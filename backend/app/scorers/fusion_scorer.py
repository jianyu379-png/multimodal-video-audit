"""
多模态对齐融合与风险判定模块 (v2)
整合三层风险画像架构:
  1. 原有加权融合 + 跨模态惩罚 + 联合判定
  2. 三层风险画像: Score/Evidence/Confidence Layer
  3. 三分类体系: ai_gen / ai_mod / normal
  4. 数据驱动阈值 + 证据标签 + 低置信度保护
"""

import numpy as np
from app.ml.featurize import build_sample_dict
from app.ml.risk_profile import build_risk_profile


BASE_WEIGHTS = {
    "text": 0.40,
    "audio": 0.30,
    "visual": 0.30,
}


def get_risk_level(score: float) -> dict:
    if score < 0.3:
        return {"level": "低风险", "color": "#52c41a", "action": "通过"}
    elif score < 0.6:
        return {"level": "中风险", "color": "#faad14", "action": "人工复审"}
    else:
        return {"level": "高风险", "color": "#f5222d", "action": "标记预警"}


def _adaptive_weights(s_text: float, s_audio: float, s_visual: float) -> dict:
    scores = np.array([s_text, s_audio, s_visual])
    base = np.array([BASE_WEIGHTS["text"], BASE_WEIGHTS["audio"], BASE_WEIGHTS["visual"]])

    if np.max(scores) < 0.1:
        return {"text": base[0], "audio": base[1], "visual": base[2]}

    score_softmax = np.exp(scores * 3) / (np.sum(np.exp(scores * 3)) + 1e-8)
    uniform = np.array([1 / 3, 1 / 3, 1 / 3])

    alpha = 0.3
    adjusted = base * (1 - alpha) + base * (score_softmax / uniform) * alpha
    adjusted = adjusted / (np.sum(adjusted) + 1e-8)

    max_deviation = 0.3
    for i in range(3):
        lower = base[i] * (1 - max_deviation)
        upper = base[i] * (1 + max_deviation)
        adjusted[i] = np.clip(adjusted[i], lower, upper)

    adjusted = adjusted / (np.sum(adjusted) + 1e-8)

    return {
        "text": round(float(adjusted[0]), 4),
        "audio": round(float(adjusted[1]), 4),
        "visual": round(float(adjusted[2]), 4),
    }


def _cross_modal_penalty(
    text_segments: list,
    audio_segments: list,
    visual_segments: list,
    threshold: float = 0.4,
) -> tuple:
    n = max(len(text_segments), len(audio_segments), len(visual_segments))
    penalties = []
    joint_flags = []

    for i in range(n):
        t = text_segments[i] if i < len(text_segments) else 0.0
        a = audio_segments[i] if i < len(audio_segments) else 0.0
        v = visual_segments[i] if i < len(visual_segments) else 0.0

        high_count = sum(1 for s in [t, a, v] if s > threshold)

        if high_count >= 3:
            penalties.append(1.30)
            joint_flags.append("triple")
        elif high_count >= 2:
            penalties.append(1.15)
            joint_flags.append("double")
        else:
            penalties.append(1.0)
            joint_flags.append("none")

    return penalties, joint_flags


def _joint_anomaly_detection(
    text_result: dict,
    audio_result: dict,
    visual_result: dict,
) -> dict:
    text_high = text_result["total_score"] > 0.5
    audio_high = audio_result["total_score"] > 0.5
    visual_high = visual_result["total_score"] > 0.5

    high_count = sum([text_high, audio_high, visual_high])

    if high_count >= 3:
        joint_level = "强协同异常"
        joint_boost = 0.10
    elif high_count >= 2:
        joint_level = "双模态协同异常"
        joint_boost = 0.05
    elif high_count == 1:
        joint_level = "单模态异常"
        joint_boost = 0.0
    else:
        joint_level = "无显著异常"
        joint_boost = 0.0

    score_variance = float(np.var([
        text_result["total_score"],
        audio_result["total_score"],
        visual_result["total_score"],
    ]))

    if score_variance > 0.04 and high_count >= 1:
        divergence_note = "模态间评分离散度较高，建议关注单模态异常来源"
    else:
        divergence_note = "模态间评分一致性良好"

    return {
        "joint_level": joint_level,
        "joint_boost": joint_boost,
        "high_modalities": [
            m for m, h in [("text", text_high), ("audio", audio_high), ("visual", visual_high)] if h
        ],
        "score_variance": round(score_variance, 4),
        "divergence_note": divergence_note,
    }


def compute_fusion_score(
    text_result: dict,
    audio_result: dict,
    visual_result: dict,
    text_embeddings: np.ndarray = None,
    audio_embeddings: np.ndarray = None,
    visual_embeddings: np.ndarray = None,
    rms_values: np.ndarray = None,
) -> dict:
    """
    多模态对齐融合与风险判定主入口 (v2)

    新增: 三层风险画像 + 三分类 + 治理建议
    """
    s_text = text_result["total_score"]
    s_audio = audio_result["total_score"]
    s_visual = visual_result["total_score"]

    # 1. 自适应权重
    weights = _adaptive_weights(s_text, s_audio, s_visual)

    # 2. 基础加权融合
    base_score = (
        weights["text"] * s_text
        + weights["audio"] * s_audio
        + weights["visual"] * s_visual
    )

    # 3. 异常联合判定
    joint = _joint_anomaly_detection(text_result, audio_result, visual_result)

    # 4. 联合加成
    total = min(base_score + joint["joint_boost"], 1.0)
    total = round(float(total), 4)

    risk = get_risk_level(total)

    # 5. 时间轴逐片段融合
    text_segs = text_result.get("per_segment_scores", [])
    audio_segs = audio_result.get("per_segment_scores", [])
    visual_segs = visual_result.get("per_segment_scores", [])

    penalties, joint_flags = _cross_modal_penalty(text_segs, audio_segs, visual_segs)

    n = max(len(text_segs), len(audio_segs), len(visual_segs))
    timeline = []
    risk_segments = []

    for i in range(n):
        t = text_segs[i] if i < len(text_segs) else 0.0
        a = audio_segs[i] if i < len(audio_segs) else 0.0
        v = visual_segs[i] if i < len(visual_segs) else 0.0

        fused = weights["text"] * t + weights["audio"] * a + weights["visual"] * v
        penalty = penalties[i] if i < len(penalties) else 1.0
        fused = min(fused * penalty, 1.0)
        fused = round(float(fused), 4)

        seg_data = {
            "segment": i,
            "time_range": f"{i}s-{i+1}s",
            "text_score": round(float(t), 4),
            "audio_score": round(float(a), 4),
            "visual_score": round(float(v), 4),
            "fused_score": fused,
            "penalty": round(float(penalty), 2),
            "joint_flag": joint_flags[i] if i < len(joint_flags) else "none",
            "risk_level": get_risk_level(fused),
        }
        timeline.append(seg_data)

        if fused >= 0.3:
            risk_segments.append(seg_data)

    # 贡献度
    contribution = {
        "text": round(weights["text"] * s_text / (total + 1e-8) * 100, 1),
        "audio": round(weights["audio"] * s_audio / (total + 1e-8) * 100, 1),
        "visual": round(weights["visual"] * s_visual / (total + 1e-8) * 100, 1),
    }

    # ─── 收集AI生成检测分数 ──────────────────────────────────────
    ai_gen_scores = {
        "text": text_result.get("ai_gen_text_score", 0.0),
        "audio": audio_result.get("ai_synth_score", 0.0),
        "visual": visual_result.get("ai_gen_visual_score", 0.0),
    }

    # ─── 三层风险画像 ──────────────────────────────────────────
    risk_profile = None
    if text_embeddings is not None or audio_embeddings is not None or visual_embeddings is not None:
        sample = build_sample_dict(
            text_embeddings=text_embeddings,
            audio_embeddings=audio_embeddings,
            visual_embeddings=visual_embeddings,
            rms_values=rms_values if rms_values is not None else np.array([]),
        )
        risk_profile = build_risk_profile(sample, ai_gen_scores=ai_gen_scores)

    # 如果有风险画像，用画像的分级覆盖简单阈值分级
    if risk_profile:
        gov = risk_profile["governance"]
        level_map = {"HIGH": "高风险", "MID": "中风险", "LOW": "低风险"}
        color_map = {"HIGH": "#f5222d", "MID": "#faad14", "LOW": "#52c41a"}
        profile_level = gov["risk_level"]
        risk["level"] = level_map.get(profile_level, risk["level"])
        risk["color"] = color_map.get(profile_level, risk["color"])
        risk["action"] = gov["actions"][0] if gov["actions"] else risk["action"]

    return {
        "total_score": total,
        "risk_level": risk["level"],
        "risk_color": risk["color"],
        "risk_action": risk["action"],
        "modality_scores": {
            "text": s_text,
            "audio": s_audio,
            "visual": s_visual,
        },
        "modality_weights": weights,
        "base_weights": BASE_WEIGHTS,
        "contribution": contribution,
        "joint_analysis": joint,
        "timeline": timeline,
        "risk_segments": risk_segments,
        "text_detail": text_result,
        "audio_detail": audio_result,
        "visual_detail": visual_result,
        # ─── 新增: 三层风险画像 ──
        "risk_profile": risk_profile,
    }
