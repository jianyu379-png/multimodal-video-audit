"""
三层风险画像模块
融合自 ai_video_260215/src/risk_profile.py 的设计：
  Score Layer   — 模态级风险分值 (R_text, R_audio, R_video, R_overall)
  Evidence Layer — 可解释证据标签 (数据驱动阈值)
  Confidence Layer — 置信度估计 + 低置信度保护

三分类体系: ai_gen / ai_mod / normal
风险指数 = P(ai_mod)
"""

import json
import numpy as np
from pathlib import Path
from typing import Optional

_CFG_DIR = Path(__file__).resolve().parent

# ─── 加载数据驱动阈值 ──────────────────────────────────────────────
_risk_cfg = None

def _load_cfg() -> dict:
    global _risk_cfg
    if _risk_cfg is not None:
        return _risk_cfg

    cfg_path = _CFG_DIR / "risk_thresholds.json"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            _risk_cfg = json.load(f)
    else:
        _risk_cfg = {
            "risk_index_mid": 0.30,
            "risk_index_high": 0.70,
            "alpha": 0.40,
            "beta": 0.30,
            "gamma": 0.30,
            "energy_cv_thresh": 1.0,
            "voiceprint_jump_thresh": 0.8,
            "cross_frame_thresh": 0.8,
            "semantic_shift_thresh": 0.8,
            "risk_word_thresh": 0.8,
            "evidence_weight": 0.2,
            "low_confidence_thresh": 0.25,
        }
    return _risk_cfg


def _normalize(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(np.clip((val - lo) / (hi - lo + 1e-9), 0.0, 1.0))


# ─── Score Layer: 模态级风险分值 ───────────────────────────────────

def compute_text_risk(sample: dict, cfg: dict) -> Optional[float]:
    scores = []
    if "text_stat" in sample:
        ts = np.array(sample["text_stat"], dtype=np.float32)
        if ts.ndim == 2:
            semantic_shift = float(np.std(ts[:, 0]))
            scores.append(_normalize(semantic_shift, 0, 1.0))
    if "text_feat" in sample:
        tf = np.array(sample["text_feat"], dtype=np.float32)
        if tf.ndim == 2:
            feat_instability = float(np.mean(np.std(tf, axis=0)))
            scores.append(_normalize(feat_instability, 0, 0.5))
    return float(np.mean(scores)) if scores else None


def compute_audio_risk(sample: dict, cfg: dict) -> Optional[float]:
    scores = []
    if "audio_energy" in sample:
        ae = np.array(sample["audio_energy"], dtype=np.float32)
        cv = float(np.std(ae) / (np.mean(ae) + 1e-9))
        thresh = cfg.get("energy_cv_thresh", 0.5) or 0.5
        scores.append(_normalize(cv, 0, thresh * 2))
    if "audio_energy_fluct" in sample:
        af = np.array(sample["audio_energy_fluct"], dtype=np.float32)
        if len(af) > 1:
            fluct = float(np.mean(np.abs(np.diff(af))))
            scores.append(_normalize(fluct, 0, 0.5))
    if "audio_feat" in sample:
        af2 = np.array(sample["audio_feat"], dtype=np.float32)
        if af2.ndim == 2 and af2.shape[0] > 1:
            norms = np.linalg.norm(af2, axis=1, keepdims=True) + 1e-9
            af_norm = af2 / norms
            cos_sim = np.sum(af_norm[:-1] * af_norm[1:], axis=1)
            voiceprint_jump = float(np.mean(1.0 - cos_sim))
            thresh = cfg.get("voiceprint_jump_thresh", 0.4) or 0.4
            scores.append(_normalize(voiceprint_jump, 0, thresh * 2))
    if "spike_ratio" in sample:
        sr = float(np.array(sample["spike_ratio"]).ravel()[0])
        scores.append(_normalize(sr, 0, 1.0))
    return float(np.mean(scores)) if scores else None


def compute_video_risk(sample: dict, cfg: dict) -> Optional[float]:
    scores = []
    if "image_feat" in sample:
        vf = np.array(sample["image_feat"], dtype=np.float32)
        if vf.ndim == 2 and vf.shape[0] > 1:
            norms = np.linalg.norm(vf, axis=1, keepdims=True) + 1e-9
            vf_norm = vf / norms
            cos_sim = np.sum(vf_norm[:-1] * vf_norm[1:], axis=1)
            cross_frame_incon = float(np.mean(1.0 - cos_sim))
            thresh = cfg.get("cross_frame_thresh", 0.5) or 0.5
            scores.append(_normalize(cross_frame_incon, 0, thresh * 2))
            texture_drift = float(np.mean(np.std(vf, axis=0)))
            scores.append(_normalize(texture_drift, 0, 0.5))
    return float(np.mean(scores)) if scores else None


def compute_overall_risk(
    r_text: Optional[float],
    r_audio: Optional[float],
    r_video: Optional[float],
    cfg: dict,
) -> float:
    """缺失模态自动调整权重"""
    alpha = cfg.get("alpha", 0.4)
    beta = cfg.get("beta", 0.3)
    gamma = cfg.get("gamma", 0.3)

    modalities, weights = [], []
    if r_text is not None:
        modalities.append(r_text)
        weights.append(alpha)
    if r_audio is not None:
        modalities.append(r_audio)
        weights.append(beta)
    if r_video is not None:
        modalities.append(r_video)
        weights.append(gamma)

    if not modalities:
        return 0.5

    total_w = sum(weights)
    norm_w = [w / total_w for w in weights]
    R = sum(m * w for m, w in zip(modalities, norm_w))
    return float(np.clip(R, 0.0, 1.0))


# ─── Evidence Layer: 证据标签 (数据驱动阈值) ──────────────────────

def generate_evidence_labels(sample: dict, cfg: dict) -> list:
    labels = []

    if "text_stat" in sample:
        ts = np.array(sample["text_stat"], dtype=np.float32)
        if ts.ndim == 2:
            thresh = cfg.get("semantic_shift_thresh")
            if thresh and np.std(ts[:, 0]) > thresh:
                labels.append("ASR语义偏移过大")
            if ts.shape[1] > 1:
                thresh_rw = cfg.get("risk_word_thresh")
                if thresh_rw and np.mean(ts[:, 1]) > thresh_rw:
                    labels.append("风险词命中率高")

    if "audio_energy" in sample:
        ae = np.array(sample["audio_energy"], dtype=np.float32)
        cv = np.std(ae) / (np.mean(ae) + 1e-9)
        thresh = cfg.get("energy_cv_thresh")
        if thresh and cv > thresh:
            labels.append("能量变异系数异常")

    if "audio_feat" in sample:
        af = np.array(sample["audio_feat"], dtype=np.float32)
        if af.ndim == 2 and af.shape[0] > 1:
            norms = np.linalg.norm(af, axis=1, keepdims=True) + 1e-9
            af_norm = af / norms
            cos_sim = np.sum(af_norm[:-1] * af_norm[1:], axis=1)
            thresh = cfg.get("voiceprint_jump_thresh")
            if thresh and np.mean(1.0 - cos_sim) > thresh:
                labels.append("相邻片段声纹相似度突变")

    if "image_feat" in sample:
        vf = np.array(sample["image_feat"], dtype=np.float32)
        if vf.ndim == 2 and vf.shape[0] > 1:
            norms = np.linalg.norm(vf, axis=1, keepdims=True) + 1e-9
            vf_norm = vf / norms
            cos_sim = np.sum(vf_norm[:-1] * vf_norm[1:], axis=1)
            thresh = cfg.get("cross_frame_thresh")
            if thresh and np.mean(1.0 - cos_sim) > thresh:
                labels.append("跨帧一致性破坏明显")

    if "audio_energy_fluct" in sample:
        af2 = np.array(sample["audio_energy_fluct"], dtype=np.float32)
        if len(af2) > 1 and np.mean(np.abs(np.diff(af2))) > 0.5:
            labels.append("音频能量波动显著")

    return labels


# ─── Confidence Layer ──────────────────────────────────────────────

def compute_confidence(class_proba: np.ndarray) -> float:
    sorted_p = np.sort(class_proba)[::-1]
    return float(sorted_p[0] - sorted_p[1]) if len(sorted_p) > 1 else float(sorted_p[0])


# ─── 三分类概率估计 (规则+统计方法) ────────────────────────────────

def estimate_class_proba(
    R_overall: float,
    evidence: list,
    sample: dict,
    ai_gen_scores: dict = None,
) -> np.ndarray:
    """
    基于风险分值、证据标签和AI生成检测分数估计三分类概率。
    [P(ai_gen), P(ai_mod), P(normal)]

    核心区分逻辑:
    - ai_gen: 高AI生成分数 + 低篡改证据 (整体生成，过度一致/平滑)
    - ai_mod: 高篡改证据 + 不一致/突变信号 (局部替换/拼接)
    - normal: 低风险 + 低AI生成分数
    """
    n_evidence = len(evidence)

    # AI生成综合信号
    if ai_gen_scores is None:
        ai_gen_scores = {}
    s_text_ai = ai_gen_scores.get("text", 0.0)
    s_audio_ai = ai_gen_scores.get("audio", 0.0)
    s_visual_ai = ai_gen_scores.get("visual", 0.0)
    ai_gen_signal = 0.30 * s_text_ai + 0.30 * s_audio_ai + 0.40 * s_visual_ai

    # 篡改信号: 来自证据标签 (不一致/突变 = 篡改痕迹)
    mod_signal = 0.0
    for e in evidence:
        if "偏移" in e or "突变" in e or "破坏" in e or "波动" in e:
            mod_signal += 0.15
        if "跨帧" in e:
            mod_signal += 0.12
        if "声纹" in e:
            mod_signal += 0.10
        if "能量" in e and "变异" in e:
            mod_signal += 0.08
    mod_signal = min(mod_signal, 0.8)

    # 帧间不一致性 (篡改特有信号)
    if "image_feat" in sample:
        vf = np.array(sample["image_feat"], dtype=np.float32)
        if vf.ndim == 2 and vf.shape[0] > 1:
            norms = np.linalg.norm(vf, axis=1, keepdims=True) + 1e-9
            vf_norm = vf / norms
            cos_sim = np.sum(vf_norm[:-1] * vf_norm[1:], axis=1)
            var_cos = float(np.var(cos_sim))
            # 高方差 = 有些帧很像有些帧很不像 = 篡改
            if var_cos > 0.005:
                mod_signal += min(var_cos * 10.0, 0.2)

    # 概率分配
    # P(normal): 风险越高越低，AI生成信号越强越低
    risk_signal = max(R_overall, ai_gen_signal)
    p_normal = max(0.03, 1.0 - risk_signal * 1.8)

    remaining = 1.0 - p_normal

    # 区分 ai_gen vs ai_mod:
    # ai_gen 信号强 + mod 信号弱 → ai_gen
    # mod 信号强 → ai_mod
    # 两者都强 → 偏向 ai_mod (篡改证据更可靠)
    if ai_gen_signal > 0.1 or mod_signal > 0.1:
        gen_weight = ai_gen_signal * (1.0 - mod_signal * 0.5)
        mod_weight = mod_signal * (1.0 - ai_gen_signal * 0.3) + 0.1
        total_weight = gen_weight + mod_weight + 1e-8
        p_ai_gen = remaining * (gen_weight / total_weight)
        p_ai_mod = remaining * (mod_weight / total_weight)
    else:
        p_ai_gen = remaining * 0.3
        p_ai_mod = remaining * 0.7

    p_ai_gen = max(0.02, p_ai_gen)
    p_ai_mod = max(0.02, p_ai_mod)
    p_normal = max(0.02, p_normal)

    total = p_ai_gen + p_ai_mod + p_normal
    proba = np.array([p_ai_gen / total, p_ai_mod / total, p_normal / total], dtype=np.float32)
    return proba


# ─── 风险分级 + 治理建议 ──────────────────────────────────────────

CLASS_NAMES = ["ai_gen", "ai_mod", "normal"]

def get_risk_level_v2(
    risk_index: float,
    R_overall: float,
    evidence: list,
    confidence: float,
    cfg: dict,
) -> dict:
    ri_mid = cfg.get("risk_index_mid", 0.30)
    ri_high = cfg.get("risk_index_high", 0.70)
    evidence_weight = cfg.get("evidence_weight", 0.2)
    low_conf_thresh = cfg.get("low_confidence_thresh", 0.25)

    evidence_boost = min(len(evidence) * 0.05, evidence_weight)
    adjusted_risk = risk_index + evidence_boost

    if confidence < low_conf_thresh:
        if adjusted_risk >= ri_mid:
            level = "MID"
            actions = ["转抽检与轻治理（置信度不足）", "人工复核优先"]
            operator_hint = "中风险：模型置信度不足，建议人工复核确认"
            creator_hint = "您的内容需要进一步审核"
        else:
            level = "LOW"
            actions = ["正常分发", "常规抽检池"]
            operator_hint = "低风险：正常分发"
            creator_hint = "内容风险正常"
    else:
        if adjusted_risk >= ri_high:
            level = "HIGH"
            actions = ["限流/暂停推荐", "强制人工复核"]
            if evidence:
                actions.append("关注证据: " + ", ".join(evidence[:2]))
            operator_hint = f"高风险(risk_index={risk_index:.2f})：限流并强制复核"
            creator_hint = "您的内容存在较高风险，建议检查内容真实性"
        elif adjusted_risk >= ri_mid:
            level = "MID"
            actions = ["推荐权重下调", "提高抽检率"]
            operator_hint = f"中风险(risk_index={risk_index:.2f})：降权并抽检"
            creator_hint = "您的内容存在潜在风险，建议核查内容"
        else:
            level = "LOW"
            actions = ["正常分发", "常规抽检池"]
            operator_hint = f"低风险(risk_index={risk_index:.2f})：正常分发"
            creator_hint = "内容风险正常，无需处理"

    return {
        "risk_level": level,
        "actions": actions,
        "operator_hint": operator_hint,
        "creator_hint": creator_hint,
        "adjusted_risk": round(adjusted_risk, 4),
        "evidence_boost": round(evidence_boost, 4),
    }


# ─── 主接口: 构建完整风险画像 ─────────────────────────────────────

def build_risk_profile(sample: dict, ai_gen_scores: dict = None) -> dict:
    """
    构建单样本完整风险画像。

    输入:
      sample: dict (由 featurize.build_sample_dict 构建)
      ai_gen_scores: dict, 可选, {"text": float, "audio": float, "visual": float}
    输出: 完整风险画像字典，包含三层架构 + 三分类 + 治理建议
    """
    cfg = _load_cfg()

    # ── Score Layer ──
    r_text = compute_text_risk(sample, cfg)
    r_audio = compute_audio_risk(sample, cfg)
    r_video = compute_video_risk(sample, cfg)
    R = compute_overall_risk(r_text, r_audio, r_video, cfg)

    # ── Evidence Layer ──
    evidence = generate_evidence_labels(sample, cfg)

    # AI生成证据
    if ai_gen_scores:
        if ai_gen_scores.get("text", 0) > 0.5:
            evidence.append("文本AI生成特征显著")
        if ai_gen_scores.get("audio", 0) > 0.5:
            evidence.append("音频AI合成特征显著")
        if ai_gen_scores.get("visual", 0) > 0.5:
            evidence.append("画面AI生成特征显著")

    # ── 三分类概率估计 ──
    proba = estimate_class_proba(R, evidence, sample, ai_gen_scores)

    # ── Confidence Layer ──
    confidence = compute_confidence(proba)

    # ── 风险指数 = P(ai_mod) ──
    risk_index = float(proba[1])

    # ── 分级治理 ──
    governance = get_risk_level_v2(risk_index, R, evidence, confidence, cfg)

    # ── 缺失模态标记 ──
    available_modalities = []
    if r_text is not None:
        available_modalities.append("text")
    if r_audio is not None:
        available_modalities.append("audio")
    if r_video is not None:
        available_modalities.append("video")

    return {
        "R_text": round(r_text, 4) if r_text is not None else None,
        "R_audio": round(r_audio, 4) if r_audio is not None else None,
        "R_video": round(r_video, 4) if r_video is not None else None,
        "R_overall": round(R, 4),
        "evidence_labels": evidence,
        "confidence": round(confidence, 4),
        "risk_index": round(risk_index, 4),
        "class_proba": {
            name: round(float(p), 4) for name, p in zip(CLASS_NAMES, proba)
        },
        "governance": governance,
        "available_modalities": available_modalities,
    }
