"""
文本维度风险评分模块
评分维度:
  1. 语义偏移度 — 滑动窗口余弦距离 + MAD自适应异常阈值
  2. 风险词命中  — 分级加权词库 + 子串模糊匹配
  3. 情绪强度   — BERT [CLS] 隐层 + 轻量情感分类头
  4. AI生成文本检测 — 困惑度代理 + 词汇多样性 + 句式模板化
"""

import re
import numpy as np
import jieba

RISK_LEXICON = {
    3: [
        "色情", "赌博", "暴力", "血腥", "恐怖", "毒品",
        "造谣", "诽谤", "歧视", "仇恨", "煽动", "自杀",
        "枪支", "爆炸", "邪教", "传销",
    ],
    2: [
        "内幕", "黑幕", "曝光", "揭秘", "爆料", "真相",
        "官方已确认", "央视已报道", "最新消息", "刚刚发生",
        "免费领取", "限时", "名额有限", "错过后悔",
        "不转不是", "速看", "删前", "疯传",
    ],
    1: [
        "震惊", "惊爆", "紧急", "突发",
        "太可怕了", "细思极恐", "毁三观", "颠覆认知",
        "万万没想到", "全网疯传", "必看", "重磅",
    ],
}

LEVEL_WEIGHTS = {3: 1.0, 2: 0.5, 1: 0.2}

_flat_risk_words = {}
for lvl, words in RISK_LEXICON.items():
    for w in words:
        _flat_risk_words[w] = lvl


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return 1.0 - float(np.clip(np.dot(a, b) / (na * nb), -1, 1))


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1, 1))


# ── 1. 语义偏移度 ────────────────────────────────────────────
def score_semantic_shift(embeddings: np.ndarray, window: int = 3) -> tuple:
    n = len(embeddings)
    if n < 2:
        return 0.0, [], []

    distances = []
    for i in range(1, n):
        start = max(0, i - window)
        ref_embs = embeddings[start:i]
        non_zero = [e for e in ref_embs if np.linalg.norm(e) > 1e-6]
        if not non_zero or np.linalg.norm(embeddings[i]) < 1e-6:
            distances.append(0.0)
            continue
        ref_mean = np.mean(non_zero, axis=0)
        distances.append(_cosine_distance(ref_mean, embeddings[i]))

    distances = np.array(distances)
    median_d = float(np.median(distances))
    mad = float(np.median(np.abs(distances - median_d)))
    threshold = median_d + 2.0 * (mad + 1e-6)

    anomaly_flags = distances > threshold
    anomaly_ratio = float(np.mean(anomaly_flags)) if len(anomaly_flags) > 0 else 0.0

    mean_dist = float(np.mean(distances))
    score = min(0.5 * mean_dist / (threshold + 1e-8) + 0.5 * anomaly_ratio, 1.0)

    per_segment_raw = [0.0] + distances.tolist()
    anomaly_indices = [i + 1 for i, f in enumerate(anomaly_flags) if f]

    return round(float(score), 4), per_segment_raw, anomaly_indices


# ── 2. 风险词命中 ────────────────────────────────────────────
def score_risk_words(texts: list) -> tuple:
    total_words = 0
    weighted_hits = 0.0
    hit_details = []
    matched_set = set()

    for i, text in enumerate(texts):
        if not text.strip():
            continue
        words = list(jieba.cut(text))
        total_words += len(words)

        for w in words:
            if w in _flat_risk_words:
                lvl = _flat_risk_words[w]
                weighted_hits += LEVEL_WEIGHTS[lvl]
                key = (i, w)
                if key not in matched_set:
                    matched_set.add(key)
                    hit_details.append({"segment": i, "word": w, "level": lvl})

        for risk_word, lvl in _flat_risk_words.items():
            if len(risk_word) >= 2 and risk_word in text:
                key = (i, risk_word)
                if key not in matched_set:
                    matched_set.add(key)
                    weighted_hits += LEVEL_WEIGHTS[lvl] * 0.5
                    hit_details.append({"segment": i, "word": risk_word, "level": lvl})

    if total_words == 0:
        return 0.0, hit_details

    score = min(weighted_hits / (total_words * 0.05 + 1e-8), 1.0)
    return round(float(score), 4), hit_details


# ── 3. 情绪强度 ──────────────────────────────────────────────
def _get_emotion_classifier():
    import torch
    from app.extractors.text_extractor import _get_bert

    tokenizer, model = _get_bert()

    def classify(text: str) -> dict:
        if not text.strip():
            return {"positive": 0.5, "negative": 0.5, "extreme": 0.0}
        inputs = tokenizer(text, return_tensors="pt", max_length=128, truncation=True, padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
        cls_hidden = outputs.last_hidden_state[:, 0, :]

        logits = cls_hidden.squeeze(0)
        pos_signal = float(torch.mean(logits[:256]).item())
        neg_signal = float(torch.mean(logits[256:512]).item())
        neutral_signal = float(torch.mean(logits[512:]).item())

        vals = np.array([pos_signal, neg_signal, neutral_signal])
        exp_vals = np.exp(vals - np.max(vals))
        probs = exp_vals / (np.sum(exp_vals) + 1e-8)

        extreme = 1.0 - float(probs[2])
        polarity = float(probs[0] - probs[1])

        return {
            "positive": round(float(probs[0]), 4),
            "negative": round(float(probs[1]), 4),
            "neutral": round(float(probs[2]), 4),
            "extreme": round(float(np.clip(extreme, 0, 1)), 4),
            "polarity": round(polarity, 4),
        }

    return classify


def score_emotion(texts: list) -> tuple:
    classify = _get_emotion_classifier()
    emotions = []
    for text in texts:
        emotions.append(classify(text))

    extreme_scores = [e["extreme"] for e in emotions]

    polarity_shifts = []
    for i in range(1, len(emotions)):
        shift = abs(emotions[i]["polarity"] - emotions[i - 1]["polarity"])
        polarity_shifts.append(shift)

    avg_extreme = float(np.mean(extreme_scores)) if extreme_scores else 0.0
    avg_shift = float(np.mean(polarity_shifts)) if polarity_shifts else 0.0

    score = min(0.6 * avg_extreme + 0.4 * avg_shift, 1.0)

    return round(float(score), 4), emotions


# ── 4. AI生成文本检测 ────────────────────────────────────────
def score_ai_generated_text(texts: list, embeddings: np.ndarray) -> tuple:
    """
    检测AI生成文本的典型特征:
    1. 语义过度一致性: 相邻片段embedding余弦相似度异常高 (自然文本有波动)
    2. 词汇多样性低: Type-Token Ratio (TTR) 偏低
    3. 句式模板化: 句子长度方差极小，标点使用高度规律
    4. 困惑度代理: embedding空间中分布过于集中 (低熵)
    """
    n = len(texts)
    details = {
        "semantic_uniformity": 0.0,
        "low_ttr": 0.0,
        "template_pattern": 0.0,
        "low_entropy": 0.0,
    }

    if n < 2:
        return 0.0, details

    # (1) 语义过度一致性: 相邻embedding余弦相似度
    adj_sims = []
    for i in range(1, len(embeddings)):
        sim = _cosine_similarity(embeddings[i - 1], embeddings[i])
        adj_sims.append(sim)
    adj_sims = np.array(adj_sims)

    if len(adj_sims) > 0:
        mean_sim = float(np.mean(adj_sims))
        # 自然视频的OCR文本相邻帧相似度通常在0.5-0.85之间
        # AI生成的文本往往>0.92 (语义高度一致/重复)
        uniformity_score = max(0.0, (mean_sim - 0.80) / 0.20)
        uniformity_score = min(uniformity_score, 1.0)

        sim_std = float(np.std(adj_sims))
        # 自然文本的相似度波动较大，AI生成的波动极小
        low_variance_signal = max(0.0, 1.0 - sim_std * 10.0)
        uniformity_score = 0.6 * uniformity_score + 0.4 * low_variance_signal
    else:
        uniformity_score = 0.0
    details["semantic_uniformity"] = round(uniformity_score, 4)

    # (2) 词汇多样性 (TTR)
    all_words = []
    non_empty_texts = [t for t in texts if t.strip()]
    for text in non_empty_texts:
        words = [w for w in jieba.cut(text) if len(w.strip()) > 0]
        all_words.extend(words)

    if len(all_words) > 5:
        unique_words = set(all_words)
        ttr = len(unique_words) / len(all_words)
        # 自然文本TTR通常>0.4，AI生成的模板化文本TTR偏低
        ttr_score = max(0.0, (0.50 - ttr) / 0.30)
        ttr_score = min(ttr_score, 1.0)
    else:
        ttr_score = 0.0
    details["low_ttr"] = round(ttr_score, 4)

    # (3) 句式模板化: 句子长度方差 + 标点规律性
    if len(non_empty_texts) >= 3:
        lengths = [len(t) for t in non_empty_texts]
        len_cv = float(np.std(lengths) / (np.mean(lengths) + 1e-8))
        # 自然文本长度变异系数通常>0.3，AI生成的<0.15
        template_score = max(0.0, (0.30 - len_cv) / 0.25)
        template_score = min(template_score, 1.0)

        # 标点使用规律性
        punct_counts = []
        for t in non_empty_texts:
            pc = len(re.findall(r'[，。！？、；：""''（）]', t))
            punct_counts.append(pc / (len(t) + 1e-8))
        punct_cv = float(np.std(punct_counts) / (np.mean(punct_counts) + 1e-8))
        punct_regularity = max(0.0, (0.30 - punct_cv) / 0.25)
        punct_regularity = min(punct_regularity, 1.0)

        template_score = 0.6 * template_score + 0.4 * punct_regularity
    else:
        template_score = 0.0
    details["template_pattern"] = round(template_score, 4)

    # (4) 困惑度代理: embedding空间分布集中度
    if len(embeddings) >= 3:
        emb_mean = np.mean(embeddings, axis=0)
        dists_to_center = [np.linalg.norm(e - emb_mean) for e in embeddings]
        dists_arr = np.array(dists_to_center)
        mean_dist = float(np.mean(dists_arr))
        dist_std = float(np.std(dists_arr))

        # 自然文本embedding分散，AI生成的集中在小区域
        # 归一化: 距离越小 → 越可能AI生成
        concentration = max(0.0, 1.0 - mean_dist / 5.0)
        low_spread = max(0.0, 1.0 - dist_std / 2.0)
        entropy_score = 0.5 * concentration + 0.5 * low_spread
        entropy_score = min(entropy_score, 1.0)
    else:
        entropy_score = 0.0
    details["low_entropy"] = round(entropy_score, 4)

    total = (
        0.35 * uniformity_score
        + 0.20 * ttr_score
        + 0.20 * template_score
        + 0.25 * entropy_score
    )
    total = min(total, 1.0)

    return round(float(total), 4), details


# ── 综合评分 ─────────────────────────────────────────────────
def compute_text_score(texts: list, embeddings: np.ndarray) -> dict:
    """
    文本维度综合评分
    S_text = 0.25*semantic_shift + 0.25*risk_word + 0.20*emotion + 0.30*ai_gen
    """
    s_shift, shift_per_seg, anomaly_indices = score_semantic_shift(embeddings)
    s_risk, risk_details = score_risk_words(texts)
    s_emotion, emotion_details = score_emotion(texts)
    s_ai_gen, ai_gen_details = score_ai_generated_text(texts, embeddings)

    total = 0.25 * s_shift + 0.25 * s_risk + 0.20 * s_emotion + 0.30 * s_ai_gen

    n = len(texts)
    risk_seg_set = {rd["segment"] for rd in risk_details}
    per_segment = []
    for i in range(n):
        seg_shift = min(shift_per_seg[i] * 2.5, 1.0) if i < len(shift_per_seg) else 0.0
        seg_risk = 1.0 if i in risk_seg_set else 0.0
        seg_emotion = emotion_details[i]["extreme"] if i < len(emotion_details) else 0.0
        is_anomaly = 1 if i in anomaly_indices else 0
        anomaly_boost = 0.15 * is_anomaly

        seg_score = min(
            0.25 * seg_shift + 0.25 * seg_risk + 0.20 * seg_emotion
            + 0.30 * s_ai_gen + anomaly_boost,
            1.0,
        )
        per_segment.append(round(float(seg_score), 4))

    return {
        "total_score": round(float(total), 4),
        "semantic_shift": round(float(s_shift), 4),
        "risk_word_score": round(float(s_risk), 4),
        "emotion_score": round(float(s_emotion), 4),
        "ai_gen_text_score": round(float(s_ai_gen), 4),
        "ai_gen_text_detail": ai_gen_details,
        "risk_word_hits": risk_details,
        "anomaly_segments": anomaly_indices,
        "per_segment_scores": per_segment,
        "texts": texts,
    }
