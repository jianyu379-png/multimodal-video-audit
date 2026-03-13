"""
音频维度风险评分模块
评分维度:
  1. 能量突变检测 — 短时能量比 + CUSUM突变点检测
  2. 声纹连续性   — MFCC余弦距离 + DTW对齐代价
  3. 音文一致性   — 活跃度互信息估计 + 基频稳定性
  4. AI合成语音检测 — 过度平滑 / 缺乏微抖动 / 呼吸间隔缺失
"""

import numpy as np
from scipy.spatial.distance import cosine as cosine_dist


def _safe_cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(1.0 - np.clip(np.dot(a, b) / (na * nb), -1, 1))


def _safe_cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1, 1))


def _dtw_distance(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    n, m = len(seq_a), len(seq_b)
    if n == 0 or m == 0:
        return 0.0
    n = min(n, 100)
    m = min(m, 100)
    seq_a = seq_a[:n]
    seq_b = seq_b[:m]

    dtw = np.full((n + 1, m + 1), np.inf)
    dtw[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(float(seq_a[i - 1]) - float(seq_b[j - 1]))
            dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])
    return float(dtw[n, m]) / (n + m)


def _estimate_mutual_info(x: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    n = min(len(x), len(y))
    if n < 3:
        return 0.0
    x, y = x[:n], y[:n]

    x_d = np.digitize(x, np.linspace(np.min(x) - 1e-8, np.max(x) + 1e-8, bins + 1))
    y_d = np.digitize(y, np.linspace(np.min(y) - 1e-8, np.max(y) + 1e-8, bins + 1))

    pxy = np.zeros((bins + 2, bins + 2))
    for xi, yi in zip(x_d, y_d):
        pxy[xi, yi] += 1
    pxy /= (n + 1e-10)

    px = np.sum(pxy, axis=1)
    py = np.sum(pxy, axis=0)

    mi = 0.0
    for i in range(bins + 2):
        for j in range(bins + 2):
            if pxy[i, j] > 1e-10 and px[i] > 1e-10 and py[j] > 1e-10:
                mi += pxy[i, j] * np.log2(pxy[i, j] / (px[i] * py[j]))
    return float(mi)


# ── 1. 能量突变检测 ──────────────────────────────────────────
def score_energy_anomaly(rms_values: np.ndarray, ste_list: list) -> tuple:
    n = len(rms_values)
    if n < 2:
        return 0.0, []

    ser = []
    for i in range(1, n):
        if rms_values[i - 1] > 1e-8:
            ratio = rms_values[i] / rms_values[i - 1]
            ser.append(abs(np.log(ratio + 1e-8)))
        else:
            ser.append(0.0)
    ser = np.array(ser)

    diffs = np.diff(rms_values)
    mu = np.mean(diffs)
    sigma = np.std(diffs) + 1e-8
    cusum_pos = np.zeros(len(diffs))
    cusum_neg = np.zeros(len(diffs))
    threshold_h = 3.0 * sigma
    changepoints = []

    for i in range(len(diffs)):
        z = (diffs[i] - mu) / sigma
        cusum_pos[i] = max(0, (cusum_pos[i - 1] if i > 0 else 0) + z - 0.5)
        cusum_neg[i] = max(0, (cusum_neg[i - 1] if i > 0 else 0) - z - 0.5)
        if cusum_pos[i] > threshold_h or cusum_neg[i] > threshold_h:
            changepoints.append(i + 1)
            cusum_pos[i] = 0
            cusum_neg[i] = 0

    cp_density = len(changepoints) / (n + 1e-8)
    max_jump = float(np.max(ser)) if len(ser) > 0 else 0.0
    mean_ser = float(np.mean(ser)) if len(ser) > 0 else 0.0

    score = min(0.4 * cp_density * 5.0 + 0.3 * min(max_jump / 2.0, 1.0) + 0.3 * min(mean_ser, 1.0), 1.0)

    per_segment = [0.0]
    for i in range(len(ser)):
        is_cp = 1.0 if (i + 1) in changepoints else 0.0
        seg = min(0.5 * min(ser[i], 1.0) + 0.5 * is_cp, 1.0)
        per_segment.append(round(float(seg), 4))

    return round(float(score), 4), per_segment


# ── 2. 声纹连续性 ────────────────────────────────────────────
def score_voiceprint_continuity(
    embeddings: np.ndarray,
    pitch_values: np.ndarray = None,
) -> tuple:
    n = len(embeddings)
    if n < 2:
        return 0.0, []

    cos_dists = []
    dtw_costs = []
    for i in range(1, n):
        cos_dists.append(_safe_cosine_dist(embeddings[i - 1], embeddings[i]))
        mfcc_a = embeddings[i - 1][:20]
        mfcc_b = embeddings[i][:20]
        dtw_costs.append(_dtw_distance(mfcc_a, mfcc_b))

    cos_dists = np.array(cos_dists)
    dtw_costs = np.array(dtw_costs)

    cos_median = float(np.median(cos_dists))
    cos_mad = float(np.median(np.abs(cos_dists - cos_median)))
    cos_threshold = cos_median + 2.5 * (cos_mad + 1e-6)

    dtw_median = float(np.median(dtw_costs))
    dtw_mad = float(np.median(np.abs(dtw_costs - dtw_median)))
    dtw_threshold = dtw_median + 2.5 * (dtw_mad + 1e-6)

    cos_anomaly = float(np.mean(cos_dists > cos_threshold))
    dtw_anomaly = float(np.mean(dtw_costs > dtw_threshold))

    pitch_score = 0.0
    if pitch_values is not None and len(pitch_values) >= 2:
        valid_pitches = pitch_values[pitch_values > 0]
        if len(valid_pitches) >= 2:
            pitch_diffs = np.abs(np.diff(valid_pitches))
            pitch_median = float(np.median(valid_pitches))
            if pitch_median > 0:
                pitch_jumps = pitch_diffs / pitch_median
                pitch_score = float(np.mean(pitch_jumps > 0.3))

    score = min(0.4 * cos_anomaly + 0.35 * dtw_anomaly + 0.25 * pitch_score, 1.0)
    score = max(score, min(float(np.mean(cos_dists)) * 1.5, 1.0) * 0.3)

    per_segment = [0.0]
    for i in range(len(cos_dists)):
        c = min(cos_dists[i] / (cos_threshold + 1e-8), 1.0)
        d = min(dtw_costs[i] / (dtw_threshold + 1e-8), 1.0)
        seg = 0.5 * c + 0.5 * d
        per_segment.append(round(float(seg), 4))

    return round(float(score), 4), per_segment


# ── 3. 音文一致性 ────────────────────────────────────────────
def score_audio_text_consistency(
    audio_embeddings: np.ndarray,
    text_embeddings: np.ndarray,
    rms_values: np.ndarray,
) -> tuple:
    n = min(len(audio_embeddings), len(text_embeddings), len(rms_values))
    if n < 3:
        return 0.0, [0.0] * max(len(audio_embeddings), 1)

    audio_activity = rms_values[:n].copy()
    text_norms = np.linalg.norm(text_embeddings[:n], axis=1)

    a_max = np.max(audio_activity)
    t_max = np.max(text_norms)
    if a_max > 0:
        audio_activity = audio_activity / a_max
    if t_max > 0:
        text_norms = text_norms / t_max

    mi = _estimate_mutual_info(audio_activity, text_norms)
    max_mi = np.log2(10)
    mi_score = 1.0 - min(mi / (max_mi + 1e-8), 1.0)

    if np.std(audio_activity) > 1e-6 and np.std(text_norms) > 1e-6:
        corr = float(np.corrcoef(audio_activity, text_norms)[0, 1])
        corr = max(0.0, corr)
    else:
        corr = 0.5
    corr_score = 1.0 - corr

    audio_silent = audio_activity < 0.1
    text_active = text_norms > 0.1
    contradiction = np.logical_xor(audio_silent, ~text_active)
    contradict_ratio = float(np.mean(contradiction))

    score = min(0.35 * mi_score + 0.35 * corr_score + 0.30 * contradict_ratio, 1.0)

    per_segment = []
    for i in range(n):
        local_diff = abs(audio_activity[i] - text_norms[i])
        is_contradict = 1.0 if (audio_activity[i] < 0.1 and text_norms[i] > 0.3) or \
                                (audio_activity[i] > 0.3 and text_norms[i] < 0.1) else 0.0
        seg = min(0.5 * local_diff * 2.0 + 0.5 * is_contradict, 1.0)
        per_segment.append(round(float(seg), 4))

    while len(per_segment) < len(audio_embeddings):
        per_segment.append(0.0)

    return round(float(score), 4), per_segment


# ── 4. AI合成语音检测 ────────────────────────────────────────
def score_ai_synthesized_audio(
    embeddings: np.ndarray,
    rms_values: np.ndarray,
    pitch_values: np.ndarray = None,
    ste_list: list = None,
) -> tuple:
    """
    检测AI合成语音(TTS)的典型特征:
    1. 特征过度平滑: 相邻帧MFCC余弦相似度异常高 (自然语音有微抖动)
    2. 能量节律机械化: RMS能量变异系数极低，缺乏自然呼吸起伏
    3. 基频过度稳定: 自然语音基频有微颤(jitter)，TTS基频几乎恒定
    4. 短时能量缺乏呼吸间隔: 自然语音有周期性静默/呼吸，TTS连续输出
    """
    n = len(embeddings)
    details = {
        "feature_smoothness": 0.0,
        "energy_mechanical": 0.0,
        "pitch_stability": 0.0,
        "breath_absence": 0.0,
    }

    if n < 2:
        return 0.0, details

    # (1) 特征过度平滑: 相邻帧余弦相似度
    adj_sims = []
    for i in range(1, n):
        adj_sims.append(_safe_cosine_sim(embeddings[i - 1], embeddings[i]))
    adj_sims = np.array(adj_sims)

    mean_sim = float(np.mean(adj_sims))
    sim_std = float(np.std(adj_sims))
    # 自然语音相邻帧相似度通常0.6-0.85，TTS>0.92
    smoothness = max(0.0, (mean_sim - 0.80) / 0.20)
    # 自然语音相似度波动大，TTS波动极小
    low_jitter = max(0.0, 1.0 - sim_std * 15.0)
    feature_smooth_score = min(0.5 * smoothness + 0.5 * low_jitter, 1.0)
    details["feature_smoothness"] = round(feature_smooth_score, 4)

    # (2) 能量节律机械化
    if len(rms_values) >= 3:
        rms_mean = float(np.mean(rms_values))
        rms_std = float(np.std(rms_values))
        rms_cv = rms_std / (rms_mean + 1e-8)
        # 自然语音CV通常>0.3，TTS的CV<0.15
        mechanical_score = max(0.0, (0.30 - rms_cv) / 0.25)
        mechanical_score = min(mechanical_score, 1.0)

        # 能量自相关: TTS能量模式高度周期性
        if len(rms_values) >= 5:
            rms_norm = (rms_values - rms_mean) / (rms_std + 1e-8)
            autocorr = float(np.mean(rms_norm[:-1] * rms_norm[1:]))
            high_autocorr = max(0.0, (autocorr - 0.5) / 0.5)
            mechanical_score = 0.6 * mechanical_score + 0.4 * high_autocorr
    else:
        mechanical_score = 0.0
    details["energy_mechanical"] = round(mechanical_score, 4)

    # (3) 基频过度稳定
    pitch_stable_score = 0.0
    if pitch_values is not None and len(pitch_values) >= 3:
        valid = pitch_values[pitch_values > 0]
        if len(valid) >= 3:
            pitch_cv = float(np.std(valid) / (np.mean(valid) + 1e-8))
            # 自然语音基频CV通常>0.08，TTS<0.03
            pitch_stable_score = max(0.0, (0.08 - pitch_cv) / 0.06)
            pitch_stable_score = min(pitch_stable_score, 1.0)

            # 基频差分的标准差 (jitter): TTS几乎为0
            pitch_diffs = np.abs(np.diff(valid))
            jitter = float(np.std(pitch_diffs) / (np.mean(valid) + 1e-8))
            low_jitter_score = max(0.0, (0.05 - jitter) / 0.04)
            low_jitter_score = min(low_jitter_score, 1.0)

            pitch_stable_score = 0.5 * pitch_stable_score + 0.5 * low_jitter_score
    details["pitch_stability"] = round(pitch_stable_score, 4)

    # (4) 呼吸间隔缺失
    breath_score = 0.0
    if len(rms_values) >= 5:
        rms_max = float(np.max(rms_values))
        if rms_max > 1e-6:
            rms_norm = rms_values / rms_max
            # 自然语音中有周期性的低能量段(呼吸/停顿)
            silence_frames = rms_norm < 0.1
            silence_ratio = float(np.mean(silence_frames))
            # 自然语音静默比例通常>0.15，TTS<0.05
            breath_score = max(0.0, (0.15 - silence_ratio) / 0.12)
            breath_score = min(breath_score, 1.0)

            # 检查是否有周期性静默模式
            if np.sum(silence_frames) >= 2:
                silence_indices = np.where(silence_frames)[0]
                if len(silence_indices) >= 2:
                    gaps = np.diff(silence_indices)
                    gap_cv = float(np.std(gaps) / (np.mean(gaps) + 1e-8))
                    # 自然呼吸间隔有规律但不完全一致
                    # 完全没有静默 → 高分; 有但太规律 → 也可疑
                    pass
    details["breath_absence"] = round(breath_score, 4)

    total = (
        0.30 * feature_smooth_score
        + 0.25 * mechanical_score
        + 0.25 * pitch_stable_score
        + 0.20 * breath_score
    )
    total = min(total, 1.0)

    return round(float(total), 4), details


# ── 综合评分 ─────────────────────────────────────────────────
def compute_audio_score(
    audio_embeddings: np.ndarray,
    rms_values: np.ndarray,
    text_embeddings: np.ndarray = None,
    ste_list: list = None,
    pitch_values: np.ndarray = None,
) -> dict:
    """
    音频维度综合评分
    S_audio = 0.20*energy + 0.25*voiceprint + 0.25*consistency + 0.30*ai_synth
    """
    s_energy, energy_segments = score_energy_anomaly(rms_values, ste_list or [])
    s_voice, voice_segments = score_voiceprint_continuity(audio_embeddings, pitch_values)

    if text_embeddings is not None:
        s_consist, consist_segments = score_audio_text_consistency(
            audio_embeddings, text_embeddings, rms_values
        )
    else:
        s_consist = 0.0
        consist_segments = [0.0] * len(audio_embeddings)

    s_ai_synth, ai_synth_details = score_ai_synthesized_audio(
        audio_embeddings, rms_values, pitch_values, ste_list
    )

    total = 0.20 * s_energy + 0.25 * s_voice + 0.25 * s_consist + 0.30 * s_ai_synth

    n = len(audio_embeddings)
    per_segment = []
    for i in range(n):
        e = energy_segments[i] if i < len(energy_segments) else 0.0
        v = voice_segments[i] if i < len(voice_segments) else 0.0
        c = consist_segments[i] if i < len(consist_segments) else 0.0
        seg = 0.20 * e + 0.25 * v + 0.25 * c + 0.30 * s_ai_synth
        per_segment.append(round(float(seg), 4))

    return {
        "total_score": round(float(total), 4),
        "energy_score": round(float(s_energy), 4),
        "voiceprint_score": round(float(s_voice), 4),
        "consistency_score": round(float(s_consist), 4),
        "ai_synth_score": round(float(s_ai_synth), 4),
        "ai_synth_detail": ai_synth_details,
        "per_segment_scores": per_segment,
    }
