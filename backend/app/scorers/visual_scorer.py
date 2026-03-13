"""
视觉维度风险评分模块
评分维度:
  1. 深层特征一致性 — ResNet特征余弦距离 + 局部离群因子 (LOF)
  2. 结构相似性     — SSIM指标检测画面结构篡改
  3. 颜色分布异常   — 直方图交叉熵检测色调突变
  4. 全局异常帧检测 — Isolation Forest思想的统计异常检测
  5. AI生成画面检测 — 纹理平滑度 / 频域异常 / 帧间过度一致
"""

import numpy as np
from PIL import Image


def _safe_cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return 1.0 - float(np.clip(np.dot(a, b) / (na * nb), -1, 1))


def _safe_cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1, 1))


# ── 1. 深层特征一致性 ────────────────────────────────────────
def score_deep_feature_consistency(embeddings: np.ndarray) -> tuple:
    n = len(embeddings)
    if n < 2:
        return 0.0, [], []

    adj_dists = []
    for i in range(1, n):
        adj_dists.append(_safe_cosine_dist(embeddings[i - 1], embeddings[i]))
    adj_dists = np.array(adj_dists)

    k = min(5, n - 1)
    lof_scores = np.zeros(n)
    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = _safe_cosine_dist(embeddings[i], embeddings[j])
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d

    for i in range(n):
        sorted_dists = np.sort(dist_matrix[i])
        knn_dist = np.mean(sorted_dists[1:k + 1])
        lof_scores[i] = knn_dist

    if np.std(lof_scores) > 1e-8:
        lof_z = (lof_scores - np.mean(lof_scores)) / (np.std(lof_scores) + 1e-8)
        lof_norm = np.abs(lof_z) / (np.max(np.abs(lof_z)) + 1e-8)
    else:
        lof_norm = np.zeros(n)

    median_d = float(np.median(adj_dists))
    mad = float(np.median(np.abs(adj_dists - median_d)))
    threshold = median_d + 2.5 * (mad + 1e-6)
    anomaly_ratio = float(np.mean(adj_dists > threshold))
    anomaly_indices = [i + 1 for i, d in enumerate(adj_dists) if d > threshold]

    mean_dist = float(np.mean(adj_dists))
    score = min(
        0.4 * anomaly_ratio +
        0.3 * min(mean_dist / (threshold + 1e-8), 1.0) +
        0.3 * float(np.mean(lof_norm)),
        1.0
    )

    per_segment = [round(float(lof_norm[0]), 4)]
    for i in range(len(adj_dists)):
        adj_score = min(adj_dists[i] / (threshold + 1e-8), 1.0)
        seg = 0.5 * adj_score + 0.5 * float(lof_norm[i + 1])
        per_segment.append(round(float(seg), 4))

    return round(float(score), 4), per_segment, anomaly_indices


# ── 2. 结构相似性 (SSIM) ─────────────────────────────────────
def _compute_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    mu_a = np.mean(img_a)
    mu_b = np.mean(img_b)
    sigma_a = np.std(img_a)
    sigma_b = np.std(img_b)
    sigma_ab = np.mean((img_a - mu_a) * (img_b - mu_b))

    numerator = (2 * mu_a * mu_b + C1) * (2 * sigma_ab + C2)
    denominator = (mu_a ** 2 + mu_b ** 2 + C1) * (sigma_a ** 2 + sigma_b ** 2 + C2)

    return float(numerator / (denominator + 1e-10))


def score_structural_similarity(frame_paths: list) -> tuple:
    n = len(frame_paths)
    if n < 2:
        return 0.0, []

    target_size = (128, 128)
    gray_frames = []
    for fp in frame_paths:
        try:
            img = Image.open(fp).convert("L").resize(target_size)
            gray_frames.append(np.array(img, dtype=np.float64))
        except Exception:
            gray_frames.append(np.zeros(target_size, dtype=np.float64))

    ssim_values = []
    for i in range(1, n):
        ssim_val = _compute_ssim(gray_frames[i - 1], gray_frames[i])
        ssim_values.append(ssim_val)

    ssim_arr = np.array(ssim_values)
    dissim = 1.0 - np.clip(ssim_arr, 0, 1)

    median_d = float(np.median(dissim))
    mad = float(np.median(np.abs(dissim - median_d)))
    threshold = median_d + 2.0 * (mad + 1e-6)

    anomaly_ratio = float(np.mean(dissim > threshold))
    mean_dissim = float(np.mean(dissim))

    score = min(0.5 * anomaly_ratio + 0.5 * min(mean_dissim * 3.0, 1.0), 1.0)

    per_segment = [0.0]
    for d in dissim:
        per_segment.append(round(min(float(d) * 3.0, 1.0), 4))

    return round(float(score), 4), per_segment


# ── 3. 颜色分布异常 ──────────────────────────────────────────
def _color_histogram(img: np.ndarray, bins: int = 32) -> np.ndarray:
    hists = []
    for c in range(3):
        h, _ = np.histogram(img[:, :, c], bins=bins, range=(0, 256))
        h = h.astype(np.float64)
        h /= (np.sum(h) + 1e-10)
        hists.append(h)
    return np.concatenate(hists)


def _histogram_cross_entropy(p: np.ndarray, q: np.ndarray) -> float:
    q_safe = np.clip(q, 1e-10, 1.0)
    p_safe = np.clip(p, 1e-10, 1.0)
    return float(-np.sum(p_safe * np.log(q_safe)))


def score_color_distribution(frame_paths: list) -> tuple:
    n = len(frame_paths)
    if n < 2:
        return 0.0, []

    target_size = (64, 64)
    histograms = []
    for fp in frame_paths:
        try:
            img = Image.open(fp).convert("RGB").resize(target_size)
            histograms.append(_color_histogram(np.array(img)))
        except Exception:
            histograms.append(np.ones(96) / 96.0)

    ce_values = []
    for i in range(1, n):
        ce = _histogram_cross_entropy(histograms[i - 1], histograms[i])
        ce_values.append(ce)

    ce_arr = np.array(ce_values)
    baseline_ce = float(np.log(32) * 3)
    excess_ce = np.clip(ce_arr - baseline_ce, 0, None)

    if np.max(excess_ce) > 1e-6:
        excess_norm = excess_ce / (np.max(excess_ce) + 1e-8)
    else:
        excess_norm = np.zeros_like(excess_ce)

    median_e = float(np.median(excess_norm))
    mad = float(np.median(np.abs(excess_norm - median_e)))
    threshold = median_e + 2.0 * (mad + 1e-6)
    anomaly_ratio = float(np.mean(excess_norm > threshold))

    score = min(0.5 * anomaly_ratio + 0.5 * float(np.mean(excess_norm)), 1.0)

    per_segment = [0.0]
    for e in excess_norm:
        per_segment.append(round(float(e), 4))

    return round(float(score), 4), per_segment


# ── 4. 全局异常帧检测 ────────────────────────────────────────
def score_global_anomaly(embeddings: np.ndarray) -> tuple:
    n = len(embeddings)
    if n < 3:
        return 0.0, [0.0] * n

    mean_feat = np.mean(embeddings, axis=0)
    std_feat = np.std(embeddings, axis=0) + 1e-8

    standardized = (embeddings - mean_feat) / std_feat
    distances = np.linalg.norm(standardized, axis=1)

    q1 = np.percentile(distances, 25)
    q3 = np.percentile(distances, 75)
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr

    outlier_flags = distances > upper_fence
    outlier_ratio = float(np.mean(outlier_flags))

    if np.max(distances) > 1e-6:
        dist_norm = distances / (np.max(distances) + 1e-8)
    else:
        dist_norm = np.zeros(n)

    score = min(0.5 * outlier_ratio + 0.5 * float(np.mean(dist_norm)), 1.0)
    per_segment = [round(float(d), 4) for d in dist_norm]

    return round(float(score), 4), per_segment


# ── 5. AI生成画面检测 ────────────────────────────────────────
def score_ai_generated_visual(
    embeddings: np.ndarray,
    frame_paths: list = None,
) -> tuple:
    """
    检测AI生成画面的典型特征:
    1. 帧间特征过度一致: ResNet特征余弦相似度异常高 (自然视频有自然波动)
    2. 纹理过度平滑: 图像高频分量缺失 (AI生成画面缺乏自然纹理细节)
    3. 频域异常: DCT/FFT高频能量异常低 (AI画面频谱特征与自然图像不同)
    4. 色彩分布过度均匀: 颜色直方图熵异常高 (AI生成的色彩过于"完美")
    """
    n = len(embeddings)
    details = {
        "feature_uniformity": 0.0,
        "texture_smoothness": 0.0,
        "frequency_anomaly": 0.0,
        "color_perfection": 0.0,
    }

    if n < 2:
        return 0.0, details

    # (1) 帧间特征过度一致
    adj_sims = []
    for i in range(1, n):
        adj_sims.append(_safe_cosine_sim(embeddings[i - 1], embeddings[i]))
    adj_sims = np.array(adj_sims)

    mean_sim = float(np.mean(adj_sims))
    sim_std = float(np.std(adj_sims))
    # 自然视频帧间相似度通常0.7-0.90，AI生成>0.95
    uniformity = max(0.0, (mean_sim - 0.88) / 0.12)
    uniformity = min(uniformity, 1.0)
    # 波动极小也是AI特征
    low_var = max(0.0, 1.0 - sim_std * 20.0)
    feature_uniform_score = min(0.5 * uniformity + 0.5 * low_var, 1.0)
    details["feature_uniformity"] = round(feature_uniform_score, 4)

    # (2) 特征空间集中度 (代理纹理平滑度)
    emb_mean = np.mean(embeddings, axis=0)
    dists_to_center = np.array([np.linalg.norm(e - emb_mean) for e in embeddings])
    mean_dist = float(np.mean(dists_to_center))
    dist_cv = float(np.std(dists_to_center) / (mean_dist + 1e-8))
    # AI生成的帧在特征空间中高度聚集
    concentration = max(0.0, 1.0 - mean_dist / 10.0)
    low_spread = max(0.0, 1.0 - dist_cv * 3.0)
    texture_score = min(0.5 * concentration + 0.5 * low_spread, 1.0)
    details["texture_smoothness"] = round(texture_score, 4)

    # (3) 频域异常 (基于图像的FFT高频能量比)
    freq_score = 0.0
    if frame_paths and len(frame_paths) >= 2:
        high_freq_ratios = []
        for fp in frame_paths[:min(10, len(frame_paths))]:
            try:
                img = Image.open(fp).convert("L").resize((128, 128))
                img_arr = np.array(img, dtype=np.float64)
                f_transform = np.fft.fft2(img_arr)
                f_shift = np.fft.fftshift(f_transform)
                magnitude = np.abs(f_shift)

                h, w = magnitude.shape
                cy, cx = h // 2, w // 2
                radius = min(h, w) // 4

                total_energy = np.sum(magnitude ** 2)
                # 低频区域 (中心)
                y_grid, x_grid = np.ogrid[:h, :w]
                low_mask = ((y_grid - cy) ** 2 + (x_grid - cx) ** 2) <= radius ** 2
                low_energy = np.sum(magnitude[low_mask] ** 2)
                high_energy = total_energy - low_energy

                if total_energy > 1e-6:
                    hf_ratio = high_energy / total_energy
                    high_freq_ratios.append(float(hf_ratio))
            except Exception:
                continue

        if high_freq_ratios:
            mean_hf = float(np.mean(high_freq_ratios))
            # 自然图像高频能量比通常>0.3，AI生成的<0.15
            freq_score = max(0.0, (0.30 - mean_hf) / 0.20)
            freq_score = min(freq_score, 1.0)

            # 高频能量一致性: AI生成的各帧高频比例高度一致
            if len(high_freq_ratios) >= 3:
                hf_cv = float(np.std(high_freq_ratios) / (mean_hf + 1e-8))
                hf_uniform = max(0.0, (0.15 - hf_cv) / 0.12)
                freq_score = 0.6 * freq_score + 0.4 * hf_uniform
    details["frequency_anomaly"] = round(freq_score, 4)

    # (4) 色彩分布过度均匀
    color_score = 0.0
    if frame_paths and len(frame_paths) >= 2:
        entropies = []
        for fp in frame_paths[:min(10, len(frame_paths))]:
            try:
                img = Image.open(fp).convert("RGB").resize((64, 64))
                arr = np.array(img)
                for c in range(3):
                    hist, _ = np.histogram(arr[:, :, c], bins=32, range=(0, 256))
                    hist = hist / (np.sum(hist) + 1e-10)
                    ent = -np.sum(hist[hist > 0] * np.log2(hist[hist > 0]))
                    entropies.append(ent)
            except Exception:
                continue

        if entropies:
            mean_ent = float(np.mean(entropies))
            max_ent = np.log2(32)  # 均匀分布的最大熵
            # AI生成的色彩分布更接近均匀 → 熵更高
            ent_ratio = mean_ent / (max_ent + 1e-8)
            color_score = max(0.0, (ent_ratio - 0.75) / 0.25)
            color_score = min(color_score, 1.0)

            # 各帧熵的一致性
            if len(entropies) >= 6:
                ent_cv = float(np.std(entropies) / (mean_ent + 1e-8))
                ent_uniform = max(0.0, (0.10 - ent_cv) / 0.08)
                color_score = 0.6 * color_score + 0.4 * ent_uniform
    details["color_perfection"] = round(color_score, 4)

    total = (
        0.30 * feature_uniform_score
        + 0.20 * texture_score
        + 0.30 * freq_score
        + 0.20 * color_score
    )
    total = min(total, 1.0)

    return round(float(total), 4), details


# ── 综合评分 ─────────────────────────────────────────────────
def compute_visual_score(visual_embeddings: np.ndarray, frame_paths: list = None) -> dict:
    """
    视觉维度综合评分
    S_visual = 0.20*deep + 0.15*ssim + 0.10*color + 0.15*anomaly + 0.40*ai_gen
    """
    s_deep, deep_segments, deep_anomalies = score_deep_feature_consistency(visual_embeddings)
    s_anomaly, anomaly_segments = score_global_anomaly(visual_embeddings)

    if frame_paths and len(frame_paths) >= 2:
        s_ssim, ssim_segments = score_structural_similarity(frame_paths)
        s_color, color_segments = score_color_distribution(frame_paths)
    else:
        s_ssim = 0.0
        ssim_segments = [0.0] * len(visual_embeddings)
        s_color = 0.0
        color_segments = [0.0] * len(visual_embeddings)

    s_ai_gen, ai_gen_details = score_ai_generated_visual(visual_embeddings, frame_paths)

    total = (
        0.20 * s_deep
        + 0.15 * s_ssim
        + 0.10 * s_color
        + 0.15 * s_anomaly
        + 0.40 * s_ai_gen
    )

    n = len(visual_embeddings)
    per_segment = []
    for i in range(n):
        d = deep_segments[i] if i < len(deep_segments) else 0.0
        ss = ssim_segments[i] if i < len(ssim_segments) else 0.0
        c = color_segments[i] if i < len(color_segments) else 0.0
        a = anomaly_segments[i] if i < len(anomaly_segments) else 0.0
        seg = 0.20 * d + 0.15 * ss + 0.10 * c + 0.15 * a + 0.40 * s_ai_gen
        per_segment.append(round(float(seg), 4))

    return {
        "total_score": round(float(total), 4),
        "deep_feature_score": round(float(s_deep), 4),
        "ssim_score": round(float(s_ssim), 4),
        "color_score": round(float(s_color), 4),
        "global_anomaly_score": round(float(s_anomaly), 4),
        "ai_gen_visual_score": round(float(s_ai_gen), 4),
        "ai_gen_visual_detail": ai_gen_details,
        "anomaly_frames": deep_anomalies,
        "per_segment_scores": per_segment,
    }
