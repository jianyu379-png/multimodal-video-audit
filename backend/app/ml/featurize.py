"""
统计池化特征工程模块
将多模态时序特征通过 mean+std 池化压缩为固定维度向量，
供分类模型和风险画像使用。

融合自 ai_video_260215/src/featurize.py 的设计思路，
适配本项目的特征提取输出格式。
"""

import numpy as np


def _pool_1d(arr: np.ndarray) -> list:
    """1D序列 → [mean, std]"""
    arr = arr.astype(np.float32).ravel()
    if len(arr) == 0:
        return [0.0, 0.0]
    return [float(np.mean(arr)), float(np.std(arr))]


def _pool_2d(arr: np.ndarray) -> list:
    """2D矩阵 (T, D) → 按列 mean+std 池化，输出 D*2 维"""
    arr = arr.astype(np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    out = []
    for col in range(arr.shape[1]):
        out.extend(_pool_1d(arr[:, col]))
    return out


def featurize_for_model(
    text_embeddings: np.ndarray,
    audio_embeddings: np.ndarray,
    visual_embeddings: np.ndarray,
    rms_values: np.ndarray,
    texts: list = None,
) -> np.ndarray:
    """
    将三模态特征池化为固定维度向量，用于分类模型输入。

    输入:
      text_embeddings:   (N, 768)
      audio_embeddings:  (N, 128)
      visual_embeddings: (N, 2048)
      rms_values:        (N,)
      texts:             list[str], 可选

    输出:
      np.ndarray, shape (D,) 固定维度特征向量
    """
    features = []

    # 文本特征池化: (N, 768) → 768*2 = 1536维
    if text_embeddings is not None and len(text_embeddings) > 0:
        features.extend(_pool_2d(text_embeddings))

    # 音频特征池化: (N, 128) → 128*2 = 256维
    if audio_embeddings is not None and len(audio_embeddings) > 0:
        features.extend(_pool_2d(audio_embeddings))

    # 视觉特征池化: (N, 2048) → 2048*2 = 4096维
    if visual_embeddings is not None and len(visual_embeddings) > 0:
        features.extend(_pool_2d(visual_embeddings))

    # 能量序列池化: (N,) → 2维
    if rms_values is not None and len(rms_values) > 0:
        features.extend(_pool_1d(rms_values))
        # 能量波动: diff的std
        if len(rms_values) > 1:
            diff = np.diff(rms_values)
            features.append(float(np.std(diff)))
            # 能量尖峰比例
            threshold = np.mean(rms_values) + 2 * np.std(rms_values)
            spike_ratio = float(np.mean(rms_values > threshold))
            features.append(spike_ratio)
        else:
            features.extend([0.0, 0.0])

    # 文本统计特征 (如果有OCR文本)
    if texts is not None:
        text_lengths = [len(t) for t in texts]
        features.extend(_pool_1d(np.array(text_lengths, dtype=np.float32)))
        non_empty_ratio = float(np.mean([1.0 if t.strip() else 0.0 for t in texts]))
        features.append(non_empty_ratio)

    return np.array(features, dtype=np.float32)


def build_sample_dict(
    text_embeddings: np.ndarray,
    audio_embeddings: np.ndarray,
    visual_embeddings: np.ndarray,
    rms_values: np.ndarray,
) -> dict:
    """
    构建与 ai_video_260215 兼容的 sample 字典格式，
    用于风险画像的证据标签生成。
    """
    sample = {}

    if text_embeddings is not None and len(text_embeddings) > 0:
        sample["text_feat"] = text_embeddings
        # text_stat: 模拟 (N, 3) 格式 — [语义偏移, 风险词信号, 情绪信号]
        n = len(text_embeddings)
        text_stat = np.zeros((n, 3), dtype=np.float32)
        if n > 1:
            for i in range(1, n):
                na = np.linalg.norm(text_embeddings[i - 1])
                nb = np.linalg.norm(text_embeddings[i])
                if na > 1e-6 and nb > 1e-6:
                    cos_sim = np.dot(text_embeddings[i - 1], text_embeddings[i]) / (na * nb)
                    text_stat[i, 0] = 1.0 - float(np.clip(cos_sim, -1, 1))
        sample["text_stat"] = text_stat

    if audio_embeddings is not None and len(audio_embeddings) > 0:
        sample["audio_feat"] = audio_embeddings

    if visual_embeddings is not None and len(visual_embeddings) > 0:
        sample["image_feat"] = visual_embeddings

    if rms_values is not None and len(rms_values) > 0:
        sample["audio_energy"] = rms_values
        if len(rms_values) > 1:
            sample["audio_energy_fluct"] = np.diff(rms_values).astype(np.float32)
            threshold = np.mean(rms_values) + 2 * np.std(rms_values)
            sample["energy_spike"] = (rms_values > threshold).astype(np.float32)
            sample["spike_ratio"] = np.array([float(np.mean(rms_values > threshold))])
        else:
            sample["audio_energy_fluct"] = np.array([0.0], dtype=np.float32)
            sample["energy_spike"] = np.array([0.0], dtype=np.float32)
            sample["spike_ratio"] = np.array([0.0])

    return sample
