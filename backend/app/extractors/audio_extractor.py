"""
音频特征提取模块
提取128维时域+频域特征向量，包含MFCC及其动态特征、频谱统计量、能量特征
"""

import numpy as np
import librosa


def extract_audio_features_from_slice(audio_path: str, sr: int = 16000) -> dict:
    """
    从单个音频切片提取128维特征向量及辅助统计量

    特征构成 (精确128维):
      MFCC均值 20维 + MFCC标准差 20维
      + Delta-MFCC均值 20维 + Delta-MFCC标准差 20维
      + Mel频谱均值 20维 + 色度特征 12维
      + 频谱对比度 7维 + 频谱质心 1维 + 频谱带宽 1维
      + 频谱滚降点 1维 + 频谱平坦度 1维
      + 过零率 1维 + RMS 1维
      + 谐波能量比 1维 + 短时能量变化率 1维 + 静音帧占比 1维
      = 128维
    """
    y, _ = librosa.load(audio_path, sr=sr, mono=True)

    if len(y) < sr * 0.05:
        return {
            "feature": np.zeros(128, dtype=np.float32),
            "rms": 0.0,
            "ste_series": np.array([0.0]),
            "zcr_series": np.array([0.0]),
            "pitch_hz": 0.0,
        }

    features = []

    # MFCC (20维均值 + 20维标准差 = 40维)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    features.append(np.mean(mfcc, axis=1))
    features.append(np.std(mfcc, axis=1))

    # Delta-MFCC (20维均值 + 20维标准差 = 40维) — 捕捉时域动态变化
    delta_mfcc = librosa.feature.delta(mfcc)
    features.append(np.mean(delta_mfcc, axis=1))
    features.append(np.std(delta_mfcc, axis=1))

    # Mel频谱 (20维均值)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=20)
    features.append(np.mean(librosa.power_to_db(mel + 1e-10), axis=1))

    # 色度特征 (12维)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features.append(np.mean(chroma, axis=1))

    # 频谱对比度 (7维)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    features.append(np.mean(contrast, axis=1))

    # 频谱质心 (1维)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features.append(np.mean(centroid, axis=1))

    # 频谱带宽 (1维)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    features.append(np.mean(bandwidth, axis=1))

    # 频谱滚降点 (1维) — 85%能量截止频率
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)
    features.append(np.mean(rolloff, axis=1))

    # 频谱平坦度 (1维) — 区分噪声与谐波信号
    flatness = librosa.feature.spectral_flatness(y=y)
    features.append(np.mean(flatness, axis=1))

    # 过零率 (1维)
    zcr = librosa.feature.zero_crossing_rate(y)
    features.append(np.mean(zcr, axis=1))

    # RMS能量 (1维)
    rms_feat = librosa.feature.rms(y=y)
    features.append(np.mean(rms_feat, axis=1))

    # 谐波能量比 (1维) — 谐波/打击分离后的能量占比
    y_harm, y_perc = librosa.effects.hpss(y)
    harm_energy = float(np.sum(y_harm ** 2))
    total_energy = float(np.sum(y ** 2)) + 1e-10
    features.append(np.array([harm_energy / total_energy]))

    # 短时能量变化率 (1维) — 相邻帧能量差的标准差
    frame_length = int(sr * 0.025)
    hop_length = int(sr * 0.01)
    ste = np.array([
        np.sum(y[i:i + frame_length] ** 2)
        for i in range(0, max(1, len(y) - frame_length), hop_length)
    ])
    ste_diff = np.diff(ste) if len(ste) > 1 else np.array([0.0])
    features.append(np.array([float(np.std(ste_diff))]))

    # 静音帧占比 (1维) — 低于RMS阈值的帧比例
    rms_frames = rms_feat.flatten()
    silence_threshold = 0.02 * np.max(rms_frames) if np.max(rms_frames) > 0 else 0.0
    silence_ratio = float(np.mean(rms_frames < silence_threshold))
    features.append(np.array([silence_ratio]))

    feat_vec = np.concatenate(features)
    assert len(feat_vec) == 128, f"Expected 128-dim, got {len(feat_vec)}-dim"

    rms_value = float(np.sqrt(np.mean(y ** 2)))

    # 基频估计 (用于声纹分析)
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
    pitch_values = pitches[magnitudes > np.median(magnitudes)]
    pitch_hz = float(np.median(pitch_values[pitch_values > 0])) if len(pitch_values[pitch_values > 0]) > 0 else 0.0

    return {
        "feature": feat_vec.astype(np.float32),
        "rms": rms_value,
        "ste_series": ste.astype(np.float32),
        "zcr_series": zcr.flatten().astype(np.float32),
        "pitch_hz": pitch_hz,
    }


def extract_audio_features(audio_slices: list) -> dict:
    """
    音频特征提取主入口
    返回128维特征矩阵、RMS序列、短时能量序列、基频序列
    """
    embeddings = []
    rms_values = []
    ste_list = []
    pitch_list = []

    for audio_path in audio_slices:
        result = extract_audio_features_from_slice(audio_path)
        embeddings.append(result["feature"])
        rms_values.append(result["rms"])
        ste_list.append(result["ste_series"])
        pitch_list.append(result["pitch_hz"])

    return {
        "embeddings": np.array(embeddings, dtype=np.float32),
        "rms_values": np.array(rms_values, dtype=np.float32),
        "ste_list": ste_list,
        "pitch_values": np.array(pitch_list, dtype=np.float32),
    }
