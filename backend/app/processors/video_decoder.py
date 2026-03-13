"""
视频解码与预处理模块
负责视频解码、按1秒粒度切片、音频轨道分离、关键帧提取
"""

import os
import subprocess
import json
import re
from pathlib import Path


def _get_ffmpeg():
    """获取ffmpeg可执行文件路径，优先使用imageio_ffmpeg内置版本"""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


FFMPEG = _get_ffmpeg()


def get_video_info(video_path: str) -> dict:
    """获取视频元信息（时长、分辨率、帧率等），使用ffmpeg -i 解析"""
    cmd = [FFMPEG, "-i", video_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stderr

    duration_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+)\.(\d+)", output)
    if not duration_match:
        raise RuntimeError(f"无法解析视频时长: {video_path}")

    h, m, s, cs = map(int, duration_match.groups())
    duration = h * 3600 + m * 60 + s + cs / 100.0

    info = {"duration": duration, "has_video": False, "has_audio": False}

    if re.search(r"Stream.*Video:", output):
        info["has_video"] = True
        res_match = re.search(r"(\d{2,5})x(\d{2,5})", output)
        if res_match:
            info["width"] = int(res_match.group(1))
            info["height"] = int(res_match.group(2))
        fps_match = re.search(r"([\d.]+)\s*fps", output)
        info["fps"] = float(fps_match.group(1)) if fps_match else 30.0

    if re.search(r"Stream.*Audio:", output):
        info["has_audio"] = True

    return info


def extract_keyframes(video_path: str, output_dir: str, duration: float) -> list:
    """
    每秒提取1帧关键帧，保存为 frame_001.jpg, frame_002.jpg ...
    返回帧文件路径列表
    """
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        FFMPEG, "-y", "-i", video_path,
        "-vf", "fps=1",
        "-q:v", "2",
        os.path.join(output_dir, "frame_%03d.jpg")
    ]
    subprocess.run(cmd, capture_output=True, check=True)

    frames = sorted([
        os.path.join(output_dir, f)
        for f in os.listdir(output_dir)
        if f.startswith("frame_") and f.endswith(".jpg")
    ])
    return frames


def extract_audio(video_path: str, output_dir: str) -> str:
    """
    分离音频轨道，归一化为16kHz单声道WAV
    返回音频文件路径
    """
    os.makedirs(output_dir, exist_ok=True)
    audio_path = os.path.join(output_dir, "audio_full.wav")
    cmd = [
        FFMPEG, "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le",
        "-ar", "16000", "-ac", "1",
        audio_path
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return audio_path


def slice_audio(audio_path: str, output_dir: str, duration: float) -> list:
    """
    按1秒粒度切片音频
    返回切片文件路径列表
    """
    os.makedirs(output_dir, exist_ok=True)
    slices = []
    num_slices = int(duration)
    for i in range(num_slices):
        slice_path = os.path.join(output_dir, f"audio_{i:03d}.wav")
        cmd = [
            FFMPEG, "-y", "-i", audio_path,
            "-ss", str(i), "-t", "1",
            "-acodec", "pcm_s16le",
            slice_path
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        slices.append(slice_path)
    return slices


def preprocess_video(video_path: str, work_dir: str) -> dict:
    """
    视频预处理主入口
    返回包含所有中间产物路径的字典
    """
    frames_dir = os.path.join(work_dir, "frames")
    audio_dir = os.path.join(work_dir, "audio")
    audio_slices_dir = os.path.join(work_dir, "audio_slices")

    info = get_video_info(video_path)
    duration = info["duration"]

    frames = extract_keyframes(video_path, frames_dir, duration)
    audio_path = extract_audio(video_path, audio_dir)
    audio_slices = slice_audio(audio_path, audio_slices_dir, duration)

    return {
        "video_info": info,
        "frames": frames,
        "audio_full": audio_path,
        "audio_slices": audio_slices,
        "duration": duration,
        "num_segments": int(duration),
        "work_dir": work_dir,
    }
