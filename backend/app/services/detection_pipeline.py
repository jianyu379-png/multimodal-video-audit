"""
检测流水线服务
编排视频预处理 → 特征提取 → 风险评分的完整流程
"""

import os
import time
import uuid
import shutil
import numpy as np
from pathlib import Path

from app.processors.video_decoder import preprocess_video
from app.extractors.text_extractor import extract_text_features
from app.extractors.audio_extractor import extract_audio_features
from app.extractors.visual_extractor import extract_visual_features
from app.scorers.text_scorer import compute_text_score
from app.scorers.audio_scorer import compute_audio_score
from app.scorers.visual_scorer import compute_visual_score
from app.scorers.fusion_scorer import compute_fusion_score


BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"

task_store = {}


def create_task(video_path: str, filename: str) -> str:
    task_id = str(uuid.uuid4())[:8]
    task_store[task_id] = {
        "id": task_id,
        "filename": filename,
        "video_path": video_path,
        "status": "pending",
        "progress": 0,
        "current_step": "等待处理",
        "steps": {
            "preprocess": {"status": "pending", "progress": 0},
            "text_extract": {"status": "pending", "progress": 0},
            "audio_extract": {"status": "pending", "progress": 0},
            "visual_extract": {"status": "pending", "progress": 0},
            "scoring": {"status": "pending", "progress": 0},
        },
        "result": None,
        "error": None,
        "created_at": time.time(),
    }
    return task_id


def update_step(task_id: str, step: str, status: str, progress: int, step_label: str = ""):
    if task_id not in task_store:
        return
    task = task_store[task_id]
    task["steps"][step]["status"] = status
    task["steps"][step]["progress"] = progress
    if step_label:
        task["current_step"] = step_label

    completed = sum(1 for s in task["steps"].values() if s["status"] == "completed")
    total = len(task["steps"])
    task["progress"] = int(completed / total * 100)


def run_detection(task_id: str):
    """执行完整检测流水线"""
    task = task_store.get(task_id)
    if not task:
        return

    task["status"] = "running"
    video_path = task["video_path"]
    work_dir = str(DATA_DIR / "features" / task_id)
    os.makedirs(work_dir, exist_ok=True)

    try:
        # Step 1: 视频解码与切片
        update_step(task_id, "preprocess", "running", 0, "视频解码与切片")
        prep = preprocess_video(video_path, work_dir)
        update_step(task_id, "preprocess", "completed", 100)

        # Step 2: 文本语义特征提取（OCR + BERT语义编码）
        update_step(task_id, "text_extract", "running", 0, "文本语义特征提取（OCR + BERT语义编码）")
        text_feats = extract_text_features(prep["frames"])
        update_step(task_id, "text_extract", "completed", 100)

        # Step 3: 音频特征提取（128维时域特征 + 能量计算）
        update_step(task_id, "audio_extract", "running", 0, "音频特征提取（128维时域特征 + 能量计算）")
        audio_feats = extract_audio_features(prep["audio_slices"])
        update_step(task_id, "audio_extract", "completed", 100)

        # Step 4: 视觉表观特征提取（ResNet50）
        update_step(task_id, "visual_extract", "running", 0, "视觉表观特征提取（ResNet50）")
        visual_feats = extract_visual_features(prep["frames"])
        update_step(task_id, "visual_extract", "completed", 100)

        # 保存NPZ特征文件
        npz_path = os.path.join(work_dir, "features.npz")
        np.savez(
            npz_path,
            text_embeddings=text_feats["embeddings"],
            audio_embeddings=audio_feats["embeddings"],
            visual_embeddings=visual_feats["embeddings"],
            rms_values=audio_feats["rms_values"],
        )

        # Step 5: 多模态对齐融合与风险判定
        update_step(task_id, "scoring", "running", 0, "多模态对齐融合与风险判定")

        text_score = compute_text_score(
            text_feats["texts"], text_feats["embeddings"]
        )
        audio_score = compute_audio_score(
            audio_feats["embeddings"],
            audio_feats["rms_values"],
            text_feats["embeddings"],
            ste_list=audio_feats.get("ste_list"),
            pitch_values=audio_feats.get("pitch_values"),
        )
        visual_score = compute_visual_score(
            visual_feats["embeddings"],
            frame_paths=prep["frames"],
        )
        fusion_result = compute_fusion_score(
            text_score,
            audio_score,
            visual_score,
            text_embeddings=text_feats["embeddings"],
            audio_embeddings=audio_feats["embeddings"],
            visual_embeddings=visual_feats["embeddings"],
            rms_values=audio_feats["rms_values"],
        )

        update_step(task_id, "scoring", "completed", 100)

        fusion_result["video_info"] = prep["video_info"]
        fusion_result["filename"] = task["filename"]
        fusion_result["task_id"] = task_id
        fusion_result["npz_path"] = npz_path

        task["result"] = fusion_result
        task["status"] = "completed"
        task["progress"] = 100
        task["current_step"] = "检测完成"

    except Exception as e:
        task["status"] = "failed"
        task["error"] = str(e)
        task["current_step"] = f"处理失败: {str(e)[:100]}"
        raise
