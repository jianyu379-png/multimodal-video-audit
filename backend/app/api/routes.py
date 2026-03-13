"""
Flask API路由
提供视频上传、任务状态查询、检测结果获取等接口
"""

import os
import threading
from pathlib import Path
from flask import Blueprint, request, jsonify, send_from_directory

from app.services.detection_pipeline import (
    create_task, run_detection, task_store,
)

api = Blueprint("api", __name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"}


@api.route("/upload", methods=["POST"])
def upload_video():
    """上传视频并创建检测任务"""
    if "video" not in request.files:
        return jsonify({"error": "未找到视频文件"}), 400

    file = request.files["video"]
    if not file.filename:
        return jsonify({"error": "文件名为空"}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": f"不支持的文件格式: {ext}"}), 400

    import uuid
    safe_name = f"{uuid.uuid4().hex[:8]}{ext}"
    save_path = str(UPLOAD_DIR / safe_name)
    file.save(save_path)

    task_id = create_task(save_path, file.filename)

    thread = threading.Thread(target=run_detection, args=(task_id,), daemon=True)
    thread.start()

    return jsonify({
        "task_id": task_id,
        "filename": file.filename,
        "message": "视频上传成功，检测任务已启动",
    })


@api.route("/task/<task_id>/status", methods=["GET"])
def get_task_status(task_id):
    """查询任务状态与进度"""
    task = task_store.get(task_id)
    if not task:
        return jsonify({"error": "任务不存在"}), 404

    return jsonify({
        "task_id": task["id"],
        "filename": task["filename"],
        "status": task["status"],
        "progress": task["progress"],
        "current_step": task["current_step"],
        "steps": task["steps"],
        "error": task["error"],
    })


@api.route("/task/<task_id>/result", methods=["GET"])
def get_task_result(task_id):
    """获取检测结果"""
    task = task_store.get(task_id)
    if not task:
        return jsonify({"error": "任务不存在"}), 404

    if task["status"] != "completed":
        return jsonify({
            "error": "任务尚未完成",
            "status": task["status"],
        }), 400

    result = task["result"]
    clean_result = {k: v for k, v in result.items() if k != "npz_path"}

    if "text_detail" in clean_result:
        td = clean_result["text_detail"]
        td.pop("texts", None)

    return jsonify(clean_result)


@api.route("/task/<task_id>/report", methods=["GET"])
def get_full_report(task_id):
    """获取完整检测报告（含OCR文本）"""
    task = task_store.get(task_id)
    if not task:
        return jsonify({"error": "任务不存在"}), 404
    if task["status"] != "completed":
        return jsonify({"error": "任务尚未完成"}), 400

    return jsonify(task["result"])


@api.route("/tasks", methods=["GET"])
def list_tasks():
    """列出所有任务"""
    tasks = []
    for tid, task in task_store.items():
        tasks.append({
            "task_id": task["id"],
            "filename": task["filename"],
            "status": task["status"],
            "progress": task["progress"],
            "created_at": task["created_at"],
        })
    tasks.sort(key=lambda x: x["created_at"], reverse=True)
    return jsonify(tasks)
