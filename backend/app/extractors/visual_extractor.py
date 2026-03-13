"""
视觉特征提取模块
使用预训练ResNet50提取2048维全局特征
"""

import numpy as np
import torch
from torchvision import models, transforms
from PIL import Image

_model = None
_transform = None


def _get_model():
    global _model, _transform
    if _model is None:
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        _model = torch.nn.Sequential(*list(resnet.children())[:-1])
        _model.eval()

        _transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])
    return _model, _transform


def extract_frame_feature(frame_path: str) -> np.ndarray:
    """提取单帧2048维特征"""
    model, transform = _get_model()
    img = Image.open(frame_path).convert("RGB")
    tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        feat = model(tensor)
    return feat.squeeze().numpy().astype(np.float32)


def extract_visual_features(frame_paths: list) -> dict:
    """
    视觉特征提取主入口
    返回 shape: (num_segments, 2048) 的特征矩阵
    """
    embeddings = []
    for fp in frame_paths:
        try:
            feat = extract_frame_feature(fp)
        except Exception:
            feat = np.zeros(2048, dtype=np.float32)
        embeddings.append(feat)

    return {
        "embeddings": np.array(embeddings, dtype=np.float32),  # (N, 2048)
    }
