"""
文本特征提取模块
OCR字幕提取 + BERT-base-chinese Embedding (768维)
"""

import numpy as np
import torch

_ocr_engine = None
_tokenizer = None
_bert_model = None


def _get_ocr():
    global _ocr_engine
    if _ocr_engine is None:
        from paddleocr import PaddleOCR
        _ocr_engine = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)
    return _ocr_engine


def _get_bert():
    global _tokenizer, _bert_model
    if _bert_model is None:
        from transformers import BertTokenizer, BertModel
        _tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
        _bert_model = BertModel.from_pretrained("bert-base-chinese")
        _bert_model.eval()
    return _tokenizer, _bert_model


def ocr_from_frames(frame_paths: list) -> list:
    """对每一帧进行OCR识别，返回每帧的文本"""
    ocr = _get_ocr()
    texts = []
    for fp in frame_paths:
        try:
            result = ocr.ocr(fp, cls=True)
            if result and result[0]:
                frame_text = " ".join([line[1][0] for line in result[0]])
            else:
                frame_text = ""
        except Exception:
            frame_text = ""
        texts.append(frame_text)
    return texts


def _bert_encode(text: str) -> np.ndarray:
    """使用BERT-base-chinese提取[CLS]向量作为句子级768维表征"""
    tokenizer, model = _get_bert()
    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=512,
        truncation=True,
        padding=True,
    )
    with torch.no_grad():
        outputs = model(**inputs)
    cls_embedding = outputs.last_hidden_state[:, 0, :].squeeze(0)
    return cls_embedding.numpy().astype(np.float32)


def extract_text_embeddings(texts: list) -> np.ndarray:
    """
    将文本列表转为768维Embedding矩阵 (BERT-base-chinese [CLS] pooling)
    返回 shape: (num_segments, 768)
    """
    embeddings = []
    for text in texts:
        if text.strip():
            emb = _bert_encode(text)
        else:
            emb = np.zeros(768, dtype=np.float32)
        embeddings.append(emb)
    return np.array(embeddings, dtype=np.float32)


def extract_text_features(frame_paths: list) -> dict:
    """
    文本特征提取主入口
    返回OCR文本列表和BERT Embedding矩阵
    """
    texts = ocr_from_frames(frame_paths)
    embeddings = extract_text_embeddings(texts)
    return {
        "texts": texts,
        "embeddings": embeddings,  # (N, 768)
    }
