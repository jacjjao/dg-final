"""嵌入模型包裝（sentence-transformers，預設跑 CPU 以保留 GPU VRAM）。

用單例延遲載入，避免每次查詢都重載模型；首次呼叫才把模型載入記憶體。
"""
from __future__ import annotations

from threading import Lock

import config

_model = None
_lock = Lock()


def _get_model():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                # 延遲匯入：未用到影像/嵌入功能時不必付載入成本
                from sentence_transformers import SentenceTransformer
                _model = SentenceTransformer(config.EMBED_MODEL, device=config.EMBED_DEVICE)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """把多段文字編碼成向量（給「建索引」用）。"""
    model = _get_model()
    vecs = model.encode(
        texts,
        normalize_embeddings=True,   # 餘弦相似度檢索建議正規化
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vecs.tolist()


def embed_query(text: str) -> list[float]:
    """把單一查詢編碼成向量（給「檢索」用）。"""
    return embed_texts([text])[0]
