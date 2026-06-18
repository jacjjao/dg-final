"""ChromaDB persistent 向量庫包裝：建索引 / 查詢 / 統計 / 清空。

刻意用「自帶嵌入」模式（embeddings 由 rag.embeddings 提供），
不依賴 Chroma 內建的嵌入函式，方便換模型與離線運作。
"""
from __future__ import annotations

import chromadb

import config
from rag import embeddings
from rag.ingest import Chunk


def _client() -> "chromadb.ClientAPI":
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def _collection():
    client = _client()
    # cosine 空間配合正規化向量
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(chunks: list[Chunk]) -> int:
    """把切好的 Chunk 嵌入並寫入向量庫，回傳新增筆數。"""
    if not chunks:
        return 0
    col = _collection()
    vectors = embeddings.embed_texts([c.text for c in chunks])
    col.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[{"source": c.source, "index": c.index} for c in chunks],
    )
    return len(chunks)


def query(text: str, top_k: int | None = None) -> list[dict]:
    """以查詢向量取回最相關的片段，含來源 metadata 與距離。"""
    top_k = top_k or config.TOP_K
    col = _collection()
    if col.count() == 0:
        return []
    qvec = embeddings.embed_query(text)
    res = col.query(
        query_embeddings=[qvec],
        n_results=min(top_k, col.count()),
        include=["documents", "metadatas", "distances"],
    )
    out: list[dict] = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        out.append({
            "text": doc,
            "source": meta.get("source", "?"),
            "index": meta.get("index", -1),
            "distance": dist,
        })
    return out


def count() -> int:
    """目前已索引的片段數。"""
    return _collection().count()


def list_sources() -> dict[str, int]:
    """列出每個來源檔各有幾個片段。"""
    col = _collection()
    if col.count() == 0:
        return {}
    metas = col.get(include=["metadatas"]).get("metadatas", [])
    counts: dict[str, int] = {}
    for m in metas:
        src = m.get("source", "?")
        counts[src] = counts.get(src, 0) + 1
    return counts


def reset() -> None:
    """清空整個 collection（重建知識庫）。"""
    client = _client()
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass
