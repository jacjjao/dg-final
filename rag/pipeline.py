"""RAG 問答流程：檢索 → 組裝帶引用的 prompt → 呼叫 LLM → 回傳答案 + 來源。"""
from __future__ import annotations

from dataclasses import dataclass

import config
from llm import ollama_client
from rag import vectorstore

_SYSTEM = (
    "你是一個嚴謹的知識助理。請『只根據提供的參考片段』回答使用者問題，"
    "並在引用內容處標註來源編號，例如 [1]、[2]。"
    "若參考片段不足以回答，請明確說「根據現有文件無法回答」，不要編造。"
    "請用繁體中文作答。"
)


@dataclass
class RagResult:
    answer: str
    sources: list[dict]      # 檢索到的片段（含 source / text / distance）
    used_context: bool       # 是否有檢索到任何片段


def _format_context(hits: list[dict]) -> str:
    """把檢索片段編號後串成 context 區塊。"""
    blocks = []
    for i, h in enumerate(hits, start=1):
        blocks.append(f"[{i}] (來源：{h['source']})\n{h['text']}")
    return "\n\n".join(blocks)


def answer(question: str, top_k: int | None = None, model: str | None = None) -> RagResult:
    """對單一問題做 RAG 問答。"""
    hits = vectorstore.query(question, top_k=top_k or config.TOP_K)
    if not hits:
        return RagResult(
            answer="知識庫是空的，或找不到相關內容。請先到「知識庫」分頁上傳並建立索引。",
            sources=[],
            used_context=False,
        )

    context = _format_context(hits)
    user_msg = (
        f"參考片段：\n{context}\n\n"
        f"問題：{question}\n\n"
        "請依指示作答，並標註引用來源編號。"
    )
    reply = ollama_client.chat(
        [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        model=model,
    )
    return RagResult(answer=reply, sources=hits, used_context=True)
