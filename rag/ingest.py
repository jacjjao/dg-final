"""文件載入與切塊。

支援 .pdf / .md / .txt：讀出純文字後，依字元長度做有重疊的遞迴切塊，
每塊都帶上來源 metadata（檔名 + 片段序號），供之後做引用標註。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader

import config


@dataclass
class Chunk:
    """一個可索引的文字片段。"""
    text: str
    source: str          # 來源檔名
    index: int           # 該檔內的片段序號
    chunk_id: str = field(init=False)

    def __post_init__(self) -> None:
        self.chunk_id = f"{self.source}::{self.index}"


# --- 文字擷取 ---------------------------------------------------------
def read_text(path: Path) -> str:
    """依副檔名讀出純文字。"""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    if suffix in (".md", ".txt", ".markdown"):
        return path.read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"不支援的檔案格式：{path.suffix}（僅支援 pdf / md / txt）")


# --- 切塊 -------------------------------------------------------------
def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """以字元為單位的滑動視窗切塊；優先在換行/句號等邊界斷開以保語意。"""
    text = text.strip()
    if not text:
        return []

    separators = ["\n\n", "\n", "。", "！", "？", ". ", " "]
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # 在視窗尾端往回找一個自然斷點，避免硬切字句
            window = text[start:end]
            cut = -1
            for sep in separators:
                pos = window.rfind(sep)
                if pos > chunk_size * 0.5:   # 只在後半段找，避免切太短
                    cut = pos + len(sep)
                    break
            if cut != -1:
                end = start + cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_file(path: Path) -> list[Chunk]:
    """讀單一檔案 → 切塊 → 包成 Chunk 清單。"""
    text = read_text(path)
    pieces = split_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    return [Chunk(text=p, source=path.name, index=i) for i, p in enumerate(pieces)]


def chunk_files(paths: Iterable[Path]) -> list[Chunk]:
    """批次處理多個檔案。"""
    out: list[Chunk] = []
    for p in paths:
        out.extend(chunk_file(Path(p)))
    return out
