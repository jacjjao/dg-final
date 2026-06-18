"""集中管理所有路徑、模型名稱與超參數。

調整模型 / 步數 / top-k 等只需改這裡一個檔案。
"""
from __future__ import annotations

import os
from pathlib import Path

# --- 路徑 --------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHROMA_DIR = DATA_DIR / "chroma"
UPLOAD_DIR = DATA_DIR / "uploads"
SAMPLES_DIR = ROOT / "samples"
ASSETS_DIR = ROOT / "assets"

for _d in (DATA_DIR, CHROMA_DIR, UPLOAD_DIR, ASSETS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- LLM（Ollama，OpenAI 相容 / 原生 API）-----------------------------
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
# 主力模型；VRAM 緊張時可改成 "qwen2.5:3b-instruct"
LLM_MODEL = os.getenv("DG_LLM_MODEL", "qwen2.5:7b-instruct")
LLM_TEMPERATURE = float(os.getenv("DG_LLM_TEMPERATURE", "0.3"))

# --- 嵌入模型（sentence-transformers，跑 CPU 以保留 VRAM）-------------
# 多語（含中文）；退而求其次：intfloat/multilingual-e5-small
EMBED_MODEL = os.getenv("DG_EMBED_MODEL", "BAAI/bge-m3")
EMBED_DEVICE = os.getenv("DG_EMBED_DEVICE", "cpu")

# --- 向量庫（ChromaDB persistent）------------------------------------
COLLECTION_NAME = "dg_knowledge"

# --- 切塊 -------------------------------------------------------------
CHUNK_SIZE = 500          # 每塊約略字元/詞數
CHUNK_OVERLAP = 80        # 相鄰塊重疊，避免語意被切斷

# --- 檢索 -------------------------------------------------------------
TOP_K = 4

# --- 影像生成（SD1.5 + LCM-LoRA）-------------------------------------
# SD1.5 系社群 checkpoint（插圖品質佳）；runwayml 原版已自 HF 下架
SD_MODEL = os.getenv("DG_SD_MODEL", "Lykon/dreamshaper-8")
LCM_LORA = "latent-consistency/lcm-lora-sdv1-5"
IMG_STEPS = int(os.getenv("DG_IMG_STEPS", "6"))      # LCM 少步數即可
IMG_GUIDANCE = float(os.getenv("DG_IMG_GUIDANCE", "1.5"))  # LCM 建議 1.0~2.0
IMG_HEIGHT = 512
IMG_WIDTH = 512
