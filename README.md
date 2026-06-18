# 📚🖼️ RAG 知識助理 + 視覺化（DG-Final）

> 深度生成模型 期末專題 — 一個同時整合 **LLM/RAG** 與 **Diffusion** 的生成式 AI App。
> 對使用者上傳的文件做檢索問答（本機 Ollama，離線、帶引用來源），
> 並能把任一主題「一鍵生成示意圖」（Stable Diffusion 1.5 + LCM 加速）。

---

## ✨ 功能特色

- **RAG 問答**：上傳 PDF / Markdown / TXT → 切塊 → 嵌入 → ChromaDB 向量檢索 → LLM 帶引用作答。
- **影像視覺化**：由 LLM 做 **Prompt Engineering**，把主題/答案轉成英文 SD 提示詞（結構化 JSON），
  再用 SD1.5 + **LCM-LoRA** 少步數快速生圖。
- **全離線 / 端側**：LLM 走本機 **Ollama**；嵌入在 CPU 跑；影像在本機 GPU 跑。
- **VRAM 友善**：嵌入用 CPU、SD pipeline 延遲載入 + `model_cpu_offload`，可在 10GB 顯卡與 7B LLM 共存。
- **Gradio 介面**：知識庫 / 問答+視覺化 / 設定 三分頁。

## 🧱 系統架構

```
文件 (PDF/MD/TXT)
   │ ingest：載入 → 切塊（含來源 metadata）
   ▼
ChromaDB 向量庫（persistent, 本機磁碟）
   │ 檢索 top-k（餘弦相似度）
   ▼
RAG Prompt 組裝 ──► Ollama LLM (qwen2.5) ──► 帶引用的答案
                                              │
                          （按「生成示意圖」） │  Prompt Engineering
                                              ▼  主題 → SD prompt (JSON)
              SD1.5 + LCM-LoRA（本機 GPU, fp16, lazy load）──► 概念示意圖
                                              │
                                              ▼
                                  Gradio App（三分頁）
```

| 元件 | 技術 |
|---|---|
| LLM 推論 | Ollama · `qwen2.5:7b-instruct`（VRAM 緊可換 `qwen2.5:3b-instruct`） |
| 嵌入 | sentence-transformers · `BAAI/bge-m3`（多語，CPU） |
| 向量庫 | ChromaDB（persistent，cosine/HNSW） |
| 影像 | diffusers · `Lykon/dreamshaper-8` + `latent-consistency/lcm-lora-sdv1-5` |
| 介面 | Gradio Blocks |

## 📂 專案結構

```
dg-final/
├── app.py                 # Gradio 入口
├── config.py              # 路徑 / 模型 / 超參數
├── rag/                   # ingest, embeddings, vectorstore, pipeline
├── llm/ollama_client.py   # Ollama 對話 + 主題→SD prompt
├── imagegen/generator.py  # SD1.5 + LCM pipeline
├── scripts/smoke_test.py  # 免 UI 端到端測試
├── samples/               # 示範文件
├── requirements.txt
├── README.md
└── WORKFLOW_LOG.md        # Agent 協作紀錄
```

---

## 🚀 本地端執行步驟

### 0. 先備條件
- Windows / Linux，NVIDIA GPU（建議 ≥ 8GB VRAM；本專案於 RTX 3080 10GB 開發）。
- **Python 3.11 / 3.12 / 3.13** 皆可（本專案於 Windows + Microsoft Store Python **3.13** 實測通過）。
- 已安裝 [Ollama](https://ollama.com/download)。

### 1. 安裝 Ollama 並下載模型
```bash
# 安裝 Ollama 後（背景服務會自動啟動，或手動 `ollama serve`）：
ollama pull qwen2.5:7b-instruct
# VRAM 吃緊可改用較小模型：
# ollama pull qwen2.5:3b-instruct
```

### 2. 建立虛擬環境並安裝依賴
```bash
python -m venv .venv
# Windows PowerShell：
.\.venv\Scripts\Activate.ps1
# （Linux/macOS：source .venv/bin/activate）

# 1) 先裝一般依賴
pip install -r requirements.txt

# 2) 最後再裝 CUDA 版 torch（force-reinstall 覆蓋掉預設 PyPI 可能帶入的 CPU/不相容版本）
#    cu124 適用 RTX 30/40 系；本專案實測 torch 2.6.0+cu124 可用。
pip install --force-reinstall torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```
> ⚠️ torch 一定要「最後」裝：若先裝 CUDA torch 再 `pip install -r requirements.txt`，
> 預設 PyPI 解析可能把它覆蓋成 CPU/不相容版，導致 `torch_cuda.dll` 載入失敗（WinError 127）。

### 3. 端到端煙霧測試（建議先跑，確認三條鏈路都通）
```bash
python scripts/smoke_test.py
# 只測 RAG、不生圖：
python scripts/smoke_test.py --no-image
```
> 首次執行會自 Hugging Face 下載嵌入模型與 SD 權重（需連網一次，之後可離線）。

### 4. 啟動 App
```bash
python app.py
```
瀏覽器開啟終端機顯示的網址（預設 http://127.0.0.1:7860）。
操作流程：**① 知識庫**上傳文件 → 建立索引 → **② 問答**輸入問題 → 取得帶引用的答案
→ 按「✨ 生成示意圖」把主題視覺化。

---

## ⚙️ 設定與調校
所有參數集中在 [`config.py`](config.py)，也可用環境變數覆寫，例如：
```bash
# Windows PowerShell
$env:DG_LLM_MODEL = "qwen2.5:3b-instruct"   # 換較小模型省 VRAM
$env:DG_IMG_STEPS = "4"                       # 生圖步數
```
App 的「③ 設定」分頁亦可即時調整模型、溫度、生圖步數與 guidance。

## 🛠️ 疑難排解
- **狀態列顯示 🔴 未連線**：確認 Ollama 服務在跑、已 `ollama pull` 模型。
- **CUDA out of memory**：把 LLM 換成 `qwen2.5:3b-instruct`，或降低生圖步數/解析度。
- **`torch.cuda.is_available()` 為 False**：torch 裝成了 CPU 版，請依步驟 2 用 CUDA index-url 重裝。
- **首次生圖很久**：在下載/載入 SD 權重，屬正常；之後會快很多。

## 📸 展示

| 知識庫建立索引 | 問答（含引用來源） |
|---|---|
| ![知識庫](assets/screenshots/02_kb_upload.png) | ![問答](assets/screenshots/03_qa_answer.png) |

| 生成示意圖 | 設定分頁 |
|---|---|
| ![生圖](assets/screenshots/04_image_gen.png) | ![設定](assets/screenshots/05_settings.png) |

啟動時的狀態列：![狀態列](assets/screenshots/01_status.png)

## 📄 授權與用途
本專案為課程作業用途，模型權重各自遵循其原始授權。
