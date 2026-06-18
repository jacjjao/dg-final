# Agent 協作紀錄（Workflow Log）

本文件記錄以 **AI Coding Agent（Claude Code，模型 Opus 4.8）** 開發本專題的過程，
對應作業要求的四個階段：發想 → 架構設計 → 實作 → 封裝。
重點呈現：關鍵 Prompt、使用的工具組合、以及 Agent 協助解決的技術問題。

---

## 工具組合（Tooling）
- **Agent / CLI**：Claude Code（終端機/IDE Agent），驅動程式碼生成與專案結構建置。
- **LLM 後端（產品內）**：本機 **Ollama**（`qwen2.5:7b-instruct`），OpenAI 相容 API。
- **影像生成**：Hugging Face `diffusers`（SD1.5 + LCM-LoRA）。
- **檢索**：`sentence-transformers`（bge-m3）+ `ChromaDB`。
- **介面**：Gradio。
- **環境**：Windows 11 + RTX 3080 (10GB)。

---

## 階段一：發想與企劃

**初始 Context（給 Agent）**：課程期末作業需整合 LLM 與 Diffusion/Flow Matching，
須用 Agent 流程開發並產出可互動 App；機器為 Windows + RTX 3080 (10GB)。

**Agent 行為**：先偵測環境（Python/Ollama/GPU/git）確認可行性，
再以選項方式收斂方向。最終定案：

| 決策 | 選擇 | 理由 |
|---|---|---|
| 主題 | RAG 知識助理 + 視覺化 | 一個 App 同時涵蓋 LLM/RAG 與 Diffusion，符合「鼓勵兩者結合」加分 |
| LLM 後端 | 本機 Ollama | 離線、免費、符合端側運算重點 |
| 介面 | Gradio | ML demo 最快、內建上傳/圖庫 |
| 影像模型 | SD1.5 + LCM | 10GB VRAM 順暢、ControlNet/LoRA 生態成熟 |

**關鍵 Prompt（摘要）**：
> 「這是深度生成模型期末作業……請先看我的機器環境，再幫我把『要做什麼題目、用哪個技術堆疊』收斂成具體方案。」

---

## 階段二：架構設計與任務拆解

Agent 將題目拆解為模組化架構，並定義資料流與介接格式：

- **資料流**：文件 → 切塊（含來源 metadata）→ 嵌入 → ChromaDB → 檢索 top-k → RAG prompt → LLM 帶引用作答。
- **整合點（LLM↔Diffusion）**：問答後由 LLM 以**結構化輸出（JSON `{prompt, negative_prompt}`）**
  把主題轉成英文 SD 提示詞，再交給 diffusers 生圖。此步同時滿足 Prompt Engineering 要求。
- **模組切分**：`rag/`（ingest, embeddings, vectorstore, pipeline）、`llm/`、`imagegen/`、`app.py`、`config.py`。

**關鍵 Prompt（摘要）**：
> 「把這個 RAG+視覺化 App 拆成可獨立測試的模組，定義各模組介面與 LLM→影像的資料交換格式（用 JSON）。」

---

## 階段三：程式碼生成與實作

開發者擔任系統規劃者，提供精確 Context（框架版本、VRAM 限制、離線需求），引導 Agent 實作。

### Agent 協助解決的技術問題
1. **VRAM 共存（10GB 同時跑 7B LLM + SD）**
   - 對策：嵌入模型強制跑 **CPU**；SD pipeline **延遲載入**且 `enable_model_cpu_offload()` + `enable_vae_slicing()`；fp16。
   - 備援：VRAM 不足時於「設定」分頁一鍵把 LLM 換 `qwen2.5:3b-instruct`。
2. **SD1.5 base 權重下架**
   - `runwayml/stable-diffusion-v1-5` 已自 HF 下架 → 改用社群 `Lykon/dreamshaper-8`（SD1.5 系、插圖佳、相容 LCM-LoRA）。
3. **取樣加速**
   - 掛 `latent-consistency/lcm-lora-sdv1-5` + `LCMScheduler`，6 步左右即可出圖，互動體驗佳。
4. **LLM 結構化輸出不穩定**
   - `topic_to_sd_prompt()` 加入 JSON 擷取後備（直接 parse → regex 抓 `{...}` → 失敗則用模板 fallback），確保生圖流程不中斷。
5. **檢索可引用性**
   - 切塊時保留 `source`/`index` metadata，答題 prompt 要求標註 `[1][2]` 來源編號，前端可展開原文片段。
6. **Windows / Python 版本相容性**
   - 環境僅有 Microsoft Store Python 3.13；實測該版 venv 可正常運作（torch/chromadb/gradio 皆有 cp313 輪子），故沿用 3.13，未額外安裝 3.11/3.12。

### 實機部署時 Agent 實際除錯的問題（真實踩雷紀錄）
7. **torch CUDA DLL 載入失敗（WinError 127）**
   - 現象：`import torch` 報 `Error loading torch_cuda.dll`。
   - 根因：先以 `--index-url cu124` 裝好 `torch 2.6.0+cu124`，之後 `pip install -r requirements.txt`
     從預設 PyPI 解析時把 torch「升級」成不相容的 `2.12.1`，破壞了 CUDA DLL。
   - 解法：把 CUDA torch 改成**最後**安裝並 `--force-reinstall torch==2.6.0+cu124`；
     requirements 釘選版本避免漂移。最終 `torch.cuda.is_available()=True`、抓到 RTX 3080。
8. **Windows Defender 檔案鎖（WinError 32）**
   - 安裝 onnxruntime 時偶發「檔案被其他程序占用」→ 即時掃描鎖檔。重跑一次 pip 即通過（套件已快取，很快）。
9. **PowerShell 重導向地雷**
   - 背景安裝把 log 導到尚未建立的 `data/` 目錄，導致整條語句在 pip 執行「之前」就失敗、靜默 no-op。
     先建好目錄再重跑解決。教訓：背景任務要驗證「真的有跑」，不能只看 exit code。
10. **Ollama 服務與 GPU 後備**
    - winget 裝好後服務未自動啟動 → 手動 `ollama serve`。
    - 啟動日誌顯示 RTX 3080（cc 8.6）不在某 CUDA 編譯架構清單，Ollama 自動退回 `cuda_v12` 函式庫，
      仍成功以 GPU 推論（可用 ~8.9 GiB）。
11. **新版函式庫 API 變動**
    - gradio 6.x：`theme` 參數從 `Blocks()` 移到 `launch()`，依警告調整。
    - transformers 5.x：`CLIPFeatureExtractor` 改名 `CLIPImageProcessor`（僅警告，SD pipeline 仍正常載入）。
    - diffusers 0.40 將移除 `enable_vae_slicing()` → 改用 `pipe.vae.enable_slicing()`。

**關鍵 Prompt（摘要）**：
> 「在 10GB VRAM 上要讓 Ollama 7B 與 SD 同時可用，請用延遲載入與 cpu offload，並寫一個不開 UI 的煙霧測試讓我先驗證三條鏈路。」

---

## 階段四：介面封裝與總結

- Agent 產生 **Gradio** 三分頁介面（知識庫 / 問答+視覺化 / 設定），含狀態列（Ollama 連線、已索引數）。
- 提供 `scripts/smoke_test.py` 做端到端驗證；附 `samples/` 示範文件。
- Agent 協助撰寫 `README.md`（架構、執行步驟、疑難排解）與本 `WORKFLOW_LOG.md`。
- 展示素材已產出：五張操作截圖（知識庫建索引、問答含引用、生成示意圖、設定分頁、狀態列）存於
  `assets/screenshots/`，並嵌入 `README.md` 的「📸 展示」章節。

**關鍵 Prompt（摘要）**：
> 「把後端整合成 Gradio App，要有狀態列與『生成示意圖』按鈕；再寫 README 與這份協作紀錄。」

---

## 心得與反思
- Agent 在「環境偵測 → 方案收斂 → 模組化實作」的迴圈中效率很高；
  開發者的價值在於**提供精確約束**（VRAM、離線、版本）與**驗收**（煙霧測試、實機操作）。
- 最花心力的不是寫程式，而是**資源協調**（讓兩個大模型在單張 10GB 顯卡共存）與**穩健性**（LLM 輸出後備、權重下架替代）。
