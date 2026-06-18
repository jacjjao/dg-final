# 大型語言模型與 RAG 架構

## 大型語言模型（LLM）
大型語言模型以 Transformer 架構為基礎，透過自注意力機制（self-attention）
建模長距離的詞元（token）依賴關係。模型在海量文字上以「預測下一個詞元」的
自監督方式預訓練，之後可用指令微調（instruction tuning）與人類回饋強化學習
（RLHF）對齊，使其更能遵循指令。

## 提示工程（Prompt Engineering）
提示工程是設計輸入提示以引導模型產生期望輸出的技術，常見做法包含：
- 角色設定（system prompt）：界定模型身分與回答風格。
- 少樣本示例（few-shot）：在提示中提供範例輸入輸出。
- 思維鏈（chain-of-thought）：要求模型逐步推理。
- 結構化輸出：要求模型回傳 JSON 等固定格式，方便程式解析。

## 檢索增強生成（RAG）
RAG（Retrieval-Augmented Generation）在生成前先「檢索」外部知識，
把相關片段塞進提示，讓模型根據可靠來源作答，降低幻覺（hallucination）。
典型流程：
1. 切塊（chunking）：把文件切成數百字的片段。
2. 嵌入（embedding）：用嵌入模型把每個片段轉成向量。
3. 索引（indexing）：把向量存入向量資料庫（如 Chroma、FAISS）。
4. 檢索（retrieval）：把查詢也轉成向量，取相似度最高的前 k 個片段。
5. 生成（generation）：把片段與問題一起交給 LLM，要求標註引用來源。

## 向量資料庫與相似度
向量資料庫以近似最近鄰（ANN）演算法（如 HNSW）做高速相似度搜尋。
相似度常用餘弦相似度；若向量已正規化，餘弦相似度等價於內積，計算更快。

## 本機推論：Ollama
Ollama 是本機端的推論框架，可在離線環境執行量化後的開源模型（GGUF 格式），
並提供相容於 OpenAI 規格的 REST API，方便整合到應用程式，
適合對隱私與離線有要求的端側場景。
