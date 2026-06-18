"""端到端煙霧測試（不開 UI）。

逐步驗證三條鏈路是否打通：
  1) 嵌入 + 向量庫：索引 samples/ 的文件
  2) RAG 問答：跑一題，印出答案與來源
  3) 影像生成：把答案轉成 SD prompt 並生成一張圖，存到 assets/

用法（在已安裝依賴、Ollama 已啟動的環境）：
  python scripts/smoke_test.py
  python scripts/smoke_test.py --no-image      # 只測 RAG，不生圖
  python scripts/smoke_test.py --question "你的問題"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 讓 `python scripts/smoke_test.py` 能找到專案根目錄的套件
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config                                  # noqa: E402
from rag import ingest, vectorstore, pipeline  # noqa: E402
from llm import ollama_client                  # noqa: E402


def step(msg: str) -> None:
    print(f"\n{'=' * 60}\n▶ {msg}\n{'=' * 60}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", default="什麼是擴散模型？它如何生成圖片？")
    ap.add_argument("--no-image", action="store_true", help="略過影像生成")
    ap.add_argument("--reset", action="store_true", help="先清空知識庫再索引")
    args = ap.parse_args()

    # 0) 健康檢查
    step("0. 檢查 Ollama 連線")
    if not ollama_client.is_alive():
        print("❌ 無法連線 Ollama，請先啟動（ollama serve）並 ollama pull 模型。")
        return 1
    print("✅ Ollama 已連線；已下載模型：", ollama_client.list_models())

    # 1) 索引 samples/
    step("1. 索引 samples/ 內的文件")
    if args.reset:
        vectorstore.reset()
    sample_files = [p for p in config.SAMPLES_DIR.glob("*")
                    if p.suffix.lower() in (".pdf", ".md", ".txt", ".markdown")]
    if not sample_files:
        print(f"❌ samples/ 沒有可用文件：{config.SAMPLES_DIR}")
        return 1
    chunks = ingest.chunk_files(sample_files)
    added = vectorstore.add_chunks(chunks)
    print(f"✅ 索引完成：{added} 個片段，來自 {[p.name for p in sample_files]}")
    print("   目前向量庫片段總數：", vectorstore.count())

    # 2) RAG 問答
    step(f"2. RAG 問答：{args.question}")
    result = pipeline.answer(args.question)
    print("【答案】\n", result.answer)
    print("\n【來源】")
    for i, s in enumerate(result.sources, 1):
        print(f"  [{i}] {s['source']} (距離 {s['distance']:.3f})")

    # 3) 影像生成
    if not args.no_image:
        step("3. 主題 → SD prompt → 生成示意圖")
        topic = f"{args.question}。{result.answer[:300]}"
        sd = ollama_client.topic_to_sd_prompt(topic)
        print("SD prompt：", sd["prompt"])
        print("negative ：", sd.get("negative_prompt", ""))
        from imagegen import generator
        print("（首次會下載/載入 SD 權重，請稍候…）")
        image = generator.generate(sd["prompt"], sd.get("negative_prompt", ""))
        out = config.ASSETS_DIR / "smoke_test.png"
        image.save(out)
        print(f"✅ 已存圖：{out}")

    step("全部完成 ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
