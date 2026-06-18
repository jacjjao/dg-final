"""DG-Final：RAG 知識助理 + 視覺化（Gradio App）。

三個分頁：
  ① 知識庫  ── 上傳文件、建立/重建索引、檢視已索引來源
  ② 問答    ── RAG 問答（答案 + 引用來源）、一鍵把主題生成示意圖
  ③ 設定    ── 模型、top-k、溫度、生圖步數等即時調整
"""
from __future__ import annotations

from pathlib import Path

import gradio as gr

import config
from rag import ingest, vectorstore, pipeline
from llm import ollama_client


# --- 狀態列 -----------------------------------------------------------
def status_text() -> str:
    ollama_ok = ollama_client.is_alive()
    n = vectorstore.count()
    models = ollama_client.list_models()
    model_hint = "、".join(models[:5]) if models else "（無，請先 ollama pull）"
    dot = "🟢" if ollama_ok else "🔴"
    return (
        f"{dot} Ollama：{'已連線' if ollama_ok else '未連線（請啟動 Ollama）'} ｜ "
        f"已下載模型：{model_hint} ｜ "
        f"目前 LLM：`{config.LLM_MODEL}` ｜ "
        f"已索引片段：**{n}**"
    )


# --- 知識庫分頁 -------------------------------------------------------
def build_index(files) -> str:
    if not files:
        return "⚠️ 尚未選擇檔案。"
    paths = [Path(f) for f in files]
    try:
        chunks = ingest.chunk_files(paths)
    except Exception as e:
        return f"❌ 解析失敗：{e}"
    if not chunks:
        return "⚠️ 檔案沒有可擷取的文字內容。"
    added = vectorstore.add_chunks(chunks)
    return f"✅ 已索引 {added} 個片段，來自 {len(paths)} 個檔案。\n\n{sources_table()}"


def sources_table() -> str:
    srcs = vectorstore.list_sources()
    if not srcs:
        return "（知識庫目前是空的）"
    lines = ["| 來源檔 | 片段數 |", "|---|---|"]
    for name, c in sorted(srcs.items()):
        lines.append(f"| {name} | {c} |")
    return "\n".join(lines)


def reset_kb() -> str:
    vectorstore.reset()
    return "🗑️ 已清空知識庫。" + "\n\n" + sources_table()


# --- 問答分頁 ---------------------------------------------------------
def ask(question: str, top_k: int):
    question = (question or "").strip()
    if not question:
        return "請先輸入問題。", "", ""
    result = pipeline.answer(question, top_k=int(top_k))

    # 來源區塊（可展開）
    if result.sources:
        blocks = []
        for i, s in enumerate(result.sources, start=1):
            snippet = s["text"][:300].replace("\n", " ")
            blocks.append(
                f"**[{i}] {s['source']}** （距離 {s['distance']:.3f}）\n\n> {snippet}…"
            )
        sources_md = "\n\n".join(blocks)
    else:
        sources_md = "（無檢索結果）"

    # 把「問題 + 答案」存成生圖主題
    topic = f"{question}。{result.answer[:300]}"
    return result.answer, sources_md, topic


def make_image(topic: str, steps: int):
    topic = (topic or "").strip()
    if not topic:
        return None, "請先在上方問一題，或自行輸入要視覺化的主題。"
    # Prompt Engineering：LLM 把主題轉成英文 SD 提示詞
    sd = ollama_client.topic_to_sd_prompt(topic)
    # 延遲載入並生圖（首次會下載/載入權重，請稍候）
    from imagegen import generator
    image = generator.generate(
        sd["prompt"], sd.get("negative_prompt", ""), steps=int(steps)
    )
    info = (
        f"**SD Prompt**：{sd['prompt']}\n\n"
        f"**Negative**：{sd.get('negative_prompt', '')}"
    )
    return image, info


# --- 設定分頁（即時套用到 config）------------------------------------
def apply_settings(model, temperature, steps, guidance):
    config.LLM_MODEL = model.strip() or config.LLM_MODEL
    config.LLM_TEMPERATURE = float(temperature)
    config.IMG_STEPS = int(steps)
    config.IMG_GUIDANCE = float(guidance)
    return f"✅ 已套用：LLM=`{config.LLM_MODEL}`、溫度={temperature}、生圖步數={steps}、guidance={guidance}"


# --- 介面組裝 ---------------------------------------------------------
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="DG-Final · RAG 知識助理 + 視覺化") as demo:
        gr.Markdown("# 📚🖼️ RAG 知識助理 + 視覺化\n"
                    "對你的文件做檢索問答（本機 Ollama），並能把主題一鍵生成示意圖（SD1.5 + LCM）。")
        status = gr.Markdown(status_text())
        refresh = gr.Button("🔄 重新整理狀態", size="sm")
        refresh.click(status_text, outputs=status)

        with gr.Tab("① 知識庫"):
            gr.Markdown("上傳 PDF / Markdown / TXT，按「建立索引」寫入向量庫。")
            files = gr.Files(label="文件", file_types=[".pdf", ".md", ".txt", ".markdown"])
            with gr.Row():
                build_btn = gr.Button("📥 建立索引", variant="primary")
                reset_btn = gr.Button("🗑️ 清空知識庫")
            kb_status = gr.Markdown(sources_table())
            build_btn.click(build_index, inputs=files, outputs=kb_status).then(
                status_text, outputs=status
            )
            reset_btn.click(reset_kb, outputs=kb_status).then(status_text, outputs=status)

        with gr.Tab("② 問答 + 視覺化"):
            with gr.Row():
                with gr.Column(scale=3):
                    question = gr.Textbox(label="你的問題", lines=2,
                                          placeholder="例如：請解釋擴散模型的前向加噪與反向去噪過程")
                    topk = gr.Slider(1, 8, value=config.TOP_K, step=1, label="檢索片段數 (top-k)")
                    ask_btn = gr.Button("🔍 送出問題", variant="primary")
                    answer_md = gr.Markdown(label="答案")
                    with gr.Accordion("📎 引用來源", open=False):
                        sources_md = gr.Markdown()
                with gr.Column(scale=2):
                    gr.Markdown("### 🖼️ 把這個主題視覺化")
                    topic_box = gr.Textbox(label="視覺化主題（自動帶入問題+答案，可手動修改）", lines=3)
                    img_steps = gr.Slider(2, 12, value=config.IMG_STEPS, step=1, label="生圖步數")
                    img_btn = gr.Button("✨ 生成示意圖", variant="secondary")
                    out_image = gr.Image(label="示意圖", height=360)
                    prompt_info = gr.Markdown()

            ask_btn.click(ask, inputs=[question, topk],
                          outputs=[answer_md, sources_md, topic_box])
            img_btn.click(make_image, inputs=[topic_box, img_steps],
                          outputs=[out_image, prompt_info])

        with gr.Tab("③ 設定"):
            gr.Markdown("即時調整（不需重啟）。VRAM 吃緊時可把 LLM 改成 `qwen2.5:3b-instruct`。")
            m = gr.Textbox(label="Ollama 模型", value=config.LLM_MODEL)
            t = gr.Slider(0.0, 1.0, value=config.LLM_TEMPERATURE, step=0.05, label="LLM 溫度")
            s = gr.Slider(2, 12, value=config.IMG_STEPS, step=1, label="生圖步數")
            g = gr.Slider(0.5, 4.0, value=config.IMG_GUIDANCE, step=0.1, label="生圖 guidance")
            apply_btn = gr.Button("套用設定", variant="primary")
            set_status = gr.Markdown()
            apply_btn.click(apply_settings, inputs=[m, t, s, g], outputs=set_status).then(
                status_text, outputs=status
            )

    return demo


if __name__ == "__main__":
    # Gradio 6：theme 改在 launch() 傳入
    build_ui().launch(theme=gr.themes.Soft())
