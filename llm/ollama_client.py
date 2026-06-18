"""與本機 Ollama 溝通的薄包裝。

提供三個能力：
1. chat()            ── 一般對話（給 RAG 答題用）
2. topic_to_sd_prompt() ── Prompt Engineering：把主題/答案轉成英文 SD 提示詞(JSON)
3. list_models() / is_alive() ── 健康檢查與模型清單
"""
from __future__ import annotations

import json
import re

from ollama import Client

import config

_client = Client(host=config.OLLAMA_HOST)


# --- 健康檢查 ---------------------------------------------------------
def is_alive() -> bool:
    """Ollama 服務是否可連線。"""
    try:
        _client.list()
        return True
    except Exception:
        return False


def list_models() -> list[str]:
    """已下載的模型名稱清單。"""
    try:
        data = _client.list()
        return [m.get("model") or m.get("name") for m in data.get("models", [])]
    except Exception:
        return []


# --- 一般對話 ---------------------------------------------------------
def chat(
    messages: list[dict],
    model: str | None = None,
    temperature: float | None = None,
) -> str:
    """送出對話訊息並回傳助理的文字回覆。

    messages 形如 [{"role": "system"/"user"/"assistant", "content": "..."}]
    """
    model = model or config.LLM_MODEL
    temperature = config.LLM_TEMPERATURE if temperature is None else temperature
    resp = _client.chat(
        model=model,
        messages=messages,
        options={"temperature": temperature},
    )
    return resp["message"]["content"]


# --- Prompt Engineering：主題 → SD 提示詞 -----------------------------
_SD_SYSTEM = (
    "You are a prompt engineer for Stable Diffusion 1.5. "
    "Given a topic or an answer paragraph (possibly in Chinese), produce a concise, "
    "vivid ENGLISH image prompt that visually explains the concept as a clean, "
    "educational illustration or concept diagram. "
    "Respond with ONLY a JSON object of the form "
    '{"prompt": "...", "negative_prompt": "..."}. '
    "The prompt should include subject, style (e.g. infographic, flat illustration, "
    "diagram), and quality tags. The negative_prompt should exclude text artifacts, "
    "blur, watermark, low quality. Do not add any explanation outside the JSON."
)


def _extract_json(text: str) -> dict | None:
    """從模型輸出中盡力擷取第一個 JSON 物件。"""
    # 直接 parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # 抓第一個 {...} 區塊
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None
    return None


def topic_to_sd_prompt(topic: str, model: str | None = None) -> dict:
    """把主題/答案濃縮成 {prompt, negative_prompt}（含失敗時的後備值）。"""
    fallback = {
        "prompt": (
            f"clean educational infographic illustration explaining: {topic[:120]}, "
            "flat vector style, soft colors, clear composition, high quality"
        ),
        "negative_prompt": "text, watermark, blurry, low quality, distorted, jpeg artifacts",
    }
    try:
        raw = chat(
            [
                {"role": "system", "content": _SD_SYSTEM},
                {"role": "user", "content": topic},
            ],
            model=model,
            temperature=0.5,
        )
    except Exception:
        return fallback

    data = _extract_json(raw)
    if not data or "prompt" not in data:
        return fallback
    data.setdefault("negative_prompt", fallback["negative_prompt"])
    return data
