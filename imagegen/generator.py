"""SD1.5 + LCM-LoRA 影像生成（lazy load、fp16、VRAM 友善）。

設計重點（配合 RTX 3080 10GB，與 Ollama LLM 同機共存）：
- 延遲載入：第一次真的要生圖時才把 pipeline 載入，平常不佔 VRAM。
- 掛 LCM-LoRA + LCMScheduler：4~8 步即可出圖，互動體驗好。
- fp16 + enable_model_cpu_offload + vae slicing：壓低顯存峰值，避免 OOM。
- 無 GPU 時自動退回 CPU（很慢，但不會崩）。
"""
from __future__ import annotations

from threading import Lock

import config

_pipe = None
_lock = Lock()


def _has_cuda() -> bool:
    import torch
    return torch.cuda.is_available()


def _build_pipeline():
    """建立並設定 SD1.5 + LCM pipeline（僅呼叫一次）。"""
    import torch
    from diffusers import StableDiffusionPipeline, LCMScheduler

    use_cuda = _has_cuda()
    dtype = torch.float16 if use_cuda else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        config.SD_MODEL,
        torch_dtype=dtype,
        safety_checker=None,        # 教育用途，關閉以省記憶體與避免誤判
    )
    # LCM：換排程器並掛上 LCM-LoRA，達成少步數快速取樣
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(config.LCM_LORA)
    pipe.fuse_lora()

    if use_cuda:
        # cpu offload 會自行搬移模組進出 GPU，顯存峰值較低
        pipe.enable_model_cpu_offload()
        pipe.vae.enable_slicing()   # 降低 VAE 解碼時的顯存峰值
    else:
        pipe = pipe.to("cpu")

    pipe.set_progress_bar_config(disable=True)
    return pipe


def _get_pipeline():
    global _pipe
    if _pipe is None:
        with _lock:
            if _pipe is None:
                _pipe = _build_pipeline()
    return _pipe


def generate(
    prompt: str,
    negative_prompt: str = "",
    steps: int | None = None,
    guidance: float | None = None,
    seed: int | None = None,
):
    """依提示詞生成單張 PIL.Image。"""
    import torch

    pipe = _get_pipeline()
    steps = steps or config.IMG_STEPS
    guidance = config.IMG_GUIDANCE if guidance is None else guidance

    generator = None
    if seed is not None:
        device = "cuda" if _has_cuda() else "cpu"
        generator = torch.Generator(device=device).manual_seed(int(seed))

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt or None,
        num_inference_steps=steps,
        guidance_scale=guidance,
        height=config.IMG_HEIGHT,
        width=config.IMG_WIDTH,
        generator=generator,
    )
    return result.images[0]


def is_loaded() -> bool:
    """pipeline 是否已載入記憶體。"""
    return _pipe is not None
