"""src/ocr/paddle_vl_ocr.py — Bộ nhận dạng ảnh slide Google Meet 100% Offline dùng PaddleOCR-VL-1.8.

Thiết kế tối ưu tốc độ & độ chính xác (Tiếng Việt + LaTeX + Bảng biểu + 2 cột):
- 100% Offline (local_files_only=True), tổng 4 mô hình 6.17B <= 7.0B.
- prod (A30 24GB / L40 48GB): thuần bfloat16 (CẤM FP8), SDPA + use_cache=True, chống OOM tự động.
- local (RTX 3050 6GB): ưu tiên GPU (NF4 language_model + BF16 vision hoặc BF16 GPU offload), không rơi CPU 140s.
"""

from __future__ import annotations

import gc
import io
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps, ImageStat

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}

TASK_PROMPTS: dict[str, str] = {
    "ocr": "OCR:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
    "chart": "Chart Recognition:",
}


def preprocess_slide_image(
    image: Image.Image,
    *,
    min_width: int = 700,
    max_side: int = 960,
    pad_px: int = 10,
) -> Image.Image:
    """Tiền xử lý ảnh slide tối ưu cho PaddleOCR-VL-1.8: giữ gọn <=960px để prefill nhanh & nét ký hiệu toán."""
    img = ImageOps.exif_transpose(image).convert("RGB")
    gray_probe = ImageOps.grayscale(img)
    mean_luma = float(ImageStat.Stat(gray_probe).mean[0])
    if mean_luma < 105.0:
        img = ImageOps.invert(img)

    w, h = img.size
    if w > 0 and h > 0:
        long_side = max(w, h)
        if long_side > max_side:
            scale = max_side / float(long_side)
            img = img.resize(
                (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
                Image.Resampling.LANCZOS,
            )
        elif w < min_width and long_side < max_side:
            scale = min(1.6, min_width / float(w), max_side / float(long_side))
            if scale > 1.05:
                img = img.resize(
                    (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
                    Image.Resampling.LANCZOS,
                )

    img = ImageEnhance.Contrast(img).enhance(1.08)
    if pad_px > 0:
        img = ImageOps.expand(img, border=pad_px, fill=(255, 255, 255))
    return img


def split_slide_into_horizontal_strips(
    image: Image.Image,
    *,
    target_strips: int = 5,
) -> list[Image.Image]:
    """Cắt ảnh slide theo các rãnh trắng ngang toàn phần để giải mã VLM song song theo batch (nhanh gấp 3-5x, không cắt ngang phân số/bảng)."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    w, h = rgb.size
    if h < 90 or w < 160 or target_strips <= 1:
        return [rgb]

    gray = np.asarray(ImageOps.grayscale(rgb), dtype=np.uint8)
    if float(gray.mean()) < 105.0:
        gray = 255 - gray

    # Chỉ quét phần lõi ngang (5%..95%) để tránh viền khung, nút radio hay thanh cuộn làm mất rãnh trắng
    x0 = int(round(w * 0.05))
    x1 = max(x0 + 20, int(round(w * 0.95)))
    mid_gray = gray[:, x0:x1]
    bg_luma = float(np.percentile(mid_gray, 92))
    ink_thresh = max(135, int(round(bg_luma - 38.0)))

    row_dark = (mid_gray < ink_thresh).mean(axis=1)
    is_blank = row_dark < 0.014
    min_valley_h = max(2, int(round(h * 0.010)))
    valleys: list[int] = []
    in_v = False
    v_start = 0
    for y in range(h):
        if is_blank[y] and not in_v:
            in_v = True
            v_start = y
        elif not is_blank[y] and in_v:
            in_v = False
            if (y - v_start) >= min_valley_h:
                mid = (v_start + y) // 2
                if 12 < mid < (h - 12):
                    valleys.append(mid)

    if not valleys:
        return [rgb]

    k = min(target_strips - 1, len(valleys))
    min_strip_h = max(16, int(round(h * 0.10)))
    cuts = [0]
    for i in range(1, k + 1):
        ideal = int(round(h * i / (k + 1)))
        best_v = min(valleys, key=lambda vy: abs(vy - ideal))
        if (best_v - cuts[-1]) >= min_strip_h and (h - best_v) >= min_strip_h:
            cuts.append(best_v)
    cuts.append(h)

    if len(cuts) <= 2:
        return [rgb]

    strips: list[Image.Image] = []
    for i in range(len(cuts) - 1):
        y1 = max(0, cuts[i] - 2)
        y2 = min(h, cuts[i + 1] + 2)
        strips.append(rgb.crop((0, y1, w, y2)))
    return strips


def _clean_vlm_noise(text: str) -> str:
    """Dọn nhẹ chân trang chụp màn hình NotebookLM/UI mà KHÔNG đụng công thức LaTeX."""
    if not text:
        return ""
    s = text.strip()
    s = re.sub(r"\s*[tT]?Lo[Tt]r[rniì]nh[_\s\.\-©®]*R[Aa]G[^\n]*", "", s)
    s = re.sub(r"\s*[A-Za-zÀ-ỹ0-9_©®\.\-]{0,16}A[Il1]4[Il1]ndustry[^\n]*", "", s)
    s = re.sub(r"(?m)\s*\+\d+\s*$", "", s)
    return s.strip()


class PaddleOCRVLEngine:
    """Lõi OCR VLM 0.96B chuyên dụng cho Tiếng Việt, công thức LaTeX, bảng biểu và slide 2 cột."""

    uses_gpu: bool = True

    def __init__(
        self,
        model_dir: str | Path = "models/ocr",
        *,
        device: str = "cuda",
        dtype: str = "bfloat16",
        offload_after_call: bool = False,
        max_new_tokens: int = 512,
        lazy_load: bool = False,
        use_4bit_local: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục mô hình OCR: {self.model_dir}")
        self.target_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        dt_key = str(dtype).strip().lower()
        if "fp8" in dt_key or "float8" in dt_key:
            raise ValueError("CẤM FP8 cho PaddleOCR-VL-1.8.")
        self.dtype_name = dt_key
        self.torch_dtype = DTYPE_MAP.get(dt_key, torch.bfloat16)
        if self.target_device == "cpu":
            self.torch_dtype = torch.float32
        elif self.torch_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            self.torch_dtype = torch.float16
        self.offload_after_call = bool(offload_after_call)
        self.max_new_tokens = max(128, min(1024, int(max_new_tokens)))
        self.use_4bit_local = bool(use_4bit_local) and self.target_device.startswith("cuda")

        self._lock = threading.Lock()
        self._model: Any = None
        self._processor: Any = None
        self._load_mode: str = "unloaded"
        self._is_quantized: bool = False

        if not lazy_load:
            self._ensure_loaded()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def _ensure_loaded(self) -> None:
        if self.is_loaded:
            return
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        try:
            self._processor = AutoProcessor.from_pretrained(
                str(self.model_dir),
                local_files_only=True,
                trust_remote_code=False,
            )
            self._use_trust_rc = False
        except Exception:
            self._use_trust_rc = True
            self._processor = AutoProcessor.from_pretrained(
                str(self.model_dir),
                local_files_only=True,
                trust_remote_code=True,
            )

        dt_key = "dtype" if tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 56) else "torch_dtype"
        loaded = False

        # Chế độ 4-bit chỉ bật khi KHÔNG yêu cầu offload_after_call (vì bitsandbytes không hỗ trợ .to("cpu") để nhả VRAM).
        # Trên Laptop 6GB VRAM dùng BF16 + offload_after_call=True (dùng ~1.85GB lúc đọc OCR rồi trả 100% về 0MB).
        if self.use_4bit_local and (not self.offload_after_call) and os.getenv("LOCAL_OCR_DISABLE_4BIT", "0") != "1":
            try:
                _, total_bytes = torch.cuda.mem_get_info(0)
                if (total_bytes / (1024.0 ** 3)) <= 10.5:
                    import bitsandbytes  # noqa: F401
                    from transformers import BitsAndBytesConfig

                    bnb_cfg = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=self.torch_dtype,
                        llm_int8_skip_modules=["visual", "vision_model", "mlp_AR", "projector", "lm_head"],
                    )
                    self._model = AutoModelForImageTextToText.from_pretrained(
                        str(self.model_dir),
                        local_files_only=True,
                        trust_remote_code=self._use_trust_rc,
                        low_cpu_mem_usage=True,
                        quantization_config=bnb_cfg,
                        device_map={"": 0},
                        attn_implementation="sdpa",
                    ).eval()
                    self._is_quantized = True
                    self.offload_after_call = False
                    self._load_mode = "gpu_nf4_local"
                    loaded = True
            except Exception:
                self._model = None
                self._is_quantized = False
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if not loaded:
            from src.retrieval.text_norm import from_pretrained_low_commit

            kw: dict[str, Any] = {
                "local_files_only": True,
                "trust_remote_code": self._use_trust_rc,
                "low_cpu_mem_usage": True,
                dt_key: self.torch_dtype,
            }
            try:
                self._model = from_pretrained_low_commit(
                    AutoModelForImageTextToText,
                    str(self.model_dir),
                    low_commit=self.offload_after_call,
                    attn_implementation="sdpa",
                    **kw,
                ).eval()
            except Exception:
                self._model = from_pretrained_low_commit(
                    AutoModelForImageTextToText,
                    str(self.model_dir),
                    low_commit=self.offload_after_call,
                    **kw,
                ).eval()
            self._is_quantized = False
            self._load_mode = "native_transformers_bf16"
            if self.target_device.startswith("cuda") and not self.offload_after_call:
                free_b, total_b = torch.cuda.mem_get_info(0)
                # Trên A30 24GB (vLLM 0.72 giữ 17.3GB, trống ~4.3GB) -> bật offload sau khi đọc để tuyệt đối không OOM khi rerank.
                # Trên L40 48GB (trống > 10GB) -> giữ thường trú GPU để OCR đạt 1-2s!
                if (free_b / (1024.0 ** 2)) >= 4500.0 and (total_b / (1024.0 ** 3)) >= 28.0:
                    self._model.to(self.target_device)
                else:
                    self.offload_after_call = True

        # Bắt buộc bật KV-cache (models/ocr/generation_config.json mặc định đặt use_cache=false làm chậm 6x!)
        if hasattr(self._model, "generation_config") and self._model.generation_config is not None:
            self._model.generation_config.use_cache = True
        if hasattr(self._model, "config") and self._model.config is not None:
            self._model.config.use_cache = True

    def offload_to_cpu(self) -> None:
        if self._model is not None and not self._is_quantized:
            try:
                self._model.to("cpu")
            except Exception:
                pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def warmup(self) -> None:
        """Làm nóng kernel CUDA cho VLM ngay lúc khởi động (trả về CPU nếu offload_after_call=True)."""
        try:
            dummy = Image.new("RGB", (128, 40), color=(255, 255, 255))
            self.recognize(dummy, task="ocr", preprocess=False, max_new_tokens=2)
        except Exception:
            pass

    def _prepare_batch_inputs(self, proc_imgs: list[Image.Image], prompt_text: str) -> dict[str, Any]:
        if len(proc_imgs) == 1:
            return self._prepare_inputs(proc_imgs[0], prompt_text)
        tok = getattr(self._processor, "tokenizer", None)
        if tok is not None:
            tok.padding_side = "left"
        msgs_batch = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": im},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            for im in proc_imgs
        ]
        texts = [
            self._processor.apply_chat_template(ms, tokenize=False, add_generation_prompt=True)
            for ms in msgs_batch
        ]
        return self._processor(text=texts, images=proc_imgs, padding=True, return_tensors="pt")

    def _prepare_inputs(self, proc_img: Image.Image, prompt_text: str) -> dict[str, Any]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": proc_img},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        try:
            return self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
        except Exception:
            text_prompt = self._processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return self._processor(text=[text_prompt], images=[proc_img], return_tensors="pt")

    def recognize(
        self,
        image_input: Image.Image | bytes | str | Path,
        *,
        task: str = "ocr",
        preprocess: bool = True,
        max_new_tokens: int | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        if isinstance(image_input, (str, Path)):
            raw_img = Image.open(image_input)
        elif isinstance(image_input, (bytes, bytearray)):
            raw_img = Image.open(io.BytesIO(image_input))
        elif isinstance(image_input, Image.Image):
            raw_img = image_input
        else:
            raise TypeError(f"Định dạng ảnh không hỗ trợ: {type(image_input)}")

        orig_size = raw_img.size
        t_pre = time.perf_counter()
        low_vram_tight = False
        if self.target_device.startswith("cuda") and torch.cuda.is_available():
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                total_gb = total_b / (1024.0 ** 3)
                free_mb_now = free_b / (1024.0 ** 2)
                low_vram_tight = (total_gb <= 8.5) and (free_mb_now < 2300.0)
            except Exception:
                pass

        # Cắt rãnh ngang song song 4–5 dải trong 1 lệnh generate() duy nhất:
        # nhanh gấp 3–3.8x so với single-shot (~2.2–3.5s trên RTX 3050), chỉ tốn +80 MB VRAM (~4.35 GB tổng)
        # và mỗi dải có trần 192 token (~768–960 token tổng toàn slide) nên tuyệt đối không cắt cụt đáp án C/D.
        use_strip_batch = (
            str(task).strip().lower() == "ocr"
            and preprocess
            and orig_size[1] >= 90
        )
        if use_strip_batch:
            raw_strips = split_slide_into_horizontal_strips(raw_img, target_strips=5)
        else:
            raw_strips = [raw_img]

        if len(raw_strips) > 1:
            default_strip_side = 680 if low_vram_tight else (720 if (self._is_quantized or self.offload_after_call) else 832)
            strip_max_side = int(os.getenv("OCR_MAX_SIDE", str(default_strip_side)))
            proc_imgs = [
                preprocess_slide_image(s, min_width=520, max_side=strip_max_side, pad_px=6)
                for s in raw_strips
            ]
            proc_size = [proc_imgs[0].size[0], sum(im.size[1] for im in proc_imgs)]
        else:
            default_side = 720 if low_vram_tight else (800 if self.offload_after_call else 960)
            vlm_max_side = int(os.getenv("OCR_MAX_SIDE", str(default_side)))
            proc_img = (
                preprocess_slide_image(raw_img, min_width=560, max_side=vlm_max_side, pad_px=8)
                if preprocess
                else ImageOps.exif_transpose(raw_img).convert("RGB")
            )
            proc_imgs = [proc_img]
            proc_size = list(proc_img.size)
        pre_ms = (time.perf_counter() - t_pre) * 1000.0

        prompt_text = TASK_PROMPTS.get(str(task).strip().lower(), TASK_PROMPTS["ocr"])
        base_gen_max = int(max_new_tokens) if max_new_tokens is not None else self.max_new_tokens
        if len(proc_imgs) > 1 and max_new_tokens is None:
            gen_max = min(base_gen_max, 192)
        elif max_new_tokens is None:
            gen_max = min(base_gen_max, 420)
        else:
            gen_max = base_gen_max

        vram_peak_mb = 0.0
        vram_after_mb = 0.0
        cpu_fallback = False
        run_device = self.target_device
        run_dtype = self.torch_dtype

        with self._lock:
            self._ensure_loaded()
            t_inf = time.perf_counter()
            try:
                if self.target_device.startswith("cuda") and not self._is_quantized:
                    torch.cuda.empty_cache()
                    cur_dev = str(next(self._model.parameters()).device)
                    if not cur_dev.startswith("cuda"):
                        free_mb = torch.cuda.mem_get_info(0)[0] / (1024.0 ** 2)
                        if free_mb >= 1750.0:
                            self._model.to(self.target_device)
                        else:
                            gc.collect()
                            torch.cuda.empty_cache()
                            free_mb = torch.cuda.mem_get_info(0)[0] / (1024.0 ** 2)
                            if free_mb >= 1750.0:
                                self._model.to(self.target_device)
                            else:
                                run_device = "cpu"
                                run_dtype = torch.float32
                                cpu_fallback = True
                                self._model.to(device="cpu", dtype=torch.float32)

                if run_device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats(run_device)

                raw_inputs = self._prepare_batch_inputs(proc_imgs, prompt_text)
                model_inputs: dict[str, Any] = {}
                for k, v in raw_inputs.items():
                    if isinstance(v, torch.Tensor):
                        if v.is_floating_point():
                            model_inputs[k] = v.to(device=run_device, dtype=run_dtype)
                        else:
                            model_inputs[k] = v.to(device=run_device)
                    else:
                        model_inputs[k] = v

                input_len = int(model_inputs["input_ids"].shape[-1])
                with torch.inference_mode():
                    try:
                        out_ids = self._model.generate(
                            **model_inputs,
                            max_new_tokens=gen_max,
                            do_sample=False,
                            use_cache=True,
                        )
                    except torch.cuda.OutOfMemoryError:
                        if self._is_quantized:
                            raise
                        del model_inputs
                        self.offload_to_cpu()
                        run_device = "cpu"
                        run_dtype = torch.float32
                        cpu_fallback = True
                        self._model.to(device="cpu", dtype=torch.float32)
                        raw_inputs_cpu = self._prepare_batch_inputs(proc_imgs, prompt_text)
                        cpu_inputs = {
                            k: (v.to(device="cpu", dtype=torch.float32) if isinstance(v, torch.Tensor) and v.is_floating_point() else (v.to("cpu") if isinstance(v, torch.Tensor) else v))
                            for k, v in raw_inputs_cpu.items()
                        }
                        input_len = int(cpu_inputs["input_ids"].shape[-1])
                        out_ids = self._model.generate(
                            **cpu_inputs,
                            max_new_tokens=gen_max,
                            do_sample=False,
                            use_cache=True,
                        )

                gen_tokens = out_ids[:, input_len:]
                decoded_parts = [
                    _clean_vlm_noise(part)
                    for part in self._processor.batch_decode(gen_tokens, skip_special_tokens=True)
                ]
                decoded = "\n".join(p for p in decoded_parts if p).strip()

                if run_device.startswith("cuda"):
                    torch.cuda.synchronize(run_device)
                    vram_peak_mb = torch.cuda.max_memory_allocated(run_device) / (1024.0 ** 2)
            finally:
                if self.offload_after_call and not self._is_quantized:
                    self.offload_to_cpu()
                elif cpu_fallback and not self._is_quantized:
                    self._model.to(dtype=self.torch_dtype)
                elif torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if torch.cuda.is_available():
                    vram_after_mb = torch.cuda.memory_allocated(0) / (1024.0 ** 2)

            inf_ms = (time.perf_counter() - t_inf) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "raw_text": decoded,
            "task": task,
            "engine": f"paddleocr_vl_1.8 ({self._load_mode})",
            "device": run_device,
            "dtype": "nf4" if self._is_quantized else str(run_dtype).replace("torch.", ""),
            "cpu_fallback": cpu_fallback,
            "orig_size": list(orig_size),
            "proc_size": list(proc_size),
            "preprocess_ms": round(pre_ms, 1),
            "ocr_ms": round(inf_ms, 1),
            "total_ms": round(total_ms, 1),
            "vram_peak_mb": round(vram_peak_mb, 1),
            "vram_after_mb": round(vram_after_mb, 1),
        }
