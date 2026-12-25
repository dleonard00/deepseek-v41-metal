"""DeepSeek-V4.1 vision encoder (`deepseek_v41`: ViT + Aligner + learned span markers).

Covers:
  - DeepSeek-V4.1-Flash-1214-MLX-Lossless (266 vision/aligner/span tensors across 33 shards, BF16)

C++ Engine Integration Notes (CRITICAL for deepseek-v41-metal):
  - Standard 1D RoPE + standard causal attention (no M-RoPE, no bidirectional mask).
  - ALL positions inside each image span (including IMAGE_START, IMAGE_NEW_LINE, IMAGE_END)
    carry `image_token_id` (129264) in `input_ids` AND `mm_token_types[pos] == 1` (MM_TYPE_IMAGE).
  - The sidecar already substitutes the learned `image_start`, `image_newline`, `image_end`
    embeddings into `mm_embeds_bf16`, so C++ simply scatters `mm_embeds_bf16[i]` into
    `hidden[mm_positions[i]]`.
  - IMPORTANT: During LLM prefill, DeepSeek-V4.1 uses `image_mask = (mm_token_types == 1)`:
      1. MoE router uses `ffn.gate.bias_vl` instead of `ffn.gate.bias` on `image_mask` tokens!
      2. Engram lookup is masked OUT (`engram_mask = ~image_mask`) on `image_mask` tokens!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_vlm.models.deepseek_v4.vision import apply_rotary, get_vision_cos_sin
from mlx_vlm.models.deepseek_v41.config import ModelConfig
from mlx_vlm.models.deepseek_v41.processing_deepseek_v41 import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    DeepseekV41Processor,
    prepare_vl_inputs,
)
from mlx_vlm.models.deepseek_v41.vision import Aligner, ViT

from .base import (
    MM_TYPE_IMAGE,
    BaseMultimodalEncoder,
    EncodeResult,
    MediaSpec,
    ParsedRequestMeta,
    apply_selective_quantization,
    detect_in_thinking,
    load_pil_image,
    load_selected_weights,
    mlx_to_bf16_u16,
)

_EXACT_SPAN_KEYS = {"image_start", "image_end", "image_newline"}


def _fast_vision_attn_call(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Memory-efficient Flash SDPA drop-in for DeepSeek-V4.1 VisionAttention.

    Avoids materializing [16, 9000, 9000] (~2.6 GB) score matrices on high-res images.
    """
    n = x.shape[0]
    q, k, v = (
        t.reshape(n, self.n_heads, self.head_dim)
        for t in mx.split(self.wqkv(x), 3, axis=-1)
    )
    q = apply_rotary(q, cos, sin).transpose(1, 0, 2)
    k = apply_rotary(k, cos, sin).transpose(1, 0, 2)
    v = v.transpose(1, 0, 2)
    o = mx.fast.scaled_dot_product_attention(
        q[None], k[None], v[None], scale=self.scale
    )[0]
    return self.wo(o.transpose(1, 0, 2).reshape(n, -1))


class DeepSeekV41Encoder(BaseMultimodalEncoder):
    """Vision-only persistent MLX encoder for DeepSeek-V4.1."""

    family = "deepseek_v41"
    modalities = ("image",)

    def __init__(self, model_dir: Path, config_dict: Dict[str, Any]):
        super().__init__(model_dir, config_dict)
        self.cfg = ModelConfig.from_dict(config_dict)
        self.hidden_size = int(self.cfg.hidden_size)
        self.image_token_id = int(self.cfg.image_token_id)

        # 1. Load DeepseekV41Processor (tokenizer + chat_template.jinja + config)
        self.processor = DeepseekV41Processor.from_pretrained(
            str(self.model_dir), local_files_only=True
        )
        self.tokenizer = self.processor.tokenizer

        # 2. Instantiate ViT + Aligner ONLY (NEVER language_model / MoE / Engram!)
        self.vision = ViT(self.cfg)
        # Use Flash SDPA in all 32 ViT blocks to keep peak RAM < 1 GiB
        for blk in self.vision.blocks:
            blk.attn.__call__ = _fast_vision_attn_call.__get__(blk.attn, type(blk.attn))
        self.aligner = Aligner(self.cfg)

        # 3. Load ONLY vision.*, aligner.*, image_start/end/newline via safe_open
        raw_weights = load_selected_weights(
            self.model_dir,
            lambda k: k.startswith(("vision.", "aligner.")) or k in _EXACT_SPAN_KEYS,
        )
        if not raw_weights:
            raise ValueError(f"No DeepSeek-V4.1 vision/aligner weights found in {self.model_dir}")

        vision_w: Dict[str, mx.array] = {}
        aligner_w: Dict[str, mx.array] = {}
        for k, v in raw_weights.items():
            if k.startswith("vision."):
                sub = k[len("vision.") :]
                # DeepSeek-V4.1-Flash-1214 stores vision block MLPs under `.ffn.`
                # while mlx_vlm's deepseek_v41.vision.VisionBlock names the submodule `.mlp.`.
                sub = sub.replace(".ffn.", ".mlp.")
                vision_w[sub] = v
            elif k.startswith("aligner."):
                aligner_w[k[len("aligner.") :]] = v

        quant_cfg = config_dict.get("quantization") or config_dict.get("quantization_config")
        apply_selective_quantization(self.vision, vision_w, quant_cfg, prefix="vision.")
        apply_selective_quantization(self.aligner, aligner_w, quant_cfg, prefix="aligner.")

        self.vision.load_weights(list(vision_w.items()), strict=True)
        self.aligner.load_weights(list(aligner_w.items()), strict=True)
        self.vision.eval()
        self.aligner.eval()

        self.image_start = raw_weights["image_start"]
        self.image_end = raw_weights["image_end"]
        self.image_newline = raw_weights["image_newline"]

        mx.eval(
            self.vision.parameters(),
            self.aligner.parameters(),
            self.image_start,
            self.image_end,
            self.image_newline,
        )
        self.vision_dtype = self.vision.patch_embed.proj.weight.dtype

    def _render_prompt(
        self, messages: List[Dict[str, Any]], meta: ParsedRequestMeta
    ) -> tuple[str, bool]:
        kw: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": meta.add_generation_prompt,
        }
        if meta.tools is not None:
            kw["tools"] = meta.tools
        if meta.enable_thinking is not None:
            kw["enable_thinking"] = meta.enable_thinking
        if meta.reasoning_effort is not None:
            kw["reasoning_effort"] = meta.reasoning_effort
        prompt_str = self.tokenizer.apply_chat_template(messages, **kw)
        return prompt_str, detect_in_thinking(prompt_str)

    def _encode_one_image(self, patches: mx.array, n_vit_h: int, n_vit_w: int) -> mx.array:
        x = self.vision(patches.astype(self.vision_dtype), n_vit_h, n_vit_w)
        return self.aligner(x, n_vit_h, n_vit_w)

    def encode(
        self,
        messages: List[Dict[str, Any]],
        images: List[MediaSpec],
        videos: List[MediaSpec],
        audios: List[MediaSpec],
        meta: ParsedRequestMeta,
    ) -> EncodeResult:
        if videos or audios:
            raise ValueError(
                f"Model family '{self.family}' supports image inputs only (got videos={len(videos)}, audios={len(audios)})"
            )

        prompt_str, in_thinking = self._render_prompt(messages, meta)
        base_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)

        if not images:
            input_ids_arr = np.asarray(base_ids, dtype=np.int32)
            return EncodeResult(
                input_ids=input_ids_arr,
                mm_positions=np.zeros((0,), dtype=np.int32),
                mm_embeds_bf16=np.zeros((0, self.hidden_size), dtype=np.uint16),
                hidden_size=self.hidden_size,
                mm_token_types=np.zeros(len(base_ids), dtype=np.uint8),
                in_thinking=in_thinking,
            )

        ds_max_px = (
            int(self.cfg.vision_max_image_tokens)
            * ((int(self.cfg.vision_patch_size) * int(self.cfg.vision_downsample_ratio)) ** 2)
        )
        pil_images = [load_pil_image(spec, draft_max_pixels=ds_max_px) for spec in images]
        expanded_ids, _token_types, image_inputs = prepare_vl_inputs(
            base_ids, pil_images, self.cfg
        )
        for im in pil_images:
            im.close()
        del pil_images

        input_ids_arr = np.asarray(expanded_ids, dtype=np.int32)
        mm_token_types = np.zeros(len(expanded_ids), dtype=np.uint8)
        pos_list: List[np.ndarray] = []
        emb_list: List[np.ndarray] = []

        marks = {
            IMAGE_START: self.image_start.astype(mx.bfloat16),
            IMAGE_END: self.image_end.astype(mx.bfloat16),
            IMAGE_NEW_LINE: self.image_newline.astype(mx.bfloat16),
        }

        for img in image_inputs:
            n_span = len(img.types)
            codes = mx.array(img.types, dtype=mx.int32)
            is_image = codes == IMAGE
            order = mx.cumsum(is_image.astype(mx.int32), axis=0) - 1
            embeds = self._encode_one_image(img.patches, img.n_vit_h, img.n_vit_w).astype(mx.bfloat16)
            span = embeds[mx.clip(order, 0, embeds.shape[0] - 1)]
            for code, mark in marks.items():
                span = mx.where((codes == code)[:, None], mark[None, :], span)
            mx.eval(span)

            span_positions = np.arange(img.start, img.start + n_span, dtype=np.int32)
            mm_token_types[img.start : img.start + n_span] = MM_TYPE_IMAGE
            pos_list.append(span_positions)
            emb_list.append(mlx_to_bf16_u16(span))
            if len(image_inputs) > 2:
                mx.clear_cache()

        mm_positions = np.ascontiguousarray(np.concatenate(pos_list, axis=0), dtype=np.int32)
        mm_embeds_bf16 = np.ascontiguousarray(np.concatenate(emb_list, axis=0), dtype=np.uint16)

        return EncodeResult(
            input_ids=input_ids_arr,
            mm_positions=mm_positions,
            mm_embeds_bf16=mm_embeds_bf16,
            hidden_size=self.hidden_size,
            position_ids_3d=None,
            mrope_delta=0,
            mm_token_types=mm_token_types,
            bidir_spans=None,
            embeds_post_scale=False,
            in_thinking=in_thinking,
        )
