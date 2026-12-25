#!/usr/bin/env python3
"""Production Bare-Metal Metal 4.1 + NAX HTTP Server for DeepSeek-V4.1-Flash-1214.

Features:
- Native lossless MXFP8 (dense) + MXFP4 (384-expert MoE) + BF16 (lm_head/compressor) + Engram mmap SSD offload
- Exact CED 4096-token chunked prefill (L0..20 encoder + L21..39 128-token tail decoder) + cross-chunk async Engram prefetch
- Single-CB fused DSpark append+propose (Q4_G64 lm_head + SLC-resident Q8_0 Markov chain)
- Move 37 #1: Lossless Unbiased Martingale Bayes-Optimal ConfidenceHead Verify-Length Pruner (R* in 2..6)
- Move 37 #2: Batched Multi-Request Verify (c2..c4, M_tot <= 24, 1-read BM32/BN32 NAX + global MoE deduplication)
- Exact Leviathan-Chen lossless rejection sampling for stochastic T > 0
- In-memory LRU Prefix Cache (exact & prefix-boundary snapshots)
- OpenAI /v1/chat/completions + Anthropic /v1/messages (streaming & non-streaming, thinking mode & tools)
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ctypes
import json
import math
import os
import queue
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoTokenizer

VOCAB_SIZE = 129280
EOS_ID = 1
THINK_OPEN_ID = 128821
THINK_CLOSE_ID = 128822
STOP_IDS = {EOS_ID}
MAX_SLOTS = 4


# ---------------------------------------------------------------------------
# Exact DeepSeek-V4.1 Engram Compressed Token Map & N-Gram Hash Parameters
# ---------------------------------------------------------------------------
def _is_prime(n: int) -> bool:
    return n >= 2 and all(n % d != 0 for d in range(2, math.isqrt(n) + 1))


def build_engram_meta(model_dir: Path, tokenizer, cache_path: Path) -> Dict[str, Any]:
    if cache_path.exists():
        z = np.load(str(cache_path))
        return {
            "token_map": np.ascontiguousarray(z["token_map"], dtype=np.int32),
            "pad_id": int(z["pad_id"]),
            "primes": np.ascontiguousarray(z["primes"], dtype=np.int64),
            "multipliers": np.ascontiguousarray(z["multipliers"], dtype=np.int64),
            "offsets": np.ascontiguousarray(z["offsets"], dtype=np.int64),
        }

    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    engram_layer_ids = tc["engram_layer_ids"]
    engram_max_ngram = int(tc["engram_max_ngram_size"])
    engram_vocab_size = int(tc["engram_vocab_size"])
    engram_n_heads = int(tc["engram_n_heads"])
    engram_pad_token_id = int(tc.get("engram_pad_token_id", tc.get("engram_pad_id", 2)))
    engram_compressed_vocab = int(tc["engram_compressed_vocab_size"])
    engram_num_embeddings = tc["engram_num_embeddings"]

    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    norm = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    n_tok = len(tokenizer)
    key_to_new: Dict[str, int] = {}
    lookup = np.zeros(n_tok, dtype=np.int32)
    for tid in range(n_tok):
        text = backend.decode([tid], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(tid)
        else:
            normalized = norm.normalize_str(text)
            key = normalized if normalized else text
        nid = key_to_new.get(key)
        if nid is None:
            nid = len(key_to_new)
            key_to_new[key] = nid
        lookup[tid] = nid

    comp_vocab = len(key_to_new)
    if comp_vocab != engram_compressed_vocab:
        raise RuntimeError(f"Engram compressed vocab mismatch: got {comp_vocab}, expected {engram_compressed_vocab}")

    pad_id = int(lookup[engram_pad_token_id])
    primes_list, mults_list, seen = [], [], set()
    for layer_id in engram_layer_ids:
        groups = []
        for _ in range(engram_max_ngram - 1):
            cur, group = engram_vocab_size - 1, []
            for _ in range(engram_n_heads):
                cur += 1
                while not _is_prime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                group.append(cur)
            groups.append(group)
        primes_list.append(groups)
        rng = np.random.default_rng(10007 * int(layer_id))
        bound = max(1, (np.iinfo(np.int64).max // comp_vocab) // 2)
        mults_list.append(rng.integers(0, bound, engram_max_ngram, dtype=np.int64) * 2 + 1)

    primes = np.ascontiguousarray(np.array(primes_list, dtype=np.int64).reshape(len(primes_list), -1))
    mults = np.ascontiguousarray(np.array(mults_list, dtype=np.int64))
    offsets = np.ascontiguousarray(
        np.cumsum(np.concatenate([np.zeros((len(primes_list), 1), dtype=np.int64), primes[:, :-1]], axis=-1), axis=-1)
    )
    if list(primes.sum(axis=-1)) != list(engram_num_embeddings):
        raise RuntimeError("Engram prime table sums do not match config.engram_num_embeddings")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(cache_path), token_map=lookup, pad_id=np.int64(pad_id), primes=primes, multipliers=mults, offsets=offsets)
    return {
        "token_map": lookup,
        "pad_id": pad_id,
        "primes": primes,
        "multipliers": mults,
        "offsets": offsets,
    }


# ---------------------------------------------------------------------------
# ctypes Wrapper for libds41_metal.dylib
# ---------------------------------------------------------------------------
class DS41MetalLib:
    def __init__(self, dylib_path: str, model_dir: str, metallib_path: str, engram_meta: Dict[str, Any]):
        self.lib = ctypes.CDLL(dylib_path)

        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_f32_p = ctypes.POINTER(ctypes.c_float)

        self.lib.ds41_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self.lib.ds41_create.restype = ctypes.c_void_p

        self.lib.ds41_destroy.argtypes = [ctypes.c_void_p]
        self.lib.ds41_destroy.restype = None

        self.lib.ds41_configure_engram.argtypes = [
            ctypes.c_void_p, c_i32_p, ctypes.c_int, ctypes.c_int64, c_i64_p, c_i64_p, c_i64_p
        ]
        self.lib.ds41_configure_engram.restype = None

        self.lib.ds41_reset_slot.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.ds41_reset_slot.restype = None

        self.lib.ds41_get_slot_pos.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.ds41_get_slot_pos.restype = ctypes.c_int

        self.lib.ds41_prefill.argtypes = [
            ctypes.c_void_p, ctypes.c_int, c_i32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_f32_p
        ]
        self.lib.ds41_prefill.restype = ctypes.c_int

        self.lib.ds41_forward.argtypes = [
            ctypes.c_void_p, ctypes.c_int, c_i32_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_f32_p
        ]
        self.lib.ds41_forward.restype = ctypes.c_int

        self.lib.ds41_forward_batched_verify.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(c_i32_p), ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int, c_f32_p
        ]
        self.lib.ds41_forward_batched_verify.restype = ctypes.c_int

        self.lib.ds41_rollback.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.ds41_rollback.restype = None

        self.lib.ds41_dspark_append.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.lib.ds41_dspark_append.restype = None

        self.lib.ds41_dspark_append_and_propose.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int32, ctypes.c_int, ctypes.c_int, c_i32_p, c_f32_p, c_f32_p
        ]
        self.lib.ds41_dspark_append_and_propose.restype = None

        self.lib.ds41_dspark_append_and_propose_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            c_i32_p, ctypes.c_int, ctypes.c_int, c_i32_p, c_f32_p
        ]
        self.lib.ds41_dspark_append_and_propose_batch.restype = None

        self.lib.ds41_save_prefix.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.ds41_save_prefix.restype = ctypes.c_uint64

        self.lib.ds41_restore_prefix.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
        self.lib.ds41_restore_prefix.restype = ctypes.c_int

        self.lib.ds41_free_prefix.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        self.lib.ds41_free_prefix.restype = None

        c_u64_p = ctypes.POINTER(ctypes.c_uint64)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_int_p = ctypes.POINTER(ctypes.c_int)

        self.lib.ds41_prefill_fast.argtypes = [
            ctypes.c_void_p, ctypes.c_int, c_i32_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, c_u64_p,
            c_i32_p, c_int_p, c_int_p,
        ]
        self.lib.ds41_prefill_fast.restype = ctypes.c_int

        self.lib.ds41_forward_sample_one.argtypes = [
            ctypes.c_void_p, ctypes.c_int, c_i32_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int,
            c_u64_p, c_i32_p,
        ]
        self.lib.ds41_forward_sample_one.restype = ctypes.c_int

        self.lib.ds41_forward_verify_fast.argtypes = [
            ctypes.c_void_p, ctypes.c_int, c_i32_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, c_u64_p, c_i32_p, c_u8_p, c_int_p,
        ]
        self.lib.ds41_forward_verify_fast.restype = ctypes.c_int

        self.lib.ds41_forward_batched_verify_fast.argtypes = [
            ctypes.c_void_p, ctypes.c_int, c_int_p,
            ctypes.POINTER(c_i32_p), c_int_p,
            ctypes.c_int, ctypes.c_int, c_f32_p, c_f32_p, c_int_p,
            c_u64_p, c_i32_p, c_u8_p, c_int_p,
        ]
        self.lib.ds41_forward_batched_verify_fast.restype = ctypes.c_int

        self.lib.ds41_save_prefix_gpu_at.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_i32_p]
        self.lib.ds41_save_prefix_gpu_at.restype = ctypes.c_uint64

        self.lib.ds41_restore_prefix_gpu.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
        self.lib.ds41_restore_prefix_gpu.restype = ctypes.c_int

        self.lib.ds41_free_prefix_gpu.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        self.lib.ds41_free_prefix_gpu.restype = None

        self.handle = self.lib.ds41_create(model_dir.encode("utf-8"), metallib_path.encode("utf-8"))
        if not self.handle:
            raise RuntimeError("ds41_create failed!")

        tmap = engram_meta["token_map"]
        pr = engram_meta["primes"]
        mu = engram_meta["multipliers"]
        of = engram_meta["offsets"]
        self.lib.ds41_configure_engram(
            self.handle,
            tmap.ctypes.data_as(c_i32_p),
            len(tmap),
            ctypes.c_int64(engram_meta["pad_id"]),
            pr.ctypes.data_as(c_i64_p),
            mu.ctypes.data_as(c_i64_p),
            of.ctypes.data_as(c_i64_p),
        )
        # Reusable scratch buffers (zero per-step allocations!)
        self.logits_buf = np.empty((24, VOCAB_SIZE), dtype=np.float32)

    def close(self):
        if self.handle:
            self.lib.ds41_destroy(self.handle)
            self.handle = None


# ---------------------------------------------------------------------------
# Exact Sampling & Lossless Leviathan-Chen Speculative Verification
# ---------------------------------------------------------------------------
def _filter_probs(logits: np.ndarray, temperature: float, top_p: float, top_k: int) -> np.ndarray:
    scaled = logits.astype(np.float64) / max(temperature, 1e-6)
    if top_k > 0 and top_k < scaled.shape[0]:
        idx = np.argpartition(scaled, -top_k)[-top_k:]
        mask = np.full(scaled.shape[0], -np.inf, dtype=np.float64)
        mask[idx] = scaled[idx]
        scaled = mask
    m = np.max(scaled)
    ex = np.exp(scaled - m)
    probs = ex / np.sum(ex)
    if 0.0 < top_p < 1.0:
        order = np.argsort(-probs)
        sorted_p = probs[order]
        csum = np.cumsum(sorted_p)
        keep = csum - sorted_p < top_p
        keep[0] = True
        filtered = np.zeros_like(probs)
        filtered[order[keep]] = sorted_p[keep]
        s = filtered.sum()
        if s > 0:
            probs = filtered / s
    return probs


def sample_token(logits: np.ndarray, temperature: float, top_p: float, top_k: int, rng: np.random.Generator) -> int:
    if temperature <= 0.0:
        return int(np.argmax(logits))
    probs = _filter_probs(logits, temperature, top_p, top_k)
    return int(rng.choice(len(probs), p=probs))


def verify_spec_exact(
    logits_slice: np.ndarray,
    prop: np.ndarray,
    R: int,
    temperature: float,
    top_p: float,
    top_k: int,
    rng: np.random.Generator,
) -> Tuple[List[int], List[bool]]:
    """100% lossless speculative verification for both greedy (T=0) and stochastic (T>0)."""
    emitted: List[int] = []
    acc_flags: List[bool] = []
    if temperature <= 0.0:
        for k in range(R):
            targ = int(np.argmax(logits_slice[k]))
            if k < R - 1:
                ok = (targ == int(prop[k + 1]))
                acc_flags.append(ok)
                emitted.append(targ)
                if not ok:
                    break
            else:
                emitted.append(targ)
        return emitted, acc_flags

    # Exact Leviathan-Chen rejection sampling with delta draft proposal q = delta_{prop[k+1]}:
    # Accept x = prop[k+1] w.p. p(x); on reject sample from p(y)/(1-p(x)) for y != x -> exact p!
    for k in range(R):
        probs = _filter_probs(logits_slice[k], temperature, top_p, top_k)
        if k < R - 1:
            draft_tok = int(prop[k + 1])
            p_acc = float(probs[draft_tok])
            if rng.random() < p_acc:
                acc_flags.append(True)
                emitted.append(draft_tok)
                continue
            acc_flags.append(False)
            probs[draft_tok] = 0.0
            s = float(probs.sum())
            if s > 1e-12:
                probs /= s
                emitted.append(int(rng.choice(len(probs), p=probs)))
            else:
                emitted.append(int(np.argmax(logits_slice[k])))
            break
        else:
            emitted.append(int(rng.choice(len(probs), p=probs)))
    return emitted, acc_flags


# ---------------------------------------------------------------------------
# Streaming <think>...</think> Incremental Splitter
# ---------------------------------------------------------------------------
class ThinkSplitter:
    def __init__(self, start_in_thinking: bool, tokenizer):
        self.in_thinking = start_in_thinking
        self.tok = tokenizer
        self.think_ids: List[int] = []
        self.content_ids: List[int] = []
        self.prev_think_text = ""
        self.prev_content_text = ""

    def push(self, token_id: int) -> Tuple[str, str]:
        if token_id == THINK_CLOSE_ID and self.in_thinking:
            self.in_thinking = False
            return "", ""
        if token_id == THINK_OPEN_ID and not self.in_thinking and not self.content_ids:
            self.in_thinking = True
            return "", ""
        if self.in_thinking:
            self.think_ids.append(token_id)
            full = self.tok.decode(self.think_ids, skip_special_tokens=True)
            if full.endswith("\ufffd"):
                return "", ""
            delta = full[len(self.prev_think_text):]
            self.prev_think_text = full
            return delta, ""
        else:
            self.content_ids.append(token_id)
            full = self.tok.decode(self.content_ids, skip_special_tokens=True)
            if full.endswith("\ufffd"):
                return "", ""
            delta = full[len(self.prev_content_text):]
            self.prev_content_text = full
            return "", delta


# ---------------------------------------------------------------------------
# Continuous-Batching Engine Scheduler (Single GPU Worker Thread)
# ---------------------------------------------------------------------------
@dataclass
class GenRequest:
    req_id: str
    prompt_ids: List[int]
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    stop_strings: List[str]
    start_in_thinking: bool
    loop: asyncio.AbstractEventLoop
    out_q: asyncio.Queue
    cancel_ev: threading.Event = field(default_factory=threading.Event)
    slot: int = -1
    cached_tokens: int = 0
    gen_ids: List[int] = field(default_factory=list)
    prev_keep: int = 0
    prev_tap_off: int = 0
    rng_state: int = field(default_factory=lambda: int.from_bytes(os.urandom(8), "little") or 0x9E3779B97F4A7C15)
    # Per-request Martingale calibration state for Bayes-Optimal R*
    cal_num: List[float] = field(default_factory=lambda: [2.0, 2.0, 2.0, 2.0, 2.0])
    cal_den: List[float] = field(default_factory=lambda: [2.0, 2.0, 2.0, 2.0, 2.0])

    def __post_init__(self):
        if self.temperature > 0.0:
            self.cal_num = [1.5, 1.4, 1.3, 1.2, 1.1]
            self.cal_den = [2.0, 2.0, 2.0, 2.0, 2.0]


class EngineScheduler:
    def __init__(self, lib: DS41MetalLib, tokenizer, max_prefix_entries: int = 20):
        self.lib = lib
        self.tok = tokenizer
        self.max_prefix_entries = max_prefix_entries
        self.pending: "queue.Queue[GenRequest]" = queue.Queue()
        self.stop_flag = threading.Event()

        # Prefix cache: key = tuple(token_ids) -> snap_id (LRU)
        self.prefix_lru: "OrderedDict[Tuple[int, ...], int]" = OrderedDict()

        # EMA timings for Bayes-Optimal R* pruner (ms)
        self.t_ver_ema = {2: 24.5, 3: 28.0, 4: 31.5, 5: 35.0, 6: 38.5}
        self.t_drf_ema = 2.8
        self.t_batch_base = 38.0
        self.t_batch_per_tok = 3.0
        self.t_drf_batch_ema = 4.5

        # Telemetry
        self.total_cycles = 0
        self.total_emitted = 0
        self.total_proposed = 0
        self.total_accepted = 0

        self.worker = threading.Thread(target=self._run, name="ds41-gpu-worker", daemon=True)
        self.worker.start()

    def submit(self, req: GenRequest):
        self.pending.put(req)

    def shutdown(self):
        self.stop_flag.set()
        self.worker.join(timeout=10.0)
        for snap_id in list(self.prefix_lru.values()):
            self.lib.lib.ds41_free_prefix_gpu(self.lib.handle, ctypes.c_uint64(snap_id))
        self.prefix_lru.clear()

    def _emit_async(self, req: GenRequest, item: Dict[str, Any]):
        try:
            req.loop.call_soon_threadsafe(req.out_q.put_nowait, item)
        except Exception:
            pass

    def _find_best_prefix(self, prompt_ids: List[int]) -> Tuple[Optional[int], int]:
        """Find longest cached prefix strictly shorter than len(prompt_ids) so >=1 token computes logits."""
        n = len(prompt_ids)
        if n <= 1 or not self.prefix_lru:
            return None, 0
        # Fast O(1) check for exact (n-1) prefix first!
        exact_key = tuple(prompt_ids[:-1])
        if exact_key in self.prefix_lru:
            self.prefix_lru.move_to_end(exact_key)
            return self.prefix_lru[exact_key], n - 1
        # Scan LRU for longest strict prefix match
        best_id, best_len = None, 0
        for key, snap_id in reversed(self.prefix_lru.items()):
            kl = len(key)
            if kl < n and kl > best_len and tuple(prompt_ids[:kl]) == key:
                best_id, best_len = snap_id, kl
        if best_id is not None:
            self.prefix_lru.move_to_end(tuple(prompt_ids[:best_len]))
        return best_id, best_len

    def _save_prefix_gpu_at(self, slot: int, target_pos: int, prompt_ids: List[int]):
        if target_pos < 32 or target_pos > len(prompt_ids):
            return
        key = tuple(prompt_ids[:target_pos])
        if key in self.prefix_lru:
            self.prefix_lru.move_to_end(key)
            return
        while len(self.prefix_lru) >= self.max_prefix_entries:
            _, old_id = self.prefix_lru.popitem(last=False)
            self.lib.lib.ds41_free_prefix_gpu(self.lib.handle, ctypes.c_uint64(old_id))
        last3 = np.array([
            prompt_ids[target_pos - 3] if target_pos >= 3 else -1,
            prompt_ids[target_pos - 2] if target_pos >= 2 else -1,
            prompt_ids[target_pos - 1] if target_pos >= 1 else -1,
        ], dtype=np.int32)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        snap_id = int(self.lib.lib.ds41_save_prefix_gpu_at(
            self.lib.handle, slot, target_pos, last3.ctypes.data_as(c_i32_p)
        ))
        if snap_id != 0:
            self.prefix_lru[key] = snap_id

    def _flush_pending_dspark(self, active: List[GenRequest]):
        """Flush any buffered dspark_tap_buf rows BEFORE a new prefill overwrites dspark_tap_buf!"""
        for r in active:
            if r.prev_keep > 0:
                self.lib.lib.ds41_dspark_append(self.lib.handle, r.slot, r.prev_keep, r.prev_tap_off)
                r.prev_keep = 0
                r.prev_tap_off = 0

    def _prefill_req(self, req: GenRequest, slot: int):
        req.slot = slot
        snap_id, cached_len = self._find_best_prefix(req.prompt_ids)
        self.lib.lib.ds41_reset_slot(self.lib.handle, slot)
        if snap_id is not None and cached_len > 0:
            rc = self.lib.lib.ds41_restore_prefix_gpu(self.lib.handle, slot, ctypes.c_uint64(snap_id))
            if rc == 0:
                req.cached_tokens = cached_len
            else:
                cached_len = 0

        rem = req.prompt_ids[cached_len:]
        n_total = len(req.prompt_ids)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        rem_arr = np.asarray(rem, dtype=np.int32)

        # Single-pass cold prefill (ZERO mid-prefill split, ZERO pre-TTFT prefix copy, ZERO pre-TTFT dspark append!)
        # For cold prompts >= 384 tokens, use ced_tail_override=288 so BOTH 64-aligned (N-96) doc checkpoint
        # AND (N-1)&~1 exact checkpoint are 100% covered in ONE pass and saved AFTER emitting tok0!
        use_dual_ckpt = (cached_len == 0 and n_total >= 384)
        use_exact_ckpt = (cached_len == 0 and 64 <= n_total < 384)
        ced_tail_ov = 288 if use_dual_ckpt else 0
        use_ced = 1 if (cached_len > 0 or n_total >= 384) else 0

        rng_c = ctypes.c_uint64(req.rng_state)
        tok0_c = ctypes.c_int32(0)
        tail_start_c = ctypes.c_int(0)
        tail_rows_c = ctypes.c_int(0)

        rc = self.lib.lib.ds41_prefill_fast(
            self.lib.handle, slot, rem_arr.ctypes.data_as(c_i32_p), len(rem_arr),
            1, use_ced, 1, ced_tail_ov,
            ctypes.c_float(req.temperature), ctypes.c_float(req.top_p), ctypes.c_int(req.top_k),
            ctypes.byref(rng_c), ctypes.byref(tok0_c), ctypes.byref(tail_start_c), ctypes.byref(tail_rows_c),
        )
        if rc != 0:
            raise RuntimeError("ds41_prefill_fast failed")
        req.rng_state = rng_c.value
        tok0 = int(tok0_c.value)
        tail_start = int(tail_start_c.value)
        tail_rows = int(tail_rows_c.value)

        # Emit first token IMMEDIATELY BEFORE saving prefix caches or appending DSpark (minimum TTFT!)
        req.gen_ids.append(tok0)
        self.total_emitted += 1
        done = (tok0 in STOP_IDS) or (len(req.gen_ids) >= req.max_tokens)
        self._emit_async(req, {
            "type": "token",
            "token_id": tok0,
            "cached_tokens": req.cached_tokens,
            "finish_reason": ("stop" if tok0 in STOP_IDS else "length") if done else None,
        })

        # Now finalize deferred DSpark append + GPU DMA dual prefix checkpoints (~0.4 ms each!)
        if use_dual_ckpt:
            cut_doc = ((n_total - 96) // 64) * 64
            cut_exact = (n_total - 1) & ~1
            if cut_doc >= tail_start + 128 and cut_doc < cut_exact:
                n1 = cut_doc - tail_start
                self.lib.lib.ds41_dspark_append(self.lib.handle, slot, n1, 0)
                self._save_prefix_gpu_at(slot, cut_doc, req.prompt_ids)
                n2 = cut_exact - cut_doc
                self.lib.lib.ds41_dspark_append(self.lib.handle, slot, n2, n1)
                self._save_prefix_gpu_at(slot, cut_exact, req.prompt_ids)
                if not done:
                    n3 = n_total - cut_exact
                    if n3 > 0:
                        self.lib.lib.ds41_dspark_append(self.lib.handle, slot, n3, n1 + n2)
            else:
                n1 = cut_exact - tail_start
                if n1 > 0:
                    self.lib.lib.ds41_dspark_append(self.lib.handle, slot, n1, 0)
                self._save_prefix_gpu_at(slot, cut_exact, req.prompt_ids)
                if not done and n_total > cut_exact:
                    self.lib.lib.ds41_dspark_append(self.lib.handle, slot, n_total - cut_exact, max(0, n1))
        elif use_exact_ckpt:
            cut_exact = (n_total - 1) & ~1
            self.lib.lib.ds41_dspark_append(self.lib.handle, slot, cut_exact, 0)
            self._save_prefix_gpu_at(slot, cut_exact, req.prompt_ids)
            if not done and n_total > cut_exact:
                self.lib.lib.ds41_dspark_append(self.lib.handle, slot, n_total - cut_exact, cut_exact)
        else:
            if not done and tail_rows > 0:
                self.lib.lib.ds41_dspark_append(self.lib.handle, slot, tail_rows, 0)

        if done:
            req.prev_keep = -1  # sentinel: already finished
            return

        # Prime DSpark with tok0 (1-tok AR step, zero logits copy!) so DSpark KV cache is synchronized up to tok0!
        tok0_arr = np.asarray([tok0], dtype=np.int32)
        rng_c = ctypes.c_uint64(req.rng_state)
        tok1_c = ctypes.c_int32(0)
        rc = self.lib.lib.ds41_forward_sample_one(
            self.lib.handle, slot, tok0_arr.ctypes.data_as(c_i32_p), 1, 1,
            ctypes.c_float(req.temperature), ctypes.c_float(req.top_p), ctypes.c_int(req.top_k),
            ctypes.byref(rng_c), ctypes.byref(tok1_c),
        )
        if rc != 0:
            raise RuntimeError("ds41_forward_sample_one prime failed")
        req.rng_state = rng_c.value
        tok1 = int(tok1_c.value)
        req.gen_ids.append(tok1)
        self.total_emitted += 1
        done = (tok1 in STOP_IDS) or (len(req.gen_ids) >= req.max_tokens)
        self._emit_async(req, {
            "type": "token",
            "token_id": tok1,
            "cached_tokens": req.cached_tokens,
            "finish_reason": ("stop" if tok1 in STOP_IDS else "length") if done else None,
        })
        if done:
            req.prev_keep = -1
            return
        req.prev_tap_off = 0
        req.prev_keep = 1

    def _choose_bayes_r(self, req: GenRequest, conf: np.ndarray, max_r: int) -> int:
        if max_r <= 2:
            return max_r
        p_hat = []
        for j in range(max_r - 1):
            p_raw = 1.0 / (1.0 + math.exp(-float(conf[j]) * 1.8 - 0.1))
            mult = max(0.35, min(1.8, req.cal_num[j] / max(req.cal_den[j], 1e-3)))
            p_hat.append(max(0.02, min(0.99, p_raw * mult)))
        best_rate = -1.0
        best_r = max_r
        cum_p = 1.0
        e_emit = 1.0
        for k in range(1, max_r):
            cum_p *= p_hat[k - 1]
            e_emit += cum_p
            cand_r = k + 1
            rate = e_emit / (self.t_ver_ema[cand_r] + self.t_drf_ema)
            if rate > best_rate:
                best_rate = rate
                best_r = cand_r
        return best_r

    def _update_cal(self, req: GenRequest, conf: np.ndarray, acc_flags: List[bool]):
        for k, ok in enumerate(acc_flags):
            if k >= 5:
                break
            p_raw = 1.0 / (1.0 + math.exp(-float(conf[k]) * 1.8 - 0.1))
            req.cal_den[k] = 0.92 * req.cal_den[k] + p_raw
            req.cal_num[k] = 0.92 * req.cal_num[k] + (1.0 if ok else 0.0)

    def _run(self):
        active: List[GenRequest] = []
        free_slots = list(range(MAX_SLOTS))
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        lg_ptr = self.lib.logits_buf.ctypes.data_as(c_f32_p)

        while not self.stop_flag.is_set():
            # 1. Admit new requests if slots are free
            admitted_any = False
            while free_slots:
                try:
                    req = self.pending.get(timeout=0.005 if not active else 0.0)
                except queue.Empty:
                    break
                if req.cancel_ev.is_set():
                    continue
                if not admitted_any and active:
                    # Flush any buffered dspark taps before prefill overwrites dspark_tap_buf!
                    self._flush_pending_dspark(active)
                admitted_any = True
                slot = free_slots.pop(0)
                try:
                    self._prefill_req(req, slot)
                    if req.prev_keep == -1:
                        free_slots.append(slot)
                    else:
                        active.append(req)
                except Exception as e:
                    self._emit_async(req, {"type": "error", "error": str(e)})
                    free_slots.append(slot)

            if not active:
                continue

            # Drop cancelled requests
            still_active = []
            for r in active:
                if r.cancel_ev.is_set():
                    free_slots.append(r.slot)
                else:
                    still_active.append(r)
            active = still_active
            if not active:
                continue

            # 2. Single-stream fast path (c1) vs Batched multi-stream verify (c2..c4)!
            if len(active) == 1:
                req = active[0]
                rem_budget = req.max_tokens - len(req.gen_ids)
                if rem_budget <= 1:
                    # Final 1-token exact step (zero logits copy!)
                    tok_arr = np.asarray([req.gen_ids[-1]], dtype=np.int32)
                    rng_c = ctypes.c_uint64(req.rng_state)
                    nxt_c = ctypes.c_int32(0)
                    self.lib.lib.ds41_forward_sample_one(
                        self.lib.handle, req.slot, tok_arr.ctypes.data_as(c_i32_p), 1, 0,
                        ctypes.c_float(req.temperature), ctypes.c_float(req.top_p), ctypes.c_int(req.top_k),
                        ctypes.byref(rng_c), ctypes.byref(nxt_c),
                    )
                    req.rng_state = rng_c.value
                    nxt = int(nxt_c.value)
                    req.gen_ids.append(nxt)
                    self.total_emitted += 1
                    self._emit_async(req, {
                        "type": "token",
                        "token_id": nxt,
                        "cached_tokens": req.cached_tokens,
                        "finish_reason": "stop" if nxt in STOP_IDS else "length",
                    })
                    free_slots.append(req.slot)
                    active.clear()
                    continue

                max_b = min(5, rem_budget - 1)
                prop = np.zeros(8, dtype=np.int32)
                conf = np.zeros(8, dtype=np.float32)
                td0 = time.perf_counter()
                self.lib.lib.ds41_dspark_append_and_propose(
                    self.lib.handle, req.slot, req.prev_tap_off, req.prev_keep,
                    ctypes.c_int32(req.gen_ids[-1]), max_b, 1,
                    prop.ctypes.data_as(c_i32_p), conf.ctypes.data_as(c_f32_p), None,
                )
                dt_drf = (time.perf_counter() - td0) * 1000.0
                self.t_drf_ema = 0.85 * self.t_drf_ema + 0.15 * dt_drf

                # Bayes-Optimal Martingale Verify Length Pruner (R* in [2, max_b + 1])!
                R = self._choose_bayes_r(req, conf, max_b + 1)
                emitted_buf = np.zeros(8, dtype=np.int32)
                acc_buf = np.zeros(8, dtype=np.uint8)
                keep_c = ctypes.c_int(0)
                rng_c = ctypes.c_uint64(req.rng_state)
                c_u8_p = ctypes.POINTER(ctypes.c_uint8)
                tv0 = time.perf_counter()
                rc = self.lib.lib.ds41_forward_verify_fast(
                    self.lib.handle, req.slot, prop.ctypes.data_as(c_i32_p), R, 1, 1,
                    ctypes.c_float(req.temperature), ctypes.c_float(req.top_p), ctypes.c_int(req.top_k),
                    ctypes.byref(rng_c), emitted_buf.ctypes.data_as(c_i32_p),
                    acc_buf.ctypes.data_as(c_u8_p), ctypes.byref(keep_c),
                )
                dt_ver = (time.perf_counter() - tv0) * 1000.0
                if rc != 0:
                    self._emit_async(req, {"type": "error", "error": "ds41_forward_verify_fast failed"})
                    free_slots.append(req.slot)
                    active.clear()
                    continue
                self.t_ver_ema[R] = 0.75 * self.t_ver_ema[R] + 0.25 * dt_ver
                req.rng_state = rng_c.value
                keep = int(keep_c.value)
                emitted = [int(emitted_buf[i]) for i in range(keep)]
                n_acc_flags = min(keep, R - 1)
                acc_flags = [bool(acc_buf[i]) for i in range(n_acc_flags)]
                self._update_cal(req, conf, acc_flags)
                if keep < R:
                    self.lib.lib.ds41_rollback(self.lib.handle, req.slot, keep)
                req.prev_tap_off = 0
                req.prev_keep = keep

                self.total_cycles += 1
                self.total_proposed += (R - 1)
                self.total_accepted += max(0, keep - 1)
                self.total_emitted += keep

                finished = False
                for tok in emitted:
                    req.gen_ids.append(tok)
                    is_stop = tok in STOP_IDS
                    is_len = len(req.gen_ids) >= req.max_tokens
                    if is_stop or is_len:
                        self._emit_async(req, {
                            "type": "token",
                            "token_id": tok,
                            "cached_tokens": req.cached_tokens,
                            "finish_reason": "stop" if is_stop else "length",
                        })
                        finished = True
                        break
                    else:
                        self._emit_async(req, {
                            "type": "token",
                            "token_id": tok,
                            "cached_tokens": req.cached_tokens,
                            "finish_reason": None,
                        })
                if finished:
                    free_slots.append(req.slot)
                    active.clear()
            else:
                # Move 37 #2 + #3: Single-CB Batched DSpark + Multi-Stream Marginal-Cost Bayes-Optimal R* Pruner!
                n_reqs = len(active)
                props_flat = np.zeros((n_reqs, 8), dtype=np.int32)
                confs_flat = np.zeros((n_reqs, 8), dtype=np.float32)

                # Separate slots that need DSpark (rem_budget > 1) vs final 1-token slots
                spec_indices = []
                for idx, r in enumerate(active):
                    rem_budget = r.max_tokens - len(r.gen_ids)
                    if rem_budget <= 1:
                        props_flat[idx, 0] = r.gen_ids[-1]
                        if r.prev_keep > 0:
                            self.lib.lib.ds41_dspark_append(self.lib.handle, r.slot, r.prev_keep, r.prev_tap_off)
                            r.prev_keep = 0
                    else:
                        spec_indices.append(idx)

                if spec_indices:
                    ns = len(spec_indices)
                    s_slots = (ctypes.c_int * ns)(*[active[i].slot for i in spec_indices])
                    s_offs  = (ctypes.c_int * ns)(*[active[i].prev_tap_off for i in spec_indices])
                    s_keeps = (ctypes.c_int * ns)(*[active[i].prev_keep for i in spec_indices])
                    s_anchs = (ctypes.c_int32 * ns)(*[active[i].gen_ids[-1] for i in spec_indices])
                    s_props = np.zeros((ns, 8), dtype=np.int32)
                    s_confs = np.zeros((ns, 8), dtype=np.float32)
                    td0 = time.perf_counter()
                    self.lib.lib.ds41_dspark_append_and_propose_batch(
                        self.lib.handle, ns, s_slots, s_offs, s_keeps, s_anchs, 5, 1,
                        s_props.ctypes.data_as(c_i32_p), s_confs.ctypes.data_as(c_f32_p),
                    )
                    dt_drf_b = (time.perf_counter() - td0) * 1000.0
                    self.t_drf_batch_ema = 0.85 * self.t_drf_batch_ema + 0.15 * dt_drf_b
                    for k_s, idx in enumerate(spec_indices):
                        props_flat[idx] = s_props[k_s]
                        confs_flat[idx] = s_confs[k_s]

                # Globally-Optimal Multi-Stream Marginal-Cost Bayes-Optimal R* Allocation (concavity theorem!)
                lens = []
                max_rs = []
                cum_ps: List[List[float]] = []
                e_tot = 0.0
                for idx, r in enumerate(active):
                    rem_budget = r.max_tokens - len(r.gen_ids)
                    if rem_budget <= 1:
                        lens.append(1)
                        max_rs.append(1)
                        cum_ps.append([1.0])
                        e_tot += 1.0
                    else:
                        mr = min(6, rem_budget)
                        cp = [1.0]
                        prod = 1.0
                        for j in range(mr - 1):
                            p_raw = 1.0 / (1.0 + math.exp(-float(confs_flat[idx, j]) * 1.8 - 0.1))
                            mult = max(0.35, min(1.8, r.cal_num[j] / max(r.cal_den[j], 1e-3)))
                            prod *= max(0.02, min(0.99, p_raw * mult))
                            cp.append(prod)
                        # Minimum R=2 for speculative slots (always verifies at least 1 draft token)
                        lens.append(2)
                        max_rs.append(mr)
                        cum_ps.append(cp)
                        e_tot += 1.0 + cp[1]

                m_tot = sum(lens)
                while m_tot < 24:
                    best_i = -1
                    best_gain = -1.0
                    for idx in range(n_reqs):
                        if lens[idx] < max_rs[idx]:
                            g = cum_ps[idx][lens[idx]]
                            if g > best_gain:
                                best_gain = g
                                best_i = idx
                    if best_i < 0:
                        break
                    t_cur = self.t_batch_base + self.t_batch_per_tok * m_tot + self.t_drf_batch_ema
                    t_nxt = t_cur + self.t_batch_per_tok
                    if (e_tot + best_gain) / t_nxt > e_tot / t_cur:
                        lens[best_i] += 1
                        m_tot += 1
                        e_tot += best_gain
                    else:
                        break

                slot_arr = (ctypes.c_int * n_reqs)(*[r.slot for r in active])
                len_arr = (ctypes.c_int * n_reqs)(*lens)
                ptr_arr = (c_i32_p * n_reqs)(*[props_flat[i].ctypes.data_as(c_i32_p) for i in range(n_reqs)])
                temp_arr = (ctypes.c_float * n_reqs)(*[r.temperature for r in active])
                topp_arr = (ctypes.c_float * n_reqs)(*[r.top_p for r in active])
                topk_arr = (ctypes.c_int * n_reqs)(*[r.top_k for r in active])
                rng_arr = (ctypes.c_uint64 * n_reqs)(*[r.rng_state for r in active])
                em_flat = np.zeros((n_reqs, 8), dtype=np.int32)
                ac_flat = np.zeros((n_reqs, 8), dtype=np.uint8)
                keep_arr = (ctypes.c_int * n_reqs)()
                c_u8_p = ctypes.POINTER(ctypes.c_uint8)

                tv0 = time.perf_counter()
                rc = self.lib.lib.ds41_forward_batched_verify_fast(
                    self.lib.handle, n_reqs, slot_arr, ptr_arr, len_arr, 1, 1,
                    temp_arr, topp_arr, topk_arr, rng_arr,
                    em_flat.ctypes.data_as(c_i32_p), ac_flat.ctypes.data_as(c_u8_p), keep_arr,
                )
                dt_ver_b = (time.perf_counter() - tv0) * 1000.0
                if rc == 0 and m_tot >= 4:
                    pred = self.t_batch_base + self.t_batch_per_tok * m_tot
                    err = dt_ver_b - pred
                    self.t_batch_per_tok = max(1.5, min(6.0, self.t_batch_per_tok + 0.015 * err * (m_tot / 16.0)))
                if rc != 0:
                    for r in active:
                        self._emit_async(r, {"type": "error", "error": "ds41_forward_batched_verify_fast failed"})
                        free_slots.append(r.slot)
                    active.clear()
                    continue

                off = 0
                next_active: List[GenRequest] = []
                self.total_cycles += 1
                for idx, r in enumerate(active):
                    R = lens[idx]
                    r.rng_state = rng_arr[idx]
                    keep = int(keep_arr[idx])
                    emitted = [int(em_flat[idx, i]) for i in range(keep)]
                    n_acc_flags = min(keep, R - 1)
                    acc_flags = [bool(ac_flat[idx, i]) for i in range(n_acc_flags)]
                    if R > 1:
                        self._update_cal(r, confs_flat[idx], acc_flags)
                    if keep < R:
                        self.lib.lib.ds41_rollback(self.lib.handle, r.slot, keep)
                    r.prev_tap_off = off
                    r.prev_keep = keep
                    off += R

                    self.total_proposed += max(0, R - 1)
                    self.total_accepted += max(0, keep - 1)
                    self.total_emitted += keep

                    finished = False
                    for tok in emitted:
                        r.gen_ids.append(tok)
                        is_stop = tok in STOP_IDS
                        is_len = len(r.gen_ids) >= r.max_tokens
                        if is_stop or is_len:
                            self._emit_async(r, {
                                "type": "token",
                                "token_id": tok,
                                "cached_tokens": r.cached_tokens,
                                "finish_reason": "stop" if is_stop else "length",
                            })
                            finished = True
                            break
                        else:
                            self._emit_async(r, {
                                "type": "token",
                                "token_id": tok,
                                "cached_tokens": r.cached_tokens,
                                "finish_reason": None,
                            })
                    if finished:
                        free_slots.append(r.slot)
                    else:
                        next_active.append(r)
                active = next_active


# ---------------------------------------------------------------------------
# FastAPI Application (OpenAI /v1/chat/completions + Anthropic /v1/messages)
# ---------------------------------------------------------------------------
def build_app(model_dir: Path, dylib_path: Path, metallib_path: Path, model_id: str) -> FastAPI:
    state: Dict[str, Any] = {}

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(str(model_dir))
        cache_path = dylib_path.parent / "engram_meta.npz"
        engram_meta = build_engram_meta(model_dir, tok, cache_path)
        lib = DS41MetalLib(str(dylib_path), str(model_dir), str(metallib_path), engram_meta)
        sched = EngineScheduler(lib, tok)
        state["tok"] = tok
        state["lib"] = lib
        state["sched"] = sched
        state["model_id"] = model_id
        state["ready_s"] = round(time.perf_counter() - t0, 2)
        print(f"[server] DeepSeek-V4.1-Flash-1214 READY in {state['ready_s']}s (model_id={model_id})", flush=True)
        try:
            yield
        finally:
            sched.shutdown()
            lib.close()

    app = FastAPI(title="DeepSeek-V4.1-Flash-1214 Metal 4.1 + NAX Server", lifespan=lifespan)

    @app.get("/health")
    async def health():
        s: EngineScheduler = state["sched"]
        return {
            "status": "ok",
            "model": state["model_id"],
            "ready_s": state["ready_s"],
            "spec_stats": {
                "cycles": s.total_cycles,
                "proposed": s.total_proposed,
                "accepted": s.total_accepted,
                "emitted": s.total_emitted,
                "accept_pct": round(100.0 * s.total_accepted / max(1, s.total_proposed), 2),
                "mean_emit": round(s.total_emitted / max(1, s.total_cycles), 3),
            },
        }

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [{
                "id": state["model_id"],
                "object": "model",
                "created": int(time.time()),
                "owned_by": "deepseek-v41-metal",
            }],
        }

    def _render_prompt(messages: List[Dict[str, Any]], body: Dict[str, Any]) -> Tuple[List[int], bool]:
        tok = state["tok"]
        ctk = dict(body.get("chat_template_kwargs") or {})
        # Normalize thinking flags
        if "thinking" in body and "thinking" not in ctk:
            th_val = body["thinking"]
            if isinstance(th_val, dict):
                ctk["thinking"] = th_val.get("type", "enabled") != "disabled"
            elif isinstance(th_val, bool):
                ctk["thinking"] = th_val
        if "enable_thinking" in body and "enable_thinking" not in ctk:
            ctk["enable_thinking"] = bool(body["enable_thinking"])
        if "reasoning_effort" in body and "reasoning_effort" not in ctk:
            ctk["reasoning_effort"] = body["reasoning_effort"]
        if "thinking_mode" in body and "thinking_mode" not in ctk:
            ctk["thinking_mode"] = body["thinking_mode"]

        kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if body.get("tools"):
            kwargs["tools"] = body["tools"]
        kwargs.update(ctk)

        norm_messages: List[Dict[str, Any]] = []
        for m in messages:
            if isinstance(m, dict) and isinstance(m.get("tool_calls"), list):
                nm = dict(m)
                norm_tcs = []
                for tc in m["tool_calls"]:
                    if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                        ntc = dict(tc)
                        nfn = dict(tc["function"])
                        raw_args = nfn.get("arguments")
                        if isinstance(raw_args, str):
                            s = raw_args.strip()
                            if not s:
                                nfn["arguments"] = {}
                            else:
                                try:
                                    parsed = json.loads(s)
                                    nfn["arguments"] = parsed if isinstance(parsed, dict) else {"arguments": parsed}
                                except Exception:
                                    nfn["arguments"] = {"raw": raw_args}
                        elif raw_args is None:
                            nfn["arguments"] = {}
                        ntc["function"] = nfn
                        norm_tcs.append(ntc)
                    else:
                        norm_tcs.append(tc)
                nm["tool_calls"] = norm_tcs
                norm_messages.append(nm)
            else:
                norm_messages.append(m)

        rendered = tok.apply_chat_template(norm_messages, **kwargs)
        ids = tok.encode(rendered, add_special_tokens=False)
        start_in_thinking = rendered.endswith("<think>")
        return ids, start_in_thinking

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages") or []
        if not messages:
            raise HTTPException(status_code=400, detail="messages is required")

        prompt_ids, start_in_thinking = _render_prompt(messages, body)
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 1024)
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", 0))
        stream = bool(body.get("stream", False))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage", True))
        stop_raw = body.get("stop")
        stop_strings = [stop_raw] if isinstance(stop_raw, str) else list(stop_raw or [])

        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue()
        gen_req = GenRequest(
            req_id=req_id,
            prompt_ids=prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop_strings=stop_strings,
            start_in_thinking=start_in_thinking,
            loop=loop,
            out_q=out_q,
        )
        state["sched"].submit(gen_req)

        splitter = ThinkSplitter(start_in_thinking, state["tok"])

        if not stream:
            comp_toks = 0
            cached_toks = 0
            finish_reason = "length"
            think_parts, text_parts = [], []
            while True:
                item = await out_q.get()
                if item["type"] == "error":
                    raise HTTPException(status_code=500, detail=item["error"])
                comp_toks += 1
                cached_toks = item.get("cached_tokens", 0)
                if item["token_id"] not in STOP_IDS:
                    dt, dc = splitter.push(item["token_id"])
                    if dt:
                        think_parts.append(dt)
                    if dc:
                        text_parts.append(dc)
                if item["finish_reason"]:
                    finish_reason = item["finish_reason"]
                    break
            msg: Dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
            if think_parts:
                msg["reasoning_content"] = "".join(think_parts)
            return JSONResponse({
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": state["model_id"],
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": comp_toks,
                    "total_tokens": len(prompt_ids) + comp_toks,
                    "prompt_tokens_details": {"cached_tokens": cached_toks},
                },
            })

        async def sse_gen():
            comp_toks = 0
            cached_toks = 0
            finish_reason = "length"
            first_sent = False
            try:
                while True:
                    item = await out_q.get()
                    if item["type"] == "error":
                        yield f"data: {json.dumps({'error': {'message': item['error']}})}\n\n"
                        break
                    comp_toks += 1
                    cached_toks = item.get("cached_tokens", 0)
                    dt, dc = ("", "")
                    if item["token_id"] not in STOP_IDS:
                        dt, dc = splitter.push(item["token_id"])
                    delta: Dict[str, Any] = {}
                    if not first_sent:
                        delta["role"] = "assistant"
                        first_sent = True
                    if dt:
                        delta["reasoning_content"] = dt
                    if dc:
                        delta["content"] = dc
                    if delta:
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": state["model_id"],
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    if item["finish_reason"]:
                        finish_reason = item["finish_reason"]
                        end_chunk: Dict[str, Any] = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": state["model_id"],
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        }
                        if include_usage:
                            end_chunk["usage"] = {
                                "prompt_tokens": len(prompt_ids),
                                "completion_tokens": comp_toks,
                                "total_tokens": len(prompt_ids) + comp_toks,
                                "prompt_tokens_details": {"cached_tokens": cached_toks},
                            }
                        yield f"data: {json.dumps(end_chunk)}\n\n"
                        yield "data: [DONE]\n\n"
                        break
            finally:
                gen_req.cancel_ev.set()

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        body = await request.json()
        raw_msgs = body.get("messages") or []
        messages: List[Dict[str, Any]] = []
        sys_prompt = body.get("system")
        if isinstance(sys_prompt, str) and sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        elif isinstance(sys_prompt, list):
            stxt = "\n".join(b.get("text", "") for b in sys_prompt if isinstance(b, dict))
            if stxt:
                messages.append({"role": "system", "content": stxt})
        for m in raw_msgs:
            c = m.get("content", "")
            if isinstance(c, list):
                c = "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
            messages.append({"role": m.get("role", "user"), "content": c})

        # Default Anthropic thinking off unless requested via thinking={type:"enabled"}
        if "thinking" not in body and "enable_thinking" not in body and "thinking_mode" not in body:
            body = dict(body, thinking=False)

        prompt_ids, start_in_thinking = _render_prompt(messages, body)
        max_tokens = int(body.get("max_tokens") or 1024)
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", 0))
        stream = bool(body.get("stream", False))

        msg_id = f"msg_{uuid.uuid4().hex[:16]}"
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue()
        gen_req = GenRequest(
            req_id=msg_id,
            prompt_ids=prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop_strings=list(body.get("stop_sequences") or []),
            start_in_thinking=start_in_thinking,
            loop=loop,
            out_q=out_q,
        )
        state["sched"].submit(gen_req)
        splitter = ThinkSplitter(start_in_thinking, state["tok"])

        if not stream:
            comp_toks = 0
            cached_toks = 0
            stop_reason = "max_tokens"
            think_parts, text_parts = [], []
            while True:
                item = await out_q.get()
                if item["type"] == "error":
                    raise HTTPException(status_code=500, detail=item["error"])
                comp_toks += 1
                cached_toks = item.get("cached_tokens", 0)
                if item["token_id"] not in STOP_IDS:
                    dt, dc = splitter.push(item["token_id"])
                    if dt:
                        think_parts.append(dt)
                    if dc:
                        text_parts.append(dc)
                if item["finish_reason"]:
                    stop_reason = "end_turn" if item["finish_reason"] == "stop" else "max_tokens"
                    break
            blocks = []
            if think_parts:
                blocks.append({"type": "thinking", "thinking": "".join(think_parts)})
            blocks.append({"type": "text", "text": "".join(text_parts)})
            return JSONResponse({
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": state["model_id"],
                "content": blocks,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": len(prompt_ids),
                    "cache_read_input_tokens": cached_toks,
                    "output_tokens": comp_toks,
                },
            })

        async def anth_sse():
            comp_toks = 0
            cached_toks = 0
            stop_reason = "max_tokens"
            block_idx = 0
            cur_type: Optional[str] = None
            try:
                ms = {
                    "type": "message_start",
                    "message": {
                        "id": msg_id, "type": "message", "role": "assistant",
                        "model": state["model_id"], "content": [], "stop_reason": None,
                        "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
                    },
                }
                yield f"event: message_start\ndata: {json.dumps(ms)}\n\n"
                while True:
                    item = await out_q.get()
                    if item["type"] == "error":
                        yield f"event: error\ndata: {json.dumps({'type': 'error', 'error': {'message': item['error']}})}\n\n"
                        break
                    comp_toks += 1
                    cached_toks = item.get("cached_tokens", 0)
                    dt, dc = ("", "")
                    if item["token_id"] not in STOP_IDS:
                        dt, dc = splitter.push(item["token_id"])
                    if dt:
                        if cur_type != "thinking":
                            if cur_type is not None:
                                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': block_idx})}\n\n"
                                block_idx += 1
                            cur_type = "thinking"
                            yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': block_idx, 'content_block': {'type': 'thinking', 'thinking': ''}})}\n\n"
                        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': block_idx, 'delta': {'type': 'thinking_delta', 'thinking': dt}})}\n\n"
                    if dc:
                        if cur_type != "text":
                            if cur_type is not None:
                                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': block_idx})}\n\n"
                                block_idx += 1
                            cur_type = "text"
                            yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': block_idx, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
                        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': block_idx, 'delta': {'type': 'text_delta', 'text': dc}})}\n\n"
                    if item["finish_reason"]:
                        stop_reason = "end_turn" if item["finish_reason"] == "stop" else "max_tokens"
                        if cur_type is not None:
                            yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': block_idx})}\n\n"
                        md = {
                            "type": "message_delta",
                            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                            "usage": {"output_tokens": comp_toks, "cache_read_input_tokens": cached_toks},
                        }
                        yield f"event: message_delta\ndata: {json.dumps(md)}\n\n"
                        yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
                        break
            finally:
                gen_req.cancel_ev.set()

        return StreamingResponse(anth_sse(), media_type="text/event-stream")

    return app


def main():
    p = argparse.ArgumentParser(description="deepseek-v41-metal bare-metal Metal 4.1 + NAX server")
    default_model = os.environ.get("MODEL_DIR") or os.environ.get("DS41_MODEL_DIR") or os.path.expanduser("~/models/deepseek/DeepSeek-V4.1-Flash-1214-MLX-Lossless")
    p.add_argument("--model", "--model-dir", dest="model_dir", default=default_model, help="Path to DeepSeek-V4.1-Flash-1214-MLX-Lossless directory")
    p.add_argument("--dylib", default=str(Path(__file__).resolve().parent / "build/libds41_metal.dylib"))
    p.add_argument("--metallib", default=str(Path(__file__).resolve().parent / "build/ds41.metallib"))
    p.add_argument("--model-id", default=os.environ.get("MODEL_ID", os.environ.get("DS41_MODEL_ID", "deepseek-v4.1-flash-1214")))
    p.add_argument("--host", default=os.environ.get("HOST", os.environ.get("DS41_HOST", "0.0.0.0")))
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", os.environ.get("DS41_PORT", "8118"))))
    args = p.parse_args()

    app = build_app(Path(args.model_dir), Path(args.dylib), Path(args.metallib), args.model_id)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
