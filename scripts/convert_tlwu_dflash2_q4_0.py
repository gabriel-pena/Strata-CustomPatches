#!/usr/bin/env python3
"""Convert tlwu/NemoChonk-Nano-95B-A7B-DFlash2 (BF16 safetensors) to Q4_0 GGUF.

Input files (from https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2):
  config.json
  model.safetensors   (BF16, ~1.12 GB)

Output:
  NemoChonk-Nano-95B-A7B-DFlash2-tlwu-Q4_0.gguf  (~315 MB, 81 tensors)

The GGUF tensor names and metadata follow the TensorFold NemoChonk DFlash2
GGUF schema (the reference used by ncx-gyro's DFlash2 loader). Matrices and the
two candidate-selector codebooks are stored as Q4_0; norms and the two
convolution base kernels stay F32. The Q4_0 selector-table layout follows the
idea credited to nazeshinjite in Strata's docs.

Pure NumPy: no PyTorch required.

Example:
  python3 convert_tlwu_dflash2_q4_0.py \\
      --src /path/to/model.safetensors \\
      --config /path/to/config.json \\
      --out /path/to/NemoChonk-Nano-95B-A7B-DFlash2-tlwu-Q4_0.gguf
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path


NAME_MAP = {
    "fc.weight": "fc.weight",
    "hidden_norm.weight": "enc.output_norm.weight",
    "norm.weight": "output_norm.weight",
    "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
    "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
    "candidate_selector.successor_codebook": "selector_successor.weight",
}
for _i in range(5):
    _p = f"layers.{_i}."
    _q = f"blk.{_i}."
    NAME_MAP.update({
        _p + "input_layernorm.weight": _q + "attn_norm.weight",
        _p + "post_attention_layernorm.weight": _q + "ffn_norm.weight",
        _p + "self_attn.q_norm.weight": _q + "attn_q_norm.weight",
        _p + "self_attn.k_norm.weight": _q + "attn_k_norm.weight",
        _p + "self_attn.q_proj.weight": _q + "attn_q.weight",
        _p + "self_attn.k_proj.weight": _q + "attn_k.weight",
        _p + "self_attn.v_proj.weight": _q + "attn_v.weight",
        _p + "self_attn.o_proj.weight": _q + "attn_output.weight",
        _p + "mlp.gate_proj.weight": _q + "ffn_gate.weight",
        _p + "mlp.up_proj.weight": _q + "ffn_up.weight",
        _p + "mlp.down_proj.weight": _q + "ffn_down.weight",
        _p + "attention_conv.base_kernel": _q + "attn_conv_base",
        _p + "attention_conv.kernel_projection.weight": _q + "attn_conv_proj.weight",
        _p + "mlp_conv.base_kernel": _q + "ffn_conv_base",
        _p + "mlp_conv.kernel_projection.weight": _q + "ffn_conv_proj.weight",
    })


def _write_str(f, s: str) -> None:
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def _write_kv(f, key: str, typ: int, value) -> None:
    _write_str(f, key)
    f.write(struct.pack("<I", typ))
    if typ == 4:
        f.write(struct.pack("<i", value))
    elif typ == 6:
        f.write(struct.pack("<f", value))
    elif typ == 7:
        f.write(struct.pack("<B", 1 if value else 0))
    elif typ == 8:
        _write_str(f, value)
    elif typ == 9:
        elem_type, arr = value
        f.write(struct.pack("<IQ", elem_type, len(arr)))
        for x in arr:
            if elem_type == 4:
                f.write(struct.pack("<i", x))
            elif elem_type == 7:
                f.write(struct.pack("<B", 1 if x else 0))
            else:
                raise ValueError(f"unsupported GGUF array element type: {elem_type}")
    else:
        raise ValueError(f"unsupported GGUF KV type: {typ}")


def validate_config(cfg: dict) -> None:
    expected = {
        "hidden_size": 3072,
        "intermediate_size": 6144,
        "num_hidden_layers": 5,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
    }
    for k, want in expected.items():
        if cfg.get(k) != want:
            raise ValueError(f"unexpected {k}={cfg.get(k)!r} (expected {want})")
    dc = cfg.get("dflash_config") or {}
    if dc.get("conv_kernel_size") != 2 or dc.get("tap_mode") != "readout" \
            or dc.get("target_layer_ids") != [5, 21, 39, 57, 72] \
            or dc.get("conv_group_size") != 16 or dc.get("selector_rank") != 256 \
            or dc.get("selector_top_k") != 32 or dc.get("block_size") != 16 \
            or dc.get("arch") != "A":
        raise ValueError(f"unexpected dflash_config: {dc}")


def convert(src: Path, cfg_path: Path, dst: Path, *, delete_source: bool = False) -> None:
    import numpy as np

    t0 = time.monotonic()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    validate_config(cfg)

    def bf16_to_f32(raw_u16):
        return (raw_u16.astype(np.uint32) << 16).view(np.float32)

    def quantize_q4_0(x_f32):
        # Matches ggml quantize_row_q4_0_ref (fp16 scale, 16 packed bytes per 32 values).
        rows, cols = x_f32.shape
        if cols % 32 != 0:
            raise ValueError(f"Q4_0 needs cols % 32 == 0 (got {cols})")
        xb = x_f32.reshape(rows, cols // 32, 32)
        idx = np.argmax(np.abs(xb), axis=-1, keepdims=True)
        max_v = np.take_along_axis(xb, idx, axis=-1)
        d_fp16 = (max_v / np.float32(-8.0)).astype(np.float32).astype(np.float16)
        d_rt = d_fp16.astype(np.float32)
        id_ = np.divide(np.float32(1.0), d_rt, out=np.zeros_like(d_rt), where=(d_rt != 0.0))
        q = np.clip(np.floor(xb * id_ + np.float32(8.5)), 0, 15).astype(np.uint8)
        packed = q[..., :16] | (q[..., 16:] << 4)
        out = np.empty((rows, cols // 32, 18), dtype=np.uint8)
        out[..., :2] = d_fp16.view(np.uint8)
        out[..., 2:] = packed
        return out.reshape(-1)

    ordered = sorted(NAME_MAP.items(), key=lambda kv: kv[1])
    tensor_meta = []
    blobs = []
    cur_off = 0
    with src.open("rb") as sf:
        hlen = struct.unpack("<Q", sf.read(8))[0]
        hdr = json.loads(sf.read(hlen).decode("utf-8"))
        data_start = 8 + hlen
        hdr.pop("__metadata__", None)
        if set(hdr.keys()) != set(NAME_MAP.keys()):
            missing = sorted(set(NAME_MAP.keys()) - set(hdr.keys()))
            extra = sorted(set(hdr.keys()) - set(NAME_MAP.keys()))
            raise ValueError(f"unexpected safetensors keys (missing={missing[:5]}, extra={extra[:5]})")
        for sk, gk in ordered:
            info = hdr[sk]
            if info.get("dtype") != "BF16":
                raise ValueError(f"expected BF16 for {sk}, got {info.get('dtype')}")
            shape = list(info["shape"])
            s0, s1 = info["data_offsets"]
            sf.seek(data_start + s0)
            raw = np.frombuffer(sf.read(s1 - s0), dtype=np.uint16)
            x = bf16_to_f32(raw).reshape(shape)
            if ("norm" in gk) or ("conv_base" in gk):
                qt = 0  # F32
                blob = np.ascontiguousarray(x, dtype=np.float32).tobytes()
            else:
                qt = 2  # Q4_0
                if len(shape) != 2 or shape[0] <= 0 or shape[1] % 32 != 0:
                    raise ValueError(f"invalid Q4_0 shape for {gk}: {shape}")
                blob = quantize_q4_0(x).tobytes()
            pad = (32 - (cur_off % 32)) % 32
            cur_off += pad
            tensor_meta.append((gk, list(reversed(shape)), qt, cur_off, pad))
            blobs.append(blob)
            cur_off += len(blob)

    kvs = [
        ("general.architecture", 8, "dflash"),
        ("general.type", 8, "model"),
        ("general.name", 8, "Nemochonk Dflash2 tlwu"),
        ("general.size_label", 8, "560M"),
        ("general.quantization_version", 4, 2),
        ("general.file_type", 4, 2),
        ("dflash.block_count", 4, 5),
        ("dflash.context_length", 4, 1048576),
        ("dflash.embedding_length", 4, 3072),
        ("dflash.feed_forward_length", 4, 6144),
        ("dflash.attention.head_count", 4, 16),
        ("dflash.attention.head_count_kv", 4, 2),
        ("dflash.attention.causal", 7, True),
        ("dflash.rope.freq_base", 6, 10000.0),
        ("dflash.attention.rope_pattern", 9, (4, [1, 1, 1, 1, 1])),
        ("dflash.attention.layer_norm_rms_epsilon", 6, 1.0e-6),
        ("dflash.attention.key_length", 4, 128),
        ("dflash.attention.value_length", 4, 128),
        ("dflash.block_size", 4, 16),
        ("dflash.conv_kernel_size", 4, 2),
        ("dflash.conv_group_size", 4, 16),
        ("dflash.selector_rank", 4, 256),
        ("dflash.selector_top_k", 4, 32),
        # 1-indexed Gyro-M-Fast target blocks: tlwu layers [5, 21, 39, 57, 72] ==
        # Gyro-M-Fast blk.{3,12,22,32} + final readout.
        ("dflash.target_layers", 9, (4, [4, 13, 23, 33, 40])),
        ("dflash.target_feature_tap", 8, "layer_input"),
        ("dflash.tap_mode", 8, "readout"),
        ("dflash.arch", 8, "A"),
        ("dflash.attention.sliding_window", 4, 2048),
        ("dflash.attention.sliding_window_pattern", 9, (4, [1, 1, 1, 1, 1])),
        ("dflash.attention.global_window", 4, 2048),
        ("tokenizer.ggml.mask_token_id", 4, 999),
    ]

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    with tmp.open("wb") as out:
        out.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensor_meta), len(kvs)))
        for k, t, v in kvs:
            _write_kv(out, k, t, v)
        for gk, dims, qt, off, _ in tensor_meta:
            _write_str(out, gk)
            out.write(struct.pack("<I", len(dims)))
            for d in dims:
                out.write(struct.pack("<Q", d))
            out.write(struct.pack("<IQ", qt, off))
        pos = out.tell()
        hpad = (32 - (pos % 32)) % 32
        if hpad:
            out.write(b"\x00" * hpad)
        for (_, _, _, _, pad), blob in zip(tensor_meta, blobs):
            if pad:
                out.write(b"\x00" * pad)
            out.write(blob)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, dst)
    if delete_source and src.is_file():
        src.unlink()
    print(f"Wrote {dst} ({dst.stat().st_size / 1e6:.2f} MB, {len(tensor_meta)} tensors) in {time.monotonic() - t0:.1f}s")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Convert tlwu NemoChonk DFlash2 BF16 safetensors to a Q4_0 GGUF for ncx-gyro.")
    ap.add_argument("--src", required=True, help="path to model.safetensors from tlwu/NemoChonk-Nano-95B-A7B-DFlash2")
    ap.add_argument("--config", help="path to config.json (default: next to --src)")
    ap.add_argument("--out", help="output GGUF path (default: next to --src as NemoChonk-Nano-95B-A7B-DFlash2-tlwu-Q4_0.gguf)")
    ap.add_argument("--delete-source", action="store_true", help="remove model.safetensors after a successful conversion")
    args = ap.parse_args(argv)
    src = Path(args.src).expanduser().resolve()
    if not src.is_file():
        print(f"error: safetensors not found: {src}", file=sys.stderr)
        return 2
    cfg = Path(args.config).expanduser().resolve() if args.config else src.with_name("config.json")
    if not cfg.is_file():
        print(f"error: config.json not found: {cfg}", file=sys.stderr)
        return 2
    out = Path(args.out).expanduser().resolve() if args.out else src.with_name("NemoChonk-Nano-95B-A7B-DFlash2-tlwu-Q4_0.gguf")
    try:
        convert(src, cfg, out, delete_source=args.delete_source)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
