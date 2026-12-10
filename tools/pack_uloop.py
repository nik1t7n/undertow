#!/usr/bin/env python3
"""
Zero-dependency packer for Undertow-Loop (.uloop) bundles.
Supports any Looped Transformer (Nanbeige4.3, ByteDance Ouro, Huginn-style) or dense Llama/Qwen model.
Auto-compiles a tiny C shared library via clang -O3 for fast BF16/FP16/FP32 -> Affine Q4 (group_size=32) quantization.
"""

import argparse
import ctypes
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time

C_QUANT_SRC = r"""
#include <stdint.h>
#include <math.h>
#include <string.h>

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float fp16_to_f32(uint16_t h) {
    __fp16 v;
    memcpy(&v, &h, 2);
    return (float)v;
}

static inline uint16_t f32_to_fp16(float f) {
    __fp16 v = (__fp16)f;
    uint16_t h;
    memcpy(&h, &v, 2);
    return h;
}

// Convert raw tensor (dtype: 0=BF16, 1=FP16, 2=FP32) to FP32
void convert_to_f32(const uint8_t* src, float* dst, size_t n, int dtype) {
    if (dtype == 0) {
        const uint16_t* p = (const uint16_t*)src;
        for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(p[i]);
    } else if (dtype == 1) {
        const uint16_t* p = (const uint16_t*)src;
        for (size_t i = 0; i < n; ++i) dst[i] = fp16_to_f32(p[i]);
    } else {
        memcpy(dst, src, n * 4);
    }
}

// Convert raw tensor (dtype: 0=BF16, 1=FP16, 2=FP32) to FP16 (for embed.bin)
void convert_to_f16(const uint8_t* src, uint16_t* dst, size_t n, int dtype) {
    if (dtype == 0) {
        const uint16_t* p = (const uint16_t*)src;
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_fp16(bf16_to_f32(p[i]));
    } else if (dtype == 1) {
        memcpy(dst, src, n * 2);
    } else {
        const float* p = (const float*)src;
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_fp16(p[i]);
    }
}

// Affine Q4 quantization with group_size = 32:
// w_hat = q * scale + bias, q in [0..15]
// Packed nibbles: byte[i] = (q[2*i] & 0xF) | ((q[2*i+1] & 0xF) << 4)
// Separate arrays: qdata [rows, cols/2], scales [rows, cols/32] fp16, biases [rows, cols/32] fp16
void quantize_q4_g32(const uint8_t* src, int dtype,
                     size_t rows, size_t cols,
                     uint8_t* qdata, uint16_t* scales, uint16_t* biases) {
    const size_t ng = cols / 32;
    const size_t row_bytes_q = cols / 2;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t g = 0; g < ng; ++g) {
            float vals[32];
            size_t base = r * cols + g * 32;
            float mn = 1e30f, mx = -1e30f;
            if (dtype == 0) {
                const uint16_t* p = (const uint16_t*)src + base;
                for (int k = 0; k < 32; ++k) {
                    float v = bf16_to_f32(p[k]);
                    vals[k] = v;
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
            } else if (dtype == 1) {
                const uint16_t* p = (const uint16_t*)src + base;
                for (int k = 0; k < 32; ++k) {
                    float v = fp16_to_f32(p[k]);
                    vals[k] = v;
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
            } else {
                const float* p = (const float*)src + base;
                for (int k = 0; k < 32; ++k) {
                    float v = p[k];
                    vals[k] = v;
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
            }
            float span = mx - mn;
            float scale = (span > 1e-12f) ? (span / 15.0f) : 0.0f;
            float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            scales[r * ng + g] = f32_to_fp16(scale);
            biases[r * ng + g] = f32_to_fp16(mn);
            uint8_t* qout = qdata + r * row_bytes_q + g * 16;
            for (int k = 0; k < 16; ++k) {
                int q0 = (int)lrintf((vals[2 * k] - mn) * inv_s);
                int q1 = (int)lrintf((vals[2 * k + 1] - mn) * inv_s);
                if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                qout[k] = (uint8_t)(q0 | (q1 << 4));
            }
        }
    }
}
"""

def build_c_lib():
    tmp = tempfile.mkdtemp(prefix="uloop_pack_")
    c_path = os.path.join(tmp, "q.c")
    so_path = os.path.join(tmp, "libq.dylib")
    with open(c_path, "w") as f:
        f.write(C_QUANT_SRC)
    subprocess.check_call(["clang", "-O3", "-shared", "-fPIC", c_path, "-o", so_path, "-lm"])
    lib = ctypes.CDLL(so_path)
    lib.convert_to_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.convert_to_f16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.quantize_q4_g32.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
    ]
    return lib, tmp


class SafetensorsReader:
    def __init__(self, src_dir):
        self.src_dir = src_dir
        self.files = {}      # fname -> (fd, data_offset, header_dict)
        self.tensor_map = {} # name -> (fname, info)

        idx_path = os.path.join(src_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            idx = json.load(open(idx_path))
            fnames = sorted(set(idx["weight_map"].values()))
        else:
            fnames = ["model.safetensors"]

        for fn in fnames:
            full = os.path.join(src_dir, fn)
            f = open(full, "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            data_off = 8 + hlen
            self.files[fn] = (f, data_off, hdr)
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                self.tensor_map[k] = (fn, v)

    def has(self, name):
        return name in self.tensor_map

    def read_raw(self, name):
        fn, info = self.tensor_map[name]
        f, data_off, _ = self.files[fn]
        s, e = info["data_offsets"]
        f.seek(data_off + s)
        raw = f.read(e - s)
        dtype_str = info["dtype"]
        if dtype_str == "BF16":
            dt = 0
        elif dtype_str == "F16":
            dt = 1
        elif dtype_str == "F32":
            dt = 2
        else:
            raise ValueError(f"Unsupported dtype {dtype_str} for {name}")
        return raw, dt, info["shape"]

    def close(self):
        for f, _, _ in self.files.values():
            f.close()


def align256(f):
    pos = f.tell()
    pad = (256 - (pos & 255)) & 255
    if pad:
        f.write(b"\x00" * pad)
    return f.tell()


def pack_model(src_dir, out_dir):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    cfg = json.load(open(os.path.join(src_dir, "config.json")))
    reader = SafetensorsReader(src_dir)
    lib, tmp_dir = build_c_lib()

    model_type = cfg.get("model_type", "unknown")
    num_layers = int(cfg["num_hidden_layers"])
    num_loops = int(cfg.get("num_loops", cfg.get("total_ut_steps", 1)))
    hidden_size = int(cfg["hidden_size"])
    inter_size = int(cfg["intermediate_size"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg.get("num_key_value_heads", num_heads))
    head_dim = int(cfg.get("head_dim", hidden_size // num_heads))
    vocab_size = int(cfg["vocab_size"])
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 1000000.0))
    max_pos = int(cfg.get("max_position_embeddings", 65536))
    tie_emb = bool(cfg.get("tie_word_embeddings", False))

    sandwich_norm = reader.has("model.layers.0.input_layernorm_2.weight")
    loop_final_norm = not bool(cfg.get("skip_loop_final_norm", False))
    has_exit_gate = reader.has("model.early_exit_gate.weight")
    early_exit_threshold = float(cfg.get("early_exit_threshold", 1.0))

    print(f"Packing {model_type}: L={num_layers} x R={num_loops} (eff={num_layers*num_loops}), "
          f"D={hidden_size}, Inter={inter_size}, H={num_heads}/{num_kv_heads}x{head_dim}, "
          f"V={vocab_size}, sandwich={sandwich_norm}, exit_gate={has_exit_gate}")

    # 1. Pack embed.bin (FP16, read via pread() at runtime -> 0 GiB RAM!)
    emb_raw, emb_dt, emb_shape = reader.read_raw("model.embed_tokens.weight")
    emb_elems = emb_shape[0] * emb_shape[1]
    emb_f16 = (ctypes.c_uint16 * emb_elems)()
    lib.convert_to_f16(emb_raw, emb_f16, emb_elems, emb_dt)
    embed_path = os.path.join(out_dir, "embed.bin")
    with open(embed_path, "wb") as ef:
        ef.write(memoryview(emb_f16).cast("B"))
    print(f"  embed.bin: {emb_shape} FP16 -> {os.path.getsize(embed_path)/1e6:.1f} MB (0 RAM via pread)")
    del emb_raw, emb_f16

    # 2. Pack weights.bin (all unique layers + final norm + exit gate + lm_head)
    weights_path = os.path.join(out_dir, "weights.bin")
    wf = open(weights_path, "wb")

    def write_f32(name):
        raw, dt, shape = reader.read_raw(name)
        n = 1
        for s in shape:
            n *= s
        buf = (ctypes.c_float * n)()
        lib.convert_to_f32(raw, buf, n, dt)
        off = align256(wf)
        wf.write(memoryview(buf).cast("B"))
        return {"offset": off, "bytes": n * 4, "shape": shape, "dtype": "f32"}

    def write_q4_g32(name):
        raw, dt, shape = reader.read_raw(name)
        assert len(shape) == 2, f"Expected 2D matrix for {name}, got {shape}"
        rows, cols = shape[0], shape[1]
        assert cols % 32 == 0, f"cols={cols} not multiple of 32 for {name}"
        ng = cols // 32
        qdata = (ctypes.c_uint8 * (rows * (cols // 2)))()
        scales = (ctypes.c_uint16 * (rows * ng))()
        biases = (ctypes.c_uint16 * (rows * ng))()
        lib.quantize_q4_g32(raw, dt, rows, cols, qdata, scales, biases)
        q_off = align256(wf)
        wf.write(memoryview(qdata).cast("B"))
        s_off = align256(wf)
        wf.write(memoryview(scales).cast("B"))
        b_off = align256(wf)
        wf.write(memoryview(biases).cast("B"))
        return {
            "dtype": "q4_g32",
            "shape": [rows, cols],
            "group_size": 32,
            "q_offset": q_off, "q_bytes": rows * (cols // 2),
            "s_offset": s_off, "s_bytes": rows * ng * 2,
            "b_offset": b_off, "b_bytes": rows * ng * 2,
        }

    layers_meta = []
    for l in range(num_layers):
        pfx = f"model.layers.{l}"
        lm = {
            "index": l,
            "input_layernorm": write_f32(f"{pfx}.input_layernorm.weight"),
            "post_attention_layernorm": write_f32(f"{pfx}.post_attention_layernorm.weight"),
            "q_proj": write_q4_g32(f"{pfx}.self_attn.q_proj.weight"),
            "k_proj": write_q4_g32(f"{pfx}.self_attn.k_proj.weight"),
            "v_proj": write_q4_g32(f"{pfx}.self_attn.v_proj.weight"),
            "o_proj": write_q4_g32(f"{pfx}.self_attn.o_proj.weight"),
            "gate_proj": write_q4_g32(f"{pfx}.mlp.gate_proj.weight"),
            "up_proj": write_q4_g32(f"{pfx}.mlp.up_proj.weight"),
            "down_proj": write_q4_g32(f"{pfx}.mlp.down_proj.weight"),
        }
        if sandwich_norm:
            lm["input_layernorm_2"] = write_f32(f"{pfx}.input_layernorm_2.weight")
            lm["post_attention_layernorm_2"] = write_f32(f"{pfx}.post_attention_layernorm_2.weight")
        if reader.has(f"{pfx}.self_attn.q_proj.bias"):
            lm["q_bias"] = write_f32(f"{pfx}.self_attn.q_proj.bias")
            lm["k_bias"] = write_f32(f"{pfx}.self_attn.k_proj.bias")
            lm["v_bias"] = write_f32(f"{pfx}.self_attn.v_proj.bias")
        layers_meta.append(lm)
        if (l + 1) % 8 == 0 or l == num_layers - 1:
            print(f"  Packed layer {l+1}/{num_layers} ({wf.tell()/1e6:.1f} MB so far)")

    globals_meta = {
        "final_norm": write_f32("model.norm.weight"),
    }
    if has_exit_gate:
        globals_meta["exit_gate_weight"] = write_f32("model.early_exit_gate.weight")
        if reader.has("model.early_exit_gate.bias"):
            globals_meta["exit_gate_bias"] = write_f32("model.early_exit_gate.bias")

    lm_name = "lm_head.weight" if reader.has("lm_head.weight") else "model.embed_tokens.weight"
    globals_meta["lm_head"] = write_q4_g32(lm_name)
    wf.close()
    w_bytes = os.path.getsize(weights_path)
    print(f"  weights.bin: {w_bytes/1e9:.3f} GB ({w_bytes/(1024**3):.3f} GiB)")

    # 3. Copy tokenizer files & extract special token IDs
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"):
        sp = os.path.join(src_dir, fn)
        if os.path.exists(sp):
            shutil.copy2(sp, os.path.join(out_dir, fn))

    eos_ids = []
    for src_cfg in (cfg, json.load(open(os.path.join(src_dir, "generation_config.json"))) if os.path.exists(os.path.join(src_dir, "generation_config.json")) else {}):
        e = src_cfg.get("eos_token_id")
        if isinstance(e, int) and e not in eos_ids:
            eos_ids.append(e)
        elif isinstance(e, list):
            for x in e:
                if isinstance(x, int) and x not in eos_ids:
                    eos_ids.append(x)

    manifest = {
        "format": "uloop-v1",
        "model_type": model_type,
        "num_layers": num_layers,
        "num_loops": num_loops,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "rms_norm_eps": rms_eps,
        "rope_theta": rope_theta,
        "max_position_embeddings": max_pos,
        "tie_word_embeddings": tie_emb,
        "sandwich_norm": sandwich_norm,
        "loop_final_norm": loop_final_norm,
        "has_exit_gate": has_exit_gate,
        "early_exit_threshold": early_exit_threshold,
        "bos_token_id": cfg.get("bos_token_id", 1),
        "eos_token_ids": eos_ids,
        "embed_file": "embed.bin",
        "embed_dtype": "f16",
        "weights_file": "weights.bin",
        "weights_bytes": w_bytes,
        "layers": layers_meta,
        "globals": globals_meta,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as mf:
        json.dump(manifest, mf, indent=2)

    reader.close()
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"DONE packing {out_dir} in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src_dir", help="HuggingFace model folder with safetensors + config.json")
    ap.add_argument("out_dir", help="Output .uloop bundle directory")
    args = ap.parse_args()
    pack_model(args.src_dir, args.out_dir)
