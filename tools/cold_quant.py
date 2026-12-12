#!/usr/bin/env python3
"""D33: MSE-optimal affine group quantizer for cold experts (shared by repack_experts.py and quant_study.py).

Min-max RTN spends the outer two of 2^bits levels on the two extreme weights of each group. For a 2-bit grid on
H128-rotated (near Gaussian) weights that makes the step ~1.6 sigma where the MSE optimum is ~1.0 sigma, so most
weights round badly. fit_affine searches the clipping range per group and then alternates the two exact
sub-problems (nearest grid point for fixed scale/bias, least-squares scale/bias for fixed codes); each step can only
lower the group's squared error. The output format is unchanged: codes 0..2^bits-1, BF16 scale and bias per group,
dequant = q * scale + bias, so the Metal kernels read it exactly as before.

Optional per-input-column weights (col_w, length in_dim) turn the objective into sum_j col_w[j] (w_j - wq_j)^2,
e.g. the mean squared activation of each input channel (activation-aware error).
"""
import numpy as np


def _bf16_round(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    return r


def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def fit_affine(w: np.ndarray, bits: int, gs: int, iters: int = 12, col_w=None,
               clip_grid=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)):
    """w: [out, in] float32. Returns (q uint8 [out,in], scale_bf16 u16 [out,in/gs], bias_bf16 u16, dequant f32)."""
    out_d, in_d = w.shape
    g = w.reshape(out_d, in_d // gs, gs).astype(np.float32)
    if col_w is None:
        cw = np.ones((1, 1, gs), dtype=np.float32)
        cw_full = None
    else:
        cw_full = np.asarray(col_w, dtype=np.float32).reshape(1, in_d // gs, gs)
        cw = cw_full
    qmax = float((1 << bits) - 1)
    mn = g.min(axis=-1)
    mx = g.max(axis=-1)
    if iters <= 0:  # plain min-max RTN (the original repack_experts.py behaviour)
        s = (mx - mn) / qmax
        b = mn
    else:
        mid = 0.5 * (mx + mn)
        half = 0.5 * (mx - mn)
        best_err = np.full(mn.shape, np.inf, dtype=np.float32)
        s = np.zeros_like(mn)
        b = np.zeros_like(mn)
        for r in clip_grid:
            sr = np.maximum(2.0 * half * r / qmax, 1e-12)
            br = mid - half * r
            q = np.clip(np.rint((g - br[..., None]) / sr[..., None]), 0.0, qmax)
            err = (cw * (g - (q * sr[..., None] + br[..., None])) ** 2).sum(-1)
            better = err < best_err
            best_err = np.where(better, err, best_err)
            s = np.where(better, sr, s)
            b = np.where(better, br, b)
        for _ in range(iters):
            q = np.clip(np.rint((g - b[..., None]) / s[..., None]), 0.0, qmax)
            sw = cw.sum(-1) if cw_full is not None else np.float32(gs)
            mq = (cw * q).sum(-1) / sw
            mw = (cw * g).sum(-1) / sw
            vq = (cw * (q - mq[..., None]) ** 2).sum(-1)
            cqw = (cw * (q - mq[..., None]) * (g - mw[..., None])).sum(-1)
            ok = vq > 1e-12
            s_new = np.where(ok, cqw / np.where(ok, vq, 1.0), s)
            s_new = np.where(s_new > 1e-12, s_new, s)
            b_new = mw - s_new * mq
            err_new = (cw * (g - (q * s_new[..., None] + b_new[..., None])) ** 2).sum(-1)
            better = err_new < best_err
            s = np.where(better, s_new, s)
            b = np.where(better, b_new, b)
            best_err = np.where(better, err_new, best_err)
    s16 = _bf16_round(s)
    b16 = _bf16_round(b)
    se = _bf16_to_f32(s16)
    be = _bf16_to_f32(b16)
    inv = np.where(se > 0, 1.0 / np.where(se > 0, se, 1.0), 0.0)
    q = np.clip(np.rint((g - be[..., None]) * inv[..., None]), 0.0, qmax)
    deq = (q * se[..., None] + be[..., None]).reshape(out_d, in_d)
    return q.astype(np.uint8).reshape(out_d, in_d), s16, b16, deq
