#!/usr/bin/env python3
"""
Model-agnostic sensitivity-aware mixed-bit resident quantizer calibrator.

Discovers all resident quantized linear tensor roles automatically by collapsing
numeric layer indices (e.g. `layers.17.foo` -> `layers.*.foo`), measures marginal
KL-divergence per saved megabyte across target bitwidths {6, 4} on a compact
multi-domain calibration sequence, and solves a sequential greedy knapsack with
live compounding verification (no hardcoded model or layer names).

Output: a portable JSON policy consumed by `tools/repack_resident.py`.
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import mlx.core as mx


DEFAULT_CALIBRATION_TEXT = (
    "In systems engineering, asynchronous memory transfers overlap storage latency with compute. "
    "When a Mixture-of-Experts model runs on unified memory, resident backbone weights compete "
    "directly with the dynamic expert cache for physical pages. Compressing insensitive resident "
    "projections frees hundreds of cache slots while doubling effective memory bandwidth.\n\n"
    "В системном программировании эффективность кэша определяется локальностью обращений. "
    "Если рабочий набор превышает ёмкость кэша, политика вытеснения по давности вымывает горячие "
    "веса до повторного использования, тогда как частотная стратегия удерживает востребованные блоки.\n\n"
    "def merge_intervals(intervals):\n"
    "    if not intervals:\n"
    "        return []\n"
    "    intervals = sorted(intervals, key=lambda x: x[0])\n"
    "    merged = [list(intervals[0])]\n"
    "    for start, end in intervals[1:]:\n"
    "        if start <= merged[-1][1]:\n"
    "            merged[-1][1] = max(merged[-1][1], end)\n"
    "        else:\n"
    "            merged.append([start, end])\n"
    "    return merged\n"
)


def role_of(path: str) -> str:
    return re.sub(r"\.\d+\.", ".*.", path)


def load_model_generic(model_dir: str):
    # Optional compatibility patch if installed in environment (no hard dependency)
    try:
        from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch
        apply_mlx_vlm_qwen4_exp_compat_patch()
    except Exception:
        pass

    try:
        from mlx_vlm import load as vlm_load
        model, processor = vlm_load(model_dir)
        tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        lm = model.language_model if hasattr(model, "language_model") else model
        prefix_root = "language_model" if hasattr(model, "language_model") else ""
    except Exception:
        from mlx_lm import load as lm_load
        lm, tok = lm_load(model_dir)
        prefix_root = ""

    # Disable any cached-weight gathered decode shortcuts if present on attention modules
    inner = getattr(lm, "model", lm)
    for lay in getattr(inner, "layers", []):
        sa = getattr(lay, "self_attn", None)
        if sa is not None:
            for attr in (
                "_gathered_text_decode_eligible",
                "_gathered_text_prefill_eligible",
                "_row_exact_gathered_verify_eligible",
            ):
                if hasattr(sa, attr):
                    setattr(sa, attr, lambda *a, **k: False)
    return lm, tok, prefix_root


def collect_resident_roles(lm, prefix_root: str, min_tensor_bytes: int, exclude_substrings):
    groups = {}
    orig_state = {}

    def walk(mod, prefix=""):
        if (
            hasattr(mod, "weight")
            and hasattr(mod, "scales")
            and hasattr(mod, "biases")
            and hasattr(mod, "bits")
            and hasattr(mod, "group_size")
        ):
            full_path = f"{prefix_root}.{prefix}" if prefix_root else prefix
            if any(ex in full_path for ex in exclude_substrings):
                return
            w_bytes = mod.weight.nbytes + mod.scales.nbytes + mod.biases.nbytes
            if mod.bits >= 6 and w_bytes >= min_tensor_bytes:
                role = role_of(full_path)
                groups.setdefault(role, []).append((full_path, mod, w_bytes))
                orig_state[full_path] = (mod.weight, mod.scales, mod.biases, mod.bits, mod.group_size)
            return
        if isinstance(mod, list):
            for i, c in enumerate(mod):
                walk(c, f"{prefix}.{i}" if prefix else str(i))
        elif hasattr(mod, "children"):
            for k, v in mod.children().items():
                walk(v, f"{prefix}.{k}" if prefix else k)

    walk(lm)
    return groups, orig_state


def requant_module(mod, orig, bits: int, group_size: int = 64) -> int:
    w, s, b, ob, ogs = orig
    fp = mx.dequantize(w, s, b, group_size=ogs, bits=ob)
    in_dim = fp.shape[-1]
    use_gs = group_size if (in_dim % group_size == 0) else ogs
    nw, ns, nb = mx.quantize(fp, group_size=use_gs, bits=bits)
    mx.eval(nw, ns, nb)
    mod.weight, mod.scales, mod.biases, mod.bits, mod.group_size = nw, ns, nb, bits, use_gs
    return int(nw.nbytes + ns.nbytes + nb.nbytes)


def restore_items(items, orig_state):
    for path, mod, _ in items:
        mod.weight, mod.scales, mod.biases, mod.bits, mod.group_size = orig_state[path]


def forward_logprobs(lm, token_ids: mx.array):
    out = lm(token_ids)
    logits = (out.logits if hasattr(out, "logits") else out)[:, :-1, :].astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    mx.eval(lp)
    return lp


def eval_against(lp: mx.array, base_lp: mx.array, base_p: mx.array, targets: mx.array):
    nll = -mx.take_along_axis(lp, targets[:, :, None], axis=-1).squeeze(-1)
    ppl = math.exp(float(mx.mean(nll).item()))
    kl = float(mx.mean(mx.sum(base_p * (base_lp - lp), axis=-1)).item())
    top1 = float(mx.mean((mx.argmax(lp, axis=-1) == mx.argmax(base_lp, axis=-1)).astype(mx.float32)).item()) * 100.0
    return ppl, kl, top1


def main():
    ap = argparse.ArgumentParser(description="Model-agnostic resident mixed-bit sensitivity calibrator")
    ap.add_argument("--model", required=True, help="Path to MLX model directory")
    ap.add_argument("--target-save-mb", type=float, default=840.0, help="Target resident MiB to save")
    ap.add_argument("--max-kl", type=float, default=0.11, help="Hard ceiling on cumulative calibration KL")
    ap.add_argument("--allowed-bits", default="6,4", help="Comma-separated lower bitwidths to consider")
    ap.add_argument("--group-size", type=int, default=64, help="Quantization group size for compressed tensors")
    ap.add_argument("--min-tensor-kb", type=int, default=512, help="Skip small tensors below this size (KiB)")
    ap.add_argument("--out", required=True, help="Output policy JSON path")
    args = ap.parse_args()

    allowed_bits = sorted([int(x.strip()) for x in args.allowed_bits.split(",") if x.strip()], reverse=True)
    t_start = time.time()
    lm, tok, prefix_root = load_model_generic(args.model)

    groups, orig_state = collect_resident_roles(
        lm,
        prefix_root=prefix_root,
        min_tensor_bytes=args.min_tensor_kb * 1024,
        exclude_substrings=("experts", "switch_mlp", "embed", "ple"),
    )
    total_orig_mb = sum(sum(b for _, _, b in items) for items in groups.values()) / (1024 * 1024)
    print(f"Discovered {len(groups)} resident roles ({total_orig_mb:.1f} MiB total >= {args.min_tensor_kb} KiB)")

    ids = mx.array([tok.encode(DEFAULT_CALIBRATION_TEXT)])
    targets = ids[:, 1:]
    base_lp = forward_logprobs(lm, ids)
    base_p = mx.exp(base_lp)
    mx.eval(base_p)
    base_ppl, _, _ = eval_against(base_lp, base_lp, base_p, targets)
    print(f"Baseline calibration: tokens={ids.shape[1]}, ppl={base_ppl:.4f}")

    # Phase 1: independent single-role marginal sensitivity across allowed_bits
    t1 = time.time()
    role_meta = {}
    for role, items in sorted(groups.items()):
        orig_b = sum(b for _, _, b in items)
        orig_bits = int(items[0][1].bits)
        orig_gs = int(items[0][1].group_size)
        entry = {
            "count": len(items),
            "orig_bits": orig_bits,
            "orig_group_size": orig_gs,
            "orig_mb": orig_b / (1024 * 1024),
            "candidates": {},
        }
        for tb in allowed_bits:
            if tb >= orig_bits:
                continue
            new_b = sum(requant_module(m, orig_state[p], tb, args.group_size) for p, m, _ in items)
            lp = forward_logprobs(lm, ids)
            _, kl, _ = eval_against(lp, base_lp, base_p, targets)
            saved_mb = (orig_b - new_b) / (1024 * 1024)
            entry["candidates"][str(tb)] = {
                "solo_kl": kl,
                "saved_mb": saved_mb,
                "solo_cost": kl / max(saved_mb, 1e-6),
            }
            restore_items(items, orig_state)
        role_meta[role] = entry
    print(f"Phase 1 single-role sweep finished in {time.time() - t1:.1f}s")

    # Phase 2: sequential greedy allocation WITH live compounding verification.
    # Each step considers the cheapest marginal downgrade (cur_bits -> next_bits)
    # using solo estimates as priority, then verifies TRUE marginal KL on the live
    # compressed model so non-linear multi-layer compounding (e.g. residual streams)
    # is caught automatically without hardcoding any architecture names.
    t2 = time.time()
    chosen_bits = {r: m["orig_bits"] for r, m in role_meta.items()}
    chosen_saved = {r: 0.0 for r in role_meta}
    # Maintain dynamic cost estimate per (role, tb); updated if compounding causes rejection
    eff_cost = {}
    for r, m in role_meta.items():
        for tb_s, c in m["candidates"].items():
            eff_cost[(r, int(tb_s))] = c["solo_cost"]

    cur_kl = 0.0
    total_saved_mb = 0.0
    history = []

    while total_saved_mb < args.target_save_mb:
        # Pick lowest estimated marginal cost move available
        best = None
        for r, m in role_meta.items():
            cb = chosen_bits[r]
            prev_saved = chosen_saved[r]
            for tb in allowed_bits:
                if tb < cb and str(tb) in m["candidates"]:
                    cand = m["candidates"][str(tb)]
                    dsave = cand["saved_mb"] - prev_saved
                    if dsave <= 0.5:
                        continue
                    cost = eff_cost[(r, tb)]
                    if best is None or cost < best[0]:
                        best = (cost, r, tb, dsave, cand["saved_mb"])
        if best is None:
            break
        est_cost, role, tb, dsave, new_role_saved = best

        # Trial-apply on the live compressed model and measure TRUE compounding KL
        prev_b = chosen_bits[role]
        for p, mod, _ in groups[role]:
            requant_module(mod, orig_state[p], tb, args.group_size)
        lp = forward_logprobs(lm, ids)
        ppl, new_kl, top1 = eval_against(lp, base_lp, base_p, targets)
        true_dkl = max(new_kl - cur_kl, 1e-9)
        true_cost = true_dkl / max(dsave, 1e-6)

        # If true compounding cost spiked > 2.5x above estimate OR violates max_kl,
        # update its effective cost and roll back so a genuinely cheaper move wins!
        if new_kl > args.max_kl:
            # Roll back and block this move
            if prev_b == role_meta[role]["orig_bits"]:
                restore_items(groups[role], orig_state)
            else:
                for p, mod, _ in groups[role]:
                    requant_module(mod, orig_state[p], prev_b, args.group_size)
            eff_cost[(role, tb)] = 1e9
            print(f"  [REJECT max_kl] {role} Q{prev_b}->Q{tb} would hit KL={new_kl:.4f} > {args.max_kl:.4f}")
            # Check if any other feasible move exists
            if all(v >= 1e8 for v in eff_cost.values()):
                break
            continue

        if true_cost > est_cost * 2.5 and true_cost > 0.0005:
            # Roll back and re-queue with measured compounding cost
            if prev_b == role_meta[role]["orig_bits"]:
                restore_items(groups[role], orig_state)
            else:
                for p, mod, _ in groups[role]:
                    requant_module(mod, orig_state[p], prev_b, args.group_size)
            eff_cost[(role, tb)] = true_cost
            print(f"  [RE-RANK compounding] {role} Q{prev_b}->Q{tb}: est={est_cost:.5f} -> live={true_cost:.5f} KL/MB")
            continue

        # Accept move
        chosen_bits[role] = tb
        chosen_saved[role] = new_role_saved
        total_saved_mb += dsave
        cur_kl = new_kl
        history.append({
            "role": role,
            "from_bits": prev_b,
            "to_bits": tb,
            "dsave_mb": round(dsave, 2),
            "cum_save_mb": round(total_saved_mb, 2),
            "cum_kl": round(new_kl, 5),
            "cum_ppl": round(ppl, 4),
            "top1_pct": round(top1, 2),
        })
        print(
            f"  [ACCEPT] {role:64s} Q{prev_b}->Q{tb} | -{dsave:5.1f} MB (cum -{total_saved_mb:5.1f} MB) | "
            f"KL={new_kl:.4f} dPPL={ppl - base_ppl:+.4f} top1={top1:.1f}%"
        )

    final_lp = forward_logprobs(lm, ids)
    final_ppl, final_kl, final_top1 = eval_against(final_lp, base_lp, base_p, targets)

    policy = {
        "schema": "undertow-resident-policy-v1",
        "source_model": str(args.model),
        "target_save_mb": args.target_save_mb,
        "max_kl": args.max_kl,
        "group_size": args.group_size,
        "summary": {
            "total_saved_mb": round(total_saved_mb, 2),
            "base_ppl": round(base_ppl, 4),
            "final_ppl": round(final_ppl, 4),
            "delta_ppl": round(final_ppl - base_ppl, 4),
            "final_kl": round(final_kl, 5),
            "final_top1_pct": round(final_top1, 2),
            "calibration_seconds": round(time.time() - t_start, 2),
        },
        "roles": {
            r: {
                "orig_bits": role_meta[r]["orig_bits"],
                "target_bits": int(chosen_bits[r]),
                "group_size": int(args.group_size if chosen_bits[r] < role_meta[r]["orig_bits"] else role_meta[r]["orig_group_size"]),
                "saved_mb": round(chosen_saved[r], 2),
                "orig_mb": round(role_meta[r]["orig_mb"], 2),
            }
            for r in sorted(role_meta.keys())
        },
        "steps": history,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(policy, indent=2) + "\n")
    print(
        f"\nSaved generalized policy -> {out_path} "
        f"(saved={total_saved_mb:.1f} MiB, dPPL={final_ppl - base_ppl:+.4f}, KL={final_kl:.4f}, top1={final_top1:.1f}%)"
    )


if __name__ == "__main__":
    main()
