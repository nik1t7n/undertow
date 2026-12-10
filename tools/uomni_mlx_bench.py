"""uomni_mlx_bench.py - time the MLX implementation of Qwen3-Omni speech-to-speech on the same question WAV,
so uomni speed claims are measured against MLX on the same machine.

Reports: AuT+Thinker prefill (1 generated token), Thinker decode tok/s, Talker+CodePredictor ms per 80 ms frame
(greedy loop, the per-frame work is the same as sampled), Code2Wav seconds. Each timed part runs twice, the second
(warm) run is reported.

Usage (Mac Studio, mlx venv): python3 uomni_mlx_bench.py MODEL_DIR in.wav [--tokens 64] [--frames 100]
"""
import argparse, json, time
import numpy as np
import mlx.core as mx
from uomni_ref_dump import SYSTEM, load_wav_16k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir"); ap.add_argument("wav")
    ap.add_argument("--tokens", type=int, default=64); ap.add_argument("--frames", type=int, default=100)
    a = ap.parse_args()
    from mlx_vlm import load
    model, processor = load(a.model_dir)
    cfg = model.config
    wav = load_wav_16k(a.wav)
    conv = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "audio", "audio": wav}]}]
    prompt = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=prompt, audio=[wav], return_tensors="np", padding=True)
    ids = mx.array(inputs["input_ids"]); P = ids.shape[1]
    feats = mx.array(inputs["input_features"]); m = inputs.get("feature_attention_mask")
    mask = mx.array(m) if m is not None else None
    accept = cfg.talker_config.accept_hidden_layer

    def think(n):
        t = time.time()
        out = model._generate_thinker_with_hidden_states(
            ids, target_layer_idx=accept, thinker_max_new_tokens=n, thinker_eos_token_id=-1,
            input_features=feats, feature_attention_mask=mask)
        mx.eval(*out)
        return time.time() - t, out

    res = {}
    for _ in range(2):
        t1, _o = think(1)
        tn, out = think(a.tokens)
    res["prompt_tokens"] = int(P)
    res["prefill_s"] = round(t1, 3)
    res["prefill_ms_per_tok"] = round(t1 * 1000 / P, 2)
    res["decode_tok_s"] = round((a.tokens - 1) / (tn - t1), 2)

    seqs, hidden_all, embeds_all = out
    im_start = list(np.where(np.array(ids[0]) == cfg.im_start_token_id)[0]) + [seqs.shape[1]]
    mm_mask = seqs == cfg.thinker_config.audio_token_id
    sp = model.thinker.language_model.model.embed_tokens(
        mx.array([[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]]))
    spp = model.talker.text_projection(sp)
    tts_bos, tts_eos, tts_pad = spp[:, 0:1], spp[:, 1:2], spp[:, 2:3]
    spk = cfg.talker_config.speaker_id["ethan"]
    parts, trailing = [], None
    sid = np.array(seqs[0])
    for i in range(len(im_start) - 1):
        s, e = int(im_start[i]), int(im_start[i + 1]); role = int(sid[s + 1])
        if role == cfg.user_token_id:
            parts.append(model._get_talker_user_parts(s, e, mm_mask, hidden_all, embeds_all))
        elif role == cfg.assistant_token_id and i == len(im_start) - 2:
            emb, _, trailing = model._get_talker_assistant_parts(s, e, spk, embeds_all, tts_pad, tts_bos, tts_eos)
            parts.append(emb)
    talker_in = mx.concatenate(parts, axis=1)
    from mlx_vlm.models.cache import KVCache
    talker = model.talker
    for _ in range(2):
        kv = [KVCache() for _ in range(cfg.talker_config.text_config.num_hidden_layers)]
        t = time.time()
        logits, hidden = talker(input_ids=None, inputs_embeds=talker_in, past_key_values=kv, use_cache=True)
        token = mx.argmax(logits[:, -1, :], axis=-1); mx.eval(token)
        tp = time.time() - t
        past = hidden[:, -1:]; codes = []
        t = time.time()
        for step in range(a.frames):
            emb, r = talker.prepare_inputs_for_generation(
                input_ids=token[:, None], past_hidden=past, trailing_text_hidden=trailing,
                tts_pad_embed=tts_pad, generation_step=step, temperature=0.0, top_p=0.8)
            logits, hidden = talker(input_ids=None, inputs_embeds=emb, past_key_values=kv, use_cache=True)
            past = hidden[:, -1:]
            token = mx.argmax(logits[:, -1, :], axis=-1)
            mx.eval(token, r); codes.append(np.array(r[0]))
        tf = time.time() - t
    res["talker_prefill_s"] = round(tp, 3)
    res["frame_ms"] = round(tf * 1000 / a.frames, 2)
    res["realtime_x"] = round(80.0 / res["frame_ms"], 2)
    c = mx.array(np.stack(codes).T[None].astype(np.int32))
    for _ in range(2):
        t = time.time(); w = model.code2wav.chunked_decode(c, chunk_size=c.shape[2], left_context_size=25); mx.eval(w)
        res["code2wav_s_per_100fr"] = round((time.time() - t) * 100 / c.shape[2], 3)
    print("MLXBENCH " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
