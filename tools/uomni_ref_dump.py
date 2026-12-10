#!/usr/bin/env python3
"""uomni_ref_dump.py - dump an MLX reference for every node of Qwen3-Omni speech-to-speech.

Runs the mlx_vlm implementation (the model the .uomni bundle was packed from) on one 16 kHz WAV and writes
float32/int32 .npy files that tools/undertow_omni.mm --ref compares against node by node:

  input_ids.npy        [P]        prompt token ids (chat template with <|audio_pad|> x N)
  mel.npy              [128, T]   Whisper-128 features from the HF processor
  audio_embeds.npy     [N, 2048]  AuT output (the rows scattered into the audio_pad positions)
  thinker_ids.npy      [P+G]      prompt + greedy Thinker tokens (EOS included)
  thinker_hidden.npy   [P+G,2048] hidden after layer accept_hidden_layer (Talker conditioning)
  thinker_top2.npy     [P+G, 4]   teacher-forced logits: top1 id, top1 value, top2 id, top2 value
  talker_in.npy        [L, 1024]  Talker prefill embeddings
  trailing.npy         [R, 1024]  trailing text embeddings, tts_pad.npy [1024]
  codes.npy            [F, 16]    greedy Talker c0 + CodePredictor c1..c15 per 80 ms frame
  talker_top2.npy      [F+1, 4]   c0 logits margin per step
  wav.npy              [S]        Code2Wav full decode of codes at 24 kHz
  meta.json            text, sizes, speaker

Usage (Mac Studio, mlx venv):
  python3 uomni_ref_dump.py MODEL_DIR in.wav OUT_DIR --speaker ethan --max-tokens 200 --max-frames 600
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile
import mlx.core as mx

SYSTEM = "You are Qwen, a helpful voice assistant. Answer clearly and concisely."


def load_wav_16k(path):
    sr, data = wavfile.read(path)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    if data.ndim > 1:
        data = data.mean(axis=1)
    assert sr == 16000, f"expected 16 kHz, got {sr}"
    return data.astype(np.float32)


def f32(x):
    return np.array(x.astype(mx.float32))


def top2(logits):  # logits [T, V] mx -> [T, 4] float32
    l = logits.astype(mx.float32)
    order = mx.argsort(-l, axis=-1)[:, :2]
    vals = mx.take_along_axis(l, order, axis=-1)
    o, v = np.array(order), np.array(vals)
    return np.stack([o[:, 0], v[:, 0], o[:, 1], v[:, 1]], axis=1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("wav")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--speaker", default="ethan")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--max-frames", type=int, default=600)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    from mlx_vlm import load
    t0 = time.time()
    model, processor = load(a.model_dir)
    print(f"loaded in {time.time() - t0:.1f}s", flush=True)
    cfg = model.config

    wav = load_wav_16k(a.wav)
    conv = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [{"type": "audio", "audio": wav}]},
    ]
    prompt = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=prompt, audio=[wav], return_tensors="np", padding=True)
    input_ids = mx.array(inputs["input_ids"])
    np.save(a.out_dir / "input_ids.npy", np.array(inputs["input_ids"][0], dtype=np.int32))
    feats = inputs["input_features"]
    mask = inputs.get("feature_attention_mask")
    n_valid = int(mask[0].sum()) if mask is not None else feats.shape[-1]
    np.save(a.out_dir / "mel.npy", np.ascontiguousarray(feats[0, :, :n_valid]).astype(np.float32))

    # Thinker: greedy, capturing the accept-layer hidden for every position (same helper generate_stream uses)
    accept = cfg.talker_config.accept_hidden_layer
    t1 = time.time()
    seqs, hidden_all, embeds_all = model._generate_thinker_with_hidden_states(
        input_ids,
        target_layer_idx=accept,
        thinker_max_new_tokens=a.max_tokens,
        thinker_eos_token_id=cfg.im_end_token_id,
        input_features=mx.array(feats),
        feature_attention_mask=mx.array(mask) if mask is not None else None,
    )
    mx.eval(seqs, hidden_all, embeds_all)
    t_think = time.time() - t1
    ids = np.array(seqs[0]).astype(np.int32)
    P = input_ids.shape[1]
    np.save(a.out_dir / "thinker_ids.npy", ids)
    np.save(a.out_dir / "thinker_hidden.npy", f32(hidden_all[0]))
    audio_pos = np.where(ids[:P] == cfg.thinker_config.audio_token_id)[0]
    np.save(a.out_dir / "audio_embeds.npy", f32(embeds_all[0])[audio_pos])

    # Teacher-forced logits margin over the whole sequence (to tell real errors from near-ties)
    out = model.thinker.language_model(seqs, inputs_embeds=embeds_all)
    np.save(a.out_dir / "thinker_top2.npy", top2(out.logits[0]))
    text = processor.tokenizer.decode(ids[P:].tolist(), skip_special_tokens=True)
    print(f"thinker {len(ids) - P} tok in {t_think:.1f}s: {text}", flush=True)

    # Talker inputs, exactly as Model.generate_stream builds them
    im_start = list(np.where(np.array(input_ids[0]) == cfg.im_start_token_id)[0]) + [len(ids)]
    mm_mask = seqs == cfg.thinker_config.audio_token_id
    sp = model.thinker.language_model.model.embed_tokens(
        mx.array([[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]]))
    spp = model.talker.text_projection(sp)
    tts_bos, tts_eos, tts_pad = spp[:, 0:1], spp[:, 1:2], spp[:, 2:3]
    speaker_id = cfg.talker_config.speaker_id[a.speaker.lower()]
    parts, trailing = [], None
    for i in range(len(im_start) - 1):
        s, e = int(im_start[i]), int(im_start[i + 1])
        role = int(ids[s + 1])
        if role == cfg.system_token_id:
            continue
        if role == cfg.user_token_id:
            parts.append(model._get_talker_user_parts(s, e, mm_mask, hidden_all, embeds_all))
        elif role == cfg.assistant_token_id and i == len(im_start) - 2:
            emb, _, trailing = model._get_talker_assistant_parts(
                s, e, speaker_id, embeds_all, tts_pad, tts_bos, tts_eos)
            parts.append(emb)
    talker_in = mx.concatenate(parts, axis=1)
    np.save(a.out_dir / "talker_in.npy", f32(talker_in[0]))
    np.save(a.out_dir / "trailing.npy", f32(trailing[0]))
    np.save(a.out_dir / "tts_pad.npy", f32(tts_pad[0, 0]))

    # Talker greedy loop (Talker.generate_stream with temperature 0), recording c0 margins
    from mlx_vlm.models.cache import KVCache
    talker = model.talker
    kv = [KVCache() for _ in range(cfg.talker_config.text_config.num_hidden_layers)]
    t2 = time.time()
    logits, hidden = talker(input_ids=None, inputs_embeds=talker_in, past_key_values=kv, use_cache=True)
    margins = [top2(logits[0, -1:])[0]]
    token = mx.argmax(logits[:, -1, :], axis=-1)
    past_hidden = hidden[:, -1:]
    codes = []
    for step in range(a.max_frames):
        if int(token.item()) == cfg.talker_config.codec_eos_token_id:
            break
        emb, res = talker.prepare_inputs_for_generation(
            input_ids=token[:, None], past_hidden=past_hidden, trailing_text_hidden=trailing,
            tts_pad_embed=tts_pad, generation_step=step, temperature=0.0, top_p=0.8)
        logits, hidden = talker(input_ids=None, inputs_embeds=emb, past_key_values=kv, use_cache=True)
        past_hidden = hidden[:, -1:]
        codes.append(np.array(res[0]).astype(np.int32))
        margins.append(top2(logits[0, -1:])[0])
        token = mx.argmax(logits[:, -1, :], axis=-1)
    t_talk = time.time() - t2
    codes = np.stack(codes, axis=0)
    np.save(a.out_dir / "codes.npy", codes)
    np.save(a.out_dir / "talker_top2.npy", np.stack(margins, axis=0))

    c = mx.array(codes.T[None, :, :])
    t3 = time.time()
    w = model.code2wav.chunked_decode(c, chunk_size=codes.shape[0], left_context_size=25)
    mx.eval(w)
    t_c2w = time.time() - t3
    w = np.array(w.astype(mx.float32)).reshape(-1)
    np.save(a.out_dir / "wav.npy", w)
    wavfile.write(a.out_dir / "answer_mlx.wav", 24000, np.clip(w * 32767.0, -32768, 32767).astype(np.int16))

    meta = {
        "text": text, "speaker": a.speaker, "prompt_tokens": int(P), "gen_tokens": int(len(ids) - P),
        "audio_tokens": int(len(audio_pos)), "frames": int(codes.shape[0]), "audio_sec": len(w) / 24000.0,
        "hit_eos": bool(codes.shape[0] < a.max_frames), "accept_hidden_layer": int(accept),
        "mlx_s": {"thinker": round(t_think, 2), "talker": round(t_talk, 2), "code2wav": round(t_c2w, 2)},
    }
    (a.out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
