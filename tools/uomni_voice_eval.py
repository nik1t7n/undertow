"""uomni_voice_eval.py - hard Russian voice-chat checks for undertow_omni, the way the app sends audio.

Clips are built like a live mic question: real crowd phone recordings (SberDevices Golos, people talking to a voice
assistant) and `say` questions, each with 1.5-2 s of room noise around the speech, quiet / loud / fast variants, and
encoded as 16 kHz mono AAC 32 kbps (the app's AVAudioRecorder settings). Each clip is answered several times by the
serve engine, every answer is transcribed by an independent ASR (whisper-large-v3, mlx-whisper), and scored:
loops (repeated word n-grams, zlib ratio), language (Cyrillic share, Ukrainian letters), EOS (Thinker and Talker stop
by themselves before the caps), and speech vs text agreement (word error rate of the ASR transcript against the
Thinker text).

Studio usage:
  PY=/Volumes/DEV_TEST2/dev_test2/qwen38/.venv/bin/python3   ASR=/Users/Shared/uomni/asrvenv/bin/python
  $PY  uomni_voice_eval.py prep  OUT --golos golos_test0.parquet
  $PY  uomni_voice_eval.py run   OUT --tag ours --bin ./undertow_omni --bundle B --engine-args "--thinker-slots 6144"
  $PY  uomni_voice_eval.py mlx   OUT --tag mlx --model /Users/Shared/uomni/mlx-qwen3-omni-4bit   (MLX baseline)
  $ASR uomni_voice_eval.py asr   OUT --tag ours
  $PY  uomni_voice_eval.py score OUT --tag ours
"""
import argparse, base64, json, os, re, subprocess, sys, time, zlib
from pathlib import Path

import numpy as np

SR = 16000
# Golos crowd test rows (index in test-00000 parquet): short, everyday, technical and emotional questions
GOLOS = {"g_tolstoy": 379, "g_medovik": 1660, "g_astro": 1104, "g_fired": 720, "g_aflatoxin": 1348}
SAY = {
    "s_hello": ("Привет, бро! Как дела? Что ты вообще умеешь?", 180),
    "s_fast": ("Слушай, объясни по-простому, чем оперативная память отличается от видеопамяти на маке, "
               "и что из этого важнее для нейросетей?", 270),
    "s_short": ("Который час?", 180),
}
# level variant per clip: peak dBFS, and a soft-clip drive for the loud one
LEVEL = {"g_medovik": (-32, 0), "s_hello": (-30, 0), "g_fired": (-1, 3.0), "s_fast": (-1, 2.0)}


def room_noise(n, rng, db=-58):
    w = rng.standard_normal(n + 64)
    pink = np.convolve(w, np.ones(64) / 64, mode="same")[:n] + 0.15 * w[:n]  # low-passed hiss, like a laptop mic floor
    return pink / (np.sqrt(np.mean(pink ** 2)) + 1e-9) * 10 ** (db / 20)


def breath(rng):
    n = int(0.35 * SR)
    env = np.sin(np.linspace(0, np.pi, n)) ** 2
    return room_noise(n, rng, -38) * env


def shape(x, name, rng):
    peak_db, drive = LEVEL.get(name, (-6, 0))
    x = x / (np.max(np.abs(x)) + 1e-9)
    if drive:
        x = np.tanh(drive * x) / np.tanh(drive)
    x = x * 10 ** (peak_db / 20)
    lead, tail = (2.0, 2.0) if name.startswith("s_") else (1.5, 2.0)
    pre = room_noise(int(lead * SR), rng)
    pre[-int(0.5 * SR):-int(0.15 * SR)] += breath(rng)[: int(0.35 * SR)]
    y = np.concatenate([pre, x + room_noise(len(x), rng), room_noise(int(tail * SR), rng)])
    return np.clip(y, -1, 1)


def write_wav(path, x, sr=SR):
    import scipy.io.wavfile as wf
    wf.write(str(path), sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def read_wav(path):
    import scipy.io.wavfile as wf
    sr, x = wf.read(str(path))
    x = x.astype(np.float32) / (32768.0 if x.dtype == np.int16 else 1.0)
    if x.ndim > 1:
        x = x.mean(1)
    return sr, x


def to_16k(x, sr):
    from scipy.signal import resample_poly
    from math import gcd
    if sr == SR:
        return x
    g = gcd(sr, SR)
    return resample_poly(x, SR // g, sr // g).astype(np.float32)


def cmd_prep(a):
    out = Path(a.out); (out / "clips").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    meta = {}
    import io, pyarrow.parquet as pq, soundfile as sf
    t = pq.read_table(a.golos).to_pydict()
    for name, row in GOLOS.items():
        x, sr = sf.read(io.BytesIO(t["audio"][row]["bytes"]), dtype="float32")
        x = to_16k(x if x.ndim == 1 else x.mean(1), sr)
        meta[name] = {"question": t["transcription"][row], "src": f"golos test0 row {row}"}
        write_wav(out / "clips" / f"{name}.wav", shape(x, name, rng))
    for name, (text, rate) in SAY.items():
        aiff = out / "clips" / f"{name}.say.wav"
        subprocess.run(["say", "-v", "Milena", "-r", str(rate), "-o", str(aiff), "--file-format=WAVE",
                        "--data-format=LEI16@16000", text], check=True)
        import soundfile as sf2
        x, sr = sf2.read(str(aiff), dtype="float32")
        aiff.unlink()
        meta[name] = {"question": text, "src": f"say Milena rate {rate}"}
        write_wav(out / "clips" / f"{name}.wav", shape(to_16k(x, sr), name, rng))
    for name in meta:
        wav, m4a = out / "clips" / f"{name}.wav", out / "clips" / f"{name}.m4a"
        subprocess.run(["afconvert", "-f", "m4af", "-d", "aac@16000", "-b", "32000", "-c", "1", str(wav), str(m4a)], check=True)
        _, x = read_wav(wav)
        meta[name]["seconds"] = round(len(x) / SR, 2)
        meta[name]["peak_db"] = round(float(20 * np.log10(np.max(np.abs(x)) + 1e-9)), 1)
    (out / "clips.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    for k, v in meta.items():
        print(f"{k:12s} {v['seconds']:5.1f}s peak {v['peak_db']:6.1f} dBFS | {v['question']}")


def cmd_run(a):
    out = Path(a.out); meta = json.loads((out / "clips.json").read_text())
    ans = out / a.tag; ans.mkdir(exist_ok=True)
    names = [n for n in meta if not a.only or n in a.only.split(",")]
    cmd = [a.bin, a.bundle, "--serve", *a.extra]
    if a.system_file:
        cmd += ["--system", Path(a.system_file).read_text()]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                         cwd=str(Path(a.bin).resolve().parent))
    def events():
        for line in p.stdout:
            if line.startswith("@@UOMNI "):
                yield json.loads(line[8:])
    ev = events()
    first = next(ev)
    assert first.get("t") == "ready", first
    res = []
    for k in range(a.runs):
        for n in names:
            rid = f"{n}#{k}"
            p.stdin.write(json.dumps({"id": rid, "wav": str((out / "clips" / f"{n}.m4a").resolve())}) + "\n")
            p.stdin.flush()
            pcm = []
            for e in ev:
                if e.get("t") == "audio":
                    pcm.append(np.frombuffer(base64.b64decode(e["pcm"]), dtype=np.int16))
                elif e.get("t") in ("done", "error"):
                    break
            wav = np.concatenate(pcm) if pcm else np.zeros(1, np.int16)
            import scipy.io.wavfile as wf
            wf.write(str(ans / f"{n}_{k}.wav"), 24000, wav)
            e["clip"], e["run"] = n, k
            e.pop("pcm", None)
            res.append(e)
            print(f"{rid:14s} {e.get('audio_s', 0):5.1f}s audio | {e.get('text', e.get('message', ''))[:110]}", flush=True)
    p.stdin.close(); p.wait(timeout=30)
    (ans / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in res) + "\n")


def voice_prompt():
    src = (Path(__file__).resolve().parent.parent / "engine" / "uomni_engine.mm")
    if not src.exists():
        src = Path(__file__).resolve().parent.parent / "engine" / "uomni_engine.mm"
    body = src.read_text().split("const char* kVoiceSystemPrompt =", 1)[1].split(";\n", 1)[0]
    s = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', body))
    return s.encode("latin-1", "backslashreplace").decode("unicode_escape")


def cmd_mlx(a):
    """MLX baseline on the same clips: model.generate with the card's sampling and the same voice system prompt."""
    import mlx.core as mx
    from mlx_vlm import load
    out = Path(a.out); meta = json.loads((out / "clips.json").read_text())
    ans = out / a.tag; ans.mkdir(exist_ok=True)
    model, proc = load(a.model)
    for path in filter(None, a.swap.split(",")):  # A/B: bf16 tensors over the 4-bit checkpoint
        import mlx.nn as nn
        w = mx.load(path)
        tk = [(k[len("talker."):], v) for k, v in w.items() if k.startswith("talker.")]
        if tk:
            from mlx_vlm.models.qwen3_omni_moe.talker import Talker
            was_q = {p for p, m in model.talker.named_modules() if type(m).__name__.startswith("Quantized")}
            model.talker = Talker(model.config.talker_config)
            model.talker.load_weights(tk)
            if a.talker_keep is not None:  # requantize what the 4-bit checkpoint had quantized, except the kept modules
                keep = re.compile(a.talker_keep)
                nn.quantize(model.talker, group_size=64, bits=a.talker_bits,
                            class_predicate=lambda p, m: p in was_q and not (a.talker_keep and keep.search(p)))
            mx.eval(model.talker.parameters())
            print("talker quantized modules:", sum(type(m).__name__.startswith("Quantized") for _, m in model.talker.named_modules()),
                  "of", len(was_q), flush=True)
        for k, v in w.items():
            if "embed_tokens" in k and k.startswith("thinker"):
                emb = nn.Embedding(v.shape[0], v.shape[1]); emb.weight = v
                model.thinker.language_model.model.embed_tokens = emb
        print("swapped", path, len(tk), "talker tensors", flush=True)
    if a.hf_layer:  # mlx_vlm captures the output of layer accept_hidden_layer; HF uses hidden_states[24] = layer 23's output
        model.config.talker_config.accept_hidden_layer -= 1
    system = Path(a.system_file).read_text() if a.system_file else voice_prompt()
    res = []
    names = [n for n in meta if not a.only or n in a.only.split(",")]
    for k in range(a.runs):
        for n in names:
            mx.random.seed(1000 + k)
            sr, x = read_wav(out / "clips" / f"{n}.wav")  # MLX reads the pre-AAC wav: AAC decode is ours to check
            if a.from_m4a:
                x = decode_m4a(out / "clips" / f"{n}.m4a")
            conv = [{"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": [{"type": "audio", "audio": x}]}]
            prompt = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
            inp = proc(text=prompt, audio=[x], return_tensors="np", padding=True)
            t0 = time.time()
            th, wavs = model.generate(mx.array(inp["input_ids"]), speaker="Ethan", thinker_max_new_tokens=400,
                                      talker_max_new_tokens=1500, thinker_temperature=0.6, thinker_top_p=0.95,
                                      thinker_top_k=20, input_features=mx.array(inp["input_features"]),
                                      feature_attention_mask=mx.array(inp["feature_attention_mask"]))
            ids = np.array(th.sequences[0])[inp["input_ids"].shape[1]:].tolist()
            text = proc.tokenizer.decode(ids, skip_special_tokens=True)
            w = np.array(wavs.reshape(-1)) if wavs is not None else np.zeros(1)
            write_wav(ans / f"{n}_{k}.wav", w, 24000)
            r = {"clip": n, "run": k, "text": text, "audio_s": len(w) / 24000, "gen_tokens": len(ids),
                 "thinker_eos": bool(ids and ids[-1] == 151645), "wall_ms": (time.time() - t0) * 1000}
            res.append(r)
            print(f"{n}#{k:<10} {r['audio_s']:5.1f}s audio | {text[:110]}", flush=True)
    (ans / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in res) + "\n")


def decode_m4a(path):
    import soundfile as sf
    tmp = Path(str(path) + ".dec.wav")
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(path), str(tmp)], check=True)
    sr, x = read_wav(tmp); tmp.unlink()
    return to_16k(x, sr)


def cmd_asr(a):
    import mlx_whisper
    out = Path(a.out); ans = out / a.tag
    model = a.whisper
    def tr(path):  # audio passed as a 16 kHz array: mlx-whisper would otherwise shell out to ffmpeg
        sr, x = read_wav(path)
        r = mlx_whisper.transcribe(to_16k(x, sr), path_or_hf_repo=model, language=None, temperature=0.0,
                                   condition_on_previous_text=False)
        return r["text"].strip(), r.get("language", "")
    asr = {}
    if a.questions and not (out / "asr_questions.json").exists():
        q = {}
        for f in sorted((out / "clips").glob("*.m4a")):
            q[f.stem] = tr(decode_m4a_path(f))
            print("Q", f.stem, q[f.stem], flush=True)
        (out / "asr_questions.json").write_text(json.dumps(q, ensure_ascii=False, indent=1))
    for f in sorted(ans.glob("*.wav")):
        asr[f.stem] = tr(f)
        print("A", f.stem, asr[f.stem], flush=True)
    (ans / "asr.json").write_text(json.dumps(asr, ensure_ascii=False, indent=1))


def decode_m4a_path(f):
    tmp = Path(str(f) + ".asr.wav")
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(f), str(tmp)], check=True)
    return tmp


def words(s):
    """Lower-case words; digits become number words (ASR writes "8", the spoken-form answer says "восемь").
    Inflected forms ("восьми") still count as a difference, which only makes the check stricter."""
    s = s.lower().replace("ё", "е")
    try:
        from num2words import num2words
        lang = "ru" if re.search(r"[а-я]", s) else "en"
        s = re.sub(r"\d+", lambda m: " " + num2words(int(m.group()), lang=lang) + " ", s)
    except ImportError:
        pass
    return re.findall(r"[\w']+", s)


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / len(r)


def loop_score(text):
    w = words(text)
    rep = 0
    for n in (2, 3, 4):
        grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
        if grams:
            from collections import Counter
            rep = max(rep, max(Counter(grams).values()))
    z = len(text.encode()) / max(1, len(zlib.compress(text.encode()))) if len(text) > 40 else 1.0
    return rep, z


def lang(text):
    letters = re.findall(r"[^\W\d_]", text)
    cyr = sum(1 for c in letters if "Ѐ" <= c <= "ӿ")
    ukr = sum(1 for c in text.lower() if c in "іїєґ")
    return (cyr / len(letters) if letters else 0.0), ukr


def cmd_score(a):
    out = Path(a.out); ans = out / a.tag
    meta = json.loads((out / "clips.json").read_text())
    res = [json.loads(l) for l in (ans / "results.jsonl").read_text().splitlines() if l.strip()]
    asr = json.loads((ans / "asr.json").read_text()) if (ans / "asr.json").exists() else {}
    rows, bad = [], 0
    for r in res:
        key = f"{r['clip']}_{r['run']}"
        text = r.get("text", "")
        heard = asr.get(key, ["", ""])[0]
        rep, z = loop_score(text)
        cyr, ukr = lang(text)
        hrep, _ = loop_score(heard)
        w = wer(text, heard) if heard else None
        extra = len(words(heard)) - len(words(text))  # > 0: speech after the text ended (babble tail)
        eos = r.get("thinker_eos", True) and r.get("talker_eos", True)
        loop = rep >= 3 or z > 2.4 or hrep >= 4
        clean_ru = cyr >= 0.97 and ukr == 0
        ok = (not loop) and clean_ru and eos and w is not None and w <= a.wer_ok and extra <= 1
        bad += not ok
        rows.append((key, ok, loop, cyr, ukr, eos, w, extra, r.get("audio_s", 0), text, heard))
    for key, ok, loop, cyr, ukr, eos, w, extra, aus, text, heard in rows:
        print(f"{'OK ' if ok else 'BAD'} {key:14s} loop={'Y' if loop else 'n'} cyr={cyr:.2f} ukr={ukr} eos={'Y' if eos else 'N'} "
              f"wer={'-' if w is None else f'{w:.2f}'} extra={extra:+d} {aus:5.1f}s\n     T: {text}\n     H: {heard}")
    tails = [r[7] for r in rows if r[7] > 1]
    print(f"\n{a.tag}: {len(rows) - bad}/{len(rows)} clean answers | babble tails {len(tails)}/{len(rows)}, "
          f"{sum(tails)} extra words | median WER {np.median([r[6] for r in rows if r[6] is not None]):.2f}")
    if a.json:
        Path(a.json).write_text(json.dumps([dict(zip(
            ["key", "ok", "loop", "cyr", "ukr", "eos", "wer", "extra", "audio_s", "text", "heard"], r)) for r in rows],
            ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep"); p.add_argument("out"); p.add_argument("--golos", required=True)
    p = sp.add_parser("run"); p.add_argument("out"); p.add_argument("--tag", required=True)
    p.add_argument("--bin", required=True); p.add_argument("--bundle", required=True)
    p.add_argument("--runs", type=int, default=3); p.add_argument("--only", default="")
    p.add_argument("--engine-args", default="", help="extra undertow_omni options, one string")
    p.add_argument("--system-file", default="", help="system prompt text for this run (A/B)")
    p = sp.add_parser("mlx"); p.add_argument("out"); p.add_argument("--tag", default="mlx")
    p.add_argument("--model", required=True); p.add_argument("--runs", type=int, default=3)
    p.add_argument("--only", default=""); p.add_argument("--from-m4a", action="store_true")
    p.add_argument("--hf-layer", action="store_true"); p.add_argument("--system-file", default="")
    p.add_argument("--swap", default="", help="comma list of bf16 safetensors to load over the model (A/B)")
    p.add_argument("--talker-keep", default=None, help="regex of talker modules kept in bf16; others requantized")
    p.add_argument("--talker-bits", type=int, default=4)
    p = sp.add_parser("asr"); p.add_argument("out"); p.add_argument("--tag", required=True)
    p.add_argument("--whisper", default="/Volumes/DEV_TEST2/dev_test2/transcriber-private/models/whisper-large-v3")
    p.add_argument("--questions", action="store_true")
    p = sp.add_parser("score"); p.add_argument("out"); p.add_argument("--tag", required=True)
    p.add_argument("--wer-ok", type=float, default=0.25); p.add_argument("--json", default="")
    a = ap.parse_args()
    if a.cmd == "run":
        import shlex
        a.extra = shlex.split(a.engine_args)
    {"prep": cmd_prep, "run": cmd_run, "mlx": cmd_mlx, "asr": cmd_asr, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
