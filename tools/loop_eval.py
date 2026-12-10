#!/usr/bin/env python3
"""Spot eval for Undertow-Loop: five operational tasks with automatic checks, speed, and token parity.

usage: loop_eval.py BUNDLE [--modes base,auto,k4] [--tasks a,b] [--max-tokens N] [--thinking] [--extra "--kv-quant q8"]
The default tasks are the five short ones; "long_fact" and "long_record" put a ~3.3K-token document (85 records) in front of a question
about one sentence in its middle (a distinct fact, and one record among hundreds of look-alike records).
Each mode is one CLI run per task. Parity: every mode's text must equal the base (--spec-k 0) text.
Checks are structural (valid JSON with the right values, the right number, code that passes tests, a tool call
naming the right function and argument), not string matches on one phrasing.
"""
import json, re, subprocess, sys, argparse

CLI = "out/undertow_loop"
MODES = {"base": ["--spec-k", "0", "--no-burst"], "auto": [], "auto_exact": ["--exact"], "auto_noburst": ["--no-burst"],
         "k2": ["--spec-k", "2"], "k3": ["--spec-k", "3"], "k4": ["--spec-k", "4"], "k6": ["--spec-k", "6"]}

def first_json(t):
    for m in re.finditer(r"\{", t):
        depth = 0
        for i in range(m.start(), len(t)):
            depth += {"{": 1, "}": -1}.get(t[i], 0)
            if depth == 0:
                try: return json.loads(t[m.start():i + 1])
                except Exception: break
    return None

def check_ru_json(t):
    j = first_json(t)
    if not isinstance(j, dict): return False
    amt = re.sub(r"\D", "", str(j.get("amount", "")))
    return "Ромашка" in str(j.get("client", "")) and amt == "250000"

def check_math(t):
    nums = re.findall(r"\$?\b(\d+)\b", t)
    return bool(nums) and nums[-1] == "40"

def check_code(t):
    m = re.findall(r"```(?:python)?\n(.*?)```", t, re.S)
    src = m[-1] if m else t
    ns = {}
    try:
        exec(src, ns)
        f = ns["count_vowels"]
        return f("Hello World") == 3 and f("") == 0 and f("AEIOU") == 5
    except Exception:
        return False

def check_tool(t):
    return "get_weather" in t and "Bishkek" in t and ("Paris" not in t)

def check_reply(t):
    cyr = len(re.findall(r"[а-яА-ЯёЁ]", t)); words = len(t.split())
    return cyr > 0.5 * len(re.findall(r"[A-Za-zа-яА-ЯёЁ]", t) or [1]) and 5 <= words <= 90 and re.search(r"пятниц", t, re.I) is not None

def _records(seed, n):
    import random
    r = random.Random(seed)
    cities = ["Tashkent", "Almaty", "Osh", "Bishkek", "Samarkand", "Karaganda", "Naryn", "Bukhara", "Shymkent", "Jalal-Abad"]
    goods = ["ceramic tiles", "cotton bales", "solar panels", "tea crates", "copper wire", "school desks", "dried apricots",
             "bicycle tyres", "printer paper", "olive oil"]
    names = ["Aziz", "Marat", "Dina", "Olga", "Timur", "Aigul", "Ruslan", "Sevara", "Bekzat", "Nadia"]
    ids = r.sample(range(1000, 9999), n)
    rows = [(ids[i], r.choice(cities), r.randint(1, 28), r.randint(110, 990), r.choice(goods), r.choice(names)) for i in range(n)]
    return [f"Shipment {a} left the {c} warehouse on day {d} carrying {k} boxes of {g}; driver {nm} signed the manifest."
            for a, c, d, k, g, nm in rows], rows

def _long_fact():
    lines, _ = _records(7, 85)
    lines.insert(len(lines) // 2, "Note from the security office: the access code for the north gate was changed to 58213 this morning.")
    return ("Below is the shipping log of the company.\n\n" + "\n".join(lines) +
            "\n\nQuestion: what is the new access code for the north gate? Answer with the code only.")

def _long_record():
    lines, rows = _records(11, 85)
    mid = rows[len(rows) // 2]
    q = (f"\n\nQuestion: how many boxes did shipment {mid[0]} carry? Answer with the number only.")
    return "Below is the shipping log of the company.\n\n" + "\n".join(lines) + q, mid

def _first_num(t, skip=()):
    return next((n for n in re.findall(r"\d+", t) if n not in skip), None)

_LR_PROMPT, _LR_ROW = _long_record()

TASKS = {
    "ru_json": ('Извлеки JSON с полями {"client","amount","currency","deadline"} из сообщения: "Привет! Компания Ромашка '
                'подтвердила заказ на 250000 рублей, дедлайн среда 15:00." Верни только JSON.', check_ru_json),
    "math": ("A store sells apples for $2 and oranges for $3. Alice buys 5 apples and twice as many oranges. "
             "How much does she spend in total? End your answer with the number.", check_math),
    "code": ("Fix the bug and return only the corrected Python code in a code block:\n```python\ndef count_vowels(s):\n"
             "    count = 0\n    for ch in s:\n        if ch in 'aeiou':\n            count += 1\n    return count - 1\n```\n"
             "It must count vowels case-insensitively.", check_code),
    "tool": ('You can call one tool: get_weather(city: string). Respond with a single JSON tool call of the form '
             '{"name": ..., "arguments": {...}}. User: what is the weather in Bishkek right now?', check_tool),
    "reply": ("Напиши клиенту короткий деловой ответ (2-3 предложения): мы получили заказ и отгрузим его в пятницу. "
              "Только текст ответа.", check_reply),
    "long_fact": (_long_fact(), lambda t: _first_num(t) == "58213"),
    "long_record": (_LR_PROMPT, lambda t: _first_num(t, skip=(str(_LR_ROW[0]),)) == str(_LR_ROW[3])),
}
SHORT = ["ru_json", "math", "code", "tool", "reply"]

def run(bundle, task, mode, max_tokens, thinking, extra):
    cmd = [CLI, bundle, "--prompt", TASKS[task][0], "--max-tokens", str(max_tokens)] + MODES[mode] + extra
    if not thinking: cmd.append("--no-thinking")
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=600).stdout
    body = out.split("\n", 1)[1] if out.startswith("Undertow-Loop") else out
    text, _, done = body.rpartition("\n---\nDONE |")
    tps = re.search(r"decode=\d+ tok \(([\d.]+) tok/s\)", done)
    k = re.search(r"spec_K=(\d+) accept=([\d.]+)% \(([\d.]+) tok/step, burst=(\d+)", done)
    fp = re.search(r"peak_fp=([\d.]+)", done)
    pf = re.search(r"prefill=(\d+) tok \(([\d.]+) tok/s\)", done)
    al = re.search(r"avg_loops=([\d.]+)", done)
    return {"text": text, "tps": float(tps.group(1)) if tps else 0.0, "k": k.groups() if k else None,
            "fp": float(fp.group(1)) if fp else 0.0, "ptok": int(pf.group(1)) if pf else 0,
            "pf_tps": float(pf.group(2)) if pf else 0.0, "loops": float(al.group(1)) if al else 0.0}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle"); ap.add_argument("--modes", default="base,auto")
    ap.add_argument("--tasks", default=",".join(SHORT)); ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--thinking", action="store_true"); ap.add_argument("--show", action="store_true")
    ap.add_argument("--extra", default="", help="extra CLI args for every run, e.g. '--kv-quant q8'")
    a = ap.parse_args()
    modes = a.modes.split(","); res = {}
    for t in a.tasks.split(","):
        for m in modes:
            r = run(a.bundle, t, m, a.max_tokens, a.thinking, a.extra.split()); res[(t, m)] = r
            base = res.get((t, "base"))
            par = "-" if m == "base" or base is None else ("same" if r["text"] == base["text"] else
                  "DIFF@%d" % next((i for i, (x, y) in enumerate(zip(r["text"], base["text"])) if x != y),
                                   min(len(r["text"]), len(base["text"]))))
            kk = "K=%s acc=%s%% %s tok/step burst=%s" % r["k"] if r["k"] else ("loops=%.2f" % r["loops"] if r["loops"] else "")
            print(f"{t:8s} {m:13s} {r['tps']:6.2f} tok/s  pass={TASKS[t][1](r['text'])!s:5s} parity={par:9s} fp={r['fp']:.2f} prompt={r['ptok']} ({r['pf_tps']:.0f} tok/s) {kk}", flush=True)
            if a.show: print("    >", r["text"][:300].replace("\n", " | "))
    print("RESULT_JSON " + json.dumps({f"{t}|{m}": {k: v for k, v in r.items() if k != "text"} for (t, m), r in res.items()}))

if __name__ == "__main__":
    main()
