#!/usr/bin/env python3
"""End-to-end stress test for tools/undertow_serve (D31).

Starts N concurrent HTTP clients against a running server and reports per-client TTFT / tokens / time,
the aggregate rate and the server's /v1/metrics. Mix (10 clients by default):
  - chat clients: OpenAI /v1/chat/completions, SSE, greedy, different prompts
  - shared-prefix clients: one long common system prompt + different questions (half OpenAI, half Anthropic SSE)
  - one /v1/parallel client: one prefill, K sampled branches (temperature 0.8)
  - one client that drops the connection after a few tokens (its slot must be released)
With --parity it then replays every greedy chat request alone and checks the text is identical to what the
client got under load (run the server with --spec-max-b 0 for a bitwise comparison: alone and together both
decode through the batched path).

usage: serve_stress.py --url http://127.0.0.1:8088 --prompts p10.txt --prefix p_long.txt [--parity]
"""
import argparse
import http.client
import json
import socket
import threading
import time
import urllib.parse


def post(url, path, body, stream, on_line=None):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if not stream:
        data = json.loads(r.read())
        c.close()
        return data
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        if on_line:
            on_line(json.loads(payload))
    c.close()
    return None


def chat_client(url, prompt, max_tokens, res, system=None, anthropic=False):
    t0 = time.time()
    st = {"ttft": None, "text": "", "chunks": 0}

    def on(ev):
        piece = ""
        if anthropic:
            if ev.get("type") == "content_block_delta":
                piece = ev["delta"].get("text", "")
        else:
            ch = ev.get("choices") or []
            if ch:
                piece = ch[0].get("delta", {}).get("content") or ""
        if piece:
            if st["ttft"] is None:
                st["ttft"] = time.time() - t0
            st["text"] += piece
            st["chunks"] += 1

    if anthropic:
        body = {"model": "undertow", "max_tokens": max_tokens, "stream": True,
                "messages": [{"role": "user", "content": prompt}]}
        if system:
            body["system"] = system
        post(url, "/v1/messages", body, True, on)
    else:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body = {"model": "undertow", "messages": msgs, "max_tokens": max_tokens, "stream": True, "temperature": 0,
                "stream_options": {"include_usage": True}}
        post(url, "/v1/chat/completions", body, True, on)
    st["time"] = time.time() - t0
    res.update(st)


def parallel_client(url, prompt, n, max_tokens, res):
    t0 = time.time()
    d = post(url, "/v1/parallel", {"prompt": prompt, "n": n, "max_tokens": max_tokens, "temperature": 0.8,
                                    "top_p": 0.95, "seed": 7}, False)
    res["time"] = time.time() - t0
    res["branches"] = [c["text"] for c in d["choices"]]
    res["tokens"] = d["usage"]["completion_tokens"]


def drop_client(url, prompt, res):
    """Starts a long stream, reads a few chunks, then closes the socket without a goodbye."""
    t0 = time.time()
    u = urllib.parse.urlparse(url)
    body = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": 400, "stream": True}).encode()
    s = socket.create_connection((u.hostname, u.port), timeout=600)
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
              + b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
    got = b""
    while got.count(b"data:") < 5:
        chunk = s.recv(4096)
        if not chunk:
            break
        got += chunk
    s.close()
    res["time"] = time.time() - t0


def get(url, path):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
    c.request("GET", path)
    d = json.loads(c.getresponse().read())
    c.close()
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8088")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--chat", type=int, default=6)
    ap.add_argument("--shared", type=int, default=2)
    ap.add_argument("--par-n", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--parity", action="store_true")
    a = ap.parse_args()
    prompts = [l.strip() for l in open(a.prompts, encoding="utf-8") if l.strip()]
    system = open(a.prefix, encoding="utf-8").read()
    questions = ["Which decision in this log matters most for memory use? Answer in two sentences.",
                 "List three measurements quoted in this log.",
                 "What does the log say about exactness? One paragraph.",
                 "Summarize the first decision in one sentence."]
    m0 = get(a.url, "/v1/metrics")
    jobs, results = [], []
    for i in range(a.chat):
        r = {"kind": "chat", "prompt": prompts[i % len(prompts)]}
        results.append(r)
        jobs.append(threading.Thread(target=chat_client, args=(a.url, r["prompt"], a.max_tokens, r)))
    for i in range(a.shared):
        r = {"kind": "shared-" + ("anthropic" if i % 2 else "openai"), "prompt": questions[i % len(questions)]}
        results.append(r)
        jobs.append(threading.Thread(target=chat_client, args=(a.url, r["prompt"], a.max_tokens, r, system, bool(i % 2))))
    rp = {"kind": "parallel"}
    results.append(rp)
    jobs.append(threading.Thread(target=parallel_client, args=(a.url, prompts[-1], a.par_n, 48, rp)))
    rd = {"kind": "dropped"}
    results.append(rd)
    jobs.append(threading.Thread(target=drop_client, args=(a.url, prompts[0], rd)))
    t0 = time.time()
    for j in jobs:
        j.start()
        time.sleep(0.02)
    for j in jobs:
        j.join()
    wall = time.time() - t0
    time.sleep(1.0)
    m1 = get(a.url, "/v1/metrics")
    toks = m1["tokens_out"] - m0["tokens_out"]
    dec_s = m1["decode_s"] - m0["decode_s"]
    pf_s = m1["prefill_s"] - m0["prefill_s"]
    print(f"clients={len(jobs)} wall={wall:.1f}s tokens_out={toks} aggregate={toks / wall:.1f} tok/s "
          f"decode={toks / max(dec_s, 1e-9):.1f} tok/s (engine decode {dec_s:.1f}s, prefill {pf_s:.1f}s)")
    for r in results:
        line = f"  {r['kind']:<18} time={r.get('time', 0):6.1f}s"
        if "ttft" in r:
            line += f" ttft={r['ttft'] or 0:6.2f}s chunks={r['chunks']}"
        if "branches" in r:
            line += f" branches={len(r['branches'])} tokens={r['tokens']} distinct={len(set(r['branches']))}"
        print(line)
    keys = ["completed", "cancelled", "active_slots", "queued", "prefills", "forks", "cached_prompt_tokens",
            "batched_steps", "speculative_steps", "ttft_avg_ms", "footprint_gib", "prefix_store_entries",
            "prefix_store_mib", "prefix_store_hits"]
    print("METRICS " + " ".join(f"{k}={m1[k]:.2f}" if isinstance(m1[k], float) else f"{k}={m1[k]}" for k in keys))
    ok = m1["active_slots"] == 0 and m1["cancelled"] - m0["cancelled"] >= 1
    print("SLOTS_RELEASED " + ("PASS" if ok else "FAIL"))
    if a.parity:
        same = 0
        chats = [r for r in results if r["kind"] == "chat"]
        for r in chats:
            solo = {}
            chat_client(a.url, r["prompt"], a.max_tokens, solo)
            same += solo["text"] == r["text"]
            if solo["text"] != r["text"]:
                print("  DIFF:", repr(r["prompt"][:40]), repr(solo["text"][:80]), "vs", repr(r["text"][:80]))
        print(f"PARITY {'PASS' if same == len(chats) else 'FAIL'} {same}/{len(chats)} chat streams identical alone vs under load")


if __name__ == "__main__":
    main()
