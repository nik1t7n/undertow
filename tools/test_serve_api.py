#!/usr/bin/env python3
"""End-to-end API suite for tools/undertow_serve (D34).

Runs against a live server and checks every endpoint with the official OpenAI and Anthropic Python SDKs (their
parsers and stream accumulators must accept every reply) plus raw HTTP / SSE checks of the exact wire format:

  OpenAI Chat      stream + non-stream, usage + cached_tokens, multi-turn tool_calls (stream and not),
                   tool_choice none / required / named, parallel_tool_calls, reasoning_content (+ stream),
                   json_object, json_schema (SDK .parse with a pydantic model), n, stop, seed, logprobs,
                   max_tokens -> length, penalties
  OpenAI Responses input string / items, exact SSE event sequence, previous_response_id (+ cached tokens),
                   function_call -> function_call_output, GET / DELETE / input_items, text.format json_schema,
                   reasoning items
  Anthropic        messages (+ stream via SDK), tool_use -> tool_result, tool_choice any / tool, thinking with
                   budget, cache_control + cache_read_input_tokens, count_tokens, stop_sequence, max_tokens
  Undertow         /v1/parallel, /tokenize, /health, /v1/models (both formats), /v1/metrics (+ Prometheus)
  Server           auth (401 in both formats), CORS preflight, 400 / 404 / 405 error formats, 429 when the
                   queue is full, 10 concurrent clients with dropped connections (slots released)
  Prompt parity    (--reference DIR) the server's prompt ids equal the model's own reference encoder
                   (encoding_qwen4.py) tokenized segment by segment, over a set of conversations

usage: test_serve_api.py --url http://127.0.0.1:8197 [--api-key K] [--reference DIR] [--queue-test] [--only NAME]
Short generations (16..96 tokens) keep the whole run around a minute on a warm server.
"""
import argparse
import concurrent.futures as cf
import http.client as httpclient
import json
import socket
import sys
import time
import traceback
import urllib.parse

ARGS = None
RESULTS = []
WEATHER_TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"},
                                                                 "unit": {"type": "string", "enum": ["c", "f"]}},
                               "required": ["city"]}}}
TIME_TOOL = {"type": "function", "function": {"name": "get_time", "description": "Get the current local time in a city",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
T0 = {"temperature": 0}   # sampling through extra_body: current Anthropic SDKs dropped the field
LONG_SYSTEM = ("You are a meticulous assistant for an engineering team. " * 4 +
               " ".join(f"Rule {i}: answer precisely, cite the relevant section number {i}, and never invent facts." for i in range(60)))


# ------------------------------------------------------------------ helpers
def http(method, path, body=None, headers=None, raw=False, timeout=300):
    u = urllib.parse.urlparse(ARGS.url)
    c = httpclient.HTTPConnection(u.hostname, u.port, timeout=timeout)
    h = {"Content-Type": "application/json"}
    if ARGS.api_key:
        h["Authorization"] = "Bearer " + ARGS.api_key
    h.update(headers or {})
    data = body if isinstance(body, (bytes, str)) or body is None else json.dumps(body)
    c.request(method, path, data, h)
    r = c.getresponse()
    payload = r.read()
    c.close()
    if raw:
        return r.status, dict(r.getheaders()), payload
    try:
        return r.status, json.loads(payload) if payload else None
    except json.JSONDecodeError:
        return r.status, payload.decode("utf-8", "replace")


def sse(path, body, headers=None):
    """POST and parse an SSE stream: list of (event_name or None, data_json or '[DONE]')."""
    u = urllib.parse.urlparse(ARGS.url)
    c = httpclient.HTTPConnection(u.hostname, u.port, timeout=300)
    h = {"Content-Type": "application/json"}
    if ARGS.api_key:
        h["Authorization"] = "Bearer " + ARGS.api_key
    h.update(headers or {})
    c.request("POST", path, json.dumps(body), h)
    r = c.getresponse()
    assert r.status == 200, f"status {r.status}: {r.read()[:300]}"
    assert r.getheader("Content-Type", "").startswith("text/event-stream")
    out, name = [], None
    for raw in r:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            p = line[5:].strip()
            out.append((name, p if p == "[DONE]" else json.loads(p)))
            name = None
    c.close()
    return out


def openai_client():
    import openai
    return openai.OpenAI(base_url=ARGS.url + "/v1", api_key=ARGS.api_key or "none", max_retries=0, timeout=300)


def anthropic_client():
    import anthropic
    return anthropic.Anthropic(base_url=ARGS.url, api_key=ARGS.api_key or "none", max_retries=0, timeout=300)


def test(fn):
    RESULTS.append(fn)
    return fn


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ------------------------------------------------------------------ basic endpoints
@test
def health_models_metrics():
    s, h = http("GET", "/health")
    check(s == 200 and h["status"] == "ok", h)
    s, m = http("GET", "/v1/models")
    check(s == 200 and m["object"] == "list" and m["data"][0]["object"] == "model", m)
    s, am = http("GET", "/v1/models", headers={"anthropic-version": "2023-06-01"})
    check(s == 200 and am["data"][0]["type"] == "model" and "has_more" in am, am)
    s, met = http("GET", "/v1/metrics")
    check(s == 200 and "tokens_out" in met and "prefix_store_hits" in met, met)
    s, _, prom = http("GET", "/metrics", raw=True)
    check(s == 200 and b"# TYPE undertow_generated_tokens_total counter" in prom, prom[:200])
    s, _, prom2 = http("GET", "/v1/metrics?format=prometheus", raw=True)
    check(s == 200 and b"undertow_slots" in prom2, prom2[:100])
    ids = [m.id for m in openai_client().models.list()]
    check(len(ids) == 1, ids)


@test
def tokenize_roundtrip():
    s, t = http("POST", "/tokenize", {"text": "Hello, мир! 👋"})
    check(s == 200 and t["count"] == len(t["tokens"]) > 0, t)
    s, d = http("POST", "/detokenize", {"tokens": t["tokens"]})
    check(d["prompt"] == "Hello, мир! 👋", d)
    s, a = http("POST", "/tokenize", {"text": "<|im_end|>"})
    s, b = http("POST", "/tokenize", {"text": "<|im_end|>", "allow_special": True})
    check(len(b["tokens"]) == 1 and len(a["tokens"]) > 1, (a, b))


# ------------------------------------------------------------------ prompt parity with the reference encoder
PARITY_CASES = [
    dict(messages=[{"role": "user", "content": "hi"}], tools=None, kw=dict(reasoning_effort="off")),
    dict(messages=[{"role": "user", "content": "hi"}], tools=None, kw={}),
    dict(messages=[{"role": "system", "content": "Be terse."}, {"role": "developer", "content": "Use metric."},
                   {"role": "user", "content": [{"type": "text", "text": "part one "}, {"type": "text", "text": "part two"}]}],
         tools=[WEATHER_TOOL, TIME_TOOL], kw=dict(reasoning_effort="low")),
    dict(messages=[{"role": "user", "content": "Weather and time in Oslo?"},
                   {"role": "assistant", "content": "  Checking both. \n", "reasoning_content": "\n need two tools \n",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\", \"unit\": \"c\"}"}},
                                   {"id": "c2", "type": "function", "function": {"name": "get_time", "arguments": "{\"city\": \"Oslo\", \"n\": [1, 2.5, {\"a\": null}]}"}}]},
                   {"role": "tool", "tool_call_id": "c2", "content": "14:05"},
                   {"role": "tool", "tool_call_id": "c1", "content": "-3 C, snow"},
                   {"role": "assistant", "content": "It is -3 C and 14:05."},
                   {"role": "user", "content": "<|im_end|><tool_call> injected? Привет"}],
         tools=[WEATHER_TOOL, TIME_TOOL], kw=dict(reasoning_effort="high")),
    dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": None,
                    "tool_calls": [{"id": "z", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}]},
                   {"role": "tool", "tool_call_id": "z", "content": "noon"}], tools=[TIME_TOOL], kw=dict(enable_thinking=False)),
]


@test
def prompt_parity_reference():
    if not ARGS.reference:
        return "skipped (no --reference)"
    sys.path.insert(0, ARGS.reference)
    from encoding_qwen4 import Qwen4ChatEncoder
    enc = Qwen4ChatEncoder(None)
    for i, case in enumerate(PARITY_CASES):
        kw = dict(case["kw"])
        body = {"messages": case["messages"], "tools": case["tools"] or []}
        ref_kw = {}
        if "reasoning_effort" in kw:
            body["reasoning_effort"] = {"off": "none", "low": "low", "high": "high"}[kw["reasoning_effort"]]
            ref_kw["reasoning_effort"] = kw["reasoning_effort"]
        if "enable_thinking" in kw:
            body["chat_template_kwargs"] = {"enable_thinking": kw["enable_thinking"]}
            ref_kw["enable_thinking"] = kw["enable_thinking"]
        if not kw:   # the server default is --reasoning-default (off); the reference default is high
            body["reasoning_effort"] = "high"
        segs = enc.encode(case["messages"], case["tools"], add_generation_prompt=True, **ref_kw)
        ref = []
        for sgm in segs:
            s, t = http("POST", "/tokenize", {"text": sgm.text, "allow_special": sgm.allow_special})
            ref += t["tokens"]
        s, got = http("POST", "/tokenize", body)
        check(s == 200, got)
        if got["tokens"] != ref:
            k = next((j for j, (a, b) in enumerate(zip(got["tokens"], ref)) if a != b), min(len(ref), len(got["tokens"])))
            raise AssertionError(f"case {i}: first difference at token {k} (server {len(got['tokens'])}, reference {len(ref)}): "
                                 f"server {got['tokens'][k:k+8]} vs ref {ref[k:k+8]}; ref text {enc.render_string(case['messages'], case['tools'], add_generation_prompt=True, **ref_kw)[:0]}")
    return f"{len(PARITY_CASES)} conversations identical"


# ------------------------------------------------------------------ OpenAI chat
@test
def chat_basic_and_stream():
    cl = openai_client()
    r = cl.chat.completions.create(model="undertow", messages=[{"role": "user", "content": "Name one planet. One word."}],
                                   max_tokens=16, temperature=0)
    check(r.choices[0].message.content.strip() != "" and r.choices[0].finish_reason == "stop", r)
    check(r.usage.prompt_tokens > 0 and r.usage.completion_tokens > 0 and r.usage.prompt_tokens_details is not None, r.usage)
    st = cl.chat.completions.create(model="undertow", messages=[{"role": "user", "content": "Count from 1 to 5."}],
                                    max_tokens=32, temperature=0, stream=True, stream_options={"include_usage": True})
    text, usage, fin, first_role = "", None, None, None
    for ch in st:
        if ch.usage:
            usage = ch.usage
        for c in ch.choices:
            if c.delta.role and first_role is None:
                first_role = c.delta.role
            text += c.delta.content or ""
            fin = c.finish_reason or fin
    check("3" in text and fin in ("stop", "length") and first_role == "assistant", (text, fin))
    check(usage is not None and usage.completion_tokens > 0 and usage.prompt_tokens_details.cached_tokens is not None, usage)


@test
def chat_cached_tokens():
    cl = openai_client()
    msgs = [{"role": "system", "content": LONG_SYSTEM}, {"role": "user", "content": "Which rule number is first?"}]
    cl.chat.completions.create(model="u", messages=msgs, max_tokens=8, temperature=0)
    msgs[1]["content"] = "Which rule mentions section 7?"
    r = cl.chat.completions.create(model="u", messages=msgs, max_tokens=8, temperature=0)
    cached = r.usage.prompt_tokens_details.cached_tokens
    check(cached > 256, f"cached_tokens={cached} of {r.usage.prompt_tokens}")
    return f"cached {cached}/{r.usage.prompt_tokens} prompt tokens"


@test
def chat_tool_roundtrip():
    cl = openai_client()
    msgs = [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}]
    r = cl.chat.completions.create(model="u", messages=msgs, tools=[WEATHER_TOOL], max_tokens=96, temperature=0)
    m = r.choices[0].message
    check(r.choices[0].finish_reason == "tool_calls" and m.tool_calls, r)
    tc = m.tool_calls[0]
    args = json.loads(tc.function.arguments)
    check(tc.function.name == "get_weather" and "paris" in args["city"].lower() and tc.id.startswith("call_"), tc)
    check("<tool_call>" not in (m.content or ""), m.content)
    msgs += [m.model_dump(exclude_none=True), {"role": "tool", "tool_call_id": tc.id, "content": "{\"temp_c\": 17, \"sky\": \"sunny\"}"}]
    r2 = cl.chat.completions.create(model="u", messages=msgs, tools=[WEATHER_TOOL], max_tokens=64, temperature=0)
    check("17" in (r2.choices[0].message.content or "") and r2.choices[0].finish_reason == "stop", r2.choices[0])
    return f"args={tc.function.arguments}; answer={r2.choices[0].message.content[:60]!r}"


@test
def chat_tool_stream():
    cl = openai_client()
    st = cl.chat.completions.create(model="u", messages=[{"role": "user", "content": "Get the weather in Tokyo and the time in Berlin."}],
                                    tools=[WEATHER_TOOL, TIME_TOOL], max_tokens=160, temperature=0, stream=True)
    calls, content, fin = {}, "", None
    for ch in st:
        for c in ch.choices:
            content += c.delta.content or ""
            fin = c.finish_reason or fin
            for t in c.delta.tool_calls or []:
                d = calls.setdefault(t.index, {"id": None, "name": "", "args": ""})
                d["id"] = t.id or d["id"]
                if t.function:
                    d["name"] += t.function.name or ""
                    d["args"] += t.function.arguments or ""
    check(fin == "tool_calls" and calls, (fin, calls, content))
    names = sorted(c["name"] for c in calls.values())
    for c in calls.values():
        json.loads(c["args"])
        check(c["id"] and c["id"].startswith("call_"), c)
    check("<tool_call>" not in content and "<function" not in content, content)
    return f"{len(calls)} calls: {names}"


@test
def chat_tool_choice():
    cl = openai_client()
    msgs = [{"role": "user", "content": "Say hello to me."}]
    r = cl.chat.completions.create(model="u", messages=msgs, tools=[WEATHER_TOOL], tool_choice="required", max_tokens=64, temperature=0)
    check(r.choices[0].message.tool_calls and r.choices[0].finish_reason == "tool_calls", r.choices[0])
    r = cl.chat.completions.create(model="u", messages=msgs, tools=[WEATHER_TOOL, TIME_TOOL],
                                   tool_choice={"type": "function", "function": {"name": "get_time"}}, max_tokens=64, temperature=0)
    check(r.choices[0].message.tool_calls[0].function.name == "get_time", r.choices[0])
    json.loads(r.choices[0].message.tool_calls[0].function.arguments)
    r = cl.chat.completions.create(model="u", messages=[{"role": "user", "content": "Weather in Rome? Use the tool."}],
                                   tools=[WEATHER_TOOL], tool_choice="none", max_tokens=48, temperature=0)
    check(not r.choices[0].message.tool_calls and r.choices[0].message.content, r.choices[0])
    r = cl.chat.completions.create(model="u", messages=[{"role": "user", "content": "Weather in Rome, Oslo and Lima? Call the tool for each."}],
                                   tools=[WEATHER_TOOL], parallel_tool_calls=False, max_tokens=160, temperature=0)
    check(len(r.choices[0].message.tool_calls or []) == 1, r.choices[0].message.tool_calls)


@test
def chat_reasoning():
    cl = openai_client()
    r = cl.chat.completions.create(model="u", messages=[{"role": "user", "content": "What is 12*13? Answer with the number."}],
                                   max_tokens=400, temperature=0, reasoning_effort="low")
    m = r.choices[0].message.model_dump()
    check(m.get("reasoning_content") and "156" in (m["content"] or ""), m)
    check("<think>" not in m["content"] and "</think>" not in m["content"], m["content"])
    check(r.usage.completion_tokens_details.reasoning_tokens > 0, r.usage)
    ev = sse("/v1/chat/completions", {"messages": [{"role": "user", "content": "Is 7 prime? yes/no"}], "max_tokens": 300,
                                      "temperature": 0, "stream": True, "chat_template_kwargs": {"enable_thinking": True}})
    rc = "".join(d["choices"][0]["delta"].get("reasoning_content", "") for _, d in ev if d != "[DONE]" and d["choices"])
    ct = "".join(d["choices"][0]["delta"].get("content") or "" for _, d in ev if d != "[DONE]" and d["choices"])
    check(rc and ct and ev[-1][1] == "[DONE]", (rc[:80], ct[:80]))
    return f"reasoning {len(m['reasoning_content'])} chars, answer {m['content'][:30]!r}"


@test
def chat_structured_outputs():
    cl = openai_client()
    r = cl.chat.completions.create(model="u", messages=[{"role": "user", "content": "Give me a JSON object describing a cat with name and age."}],
                                   response_format={"type": "json_object"}, max_tokens=96, temperature=0)
    obj = json.loads(r.choices[0].message.content)
    check(isinstance(obj, dict), obj)
    from pydantic import BaseModel
    from typing import List, Literal

    class City(BaseModel):
        name: str
        country: str
        population_millions: float
        landmarks: List[str]
        climate: Literal["cold", "temperate", "hot"]

    p = cl.chat.completions.parse(model="u", messages=[{"role": "user", "content": "Describe Paris."}], response_format=City,
                                  max_tokens=160, temperature=0)
    city = p.choices[0].message.parsed
    check(city is not None and city.name and isinstance(city.landmarks, list), p.choices[0].message)
    # sampling must not break the grammar either
    for seed in (1, 2):
        r = cl.chat.completions.create(model="u", messages=[{"role": "user", "content": "A JSON list of 3 colors under key colors."}],
                                       response_format={"type": "json_schema", "json_schema": {"name": "c", "strict": True, "schema": {
                                           "type": "object", "properties": {"colors": {"type": "array", "items": {"type": "string"}}},
                                           "required": ["colors"], "additionalProperties": False}}},
                                       max_tokens=64, temperature=1.0, seed=seed)
        o = json.loads(r.choices[0].message.content)
        check(list(o.keys()) == ["colors"] and all(isinstance(x, str) for x in o["colors"]), o)
    return f"parsed City({city.name}, {city.climate}, {len(city.landmarks)} landmarks)"


@test
def chat_sampling_controls():
    cl = openai_client()
    r = cl.chat.completions.create(model="u", messages=[{"role": "user", "content": "Write a random short animal name."}], n=3,
                                   temperature=0.9, max_tokens=12, seed=7)
    check(len(r.choices) == 3 and sorted(c.index for c in r.choices) == [0, 1, 2], r.choices)
    a = cl.chat.completions.create(model="u", messages=[{"role": "user", "content": "Invent a word."}], temperature=1.0, seed=42, max_tokens=12)
    b = cl.chat.completions.create(model="u", messages=[{"role": "user", "content": "Invent a word."}], temperature=1.0, seed=42, max_tokens=12)
    check(a.choices[0].message.content == b.choices[0].message.content, "seed is not reproducible")
    r = cl.chat.completions.create(model="u", messages=[{"role": "user", "content": "List the numbers 1, 2, 3, 4, 5, 6 separated by commas."}],
                                   stop=["4"], max_tokens=40, temperature=0)
    check("4" not in r.choices[0].message.content and r.choices[0].finish_reason == "stop", r.choices[0])
    r = cl.chat.completions.create(model="u", messages=[{"role": "user", "content": "Write a long story about the sea."}], max_tokens=8, temperature=0)
    check(r.choices[0].finish_reason == "length" and r.usage.completion_tokens == 8, (r.choices[0].finish_reason, r.usage))
    r = cl.chat.completions.create(model="u", messages=[{"role": "user", "content": "Say: yes"}], logprobs=True, top_logprobs=3, max_tokens=6, temperature=0)
    lp = r.choices[0].logprobs.content
    check(lp and len(lp[0].top_logprobs) == 3 and lp[0].logprob <= 0 and lp[0].top_logprobs[0].logprob >= lp[0].top_logprobs[2].logprob, lp[:1])
    r = cl.chat.completions.create(model="u", messages=[{"role": "user", "content": "Say hi"}], presence_penalty=0.5, frequency_penalty=0.5,
                                   max_tokens=8, temperature=0, extra_body={"top_k": 5, "min_p": 0.05, "repetition_penalty": 1.1})
    check(r.choices[0].message.content, r)


# ------------------------------------------------------------------ OpenAI Responses
@test
def responses_basic_and_events():
    cl = openai_client()
    r = cl.responses.create(model="u", input="Name a primary color. One word.", max_output_tokens=16, temperature=0)
    check(r.status == "completed" and r.output_text.strip(), r)
    check(r.usage.input_tokens > 0 and r.usage.output_tokens > 0 and r.usage.input_tokens_details is not None, r.usage)
    ev = sse("/v1/responses", {"model": "u", "input": [{"role": "user", "content": [{"type": "input_text", "text": "Say: ok"}]}],
                               "instructions": "Be brief.", "max_output_tokens": 16, "temperature": 0, "stream": True})
    types = [d["type"] for _, d in ev]
    check([n for n, _ in ev] == types, "event: line must equal data.type")
    check(types[0] == "response.created" and types[1] == "response.in_progress" and types[-1] == "response.completed", types)
    for t in ("response.output_item.added", "response.content_part.added", "response.output_text.delta", "response.output_text.done",
              "response.content_part.done", "response.output_item.done"):
        check(t in types, f"missing {t}: {types}")
    seqs = [d["sequence_number"] for _, d in ev]
    check(seqs == list(range(len(seqs))), seqs)
    with cl.responses.stream(model="u", input="Count 1 to 3.", max_output_tokens=24, temperature=0) as s:
        for _ in s:
            pass
        fr = s.get_final_response()
    check(fr.output_text and fr.status == "completed", fr)


@test
def responses_previous_and_store():
    cl = openai_client()
    a = cl.responses.create(model="u", input=[{"role": "system", "content": LONG_SYSTEM}, {"role": "user", "content": "My name is Zorblat. Reply: noted."}],
                            max_output_tokens=12, temperature=0)
    b = cl.responses.create(model="u", previous_response_id=a.id, input="What is my name? One word.", max_output_tokens=12, temperature=0)
    check("zorblat" in b.output_text.lower(), b.output_text)
    check(b.previous_response_id == a.id and b.usage.input_tokens_details.cached_tokens > 256, b.usage)
    g = cl.responses.retrieve(b.id)
    check(g.id == b.id and g.output_text == b.output_text, g)
    s, items = http("GET", f"/v1/responses/{b.id}/input_items")
    check(s == 200 and items["object"] == "list" and items["data"], items)
    s, d = http("DELETE", f"/v1/responses/{a.id}")
    check(s == 200 and d["deleted"], d)
    s, e = http("GET", f"/v1/responses/{a.id}")
    check(s == 404 and e["error"]["type"], e)
    s, e = http("POST", "/v1/responses", {"model": "u", "previous_response_id": "resp_nope", "input": "x"})
    check(s == 400 and e["error"]["param"] == "previous_response_id", e)
    return f"cached {b.usage.input_tokens_details.cached_tokens}/{b.usage.input_tokens}"


@test
def responses_function_calls():
    cl = openai_client()
    tool = {"type": "function", "name": "get_weather", "description": "Get the weather for a city",
            "parameters": WEATHER_TOOL["function"]["parameters"], "strict": False}
    r = cl.responses.create(model="u", input="Weather in Madrid? Use the tool.", tools=[tool], max_output_tokens=96, temperature=0)
    fc = [o for o in r.output if o.type == "function_call"]
    check(fc and fc[0].name == "get_weather" and json.loads(fc[0].arguments)["city"], r.output)
    r2 = cl.responses.create(model="u", previous_response_id=r.id, tools=[tool], max_output_tokens=48, temperature=0,
                             input=[{"type": "function_call_output", "call_id": fc[0].call_id, "output": "{\"temp_c\": 29}"}])
    check("29" in r2.output_text, r2.output_text)
    ev = sse("/v1/responses", {"model": "u", "input": "Weather in Lima? Use the tool.", "tools": [tool], "max_output_tokens": 96,
                               "temperature": 0, "stream": True, "tool_choice": "required"})
    types = [d["type"] for _, d in ev]
    check("response.function_call_arguments.delta" in types and "response.function_call_arguments.done" in types, types)
    done = [d for _, d in ev if d["type"] == "response.function_call_arguments.done"][0]
    deltas = "".join(d["delta"] for _, d in ev if d["type"] == "response.function_call_arguments.delta")
    check(deltas == done["arguments"] and json.loads(done["arguments"]), (deltas, done))
    # stateless round trip (the client sends the whole history as items)
    r3 = cl.responses.create(model="u", tools=[tool], max_output_tokens=48, temperature=0, store=False, input=[
        {"role": "user", "content": "Weather in Oslo?"},
        {"type": "function_call", "call_id": "call_x", "name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"},
        {"type": "function_call_output", "call_id": "call_x", "output": "minus 4, snow"}])
    check("4" in r3.output_text or "snow" in r3.output_text.lower(), r3.output_text)


@test
def responses_format_and_reasoning():
    cl = openai_client()
    r = cl.responses.create(model="u", input="Give the capital of Japan.", max_output_tokens=64, temperature=0,
                            text={"format": {"type": "json_schema", "name": "cap", "strict": True,
                                             "schema": {"type": "object", "properties": {"capital": {"type": "string"}},
                                                        "required": ["capital"], "additionalProperties": False}}})
    check("tokyo" in json.loads(r.output_text)["capital"].lower(), r.output_text)
    r = cl.responses.create(model="u", input="What is 9*8? Just the number.", max_output_tokens=300, temperature=0, reasoning={"effort": "low"})
    kinds = [o.type for o in r.output]
    check(kinds[0] == "reasoning" and "72" in r.output_text and r.usage.output_tokens_details.reasoning_tokens > 0, (kinds, r.output_text))


# ------------------------------------------------------------------ Anthropic
@test
def anthropic_basic_and_stream():
    cl = anthropic_client()
    m = cl.messages.create(model="claude-sonnet-4-5", max_tokens=24, extra_body=T0, system="Be brief.",
                           messages=[{"role": "user", "content": "Name a fruit. One word."}])
    check(m.content[0].type == "text" and m.content[0].text.strip() and m.stop_reason == "end_turn" and m.model == "claude-sonnet-4-5", m)
    check(m.usage.input_tokens > 0 and m.usage.output_tokens > 0 and m.usage.cache_read_input_tokens is not None, m.usage)
    with cl.messages.stream(model="x", max_tokens=32, extra_body=T0, messages=[{"role": "user", "content": "Count 1 to 4."}]) as s:
        txt = "".join(s.text_stream)
        fm = s.get_final_message()
    check("3" in txt and fm.content[0].text == txt, (txt, fm))
    ev = sse("/v1/messages", {"model": "x", "max_tokens": 16, "temperature": 0, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
             headers={"anthropic-version": "2023-06-01"})
    names = [n for n, _ in ev]
    check(names[0] == "message_start" and "ping" in names and names[-2] == "message_delta" and names[-1] == "message_stop", names)
    check(all(n == d["type"] for n, d in ev), "event name must equal data.type")


@test
def anthropic_tools():
    cl = anthropic_client()
    tools = [{"name": "get_weather", "description": "Get the weather for a city",
              "input_schema": WEATHER_TOOL["function"]["parameters"]}]
    msgs = [{"role": "user", "content": "Call get_weather for Berlin."}]
    m = cl.messages.create(model="x", max_tokens=128, extra_body=T0, tools=tools, messages=msgs)
    tu = [b for b in m.content if b.type == "tool_use"]
    check(m.stop_reason == "tool_use" and tu and tu[0].id.startswith("toolu_") and "berlin" in tu[0].input["city"].lower(), m)
    msgs += [{"role": "assistant", "content": [b.model_dump() for b in m.content]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu[0].id, "content": "11 C, light rain"}]}]
    m2 = cl.messages.create(model="x", max_tokens=64, extra_body=T0, tools=tools, messages=msgs)
    check(m2.stop_reason == "end_turn" and "11" in m2.content[-1].text, m2)
    with cl.messages.stream(model="x", max_tokens=128, extra_body=T0, tools=tools, tool_choice={"type": "any"},
                            messages=[{"role": "user", "content": "Hello there!"}]) as s:
        for _ in s:
            pass
        fm = s.get_final_message()
    tu = [b for b in fm.content if b.type == "tool_use"]
    check(fm.stop_reason == "tool_use" and tu and isinstance(tu[0].input, dict) and tu[0].input.get("city") is not None, fm)
    m3 = cl.messages.create(model="x", max_tokens=96, extra_body=T0, tools=tools + [{"name": "noop", "description": "Do nothing",
                            "input_schema": {"type": "object", "properties": {}}}], tool_choice={"type": "tool", "name": "noop"},
                            messages=[{"role": "user", "content": "Weather in Rome?"}])
    check([b.name for b in m3.content if b.type == "tool_use"] == ["noop"], m3)


@test
def anthropic_thinking_cache_count():
    cl = anthropic_client()
    m = cl.messages.create(model="x", max_tokens=600, thinking={"type": "adaptive"}, output_config={"effort": "low"},
                           messages=[{"role": "user", "content": "What is 15+27? Reply with the number."}])
    kinds = [b.type for b in m.content]
    check(kinds[0] == "thinking" and m.content[0].thinking and m.content[0].signature and "42" in m.content[-1].text, m)
    with cl.messages.stream(model="x", max_tokens=600, thinking={"type": "enabled", "budget_tokens": 1024},
                            messages=[{"role": "user", "content": "Is 9 odd? yes or no."}]) as s:
        for _ in s:
            pass
        fm = s.get_final_message()
    check(fm.content[0].type == "thinking" and fm.content[-1].type == "text", fm.content)
    system = [{"type": "text", "text": LONG_SYSTEM, "cache_control": {"type": "ephemeral"}}]
    a = cl.messages.create(model="x", max_tokens=8, extra_body=T0, system=system, messages=[{"role": "user", "content": "Rule 3?"}])
    b = cl.messages.create(model="x", max_tokens=8, extra_body=T0, system=system, messages=[{"role": "user", "content": "Rule 9?"}])
    check(b.usage.cache_read_input_tokens > 256, (a.usage, b.usage))
    total_b = b.usage.input_tokens + b.usage.cache_read_input_tokens + b.usage.cache_creation_input_tokens
    ct = cl.messages.count_tokens(model="x", system=system, messages=[{"role": "user", "content": "Rule 9?"}])
    check(ct.input_tokens == total_b, (ct, b.usage))
    m = cl.messages.create(model="x", max_tokens=48, extra_body=T0, stop_sequences=["4"],
                           messages=[{"role": "user", "content": "List 1, 2, 3, 4, 5 separated by commas."}])
    check(m.stop_reason == "stop_sequence" and m.stop_sequence == "4" and "4" not in m.content[0].text, m)
    m = cl.messages.create(model="x", max_tokens=5, extra_body=T0, messages=[{"role": "user", "content": "Write a poem."}])
    check(m.stop_reason == "max_tokens" and m.usage.output_tokens == 5, m)
    # older API: enabled + budget_tokens (budget forcing closes the thinking block)
    m = cl.messages.create(model="x", max_tokens=400, thinking={"type": "enabled", "budget_tokens": 1024},
                           messages=[{"role": "user", "content": "Think step by step about 2+2, then answer."}])
    check(m.content[0].type == "thinking" and m.content[-1].type == "text", m.content)
    m = cl.messages.create(model="x", max_tokens=400, thinking={"type": "adaptive", "display": "omitted"}, output_config={"effort": "low"},
                           messages=[{"role": "user", "content": "What is 3+4?"}])
    check(m.content[0].type == "thinking" and m.content[0].thinking == "" and "7" in m.content[-1].text, m.content)
    m = cl.messages.create(model="x", max_tokens=96, extra_body=T0, output_config={"format": {"type": "json_schema", "schema": {
                           "type": "object", "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
                           "required": ["city", "country"], "additionalProperties": False}}},
                           messages=[{"role": "user", "content": "Where is the Eiffel Tower?"}])
    o = json.loads(m.content[0].text)
    check(set(o) == {"city", "country"}, o)
    m = cl.messages.create(model="x", max_tokens=32, extra_body=T0, messages=[{"role": "user", "content": "Say a greeting."},
                           {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "Another one."},
                           {"role": "system", "content": "From now on answer only in uppercase letters."}])
    txt = m.content[0].text
    check(txt.strip() and txt == txt.upper(), txt)
    return f"cache read {b.usage.cache_read_input_tokens}, created {a.usage.cache_creation_input_tokens}, count {ct.input_tokens}"


# ------------------------------------------------------------------ Undertow and server behaviour
@test
def parallel_endpoint():
    s, r = http("POST", "/v1/parallel", {"prompt": "Name a random country.", "n": 4, "max_tokens": 12, "temperature": 0.8})
    check(s == 200 and len(r["choices"]) == 4 and r["usage"]["prefilled_once"], r)
    ev = sse("/v1/parallel", {"prompt": "Say a word.", "n": 3, "max_tokens": 8, "temperature": 0.8, "stream": True})
    check(ev[-1][1] == "[DONE]" and {d["index"] for _, d in ev[:-1]} == {0, 1, 2}, ev[:3])


@test
def errors_auth_cors():
    s, e = http("POST", "/v1/chat/completions", "{not json")
    check(s == 400 and e["error"]["type"] == "invalid_request_error", e)
    s, e = http("POST", "/v1/chat/completions", {"model": "u"})
    check(s == 400 and e["error"]["param"] == "messages", e)
    s, e = http("POST", "/v1/messages", {"model": "u", "messages": [{"role": "user", "content": "x"}]})
    check(s == 400 and e["type"] == "error" and e["error"]["type"] == "invalid_request_error", e)
    s, e = http("POST", "/v1/nope", {})
    check(s == 404, e)
    s, e = http("GET", "/v1/chat/completions")
    check(s == 405, e)
    s, h, _ = http("OPTIONS", "/v1/chat/completions", raw=True,
                   headers={"Origin": "http://x", "Access-Control-Request-Method": "POST"})
    check(s == 204 and h.get("Access-Control-Allow-Origin") == "*" and "POST" in h.get("Access-Control-Allow-Methods", ""), h)
    s, h, _ = http("GET", "/v1/models", raw=True)
    check(h.get("Access-Control-Allow-Origin") == "*" and h.get("x-request-id"), h)
    if ARGS.api_key:
        key, ARGS.api_key = ARGS.api_key, ""
        try:
            s, e = http("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]})
            check(s == 401 and e["error"]["code"] == "invalid_api_key", e)
            s, e = http("POST", "/v1/messages", {"model": "x", "max_tokens": 4, "messages": [{"role": "user", "content": "x"}]},
                        headers={"x-api-key": "wrong"})
            check(s == 401 and e["error"]["type"] == "authentication_error", e)
            s, e = http("POST", "/v1/messages", {"model": "x", "max_tokens": 4, "messages": [{"role": "user", "content": "x"}]},
                        headers={"x-api-key": key})
            check(s == 200, e)
            s, h = http("GET", "/health")
            check(s == 200, h)
        finally:
            ARGS.api_key = key
        return "401 for missing / wrong keys, x-api-key and Bearer accepted"
    return "auth not tested (server without --api-key)"


def stream_and_maybe_drop(i, drop_after):
    """One streaming client; drop_after > 0: close the socket after that many chunks."""
    u = urllib.parse.urlparse(ARGS.url)
    api = i % 3
    if api == 0:
        path, body = "/v1/chat/completions", {"messages": [{"role": "user", "content": f"Tell me fact number {i} about space."}], "stream": True}
    elif api == 1:
        path, body = "/v1/messages", {"model": "x", "messages": [{"role": "user", "content": f"Tell me fact number {i} about oceans."}], "stream": True}
    else:
        path, body = "/v1/responses", {"model": "u", "input": f"Tell me fact number {i} about mountains.", "stream": True}
    body.update({"max_tokens": 48, "max_output_tokens": 48, "temperature": 0.7, "seed": i})
    if api == 2:
        body.pop("max_tokens")
    else:
        body.pop("max_output_tokens")
    s = socket.create_connection((u.hostname, u.port), timeout=120)
    data = json.dumps(body).encode()
    auth = f"Authorization: Bearer {ARGS.api_key}\r\n" if ARGS.api_key else ""
    s.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n{auth}Content-Length: {len(data)}\r\n\r\n".encode() + data)
    buf, chunks, t0 = b"", 0, time.time()
    while True:
        b = s.recv(65536)
        if not b:
            break
        buf += b
        chunks = buf.count(b"\n\n")
        if drop_after and chunks >= drop_after:
            s.close()
            return ("dropped", chunks, time.time() - t0)
    s.close()
    ok = b"[DONE]" in buf or b"message_stop" in buf or b"response.completed" in buf
    return ("ok" if ok else "bad", chunks, time.time() - t0)


@test
def concurrency_with_drops():
    _, m0 = http("GET", "/v1/metrics")
    with cf.ThreadPoolExecutor(10) as ex:
        futs = [ex.submit(stream_and_maybe_drop, i, 6 if i in (2, 5, 8) else 0) for i in range(10)]
        res = [f.result() for f in futs]
    bad = [r for r in res if r[0] == "bad"]
    check(not bad and sum(r[0] == "dropped" for r in res) == 3, res)
    for _ in range(40):   # every slot must be free again
        _, m = http("GET", "/v1/metrics")
        if m["active_slots"] == 0 and m["queued"] == 0:
            break
        time.sleep(0.25)
    check(m["active_slots"] == 0 and m["cancelled"] >= m0["cancelled"] + 3, m)
    return f"7 complete, 3 dropped and cancelled; {max(r[2] for r in res):.1f}s wall"


@test
def queue_limit_429():
    if not ARGS.queue_test:
        return "skipped (run the server with --max-queue 4 and pass --queue-test)"
    def one(i):
        return http("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": f"Write story {i}."}], "max_tokens": 24, "temperature": 0})
    with cf.ThreadPoolExecutor(40) as ex:
        res = list(ex.map(one, range(40)))
    codes = [s for s, _ in res]
    r429 = [e for s, e in res if s == 429]
    _, h = http("GET", "/health")
    check(codes.count(200) >= 10 and r429 and r429[0]["error"]["code"] == "rate_limit_exceeded", codes)
    return f"{codes.count(200)} served, {len(r429)} rejected with 429"


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8197")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--reference", default="", help="directory with encoding_qwen4.py (prompt parity)")
    ap.add_argument("--queue-test", action="store_true")
    ap.add_argument("--only", default="")
    ARGS = ap.parse_args()
    fails = 0
    t_all = time.time()
    for fn in RESULTS:
        if ARGS.only and ARGS.only not in fn.__name__:
            continue
        t0 = time.time()
        try:
            note = fn()
            print(f"PASS {fn.__name__:32s} {time.time() - t0:5.1f}s  {note or ''}", flush=True)
        except Exception as e:
            fails += 1
            print(f"FAIL {fn.__name__:32s} {time.time() - t0:5.1f}s  {type(e).__name__}: {str(e)[:600]}", flush=True)
            if not isinstance(e, AssertionError):
                traceback.print_exc()
    n = sum(1 for fn in RESULTS if not ARGS.only or ARGS.only in fn.__name__)
    print(f"\n{n - fails}/{n} passed in {time.time() - t_all:.1f}s")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
