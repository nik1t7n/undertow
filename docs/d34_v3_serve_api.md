# D34. V3 Serve API: OpenAI Chat, OpenAI Responses and Anthropic Messages on `undertow_serve`

Status: implemented on `feat/v3-serve-api`, verified on the Studio against `qwen4-turbo.q4mob` (cache 8192, 10 slots,
ctx 8192). Builds on D30 (multi-slot batched decode) and D31 (prefix store, forks, elastic slots, MTP governor, HTTP
server).

## Problem

D31 shipped a native multi-slot server, but it only spoke a thin slice of the APIs: plain chat text, no tools, no
reasoning split, no structured output, no Responses API, a partial Anthropic surface, no auth and no queue limit. Real
harnesses (Claude Code, Codex, the OpenAI and Anthropic SDKs, Cursor, OpenClaw, Clust, swarms of subagents) call tools,
stream reasoning, send `previous_response_id` and `cache_control`, and parse every field with strict typed clients. Any
gap means a shim in front of the server. The goal of D34 is 1-to-1 wire compatibility so those clients connect directly.

## What was built

The server is split into one handler file and three header-only libraries, so the protocol logic can be unit tested
without a model:

| File | Role |
|---|---|
| `tools/serve/json.h` | Ordered JSON value, parser (depth 512, surrogate pairs, invalid UTF-8 to U+FFFD) and two writers (compact, and Python `json.dumps` style used inside prompts so the rendered tokens match the reference encoder). |
| `tools/serve/json_grammar.h` | JSON Schema to grammar compiler and a byte-level pushdown matcher used for constrained decoding. |
| `tools/serve/qwen_protocol.h` | Qwen4 chat renderer (prompt side) and incremental token-level output parser (reasoning / content / tool calls). |
| `tools/undertow_serve.mm` | Engine pipeline, sampling, HTTP layer and the three API front ends. |
| `tools/test_serve_unit.cpp` | 41 model-free unit tests for the three headers. |
| `tools/test_serve_api.py` | End-to-end suite against a live server with the official `openai` and `anthropic` clients. |

The only engine change is one read-only helper, `prefix_store_covered(ids)`, which reports how many prompt tokens the
prefix store already holds. It feeds `cache_creation_input_tokens` without touching the decode path, so merge risk with
the parallel engine work is minimal.

### Prompt side: one renderer for all three APIs

All three front ends convert their request into one `Conversation` (messages with text parts, reasoning, tool calls and
tool results, plus tool definitions and a reasoning effort) and render it through a single `Renderer` that follows
`encoding_qwen4.py` from the model directory exactly:

- the `Reasoning effort is set to <off|low|high|xhigh>.` system turn always comes first, tool definitions are appended
  to it;
- tool calls are rendered in Qwen4 XML (`<tool_call>` / `<function=NAME>` / `<parameter=K>`), tool results as
  `<|im_start|>tool` turns, consecutive tool results are reordered as the reference does;
- assistant history is `<think>{reasoning}</think>{content}` plus calls; the generation prompt opens `<think>` and closes
  it immediately when effort is `off`;
- client text is tokenized as data, so a client cannot inject control tokens by writing `<|im_start|>` in a message.

Parity is checked token by token against the reference encoder (`prompt_parity_reference`, 5 conversations including
tools, tool results, reasoning history and multi-part content): all identical.

Effort mapping: OpenAI `reasoning_effort` / Responses `reasoning.effort` none and minimal map to off, low to low, medium
and high to high, xhigh and max to xhigh. `chat_template_kwargs.enable_thinking` and Anthropic `thinking` /
`output_config.effort` go through the same `THINKING_MAPPING` table as the reference. The server default is
`--reasoning-default off`, because harnesses that do not ask for thinking should not pay for it.

### Output side: one incremental parser

`OutputParser` consumes tokens as they are decoded and emits typed events (reasoning text, content text, tool start,
tool argument delta, tool end). It works on control token ids, not on text matching, so raw `<think>` or `<tool_call>`
tags never leak into content. Tool arguments are converted from XML parameters to JSON on the fly and streamed as
argument deltas; string parameters are streamed raw with a small holdback for the closing `</parameter>`. A Hermes style
JSON body inside `<tool_call>` is accepted as a fallback. Leading and trailing whitespace around reasoning and content is
trimmed the same way the reference template strips it in history, so a replayed conversation renders identically.

### Constrained decoding

`response_format` json_object / json_schema (Chat), `text.format` (Responses) and `output_config.format` (Anthropic)
compile to a grammar. At each step the sampler takes candidates in probability order and feeds each token's bytes to a
copy of the matcher; the first accepted token wins (greedy) or the sample is drawn from the accepted set. End of turn is
allowed only when the JSON value is complete, and generation stops as soon as the value closes. The result always
parses, and `client.beta.chat.completions.parse` with a pydantic model succeeds.

Supported schema features: type and type lists, properties, required, additionalProperties (false when properties are
listed), items, minItems, maxItems, enum, const, anyOf, oneOf, a single allOf, nullable, local `$ref`. Not enforced:
string `pattern` and `format`, numeric ranges, `uniqueItems`. These still produce valid JSON of the right shape.

`tool_choice` required and named are implemented with forced tokens: the server injects `<tool_call>` and
`<function=NAME` before the model continues, so the call is guaranteed. `tool_choice: none` masks the tool-call token.

### Sampling

Exact top-k / top-p / min-p / temperature sampling with seed, presence, frequency and repetition penalties, logit bias
and logprobs / top_logprobs. When none of these is needed (greedy, no grammar, no forced tool) the request uses the D31
MTP speculative fast path; otherwise it decodes on the batched logits path. Default sampling when a request sends none is
the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), switchable with `--default-sampling
greedy`. Anthropic's current SDKs no longer send sampling parameters; the server still accepts them in the body.

### API surface

| API | Endpoints | Highlights |
|---|---|---|
| OpenAI Chat | `POST /v1/chat/completions` | tools, tool_choice auto/none/required/named, parallel_tool_calls, role tool and assistant tool_calls, reasoning_content (and `reasoning`) in body and SSE, response_format, stream_options.include_usage, prompt_tokens_details.cached_tokens, n via fork, stop, max_tokens / max_completion_tokens, logprobs |
| OpenAI Responses | `POST /v1/responses`, `GET` / `DELETE /v1/responses/{id}`, `GET /v1/responses/{id}/input_items` | string or item input (message, function_call, function_call_output, reasoning), instructions, previous_response_id over the prefix store, tools (function and custom), tool_choice, reasoning, text.format, store (1024 newest kept), max_output_tokens, full SSE item event sequence, usage.input_tokens_details.cached_tokens |
| Anthropic Messages | `POST /v1/messages`, `POST /v1/messages/count_tokens` | system string or blocks, cache_control (block and top level), text / thinking / tool_use / tool_result blocks, mid-conversation system messages, tools, tool_choice auto/any/tool/none, thinking adaptive / enabled with budget / disabled / between_tools, display omitted, output_config effort and format, exact SSE events, stop_reason incl. model_context_window_exceeded, cache_read / cache_creation tokens with the cache_creation breakdown |
| Service | `/health`, `/v1/models[/id]`, `/v1/metrics` and `/metrics` (JSON or Prometheus), `/v1/parallel`, `/tokenize`, `/detokenize` | `/v1/models` answers in Anthropic format when an `anthropic-version` header is present |

Thinking blocks carry the signature `undertow-local`; a replayed thinking block is put back into history as reasoning.
Images are accepted as content parts but rendered as a text placeholder (the model is text only).

### Production layer

- `--api-key KEY` (or `UNDERTOW_API_KEY`): accepts `Authorization: Bearer` and `x-api-key`; `/health` stays open.
- Errors in the caller's format: OpenAI `{"error": {message, type, param, code}}`, Anthropic `{"type": "error", "error":
  {type, message}}`, for 400 / 401 / 404 / 405 / 429 / 503.
- CORS: `OPTIONS` answers 204 with permissive headers; every response carries `x-request-id` and `request-id`.
- `--max-queue N` (default 256): a request is rejected with 429 when in-flight branches plus its `n` exceed slots plus N.
- Clean drain on SIGTERM / SIGINT: the listener closes, running streams finish (bounded by `--drain-timeout`, default
  60 s), then the process exits.
- TCP_NODELAY on every socket; a dropped client cancels its slot at once; idle keep-alive connections close after 10 s.

## Alternatives considered

- **Proxy in Python (LiteLLM style) in front of the old server.** Rejected: it adds a hop and a second process, cannot
  constrain decoding or force tool tokens, and cannot see the prefix store for cached-token accounting.
- **Text-level tag parsing of output.** Rejected for token-level parsing on control ids: text matching leaks partial tags
  in streams and is fooled by the model writing the tag text inside content.
- **Grammar via a regex or a full llguidance / xgrammar port.** Rejected for now: a byte-level pushdown matcher over a
  compiled schema covers what harnesses send, is about 470 lines with no dependency, and is copied per candidate cheaply.
  A token-trie mask would be faster for large vocab scans and is on the later list.
- **Prompt rendering with a Jinja engine.** Rejected: the reference for Qwen4 is a Python encoder, not a Jinja template,
  and a direct port is easier to verify token by token.

## Verification

All runs on the Studio, server at cache 8192, slots 10, ctx 8192, model `qwen4-turbo.q4mob`.

| Check | Result |
|---|---|
| Unit tests (`test_serve_unit.cpp`) | 41 / 41 pass |
| E2E suite (`test_serve_api.py`, official clients openai 2.x and anthropic 2.20) | 22 / 22 pass in 44 s (the queue test runs in its own pass with `--max-queue 4 --queue-test`) |
| Prompt parity with the reference encoder | 5 / 5 conversations identical |
| Cached tokens, second turn | Chat 1280 / 1375, Responses 1280 / 1403, Anthropic cache read 1280 |
| `count_tokens` vs usage total | equal (1372) |
| 10 parallel clients, 3 dropped mid-stream | 7 complete, 3 cancelled at once, 6.0 s wall |
| Queue limit (`--max-queue 4`, 40 requests) | 14 served (10 slots + 4 queued), 26 rejected with 429 |
| SIGTERM during a stream | stream ends with finish_reason and `[DONE]`, new connections refused, process exits with 0 left |
| `tools/test_gqa_moe.py` | 18 / 18 PASS (3 synthetic architectures, multi-slot, prefix store, fork) |
| `app/bridge/undertow_bridge.mm` and `engine/q4mob_engine.mm` `-fsyntax-only` | clean |

Run it yourself on a machine that may load the model:

```
make out/undertow_serve
./out/undertow_serve MODEL.q4mob --port 8197 --cache 8192 --slots 10 --api-key test-key
python3 tools/test_serve_api.py --url http://127.0.0.1:8197 --api-key test-key --reference MODEL_DIR
xcrun clang++ -std=c++20 -O1 -Itools tools/test_serve_unit.cpp -o /tmp/tsu && /tmp/tsu
```

## Known limits

- The thinking budget (Anthropic `budget_tokens`) is enforced by forcing `</think>`; on the MTP speculative path it may
  overshoot by up to 7 tokens because a speculative step commits several tokens at once.
- Grammar does not enforce string `pattern` / `format`, numeric bounds or `uniqueItems`.
- Tool arguments are not grammar constrained (the model's XML is converted to JSON; a malformed call is returned as the
  best-effort parse).
- Images are text placeholders; there is no `/v1/completions` and no embeddings endpoint.

## Later

- `/v1/completions` (legacy) for older clients.
- Strict tool-argument grammar from the tool's JSON schema.
- Token-trie grammar mask instead of per-candidate byte feeding.
- Responses `include` options (logprobs, encrypted reasoning) and `background` mode.
- Remote server mode in the SwiftUI app (`app/Sources/`): not done in this change to keep the app untouched while other
  sessions work on it.
