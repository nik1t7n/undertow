// undertow_serve (D31, D34): native HTTP server over the q4mob multi-slot engine.
// usage: undertow_serve BUNDLE [--metal PATH] [--host 127.0.0.1] [--port 8088] [--slots 10] [--ctx 8192]
//                       [--cache SLOTS] [--no-mtp] [--spec-max-b N] [--prefix-store MIB] [--prefill-budget T]
//                       [--model NAME] [--api-key KEY] [--max-queue N] [--reasoning-default off|low|high|xhigh]
//                       [--default-sampling model|greedy] [--drain-timeout S] [--quiet]
// Endpoints (D34, see docs/d34_v3_serve_api.md):
//   OpenAI     POST /v1/chat/completions, POST /v1/responses, GET|DELETE /v1/responses/{id},
//              GET /v1/responses/{id}/input_items, GET /v1/models[/{id}]
//   Anthropic  POST /v1/messages, POST /v1/messages/count_tokens
//   Undertow   POST /v1/parallel (one prefill, K forked branches), POST /tokenize, POST /detokenize,
//              GET /health, GET /v1/metrics (JSON; ?format=prometheus), GET /metrics (Prometheus)
//
// One engine thread owns the model and runs every slot. Each iteration it prefills one piece (prefill-budget
// tokens) of the waiting request with the shortest prompt, restoring a shared prefix from the prefix store when
// one matches, then decodes all live slots together in one batched forward, so a long prompt never stalls the
// streams already running. While a single plain greedy request is alone (spec-max-b), it decodes with MTP drafts
// instead (exact greedy, more tokens per expert read). Every generated token goes through the Qwen4 output
// parser (reasoning / answer / tool calls) on the engine thread; requests that need the logits (sampling,
// penalties, logprobs, JSON grammar, tool_choice) choose their tokens from the logits row of the batched step.
// Client threads parse HTTP, render the conversation, wait on their request's event queue and write the reply
// in the protocol of the endpoint; a dropped client cancels its slots at once.
#import <Foundation/Foundation.h>
#include "q4mob_engine.h"
#include "q4mob_tokenizer.h"
#include "serve/json.h"
#include "serve/json_grammar.h"
#include "serve/qwen_protocol.h"
#include <algorithm>
#include <array>
#include <arpa/inet.h>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <numeric>
#include <poll.h>
#include <random>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using sj::Value;
static double now_s() { return CFAbsoluteTimeGetCurrent(); }

// ------------------------------------------------------------------ events and requests
struct TokLP { int32_t id; float logprob; };
struct LPEntry { int32_t id = -1; float logprob = 0; std::vector<TokLP> top; };

struct Event {
    enum Kind : uint8_t { Start, Text, Reason, ToolStart, ToolArgs, ToolEnd, Fin, Done };
    Kind kind = Text;
    int index = 0;                 // branch
    std::string text;              // Text / Reason / ToolArgs
    int tool = -1;                 // tool events: index of the call in the branch's reply
    std::string id, name;          // ToolStart
    std::string reason, stop_seq;  // Fin
    std::vector<LPEntry> lps;      // Text: logprobs of the tokens behind it
};

enum ToolMode { TOOL_AUTO, TOOL_NONE, TOOL_REQUIRED };

struct Branch {
    int slot = -1;
    int32_t cur = -1;                       // last generated token, not yet fed to the model
    std::array<int32_t, 7> drafts{};
    int nd = 0;
    int gen = 0, reasoning_tokens = 0;
    bool done = false;
    std::string reason, stop_seq;
    std::mt19937_64 rng;
    proto::OutputParser parser;
    sj::JsonMatcher matcher;                // active JSON grammar (answer text only)
    std::deque<int32_t> forced;             // tokens the next steps must emit
    std::unordered_map<int32_t, int> counts;   // generated token counts (penalties)
    std::string cacc, racc;                 // answer / reasoning text after the parser
    size_t csent = 0, rsent = 0;
    bool content_begun = false;             // the answer phase started (grammar / forced tool call set up)
};

struct Request {
    enum Api { Chat, Responses, Messages, Parallel } api = Chat;
    std::string id, model;
    std::vector<int32_t> prompt;
    // sampling
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 0;
    float presence = 0, frequency = 0, repetition = 1;
    std::vector<std::pair<int32_t, float>> logit_bias;
    int max_tokens = 256, n = 1;
    uint64_t seed = 0;
    int logprobs = -1;                      // -1 off, else number of top alternatives
    std::vector<std::string> stops;
    bool stream = false, include_usage = false, hinted = false;
    // protocol
    std::string effort = "off";
    int think_budget = -1;
    ToolMode tool_mode = TOOL_AUTO;
    std::string forced_tool;
    bool parallel_tools = true, hide_reasoning = false;
    std::string id_prefix = "call_";
    std::shared_ptr<proto::ToolIndex> tools;
    std::shared_ptr<sj::JsonGrammar> grammar;
    // engine state
    std::vector<Branch> br;
    int cached_tokens = 0, cache_created = 0;
    double t_arrive = 0, t_first = 0, t_done = 0;
    std::atomic<bool> cancelled{false};
    std::mutex m;
    std::condition_variable cv;
    std::deque<Event> evs;
    bool finished = false;

    bool needs_logits() const {
        return temperature > 0.0f || presence != 0 || frequency != 0 || repetition != 1 || !logit_bias.empty() ||
               logprobs >= 0 || grammar || tool_mode != TOOL_AUTO;
    }
    bool modifies_logits() const {
        return presence != 0 || frequency != 0 || repetition != 1 || !logit_bias.empty() || tool_mode == TOOL_NONE;
    }
    void push(Event e) {
        { std::lock_guard<std::mutex> lk(m); if (e.kind == Event::Done) finished = true; evs.push_back(std::move(e)); }
        cv.notify_all();
    }
};
using ReqPtr = std::shared_ptr<Request>;

// ------------------------------------------------------------------ metrics
struct Metrics {
    std::mutex m;
    long requests = 0, completed = 0, cancelled = 0, tokens_out = 0, prompt_tokens = 0, cached_tokens = 0;
    long rows_steps = 0, spec_steps = 0, prefills = 0, forks = 0, rejected = 0, errors = 0, tool_calls = 0;
    std::map<std::string, long> by_api;
    double ttft_sum = 0, prefill_s = 0, decode_s = 0;
    int active = 0, queued = 0;
    double fp_gib = 0, store_mib = 0, slots_mib = 0;
    int store_entries = 0, store_hits = 0;
    std::deque<std::pair<double, int>> window;   // (time, tokens) for the recent aggregate rate
    double t0 = now_s();
};
static Metrics g_metrics;

// ------------------------------------------------------------------ server state
struct Server {
    q4mob::Engine eng;
    q4mob::Tokenizer tok;
    proto::Renderer render;
    proto::Specials sp;
    std::vector<uint8_t> special_mask;      // control tokens and ids the tokenizer does not know
    std::string model_name = "undertow";
    int slots = 10, ctx = 8192, spec_max_b = 1, prefill_budget = 128, max_queue = 256;
    bool spec_on = true, quiet = false;
    std::string api_key, reasoning_default = "off";
    float def_temperature = 0, def_top_p = 1;
    int def_top_k = 0;
    double drain_timeout = 60;
    std::mutex qm;
    std::condition_variable qcv;
    std::deque<ReqPtr> pending;
    std::vector<ReqPtr> active;
    std::vector<ReqPtr> waiting;      // taken from `pending` by the engine thread, not started yet
    ReqPtr job;                       // request whose prompt is being prefilled piece by piece
    std::vector<int> free_slots;
};
static Server* S = nullptr;
static std::atomic<int> g_queued{0};      // submitted, not started yet
static std::atomic<int> g_inflight{0};    // branches submitted and not finished (busy slots + waiting)
static std::atomic<int> g_open{0};        // connections being served
static std::atomic<bool> g_draining{false};

static std::string rand_id(const char* pre, int len = 24) {
    static std::mutex mu;
    static std::mt19937_64 rng(std::random_device{}() ^ uint64_t(now_s() * 1e6));
    static const char* A = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string s(pre);
    std::lock_guard<std::mutex> lk(mu);
    for (int i = 0; i < len; ++i) s.push_back(A[rng() % 62]);
    return s;
}

// ------------------------------------------------------------------ sampling
// Exact temperature / top-k / top-p / min-p sampling. The nucleus is searched among the 4096 most likely tokens
// first; only if they do not reach top_p does the full vocabulary get sorted, so the result is exact.
static int32_t sample(const float* lg, int V, float temp, float top_p, int top_k, float min_p, std::mt19937_64& rng) {
    float mx = lg[0];
    for (int i = 1; i < V; ++i) mx = std::max(mx, lg[i]);
    const float inv_t = 1.0f / std::max(temp, 1e-5f);
    thread_local std::vector<int32_t> idx;
    idx.resize(size_t(V));
    std::iota(idx.begin(), idx.end(), 0);
    auto by_logit = [&](int32_t a, int32_t b) { return lg[a] > lg[b]; };
    const int K = (top_k > 0) ? std::min(top_k, V) : V;
    double z = 0;
    for (int i = 0; i < V; ++i) z += std::exp(double((lg[i] - mx) * inv_t));
    auto pick = [&](int M) -> int32_t {
        std::vector<double> p(static_cast<size_t>(M));
        double cum = 0, kept = 0;
        int cut = M;
        const double floor_p = min_p > 0 ? double(min_p) * std::exp(double((lg[idx[0]] - mx) * inv_t)) / z : 0.0;
        for (int i = 0; i < M; ++i) {
            p[size_t(i)] = std::exp(double((lg[idx[size_t(i)]] - mx) * inv_t)) / z;
            if (i > 0 && p[size_t(i)] < floor_p) { cut = i; break; }
            cum += p[size_t(i)];
            if (top_p < 1.0f && cum >= top_p) { cut = i + 1; break; }
        }
        if (top_p < 1.0f && cut == M && cum < top_p && M < K) return -1;   // nucleus not inside the candidates
        for (int i = 0; i < cut; ++i) kept += p[size_t(i)];
        std::uniform_real_distribution<double> u(0.0, kept);
        double r = u(rng), a = 0;
        for (int i = 0; i < cut; ++i) { a += p[size_t(i)]; if (r <= a) return idx[size_t(i)]; }
        return idx[size_t(cut - 1)];
    };
    const int M0 = std::min(K, 4096);
    std::partial_sort(idx.begin(), idx.begin() + M0, idx.end(), by_logit);
    int32_t t = pick(M0);
    if (t >= 0) return t;
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), by_logit);
    return pick(K);
}

// Constrained choice: only tokens `allowed` accepts. Candidates are taken in logit order (widening until one is
// allowed); sampling renormalizes temperature / top-k / top-p / min-p over the allowed candidates found among the
// top 512+ tokens. Returns -1 when no token at all is allowed.
static int32_t pick_allowed(const float* lg, int V, float temp, float top_p, int top_k, float min_p, std::mt19937_64& rng,
                            const std::function<bool(int32_t)>& allowed) {
    thread_local std::vector<int32_t> idx;
    idx.resize(size_t(V));
    std::iota(idx.begin(), idx.end(), 0);
    auto by_logit = [&](int32_t a, int32_t b) { return lg[a] > lg[b]; };
    const bool greedy = temp <= 0.0f;
    std::vector<int32_t> cand;
    int done = 0, M = std::min(V, greedy ? 64 : 512);
    for (;;) {
        std::partial_sort(idx.begin() + done, idx.begin() + M, idx.end(), by_logit);
        for (int i = done; i < M; ++i) {
            if (!std::isfinite(lg[idx[size_t(i)]])) continue;
            if (allowed(idx[size_t(i)])) { cand.push_back(idx[size_t(i)]); if (greedy) return cand[0]; }
        }
        done = M;
        if (!cand.empty() || M >= V) break;
        M = std::min(V, M * 16);
    }
    if (cand.empty()) return -1;
    if (top_k > 0 && int(cand.size()) > top_k) cand.resize(size_t(top_k));
    const float inv_t = 1.0f / std::max(temp, 1e-5f);
    const float mx = lg[cand[0]];
    std::vector<double> p(cand.size());
    double z = 0;
    for (size_t i = 0; i < cand.size(); ++i) { p[i] = std::exp(double((lg[cand[i]] - mx) * inv_t)); z += p[i]; }
    size_t cut = cand.size();
    double cum = 0;
    for (size_t i = 0; i < cand.size(); ++i) {
        p[i] /= z;
        if (i > 0 && min_p > 0 && p[i] < double(min_p) * p[0]) { cut = i; break; }
        cum += p[i];
        if (top_p < 1.0f && cum >= top_p) { cut = i + 1; break; }
    }
    double kept = 0;
    for (size_t i = 0; i < cut; ++i) kept += p[i];
    std::uniform_real_distribution<double> u(0.0, kept);
    double r = u(rng), a = 0;
    for (size_t i = 0; i < cut; ++i) { a += p[i]; if (r <= a) return cand[i]; }
    return cand[cut - 1];
}

static void fill_logprobs(const float* lg, int V, int32_t chosen, int top, LPEntry& e) {
    float mx = lg[0];
    for (int i = 1; i < V; ++i) mx = std::max(mx, lg[i]);
    double z = 0;
    for (int i = 0; i < V; ++i) z += std::exp(double(lg[i] - mx));
    const float lse = mx + float(std::log(z));
    e.id = chosen;
    e.logprob = (chosen >= 0 && chosen < V) ? lg[chosen] - lse : -9999.0f;
    e.top.clear();
    if (top > 0) {
        thread_local std::vector<int32_t> idx;
        idx.resize(size_t(V));
        std::iota(idx.begin(), idx.end(), 0);
        const int k = std::min(top, V);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) { return lg[a] > lg[b]; });
        for (int i = 0; i < k; ++i) e.top.push_back({idx[size_t(i)], lg[idx[size_t(i)]] - lse});
    }
}

// ------------------------------------------------------------------ engine thread: token pipeline
static bool is_end(int32_t t) { return t == S->sp.eos || (S->sp.im_end >= 0 && t == S->sp.im_end); }
static std::string token_text(int32_t t) {
    if (t < 0 || t >= int32_t(S->special_mask.size()) || S->special_mask[size_t(t)]) return "";
    return S->tok.decode_token(t);
}

// Picks the next token of a branch from a logits row (greedy_tok: the GPU argmax of that row).
static int32_t choose_token(Request& r, Branch& b, const float* lg, int32_t greedy_tok, LPEntry* lp) {
    const int V = S->eng.vocab_size();
    int32_t t = -1;
    if (!b.forced.empty()) {
        t = b.forced.front();
        b.forced.pop_front();
    } else if (!r.needs_logits()) {
        return greedy_tok;
    } else {
        const float* use = lg;
        thread_local std::vector<float> buf;
        if (r.modifies_logits()) {
            buf.assign(lg, lg + V);
            for (auto& [tok, c] : b.counts) {
                if (tok < 0 || tok >= V) continue;
                float& x = buf[size_t(tok)];
                if (r.repetition != 1) x = x > 0 ? x / r.repetition : x * r.repetition;
                x -= r.frequency * float(c) + (c > 0 ? r.presence : 0.0f);
            }
            for (auto& [tok, bias] : r.logit_bias) if (tok >= 0 && tok < V) buf[size_t(tok)] += bias;
            if (r.tool_mode == TOOL_NONE && S->sp.tool_open >= 0) buf[size_t(S->sp.tool_open)] = -INFINITY;
            use = buf.data();
        }
        const bool constrained = b.matcher.valid() && b.parser.mode() == proto::OutputParser::Content;
        if (constrained) {
            auto allowed = [&](int32_t x) {
                if (is_end(x)) return b.matcher.can_end();
                if (x < 0 || x >= int32_t(S->special_mask.size()) || S->special_mask[size_t(x)]) return false;
                const std::string bytes = S->tok.decode_token(x);
                return !bytes.empty() && b.matcher.accepts(bytes);
            };
            t = pick_allowed(use, V, r.temperature, r.top_p, r.top_k, r.min_p, b.rng, allowed);
            if (t < 0) t = S->sp.im_end >= 0 ? S->sp.im_end : S->sp.eos;
        } else if (r.temperature > 0.0f) {
            t = sample(use, V, r.temperature, r.top_p, r.top_k, r.min_p, b.rng);
        } else if (use == lg) {
            t = greedy_tok;
        } else {
            t = int32_t(std::max_element(use, use + V) - use);
        }
    }
    if (lp && r.logprobs >= 0 && b.parser.mode() == proto::OutputParser::Content) fill_logprobs(lg, V, t, r.logprobs, *lp);
    else if (lp) lp->id = -1;
    return t;
}

static void push_text(Request& r, int bi, const std::string& text, std::vector<LPEntry>* lps, bool* stop_hit) {
    Branch& b = r.br[size_t(bi)];
    b.cacc += text;
    size_t safe = b.cacc.size();
    for (auto& st : r.stops) {
        if (st.empty()) continue;
        size_t from = b.csent > st.size() ? b.csent - st.size() : 0;
        size_t at = b.cacc.find(st, from);
        if (at != std::string::npos) {
            if (at > b.csent) {
                Event e; e.kind = Event::Text; e.index = bi; e.text = b.cacc.substr(b.csent, at - b.csent);
                if (lps) e.lps = std::move(*lps);
                r.push(std::move(e));
            }
            b.csent = b.cacc.size();
            b.stop_seq = st;
            *stop_hit = true;
            return;
        }
        for (size_t k = std::min(st.size() - 1, b.cacc.size()); k > 0; --k)
            if (b.cacc.compare(b.cacc.size() - k, k, st, 0, k) == 0) { safe = std::min(safe, b.cacc.size() - k); break; }
    }
    safe = proto::utf8_safe_end(b.cacc, safe);
    if (safe > b.csent || (lps && !lps->empty())) {
        Event e; e.kind = Event::Text; e.index = bi;
        if (safe > b.csent) { e.text = b.cacc.substr(b.csent, safe - b.csent); b.csent = safe; }
        if (lps) e.lps = std::move(*lps);
        r.push(std::move(e));
    }
}

static void finish_branch(Request& r, int bi, const std::string& reason);

// Routes parser output into the request's event queue. Returns false when the branch must stop now.
static bool route(Request& r, int bi, std::vector<proto::OutEvent>& evs, std::vector<LPEntry>* lps, std::string& stop_reason) {
    Branch& b = r.br[size_t(bi)];
    for (auto& ev : evs) {
        switch (ev.k) {
            case proto::OutEvent::Reasoning: {
                b.racc += ev.text;
                size_t safe = proto::utf8_safe_end(b.racc, b.racc.size());
                if (safe > b.rsent) {
                    Event e; e.kind = Event::Reason; e.index = bi; e.text = b.racc.substr(b.rsent, safe - b.rsent);
                    b.rsent = safe;
                    r.push(std::move(e));
                }
                break;
            }
            case proto::OutEvent::Content: {
                bool hit = false;
                push_text(r, bi, ev.text, lps, &hit);
                lps = nullptr;
                if (hit) { stop_reason = "stop_seq"; return false; }
                break;
            }
            case proto::OutEvent::ToolStart: {
                Event e; e.kind = Event::ToolStart; e.index = bi; e.tool = ev.tool; e.id = ev.id; e.name = ev.name;
                r.push(std::move(e));
                break;
            }
            case proto::OutEvent::ToolArgs: {
                Event e; e.kind = Event::ToolArgs; e.index = bi; e.tool = ev.tool; e.text = ev.text;
                r.push(std::move(e));
                break;
            }
            case proto::OutEvent::ToolEnd: {
                Event e; e.kind = Event::ToolEnd; e.index = bi; e.tool = ev.tool;
                r.push(std::move(e));
                { std::lock_guard<std::mutex> lk(g_metrics.m); g_metrics.tool_calls++; }
                if (!r.parallel_tools) { stop_reason = "stop"; return false; }
                break;
            }
        }
    }
    if (lps && !lps->empty()) { bool hit = false; push_text(r, bi, "", lps, &hit); }
    return true;
}

static void finish_branch(Request& r, int bi, const std::string& reason) {
    Branch& b = r.br[size_t(bi)];
    if (b.done) return;
    b.done = true;
    std::vector<proto::OutEvent> evs;
    b.parser.finish(evs);
    std::string ignore;
    if (reason != "stop_seq") route(r, bi, evs, nullptr, ignore);
    if (b.rsent < b.racc.size()) {
        Event e; e.kind = Event::Reason; e.index = bi; e.text = b.racc.substr(b.rsent); b.rsent = b.racc.size();
        r.push(std::move(e));
    }
    if (reason != "stop_seq" && b.csent < b.cacc.size()) {
        Event e; e.kind = Event::Text; e.index = bi; e.text = b.cacc.substr(b.csent); b.csent = b.cacc.size();
        r.push(std::move(e));
    }
    b.reason = (reason == "stop" && b.parser.calls() > 0) ? "tool_calls" : reason;
    if (b.slot >= 0) { S->eng.slot_release(b.slot); S->free_slots.push_back(b.slot); b.slot = -1; }
    Event e; e.kind = Event::Fin; e.index = bi; e.reason = b.reason; e.stop_seq = b.stop_seq;
    r.push(std::move(e));
    bool all = true;
    for (auto& x : r.br) all = all && x.done;
    if (all) {
        r.t_done = now_s();
        g_inflight -= r.n;
        Event f; f.kind = Event::Done; f.index = -1;
        r.push(std::move(f));
        std::lock_guard<std::mutex> lk(g_metrics.m);
        if (r.cancelled) g_metrics.cancelled++; else g_metrics.completed++;
    }
}

// The answer phase begins (at once, or after </think>): arm the JSON grammar and a forced tool call.
static void begin_content(Request& r, Branch& b) {
    if (b.content_begun) return;
    b.content_begun = true;
    if (r.grammar) b.matcher = sj::JsonMatcher(r.grammar.get());
    if (r.tool_mode == TOOL_REQUIRED && b.parser.calls() == 0 && S->sp.tool_open >= 0) {
        b.forced.push_back(S->sp.tool_open);
        for (int32_t x : S->tok.encode("\n")) b.forced.push_back(x);
        if (!r.forced_tool.empty()) for (int32_t x : S->tok.encode("<function=" + r.forced_tool)) b.forced.push_back(x);
    }
}

static void on_token(Request& r, int bi, int32_t t, LPEntry* lp) {
    Branch& b = r.br[size_t(bi)];
    if (b.done) return;
    if (is_end(t)) { finish_branch(r, bi, "stop"); return; }
    b.gen++;
    b.cur = t;
    {
        std::lock_guard<std::mutex> lk(g_metrics.m);
        g_metrics.tokens_out++;
        g_metrics.window.emplace_back(now_s(), 1);
    }
    if (r.modifies_logits()) b.counts[t]++;
    const auto mode0 = b.parser.mode();
    if (mode0 == proto::OutputParser::Reasoning) b.reasoning_tokens++;
    const std::string text = token_text(t);
    if (b.matcher.valid() && mode0 == proto::OutputParser::Content && t != S->sp.think_open && t != S->sp.tool_open)
        b.matcher.feed(text);
    std::vector<proto::OutEvent> evs;
    b.parser.on_token(t, text, evs);
    std::vector<LPEntry> lps;
    if (lp && lp->id >= 0) lps.push_back(*lp);
    std::string stop_reason;
    if (!route(r, bi, evs, lps.empty() ? nullptr : &lps, stop_reason)) { finish_branch(r, bi, stop_reason); return; }
    if (b.parser.mode() == proto::OutputParser::Content) begin_content(r, b);
    if (b.parser.mode() == proto::OutputParser::Reasoning && r.think_budget > 0 && b.reasoning_tokens >= r.think_budget &&
        b.forced.empty() && S->sp.think_close >= 0)
        b.forced.push_back(S->sp.think_close);
    if (b.matcher.valid() && b.parser.mode() == proto::OutputParser::Content && b.matcher.finished()) { finish_branch(r, bi, "stop"); return; }
    if (b.gen >= r.max_tokens) { finish_branch(r, bi, "length"); return; }
    if (b.slot >= 0 && S->eng.slot_pos(b.slot) + 10 >= S->ctx) finish_branch(r, bi, "context");
}

static int live_branches() {
    int live = 0;
    for (auto& a : S->active) for (auto& b : a->br) live += b.done ? 0 : 1;
    return live;
}

// The prompt is in branch 0's slot: pick the first tokens, fork the other branches, start streaming.
static void complete_job(const ReqPtr& rp, int32_t first, double pf_s) {
    Request& r = *rp;
    const int K = r.n;
    Branch& b0 = r.br[0];
    r.cached_tokens = S->eng.slot_prefix_hit(b0.slot);
    r.cache_created = std::max(0, S->eng.prefix_store_covered(r.prompt) - r.cached_tokens);
    for (int k = 0; k < K; ++k) {
        Branch& b = r.br[size_t(k)];
        const std::string pre = r.id_prefix;
        b.parser = proto::OutputParser(&S->sp, r.tools.get(), r.effort != "off", [pre]() { return rand_id(pre.c_str()); });
        if (b.parser.mode() == proto::OutputParser::Content) begin_content(r, b);
    }
    std::vector<int32_t> firsts(size_t(K), first);
    std::vector<LPEntry> lps(static_cast<size_t>(K));
    const float* lg = S->eng.logits_row(0);
    for (int k = 0; k < K; ++k) firsts[size_t(k)] = choose_token(r, r.br[size_t(k)], lg, first, &lps[size_t(k)]);
    if (K > 1) {
        std::vector<int> dst;
        for (int k = 1; k < K; ++k) { S->eng.slot_reset(r.br[size_t(k)].slot); dst.push_back(r.br[size_t(k)].slot); }
        S->eng.slot_fork(b0.slot, dst.data(), int(dst.size()));
    }
    r.t_first = now_s();
    {
        std::lock_guard<std::mutex> lk(g_metrics.m);
        g_metrics.prefills++;
        g_metrics.forks += K - 1;
        g_metrics.prompt_tokens += long(r.prompt.size());
        g_metrics.cached_tokens += r.cached_tokens;
        g_metrics.prefill_s += pf_s;
        g_metrics.ttft_sum += r.t_first - r.t_arrive;
    }
    Event st; st.kind = Event::Start; st.index = -1;
    r.push(std::move(st));
    S->active.push_back(rp);
    for (int k = 0; k < K; ++k) on_token(r, k, firsts[size_t(k)], &lps[size_t(k)]);
}

static double g_job_pf_s = 0;

static void begin_job(const ReqPtr& rp) {
    Request& r = *rp;
    g_queued--;
    const int K = r.n;
    r.br.resize(size_t(K));
    for (int k = 0; k < K; ++k) {
        r.br[size_t(k)].slot = S->free_slots.back();
        S->free_slots.pop_back();
        r.br[size_t(k)].rng.seed(r.seed * 1000003ull + uint64_t(k) * 7919ull + 17ull);
    }
    Branch& b0 = r.br[0];
    S->eng.slot_reset(b0.slot);
    g_job_pf_s = 0;
    // alone, plain greedy, no forced tokens at the start: prefill with MTP priming in one go, decode speculatively
    const bool forced_start = r.effort == "off" && r.tool_mode == TOOL_REQUIRED;
    const bool spec = S->spec_on && !r.needs_logits() && !forced_start && K == 1 &&
                      live_branches() + K <= S->spec_max_b && S->waiting.empty();
    if (spec) {
        double t0 = now_s();
        int32_t first = S->eng.slot_prefill(b0.slot, r.prompt, nullptr, b0.drafts.data(), &b0.nd);
        complete_job(rp, first, now_s() - t0);
        return;
    }
    S->job = rp;
}

// One piece of the current prefill job; with no stream running, the whole prompt at once.
static void advance_job() {
    if (!S->job) return;
    ReqPtr rp = S->job;
    if (rp->cancelled) {
        S->job.reset();
        for (size_t k = 0; k < rp->br.size(); ++k) finish_branch(*rp, int(k), "cancelled");
        return;
    }
    const int budget = live_branches() > 0 ? S->prefill_budget : 1 << 30;
    int32_t first = -1;
    double t0 = now_s();
    int st = S->eng.slot_prefill_some(rp->br[0].slot, rp->prompt, budget, &first);
    g_job_pf_s += now_s() - t0;
    if (st == 0) return;
    S->job.reset();
    if (st < 0) { for (size_t k = 0; k < rp->br.size(); ++k) finish_branch(*rp, int(k), "length"); return; }
    complete_job(rp, first, g_job_pf_s);
}

static void engine_step() {
    // cancelled clients give their slots back before the step
    for (auto& rp : S->active)
        if (rp->cancelled) for (size_t k = 0; k < rp->br.size(); ++k) finish_branch(*rp, int(k), "cancelled");
    S->active.erase(std::remove_if(S->active.begin(), S->active.end(), [](const ReqPtr& r) {
        for (auto& b : r->br) if (!b.done) return false;
        return true;
    }), S->active.end());
    struct Item { Request* r; int bi; };
    std::vector<Item> items;
    bool all_spec = S->spec_on;
    for (auto& rp : S->active)
        for (size_t k = 0; k < rp->br.size(); ++k) {
            Branch& b = rp->br[k];
            if (b.done) continue;
            items.push_back({rp.get(), int(k)});
            all_spec = all_spec && !rp->needs_logits() && b.forced.empty() && S->eng.slot_spec_ready(b.slot);
        }
    if (items.empty()) return;
    double t0 = now_s();
    if (all_spec && int(items.size()) <= S->spec_max_b) {
        for (auto& it : items) {
            Branch& b = it.r->br[size_t(it.bi)];
            int32_t out[8], nx[7];
            int nnd = 0, nacc = 0;
            int e = S->eng.slot_spec_step(b.slot, b.cur, b.drafts.data(), b.nd, out, nx, nnd, nacc);
            if (e <= 0) { finish_branch(*it.r, it.bi, "length"); continue; }
            for (int k = 0; k < 7; ++k) b.drafts[size_t(k)] = nx[k];
            b.nd = nnd;
            for (int k = 0; k < e && !b.done; ++k) on_token(*it.r, it.bi, out[k], nullptr);
        }
        std::lock_guard<std::mutex> lk(g_metrics.m);
        g_metrics.spec_steps++;
        g_metrics.decode_s += now_s() - t0;
        return;
    }
    std::vector<int> sl;
    std::vector<int32_t> tk, out(items.size(), -1);
    for (auto& it : items) { sl.push_back(it.r->br[size_t(it.bi)].slot); tk.push_back(it.r->br[size_t(it.bi)].cur); }
    S->eng.decode_batch(sl.data(), tk.data(), int(items.size()), out.data());
    for (size_t k = 0; k < items.size(); ++k) {
        Request& r = *items[k].r;
        Branch& b = r.br[size_t(items[k].bi)];
        LPEntry lp;
        int32_t t = choose_token(r, b, S->eng.logits_row(int(k)), out[k], &lp);
        on_token(r, items[k].bi, t, &lp);
    }
    std::lock_guard<std::mutex> lk(g_metrics.m);
    g_metrics.rows_steps++;
    g_metrics.decode_s += now_s() - t0;
}

static void engine_loop() {
    double last_stats = 0;
    for (;;) {
        @autoreleasepool {
            {
                std::unique_lock<std::mutex> lk(S->qm);
                if (S->active.empty() && S->pending.empty() && !S->job && S->waiting.empty())
                    S->qcv.wait_for(lk, std::chrono::milliseconds(200));
                while (!S->pending.empty()) { S->waiting.push_back(S->pending.front()); S->pending.pop_front(); }
            }
            for (auto it = S->waiting.begin(); it != S->waiting.end();) {
                if ((*it)->cancelled) {
                    g_queued--;
                    g_inflight -= (*it)->n;
                    Event f; f.kind = Event::Done; f.index = -1; (*it)->push(f);
                    std::lock_guard<std::mutex> lk(g_metrics.m);
                    g_metrics.cancelled++;
                    it = S->waiting.erase(it);
                    continue;
                }
                if (!(*it)->hinted) { S->eng.prefix_hint((*it)->prompt); (*it)->hinted = true; }
                ++it;
            }
            if (!S->job && !S->waiting.empty()) {   // shortest prompt first among those that fit the free slots
                auto best = S->waiting.end();
                for (auto it = S->waiting.begin(); it != S->waiting.end(); ++it)
                    if ((*it)->n <= int(S->free_slots.size()) && (best == S->waiting.end() || (*it)->prompt.size() < (*best)->prompt.size()))
                        best = it;
                if (best != S->waiting.end()) { ReqPtr r = *best; S->waiting.erase(best); begin_job(r); }
            }
            advance_job();
            engine_step();
            const double t = now_s();
            if (t - last_stats > 0.5) {
                last_stats = t;
                std::lock_guard<std::mutex> lk(g_metrics.m);
                g_metrics.active = live_branches();
                g_metrics.queued = int(S->waiting.size()) + (S->job ? 1 : 0);
                g_metrics.fp_gib = S->eng.footprint_gib();
                g_metrics.store_mib = S->eng.prefix_store_mib();
                g_metrics.store_entries = S->eng.prefix_store_entries();
                g_metrics.store_hits = S->eng.prefix_store_hits();
                g_metrics.slots_mib = S->eng.slots_state_mib();
                while (!g_metrics.window.empty() && g_metrics.window.front().first < t - 5.0) g_metrics.window.pop_front();
            }
        }
    }
}

// ------------------------------------------------------------------ HTTP
struct HttpReq {
    std::string method, path, query, body;
    std::map<std::string, std::string> headers;   // lower-case names
    std::string header(const std::string& k) const { auto it = headers.find(k); return it == headers.end() ? "" : it->second; }
    std::string query_param(const std::string& k) const {
        size_t i = 0;
        while (i < query.size()) {
            size_t amp = query.find('&', i);
            std::string kv = query.substr(i, amp == std::string::npos ? std::string::npos : amp - i);
            size_t eq = kv.find('=');
            if (kv.substr(0, eq) == k) return eq == std::string::npos ? "" : kv.substr(eq + 1);
            if (amp == std::string::npos) break;
            i = amp + 1;
        }
        return "";
    }
};

struct Conn {
    int fd;
    std::string request_id;
    int status = 0;
    bool send_all(const std::string& s) {
        size_t off = 0;
        while (off < s.size()) {
            ssize_t n = ::send(fd, s.data() + off, s.size() - off, 0);
            if (n <= 0) return false;
            off += size_t(n);
        }
        return true;
    }
    bool hung_up() {   // the client closed its side (we never expect more bytes after the request)
        pollfd p{fd, POLLIN, 0};
        if (poll(&p, 1, 0) <= 0) return false;
        if (p.revents & (POLLHUP | POLLERR)) return true;
        char c;
        return ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT) == 0;
    }
};

static const char* status_text(int code) {
    switch (code) {
        case 200: return "OK"; case 204: return "No Content"; case 400: return "Bad Request"; case 401: return "Unauthorized";
        case 404: return "Not Found"; case 405: return "Method Not Allowed"; case 413: return "Payload Too Large";
        case 429: return "Too Many Requests"; case 500: return "Internal Server Error"; case 503: return "Service Unavailable";
        default: return "Error";
    }
}
static std::string http_head(Conn& c, int code, const char* ctype, long len) {
    c.status = code;
    std::string h = "HTTP/1.1 " + std::to_string(code) + " " + status_text(code) + "\r\n";
    if (ctype) h += std::string("Content-Type: ") + ctype + "\r\n";
    if (len >= 0) h += "Content-Length: " + std::to_string(len) + "\r\n";
    else h += "Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\n";
    h += "Access-Control-Allow-Origin: *\r\nAccess-Control-Expose-Headers: x-request-id, request-id\r\n";
    if (!c.request_id.empty()) h += "x-request-id: " + c.request_id + "\r\nrequest-id: " + c.request_id + "\r\n";
    h += "Connection: close\r\n\r\n";
    return h;
}
static void reply_raw(Conn& c, int code, const char* ctype, const std::string& body) {
    c.send_all(http_head(c, code, ctype, long(body.size())) + body);
}
static void reply_json(Conn& c, int code, const Value& v) { reply_raw(c, code, "application/json", sj::dump(v)); }

enum class Fmt { OpenAI, Anthropic };
static void reply_error(Conn& c, Fmt f, int code, const std::string& msg, const std::string& param = "") {
    {
        std::lock_guard<std::mutex> lk(g_metrics.m);
        if (code == 429 || code == 503) g_metrics.rejected++; else g_metrics.errors++;
    }
    if (f == Fmt::Anthropic) {
        const char* type = code == 401 ? "authentication_error" : code == 403 ? "permission_error" : code == 404 ? "not_found_error"
                         : code == 413 ? "request_too_large" : code == 429 ? "rate_limit_error" : code == 503 ? "overloaded_error"
                         : code >= 500 ? "api_error" : "invalid_request_error";
        reply_json(c, code, Value::obj({{"type", "error"}, {"error", Value::obj({{"type", type}, {"message", msg}})},
                                        {"request_id", c.request_id}}));
        return;
    }
    const char* type = code == 401 ? "authentication_error" : code == 404 ? "not_found_error" : code == 429 ? "rate_limit_error"
                     : code >= 500 ? "server_error" : "invalid_request_error";
    Value code_v = code == 401 ? Value("invalid_api_key") : code == 429 ? Value("rate_limit_exceeded") : code == 404 ? Value("not_found") : Value();
    reply_json(c, code, Value::obj({{"error", Value::obj({{"message", msg}, {"type", type},
                                                          {"param", param.empty() ? Value() : Value(param)}, {"code", code_v}})}}));
}

// Waits for the request's events and hands them over. Returns false if the client went away.
// on_idle runs when nothing happened for a while (SSE keep-alive).
static bool pump(Conn& c, Request& r, const std::function<bool(const Event&)>& on_ev, const std::function<bool()>& on_idle = nullptr) {
    double last = now_s();
    for (;;) {
        std::deque<Event> evs;
        {
            std::unique_lock<std::mutex> lk(r.m);
            r.cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return !r.evs.empty(); });
            evs.swap(r.evs);
        }
        for (auto& e : evs) {
            if (e.kind == Event::Done) return true;
            if (!on_ev(e)) { r.cancelled = true; S->qcv.notify_all(); return false; }
            last = now_s();
        }
        if (evs.empty()) {
            if (c.hung_up()) { r.cancelled = true; S->qcv.notify_all(); return false; }
            if (on_idle && now_s() - last > 10.0) {
                if (!on_idle()) { r.cancelled = true; S->qcv.notify_all(); return false; }
                last = now_s();
            }
        }
    }
}

// Collected reply of one branch (non-streaming responses).
struct CallOut { std::string id, name, args; };
struct Collected {
    std::string content, reasoning, reason = "stop", stop_seq;
    std::vector<CallOut> calls;
    std::vector<LPEntry> lps;
    void add(const Event& e) {
        switch (e.kind) {
            case Event::Text: content += e.text; lps.insert(lps.end(), e.lps.begin(), e.lps.end()); break;
            case Event::Reason: reasoning += e.text; break;
            case Event::ToolStart: calls.push_back({e.id, e.name, ""}); break;
            case Event::ToolArgs: if (!calls.empty()) calls.back().args += e.text; break;
            case Event::Fin: reason = e.reason; stop_seq = e.stop_seq; break;
            default: break;
        }
    }
};

static Value token_lp(int32_t id, float lp) {
    const std::string t = S->tok.decode_token(id);
    Value bytes = Value::array();
    for (unsigned char ch : t) bytes.push(int(ch));
    return Value::obj({{"token", t}, {"logprob", double(lp)}, {"bytes", bytes}});
}
static Value lp_json(const std::vector<LPEntry>& lps) {
    Value arr = Value::array();
    for (auto& e : lps) {
        Value v = token_lp(e.id, e.logprob);
        Value top = Value::array();
        for (auto& x : e.top) top.push(token_lp(x.id, x.logprob));
        v.set("top_logprobs", top);
        arr.push(v);
    }
    return arr;
}

static bool submit(Conn& c, Fmt f, const ReqPtr& r) {
    if (g_draining) { reply_error(c, f, 503, "server is shutting down"); return false; }
    if (g_inflight.load() + r->n > S->slots + S->max_queue) {
        reply_error(c, f, 429, "server busy: all " + std::to_string(S->slots) + " slots in use and " + std::to_string(S->max_queue) + " requests queued");
        return false;
    }
    r->t_arrive = now_s();
    g_queued++;
    g_inflight += r->n;
    {
        std::lock_guard<std::mutex> lk(g_metrics.m);
        g_metrics.requests++;
        g_metrics.by_api[r->api == Request::Chat ? "chat" : r->api == Request::Responses ? "responses" : r->api == Request::Messages ? "messages" : "parallel"]++;
    }
    { std::lock_guard<std::mutex> lk(S->qm); S->pending.push_back(r); }
    S->qcv.notify_all();
    return true;
}

// ------------------------------------------------------------------ request parsing (shared)
static bool num(const Value& v) { return v.is_num(); }

static void parse_stops(const Value& st, Request& r) {
    if (st.is_str()) r.stops.push_back(st.str);
    else if (st.is_arr()) for (auto& x : st.items) if (x.is_str() && !x.str.empty()) r.stops.push_back(x.str);
}

// Common sampling fields; unset temperature / top_p / top_k take the server defaults (the model's
// generation_config.json, or greedy with --default-sampling greedy).
static void parse_sampling(const Value& j, Request& r) {
    r.temperature = num(j["temperature"]) ? float(j["temperature"].num) : S->def_temperature;
    r.top_p = num(j["top_p"]) ? float(j["top_p"].num) : (num(j["temperature"]) ? 1.0f : S->def_top_p);
    r.top_k = num(j["top_k"]) ? int(j["top_k"].as_int()) : (num(j["temperature"]) ? 0 : S->def_top_k);
    if (r.top_k < 0) r.top_k = 0;
    if (num(j["min_p"])) r.min_p = float(j["min_p"].num);
    if (num(j["presence_penalty"])) r.presence = float(j["presence_penalty"].num);
    if (num(j["frequency_penalty"])) r.frequency = float(j["frequency_penalty"].num);
    if (num(j["repetition_penalty"]) && j["repetition_penalty"].num > 0) r.repetition = float(j["repetition_penalty"].num);
    r.seed = num(j["seed"]) ? uint64_t(j["seed"].as_int()) : uint64_t(now_s() * 1e6);
    if (j["stream"].is_bool()) r.stream = j["stream"].b;
    r.model = j["model"].is_str() && !j["model"].str.empty() ? j["model"].str : S->model_name;
}

static std::string clip_prompt(Request& r, int max_tokens_requested) {
    if (int(r.prompt.size()) + 16 >= S->ctx)
        return "prompt is " + std::to_string(r.prompt.size()) + " tokens, longer than the context (" + std::to_string(S->ctx) + " tokens)";
    r.max_tokens = std::max(1, std::min(max_tokens_requested, S->ctx - int(r.prompt.size()) - 12));
    return "";
}

// Content as text parts: a string, or an array of parts (text / input_text / output_text; other media are
// noted as omitted, since this server runs a text model).
static std::vector<std::string> content_parts(const Value& c) {
    std::vector<std::string> parts;
    if (c.is_str()) { parts.push_back(c.str); return parts; }
    if (!c.is_arr()) { if (!c.is_null()) parts.push_back(sj::dump_py(c)); return parts; }
    for (auto& p : c.items) {
        if (p.is_str()) { parts.push_back(p.str); continue; }
        const std::string t = p["type"].as_str();
        if (t == "text" || t == "input_text" || t == "output_text" || t.empty()) { if (p["text"].is_str()) parts.push_back(p["text"].str); }
        else if (t == "refusal") parts.push_back(p["refusal"].as_str());
        else if (t == "image_url" || t == "image" || t == "input_image") parts.push_back("[image omitted: text-only model]");
        else if (t == "input_audio" || t == "audio") parts.push_back("[audio omitted: text-only model]");
        else if (t == "file" || t == "input_file" || t == "document") {
            const Value& src = p["source"];
            if (src["type"].as_str() == "text" && src["data"].is_str()) parts.push_back(src["data"].str);
            else parts.push_back("[file omitted: text-only model]");
        } else if (t == "tool_result" || t == "tool_use" || t == "thinking" || t == "redacted_thinking") {
            // handled by the Anthropic parser
        } else if (p["text"].is_str()) parts.push_back(p["text"].str);
    }
    return parts;
}

static sj::Value parse_args(const Value& a) {   // OpenAI arguments: a JSON string (or already an object)
    if (a.is_obj()) return a;
    if (a.is_str()) {
        Value v;
        if (proto::strip(a.str).empty()) return Value::object();
        if (sj::parse(a.str, v) && v.is_obj()) return v;
        return Value(a.str);
    }
    return Value::object();
}

// Shared post-parse checks: tools index, grammar from a JSON schema.
static std::string set_grammar(Request& r, const std::string& type, const Value& schema) {
    if (type == "json_object") { r.grammar = std::make_shared<sj::JsonGrammar>(sj::JsonGrammar::any_object()); return ""; }
    if (type == "json_schema") {
        auto g = std::make_shared<sj::JsonGrammar>();
        std::string err;
        if (!schema.is_obj()) { r.grammar = std::make_shared<sj::JsonGrammar>(sj::JsonGrammar::any_object()); return ""; }
        if (!sj::JsonGrammar::from_schema(schema, *g, err)) return "unsupported JSON schema: " + err;
        r.grammar = g;
        return "";
    }
    if (type.empty() || type == "text") return "";
    return "unknown response format type '" + type + "'";
}

static std::string effort_from_openai(const Value& j, int& enable) {
    enable = -1;
    std::string eff;
    const Value& kw = j["chat_template_kwargs"];
    if (kw["enable_thinking"].is_bool()) enable = kw["enable_thinking"].b ? 1 : 0;
    else if (j["enable_thinking"].is_bool()) enable = j["enable_thinking"].b ? 1 : 0;
    else if (kw["thinking"].is_bool()) enable = kw["thinking"].b ? 1 : 0;
    if (kw["reasoning_effort"].is_str()) eff = proto::map_openai_effort(kw["reasoning_effort"].str);
    if (j["reasoning_effort"].is_str()) eff = proto::map_openai_effort(j["reasoning_effort"].str);
    if (j["reasoning"].is_obj() && j["reasoning"]["effort"].is_str()) eff = proto::map_openai_effort(j["reasoning"]["effort"].str);
    return eff;
}
static std::string resolve_effort(int enable, const std::string& eff) {
    if (enable < 0 && eff.empty()) return S->reasoning_default;
    return proto::effective_effort(enable, eff);
}

// ------------------------------------------------------------------ OpenAI Chat Completions
static std::string parse_chat(const Value& j, Request& r, proto::Conversation& conv, std::string& param) {
    const Value& msgs = j["messages"];
    if (!msgs.is_arr() || msgs.items.empty()) {
        if (j["prompt"].is_str()) { proto::Msg m; m.role = "user"; m.parts.push_back(j["prompt"].str); conv.msgs.push_back(m); }
        else { param = "messages"; return "messages is required"; }
    } else {
        for (auto& m : msgs.items) {
            if (!m.is_obj()) { param = "messages"; return "each message must be an object"; }
            proto::Msg x;
            std::string role = m["role"].as_str();
            if (role == "developer") role = "system";
            if (role == "function") role = "tool";
            if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
                param = "messages"; return "unsupported message role '" + role + "'";
            }
            x.role = role;
            x.parts = content_parts(m["content"]);
            if (role == "assistant") {
                const Value& rc = m.has("reasoning_content") ? m["reasoning_content"] : m["reasoning"];
                if (rc.is_str()) x.reasoning = rc.str;
                else if (rc.is_arr()) for (auto& p : content_parts(rc)) x.reasoning += p;
                for (auto& tc : m["tool_calls"].items) {
                    proto::ToolCall c;
                    c.id = tc["id"].as_str();
                    const Value& fn = tc["function"].is_obj() ? tc["function"] : tc;
                    c.name = fn["name"].as_str();
                    c.args = parse_args(fn["arguments"]);
                    x.calls.push_back(c);
                }
                if (m["function_call"].is_obj()) {
                    proto::ToolCall c;
                    c.name = m["function_call"]["name"].as_str();
                    c.args = parse_args(m["function_call"]["arguments"]);
                    x.calls.push_back(c);
                }
            }
            if (role == "tool") x.tool_call_id = m["tool_call_id"].as_str(m["id"].as_str());
            conv.msgs.push_back(x);
        }
    }
    // tools (and the legacy functions list)
    for (auto& t : j["tools"].items) {
        if (!t.is_obj()) continue;
        if (t["type"].as_str() == "function" && t["function"].is_obj()) conv.tools.push_back(t);
        else if (t["function"].is_obj()) conv.tools.push_back(Value::obj({{"type", "function"}, {"function", t["function"]}}));
        else if (t["name"].is_str()) conv.tools.push_back(Value::obj({{"type", "function"}, {"function", t}}));
    }
    for (auto& f : j["functions"].items) if (f.is_obj()) conv.tools.push_back(Value::obj({{"type", "function"}, {"function", f}}));
    const Value& tc = j.has("tool_choice") ? j["tool_choice"] : j["function_call"];
    if (tc.is_str()) {
        if (tc.str == "none") r.tool_mode = TOOL_NONE;
        else if (tc.str == "required") r.tool_mode = TOOL_REQUIRED;
    } else if (tc.is_obj()) {
        std::string name = tc["function"]["name"].as_str(tc["name"].as_str());
        if (!name.empty()) { r.tool_mode = TOOL_REQUIRED; r.forced_tool = name; }
    }
    if (conv.tools.empty() && r.tool_mode == TOOL_REQUIRED) { param = "tool_choice"; return "tool_choice requires tools"; }
    if (j["parallel_tool_calls"].is_bool()) r.parallel_tools = j["parallel_tool_calls"].b;
    // reasoning
    int enable;
    std::string eff = effort_from_openai(j, enable);
    conv.effort = resolve_effort(enable, eff);
    if (conv.effort.empty()) { param = "reasoning_effort"; return "conflicting thinking settings (enable_thinking vs reasoning_effort)"; }
    if (num(j["chat_template_kwargs"]["thinking_budget"])) r.think_budget = int(j["chat_template_kwargs"]["thinking_budget"].as_int());
    if (num(j["thinking_budget"])) r.think_budget = int(j["thinking_budget"].as_int());
    // structured output
    const Value& rf = j["response_format"];
    if (rf.is_obj()) {
        std::string e = set_grammar(r, rf["type"].as_str(), rf["json_schema"]["schema"]);
        if (!e.empty()) { param = "response_format"; return e; }
    }
    // sampling extras
    parse_stops(j["stop"], r);
    if (j["stream_options"].is_obj()) r.include_usage = j["stream_options"]["include_usage"].as_bool();
    if (j["logprobs"].as_bool()) {
        r.logprobs = num(j["top_logprobs"]) ? int(j["top_logprobs"].as_int()) : 0;
        if (r.logprobs < 0 || r.logprobs > 20) { param = "top_logprobs"; return "top_logprobs must be between 0 and 20"; }
    }
    if (j["logit_bias"].is_obj())
        for (size_t i = 0; i < j["logit_bias"].keys.size(); ++i)
            r.logit_bias.push_back({int32_t(atoi(j["logit_bias"].keys[i].c_str())), float(j["logit_bias"].items[i].as_num())});
    if (num(j["n"])) r.n = std::max(1, int(j["n"].as_int()));
    if (r.n > S->slots) { param = "n"; return "n is larger than the number of slots (" + std::to_string(S->slots) + ")"; }
    return "";
}

static void finish_conv(Request& r, proto::Conversation& conv) {
    r.effort = conv.effort;
    if (!conv.tools.empty()) r.tools = std::make_shared<proto::ToolIndex>(proto::ToolIndex::from(conv.tools));
    r.prompt = S->render.render(conv, true);
}

static Value chat_usage(const Request& r) {
    int out = 0, rs = 0;
    for (auto& b : r.br) { out += b.gen; rs += b.reasoning_tokens; }
    return Value::obj({{"prompt_tokens", int(r.prompt.size())}, {"completion_tokens", out}, {"total_tokens", int(r.prompt.size()) + out},
                       {"prompt_tokens_details", Value::obj({{"cached_tokens", r.cached_tokens}})},
                       {"completion_tokens_details", Value::obj({{"reasoning_tokens", rs}})}});
}
static std::string finish_openai(const std::string& r) {
    return r == "stop_seq" || r == "cancelled" ? "stop" : r == "context" ? "length" : r;   // stop / length / tool_calls
}

static void handle_chat(Conn& c, const Value& j) {
    auto r = std::make_shared<Request>();
    r->api = Request::Chat;
    r->id = rand_id("chatcmpl-");
    r->id_prefix = "call_";
    parse_sampling(j, *r);
    proto::Conversation conv;
    std::string param, err = parse_chat(j, *r, conv, param);
    if (!err.empty()) { reply_error(c, Fmt::OpenAI, 400, err, param); return; }
    finish_conv(*r, conv);
    int mt = num(j["max_completion_tokens"]) ? int(j["max_completion_tokens"].as_int()) : num(j["max_tokens"]) ? int(j["max_tokens"].as_int()) : 1 << 30;
    if (!(err = clip_prompt(*r, mt)).empty()) { reply_error(c, Fmt::OpenAI, 400, err, "messages"); return; }
    if (!submit(c, Fmt::OpenAI, r)) return;
    const long created = long(time(nullptr));
    const std::string fp = "fp_undertow";
    auto base = [&](const char* object) {
        return Value::obj({{"id", r->id}, {"object", object}, {"created", created}, {"model", r->model}, {"system_fingerprint", fp}});
    };
    if (r->stream) {
        if (!c.send_all(http_head(c, 200, "text/event-stream", -1))) { r->cancelled = true; return; }
        auto chunk = [&](int index, Value delta, Value finish, Value logprobs) {
            Value ch = base("chat.completion.chunk");
            ch.set("choices", Value::arr({Value::obj({{"index", index}, {"delta", delta}, {"logprobs", logprobs}, {"finish_reason", finish}})}));
            if (r->include_usage) ch.set("usage", Value());
            return c.send_all("data: " + sj::dump(ch) + "\n\n");
        };
        bool ok = pump(c, *r, [&](const Event& e) {
            switch (e.kind) {
                case Event::Start: {
                    for (int k = 0; k < r->n; ++k)
                        if (!chunk(k, Value::obj({{"role", "assistant"}, {"content", ""}, {"refusal", Value()}}), Value(), Value())) return false;
                    return true;
                }
                case Event::Text: {
                    Value lp = e.lps.empty() ? Value() : Value::obj({{"content", lp_json(e.lps)}, {"refusal", Value()}});
                    return chunk(e.index, Value::obj({{"content", e.text}}), Value(), lp);
                }
                case Event::Reason:
                    return chunk(e.index, Value::obj({{"reasoning_content", e.text}, {"reasoning", e.text}}), Value(), Value());
                case Event::ToolStart:
                    return chunk(e.index, Value::obj({{"tool_calls", Value::arr({Value::obj({{"index", e.tool}, {"id", e.id}, {"type", "function"},
                                     {"function", Value::obj({{"name", e.name}, {"arguments", ""}})}})})}}), Value(), Value());
                case Event::ToolArgs:
                    return chunk(e.index, Value::obj({{"tool_calls", Value::arr({Value::obj({{"index", e.tool},
                                     {"function", Value::obj({{"arguments", e.text}})}})})}}), Value(), Value());
                case Event::Fin:
                    return chunk(e.index, Value::object(), Value(finish_openai(e.reason)), Value());
                default: return true;
            }
        }, [&]() { return c.send_all(": keep-alive\n\n"); });
        if (!ok) return;
        if (r->include_usage) {
            Value ch = base("chat.completion.chunk");
            ch.set("choices", Value::array());
            ch.set("usage", chat_usage(*r));
            c.send_all("data: " + sj::dump(ch) + "\n\n");
        }
        c.send_all("data: [DONE]\n\n");
        return;
    }
    std::vector<Collected> col(size_t(r->n));
    if (!pump(c, *r, [&](const Event& e) { if (e.index >= 0 && e.index < r->n) col[size_t(e.index)].add(e); return true; })) return;
    Value choices = Value::array();
    for (int k = 0; k < r->n; ++k) {
        const Collected& x = col[size_t(k)];
        Value msg = Value::obj({{"role", "assistant"}, {"content", x.content.empty() && !x.calls.empty() ? Value() : Value(x.content)}});
        if (!x.reasoning.empty()) { msg.set("reasoning_content", x.reasoning); msg.set("reasoning", x.reasoning); }
        if (!x.calls.empty()) {
            Value tcs = Value::array();
            for (auto& tc : x.calls)
                tcs.push(Value::obj({{"id", tc.id}, {"type", "function"}, {"function", Value::obj({{"name", tc.name}, {"arguments", tc.args}})}}));
            msg.set("tool_calls", tcs);
        }
        msg.set("refusal", Value());
        Value lp = r->logprobs >= 0 ? Value::obj({{"content", lp_json(x.lps)}, {"refusal", Value()}}) : Value();
        choices.push(Value::obj({{"index", k}, {"message", msg}, {"logprobs", lp}, {"finish_reason", finish_openai(x.reason)}}));
    }
    Value resp = base("chat.completion");
    resp.set("choices", choices);
    resp.set("usage", chat_usage(*r));
    reply_json(c, 200, resp);
}

// ------------------------------------------------------------------ OpenAI Responses
struct StoredResponse { Value response; std::vector<proto::Msg> history; Value input_items; double t = 0; };
static std::mutex g_resp_m;
static std::map<std::string, StoredResponse> g_responses;
static const size_t kMaxStoredResponses = 1024;

static void store_response(const std::string& id, StoredResponse s) {
    std::lock_guard<std::mutex> lk(g_resp_m);
    s.t = now_s();
    g_responses[id] = std::move(s);
    while (g_responses.size() > kMaxStoredResponses) {   // the oldest goes first
        auto old = g_responses.begin();
        for (auto it = g_responses.begin(); it != g_responses.end(); ++it) if (it->second.t < old->second.t) old = it;
        g_responses.erase(old);
    }
}

// Responses input items -> conversation messages (appended to `out`).
static std::string responses_items(const Value& input, std::vector<proto::Msg>& out, const std::map<std::string, bool>& custom) {
    auto last_asst = [&]() -> proto::Msg* {
        if (!out.empty() && out.back().role == "assistant") return &out.back();
        proto::Msg m; m.role = "assistant"; out.push_back(m); return &out.back();
    };
    std::string pending_reasoning;
    if (input.is_str()) { proto::Msg m; m.role = "user"; m.parts.push_back(input.str); out.push_back(m); return ""; }
    if (!input.is_arr()) return "input must be a string or an array of items";
    for (auto& it : input.items) {
        if (!it.is_obj()) continue;
        std::string type = it["type"].as_str();
        if (type.empty() && it.has("role")) type = "message";
        if (type == "message") {
            std::string role = it["role"].as_str("user");
            if (role == "developer") role = "system";
            if (role != "system" && role != "user" && role != "assistant") return "unsupported message role '" + role + "'";
            proto::Msg m;
            m.role = role;
            m.parts = content_parts(it["content"]);
            if (role == "assistant") {
                proto::Msg* a = (!out.empty() && out.back().role == "assistant" && !out.back().has_content() && out.back().calls.empty()) ? &out.back() : nullptr;
                if (!a) { out.push_back(proto::Msg{}); a = &out.back(); a->role = "assistant"; }
                a->parts.insert(a->parts.end(), m.parts.begin(), m.parts.end());
                if (!pending_reasoning.empty()) { a->reasoning += pending_reasoning; pending_reasoning.clear(); }
            } else out.push_back(m);
        } else if (type == "reasoning") {
            std::string txt;
            for (auto& p : it["content"].items) txt += p["text"].as_str();
            if (txt.empty()) for (auto& p : it["summary"].items) txt += p["text"].as_str();
            proto::Msg m; m.role = "assistant"; m.reasoning = txt;
            out.push_back(m);   // the reasoning starts the assistant turn; message / calls attach to it
        } else if (type == "function_call" || type == "custom_tool_call") {
            proto::Msg* a = last_asst();
            proto::ToolCall tc;
            tc.id = it["call_id"].as_str(it["id"].as_str());
            tc.name = it["name"].as_str();
            if (type == "custom_tool_call" || custom.count(tc.name)) tc.args = Value::obj({{"input", it["input"].is_str() ? it["input"] : Value(it["arguments"].as_str())}});
            else tc.args = parse_args(it["arguments"]);
            a->calls.push_back(tc);
        } else if (type == "function_call_output" || type == "custom_tool_call_output") {
            proto::Msg m;
            m.role = "tool";
            m.tool_call_id = it["call_id"].as_str();
            m.parts = content_parts(it["output"]);
            out.push_back(m);
        }
        // item_reference, built-in tool items: nothing to render
    }
    return "";
}

static void handle_responses_get(Conn& c, const HttpReq& q) {
    std::string rest = q.path.substr(strlen("/v1/responses/"));
    bool items = false;
    if (size_t k = rest.find("/input_items"); k != std::string::npos) { items = true; rest.resize(k); }
    std::lock_guard<std::mutex> lk(g_resp_m);
    auto it = g_responses.find(rest);
    if (it == g_responses.end()) { reply_error(c, Fmt::OpenAI, 404, "No response found with id '" + rest + "'."); return; }
    if (q.method == "DELETE") {
        g_responses.erase(it);
        reply_json(c, 200, Value::obj({{"id", rest}, {"object", "response.deleted"}, {"deleted", true}}));
        return;
    }
    if (items) {
        const Value& data = it->second.input_items;
        reply_json(c, 200, Value::obj({{"object", "list"}, {"data", data}, {"has_more", false},
                                       {"first_id", data.size() ? data[0]["id"] : Value()}, {"last_id", data.size() ? data[data.size() - 1]["id"] : Value()}}));
        return;
    }
    reply_json(c, 200, it->second.response);
}

static void handle_responses(Conn& c, const Value& j) {
    auto r = std::make_shared<Request>();
    r->api = Request::Responses;
    r->id = rand_id("resp_");
    r->id_prefix = "call_";
    parse_sampling(j, *r);
    proto::Conversation conv;
    std::vector<proto::Msg> history;
    const std::string prev = j["previous_response_id"].as_str();
    if (!prev.empty()) {
        std::lock_guard<std::mutex> lk(g_resp_m);
        auto it = g_responses.find(prev);
        if (it == g_responses.end()) { reply_error(c, Fmt::OpenAI, 400, "Previous response with id '" + prev + "' not found.", "previous_response_id"); return; }
        history = it->second.history;
    }
    // tools: function tools, and custom (freeform) tools as one string parameter "input"
    std::map<std::string, bool> custom;
    Value tools_echo = Value::array();
    for (auto& t : j["tools"].items) {
        if (!t.is_obj()) continue;
        const std::string ty = t["type"].as_str();
        if (ty == "function") {
            Value fn = Value::obj({{"name", t["name"]}});
            if (t.has("description")) fn.set("description", t["description"]);
            fn.set("parameters", t.has("parameters") ? t["parameters"] : Value::obj({{"type", "object"}, {"properties", Value::object()}}));
            if (t.has("strict")) fn.set("strict", t["strict"]);
            conv.tools.push_back(Value::obj({{"type", "function"}, {"function", fn}}));
            tools_echo.push(t);
        } else if (ty == "custom") {
            custom[t["name"].as_str()] = true;
            Value fn = Value::obj({{"name", t["name"]}});
            if (t.has("description")) fn.set("description", t["description"]);
            fn.set("parameters", Value::obj({{"type", "object"}, {"properties", Value::obj({{"input", Value::obj({{"type", "string"}})}})}, {"required", Value::arr({"input"})}}));
            conv.tools.push_back(Value::obj({{"type", "function"}, {"function", fn}}));
            tools_echo.push(t);
        }
    }
    const Value& tc = j["tool_choice"];
    if (tc.is_str()) { if (tc.str == "none") r->tool_mode = TOOL_NONE; else if (tc.str == "required") r->tool_mode = TOOL_REQUIRED; }
    else if (tc.is_obj() && tc["name"].is_str()) { r->tool_mode = TOOL_REQUIRED; r->forced_tool = tc["name"].str; }
    if (conv.tools.empty() && r->tool_mode == TOOL_REQUIRED) { reply_error(c, Fmt::OpenAI, 400, "tool_choice requires tools", "tool_choice"); return; }
    if (j["parallel_tool_calls"].is_bool()) r->parallel_tools = j["parallel_tool_calls"].b;
    std::vector<proto::Msg> added;
    std::string err = responses_items(j["input"], added, custom);
    if (!err.empty()) { reply_error(c, Fmt::OpenAI, 400, err, "input"); return; }
    if (added.empty() && history.empty()) { reply_error(c, Fmt::OpenAI, 400, "input is required", "input"); return; }
    if (j["instructions"].is_str() && !j["instructions"].str.empty()) {
        proto::Msg sys; sys.role = "system"; sys.parts.push_back(j["instructions"].str);
        conv.msgs.push_back(sys);
    }
    for (auto& m : history) conv.msgs.push_back(m);
    for (auto& m : added) conv.msgs.push_back(m);
    int enable;
    std::string eff = effort_from_openai(j, enable);
    conv.effort = resolve_effort(enable, eff);
    if (conv.effort.empty()) conv.effort = S->reasoning_default;
    const Value& fmt = j["text"]["format"];
    if (fmt.is_obj()) {
        err = set_grammar(*r, fmt["type"].as_str(), fmt["schema"]);
        if (!err.empty()) { reply_error(c, Fmt::OpenAI, 400, err, "text.format"); return; }
    }
    if (num(j["top_logprobs"])) r->logprobs = std::clamp(int(j["top_logprobs"].as_int()), 0, 20);
    finish_conv(*r, conv);
    int mt = num(j["max_output_tokens"]) ? int(j["max_output_tokens"].as_int()) : 1 << 30;
    if (!(err = clip_prompt(*r, mt)).empty()) { reply_error(c, Fmt::OpenAI, 400, err, "input"); return; }
    const bool store = j["store"].is_bool() ? j["store"].b : true;
    if (!submit(c, Fmt::OpenAI, r)) return;

    const long created = long(time(nullptr));
    Value reasoning_echo = Value::obj({{"effort", conv.effort == "off" ? Value() : Value(conv.effort)}, {"summary", Value()}});
    Value text_echo = Value::obj({{"format", fmt.is_obj() ? fmt : Value::obj({{"type", "text"}})}});
    auto response_obj = [&](const char* status, const Value& output, bool final_usage) {
        Value v = Value::obj({{"id", r->id}, {"object", "response"}, {"created_at", created}, {"status", status},
                              {"background", false}, {"error", Value()}, {"incomplete_details", Value()},
                              {"instructions", j["instructions"].is_str() ? j["instructions"] : Value()},
                              {"max_output_tokens", num(j["max_output_tokens"]) ? j["max_output_tokens"] : Value()},
                              {"model", r->model}, {"output", output}, {"parallel_tool_calls", r->parallel_tools},
                              {"previous_response_id", prev.empty() ? Value() : Value(prev)}, {"reasoning", reasoning_echo},
                              {"service_tier", "default"}, {"store", store}, {"temperature", double(r->temperature)},
                              {"text", text_echo}, {"tool_choice", tc.is_null() ? Value("auto") : tc}, {"tools", tools_echo},
                              {"top_p", double(r->top_p)}, {"truncation", "disabled"}, {"usage", Value()},
                              {"user", j["user"].is_str() ? j["user"] : Value()},
                              {"metadata", j["metadata"].is_obj() ? j["metadata"] : Value::object()}});
        if (final_usage) {
            const Branch& b = r->br[0];
            v.set("usage", Value::obj({{"input_tokens", int(r->prompt.size())},
                                       {"input_tokens_details", Value::obj({{"cached_tokens", r->cached_tokens}})},
                                       {"output_tokens", b.gen}, {"output_tokens_details", Value::obj({{"reasoning_tokens", b.reasoning_tokens}})},
                                       {"total_tokens", int(r->prompt.size()) + b.gen}}));
        }
        return v;
    };
    // output items as they complete
    Value output = Value::array();
    proto::Msg out_msg;            // the assistant turn, for previous_response_id
    out_msg.role = "assistant";
    std::string reason = "stop";
    int seq = 0;
    // current open item
    enum { NONE, REASONING, MESSAGE, CALL } cur = NONE;
    std::string item_id, call_id, call_name, acc;
    bool call_custom = false;
    int out_index = -1;
    std::vector<LPEntry> msg_lps;
    const bool stream = r->stream;
    auto ev = [&](const char* type, Value data) {
        if (!stream) return true;
        Value d = Value::obj({{"type", type}, {"sequence_number", seq++}});
        for (size_t i = 0; i < data.keys.size(); ++i) d.set(data.keys[i], data.items[i]);
        return c.send_all(std::string("event: ") + type + "\ndata: " + sj::dump(d) + "\n\n");
    };
    auto close_item = [&]() -> bool {
        bool ok = true;
        if (cur == REASONING) {
            Value item = Value::obj({{"id", item_id}, {"type", "reasoning"}, {"summary", Value::array()},
                                     {"content", Value::arr({Value::obj({{"type", "reasoning_text"}, {"text", acc}})})}, {"status", "completed"}});
            ok = ev("response.reasoning_text.done", Value::obj({{"item_id", item_id}, {"output_index", out_index}, {"content_index", 0}, {"text", acc}})) &&
                 ev("response.output_item.done", Value::obj({{"output_index", out_index}, {"item", item}}));
            output.push(item);
            out_msg.reasoning += acc;
        } else if (cur == MESSAGE) {
            Value part = Value::obj({{"type", "output_text"}, {"text", acc}, {"annotations", Value::array()}, {"logprobs", lp_json(msg_lps)}});
            Value item = Value::obj({{"id", item_id}, {"type", "message"}, {"status", "completed"}, {"role", "assistant"}, {"content", Value::arr({part})}});
            ok = ev("response.output_text.done", Value::obj({{"item_id", item_id}, {"output_index", out_index}, {"content_index", 0}, {"text", acc}, {"logprobs", Value::array()}})) &&
                 ev("response.content_part.done", Value::obj({{"item_id", item_id}, {"output_index", out_index}, {"content_index", 0}, {"part", part}})) &&
                 ev("response.output_item.done", Value::obj({{"output_index", out_index}, {"item", item}}));
            output.push(item);
            out_msg.parts.push_back(acc);
        } else if (cur == CALL) {
            proto::ToolCall tcall;
            tcall.id = call_id;
            tcall.name = call_name;
            Value item;
            if (call_custom) {
                Value a; sj::parse(acc, a);
                std::string input = a["input"].as_str(a.is_str() ? a.str : acc);
                item = Value::obj({{"id", item_id}, {"type", "custom_tool_call"}, {"status", "completed"}, {"call_id", call_id}, {"name", call_name}, {"input", input}});
                ok = ev("response.custom_tool_call_input.delta", Value::obj({{"item_id", item_id}, {"output_index", out_index}, {"delta", input}})) &&
                     ev("response.custom_tool_call_input.done", Value::obj({{"item_id", item_id}, {"output_index", out_index}, {"input", input}}));
                tcall.args = Value::obj({{"input", input}});
            } else {
                item = Value::obj({{"id", item_id}, {"type", "function_call"}, {"status", "completed"}, {"arguments", acc}, {"call_id", call_id}, {"name", call_name}});
                ok = ev("response.function_call_arguments.done", Value::obj({{"item_id", item_id}, {"output_index", out_index}, {"name", call_name}, {"arguments", acc}}));
                tcall.args = parse_args(Value(acc));
            }
            ok = ok && ev("response.output_item.done", Value::obj({{"output_index", out_index}, {"item", item}}));
            output.push(item);
            out_msg.calls.push_back(tcall);
        }
        cur = NONE;
        acc.clear();
        return ok;
    };
    auto open_item = [&](int kind, Value item) {
        cur = decltype(cur)(kind);
        out_index++;
        acc.clear();
        return ev("response.output_item.added", Value::obj({{"output_index", out_index}, {"item", item}}));
    };
    if (stream) {
        if (!c.send_all(http_head(c, 200, "text/event-stream", -1))) { r->cancelled = true; return; }
        Value created_obj = response_obj("in_progress", Value::array(), false);
        if (!ev("response.created", Value::obj({{"response", created_obj}})) || !ev("response.in_progress", Value::obj({{"response", created_obj}}))) {
            r->cancelled = true; return;
        }
    }
    bool ok = pump(c, *r, [&](const Event& e) {
        switch (e.kind) {
            case Event::Reason:
                if (cur != REASONING) {
                    if (!close_item()) return false;
                    item_id = rand_id("rs_");
                    if (!open_item(REASONING, Value::obj({{"id", item_id}, {"type", "reasoning"}, {"summary", Value::array()}, {"content", Value::array()}, {"status", "in_progress"}}))) return false;
                }
                acc += e.text;
                return ev("response.reasoning_text.delta", Value::obj({{"item_id", item_id}, {"output_index", out_index}, {"content_index", 0}, {"delta", e.text}}));
            case Event::Text:
                if (e.text.empty() && cur != MESSAGE) { msg_lps.insert(msg_lps.end(), e.lps.begin(), e.lps.end()); return true; }
                if (cur != MESSAGE) {
                    if (!close_item()) return false;
                    item_id = rand_id("msg_");
                    if (!open_item(MESSAGE, Value::obj({{"id", item_id}, {"type", "message"}, {"status", "in_progress"}, {"role", "assistant"}, {"content", Value::array()}}))) return false;
                    if (!ev("response.content_part.added", Value::obj({{"item_id", item_id}, {"output_index", out_index}, {"content_index", 0},
                            {"part", Value::obj({{"type", "output_text"}, {"text", ""}, {"annotations", Value::array()}, {"logprobs", Value::array()}})}}))) return false;
                }
                acc += e.text;
                msg_lps.insert(msg_lps.end(), e.lps.begin(), e.lps.end());
                if (e.text.empty()) return true;
                return ev("response.output_text.delta", Value::obj({{"item_id", item_id}, {"output_index", out_index}, {"content_index", 0},
                                                                    {"delta", e.text}, {"logprobs", e.lps.empty() ? Value::array() : lp_json(e.lps)}}));
            case Event::ToolStart: {
                if (!close_item()) return false;
                call_id = e.id;
                call_name = e.name;
                call_custom = custom.count(e.name) > 0;
                item_id = rand_id(call_custom ? "ctc_" : "fc_");
                Value item = call_custom
                    ? Value::obj({{"id", item_id}, {"type", "custom_tool_call"}, {"status", "in_progress"}, {"call_id", call_id}, {"name", call_name}, {"input", ""}})
                    : Value::obj({{"id", item_id}, {"type", "function_call"}, {"status", "in_progress"}, {"arguments", ""}, {"call_id", call_id}, {"name", call_name}});
                return open_item(CALL, item);
            }
            case Event::ToolArgs:
                acc += e.text;
                if (call_custom) return true;   // the input is unwrapped from {"input": ...} when the call closes
                return ev("response.function_call_arguments.delta", Value::obj({{"item_id", item_id}, {"output_index", out_index}, {"delta", e.text}}));
            case Event::ToolEnd:
                return close_item();
            case Event::Fin:
                reason = e.reason;
                return close_item();
            default: return true;
        }
    }, [&]() { return c.send_all(": keep-alive\n\n"); });
    if (!ok) return;
    const bool incomplete = reason == "length" || reason == "context";
    Value final_obj = response_obj(incomplete ? "incomplete" : "completed", output, true);
    if (incomplete) final_obj.set("incomplete_details", Value::obj({{"reason", "max_output_tokens"}}));
    if (store) {
        StoredResponse s;
        s.response = final_obj;
        s.history = history;
        for (auto& m : added) s.history.push_back(m);
        s.history.push_back(out_msg);
        Value items = Value::array();
        if (j["input"].is_str()) items.push(Value::obj({{"id", rand_id("msg_")}, {"type", "message"}, {"role", "user"},
                                                       {"content", Value::arr({Value::obj({{"type", "input_text"}, {"text", j["input"]}})})}}));
        else for (auto& it : j["input"].items) items.push(it);
        s.input_items = items;
        store_response(r->id, std::move(s));
    }
    if (stream) {
        ev(incomplete ? "response.incomplete" : "response.completed", Value::obj({{"response", final_obj}}));
        return;
    }
    reply_json(c, 200, final_obj);
}

// ------------------------------------------------------------------ Anthropic Messages
static std::string parse_anthropic(const Value& j, Request& r, proto::Conversation& conv) {
    const Value& sys = j["system"];
    if (sys.is_str() && !sys.str.empty()) { proto::Msg m; m.role = "system"; m.parts.push_back(sys.str); conv.msgs.push_back(m); }
    else if (sys.is_arr() && sys.size()) { proto::Msg m; m.role = "system"; m.parts = content_parts(sys); conv.msgs.push_back(m); }
    const Value& msgs = j["messages"];
    if (!msgs.is_arr() || msgs.items.empty()) return "messages: field required";
    for (auto& m : msgs.items) {
        const std::string role = m["role"].as_str();
        if (role != "user" && role != "assistant" && role != "system") return "messages: unexpected role '" + role + "'";
        const Value& content = m["content"];
        if (role == "system") {   // mid-conversation operator instruction
            proto::Msg x; x.role = "system"; x.parts = content_parts(content);
            if (x.has_content()) conv.msgs.push_back(x);
            continue;
        }
        if (content.is_str()) { proto::Msg x; x.role = role; x.parts.push_back(content.str); conv.msgs.push_back(x); continue; }
        if (!content.is_arr()) return "messages: content must be a string or an array of blocks";
        if (role == "assistant") {
            proto::Msg x;
            x.role = "assistant";
            for (auto& b : content.items) {
                const std::string t = b["type"].as_str();
                if (t == "text") x.parts.push_back(b["text"].as_str());
                else if (t == "thinking") x.reasoning += b["thinking"].as_str();
                else if (t == "tool_use" || t == "server_tool_use") {
                    proto::ToolCall tc;
                    tc.id = b["id"].as_str();
                    tc.name = b["name"].as_str();
                    tc.args = b["input"].is_obj() ? b["input"] : Value::object();
                    x.calls.push_back(tc);
                }
            }
            conv.msgs.push_back(x);
            continue;
        }
        // user: tool results become tool turns (in order), the rest one user turn after them
        proto::Msg u;
        u.role = "user";
        for (auto& b : content.items) {
            const std::string t = b["type"].as_str();
            if (t == "tool_result") {
                proto::Msg tm;
                tm.role = "tool";
                tm.tool_call_id = b["tool_use_id"].as_str();
                tm.parts = content_parts(b["content"]);
                if (b["is_error"].as_bool()) tm.parts.insert(tm.parts.begin(), "Error: ");
                conv.msgs.push_back(tm);
            } else {
                auto ps = content_parts(Value::arr({b}));
                u.parts.insert(u.parts.end(), ps.begin(), ps.end());
            }
        }
        if (!u.parts.empty()) conv.msgs.push_back(u);
    }
    for (auto& t : j["tools"].items) {
        if (!t.is_obj() || !t["name"].is_str()) continue;
        if (!t.has("input_schema") && t.has("type") && t["type"].as_str() != "custom") continue;   // server tools
        Value fn = Value::obj({{"name", t["name"]}});
        if (t.has("description")) fn.set("description", t["description"]);
        fn.set("parameters", t.has("input_schema") ? t["input_schema"] : Value::obj({{"type", "object"}, {"properties", Value::object()}}));
        conv.tools.push_back(Value::obj({{"type", "function"}, {"function", fn}}));
    }
    const Value& tc = j["tool_choice"];
    if (tc.is_obj()) {
        const std::string t = tc["type"].as_str();
        if (t == "none") r.tool_mode = TOOL_NONE;
        else if (t == "any") r.tool_mode = TOOL_REQUIRED;
        else if (t == "tool") { r.tool_mode = TOOL_REQUIRED; r.forced_tool = tc["name"].as_str(); }
        if (tc["disable_parallel_tool_use"].as_bool()) r.parallel_tools = false;
    }
    if (conv.tools.empty() && r.tool_mode == TOOL_REQUIRED) return "tool_choice requires tools";
    // thinking: adaptive (current API; depth from output_config.effort), enabled + budget_tokens (older API),
    // disabled / between_tools (off); omitted: output_config.effort if given, else --reasoning-default
    const Value& th = j["thinking"];
    const std::string tt = th["type"].as_str();
    const std::string oe = proto::map_openai_effort(j["output_config"]["effort"].as_str());
    if (tt == "enabled") {
        const int budget = int(th["budget_tokens"].as_int(0));
        if (budget < 1) return "thinking.budget_tokens: field required";
        r.think_budget = budget;
        conv.effort = budget < 4096 ? "low" : budget < 24576 ? "high" : "xhigh";
    } else if (tt == "adaptive") {
        conv.effort = oe.empty() || oe == "off" ? "high" : oe;
    } else if (tt == "disabled" || tt == "between_tools") {
        conv.effort = "off";
    } else if (tt.empty()) {
        conv.effort = oe.empty() ? S->reasoning_default : oe;
    } else return "thinking.type: unknown value '" + tt + "'";
    r.hide_reasoning = th["display"].as_str() == "omitted";
    const Value& fmt = j["output_config"]["format"].is_obj() ? j["output_config"]["format"] : j["output_format"];
    if (fmt.is_obj()) {
        std::string e = set_grammar(r, fmt["type"].as_str(), fmt["schema"]);
        if (!e.empty()) return "output_config.format: " + e;
    }
    parse_stops(j["stop_sequences"], r);
    return "";
}

static std::string finish_anthropic(const std::string& r) {
    return r == "length" ? "max_tokens" : r == "context" ? "model_context_window_exceeded" : r == "stop_seq" ? "stop_sequence"
         : r == "tool_calls" ? "tool_use" : "end_turn";
}

static void handle_count_tokens(Conn& c, const Value& j) {
    Request r;
    proto::Conversation conv;
    std::string err = parse_anthropic(j, r, conv);
    if (!err.empty()) { reply_error(c, Fmt::Anthropic, 400, err); return; }
    finish_conv(r, conv);
    reply_json(c, 200, Value::obj({{"input_tokens", int(r.prompt.size())}}));
}

static void handle_messages(Conn& c, const Value& j) {
    auto r = std::make_shared<Request>();
    r->api = Request::Messages;
    r->id = rand_id("msg_");
    r->id_prefix = "toolu_";
    parse_sampling(j, *r);
    if (!num(j["max_tokens"])) { reply_error(c, Fmt::Anthropic, 400, "max_tokens: field required"); return; }
    proto::Conversation conv;
    std::string err = parse_anthropic(j, *r, conv);
    if (!err.empty()) { reply_error(c, Fmt::Anthropic, 400, err); return; }
    finish_conv(*r, conv);
    if (!(err = clip_prompt(*r, int(j["max_tokens"].as_int()))).empty()) { reply_error(c, Fmt::Anthropic, 400, err); return; }
    if (!submit(c, Fmt::Anthropic, r)) return;
    auto usage = [&](bool with_output) {
        const int in = int(r->prompt.size()) - r->cached_tokens - r->cache_created;
        Value u = Value::obj({{"input_tokens", std::max(0, in)}, {"cache_creation_input_tokens", r->cache_created},
                              {"cache_read_input_tokens", r->cached_tokens},
                              {"cache_creation", Value::obj({{"ephemeral_5m_input_tokens", r->cache_created}, {"ephemeral_1h_input_tokens", 0}})},
                              {"output_tokens", with_output && !r->br.empty() ? r->br[0].gen : 0}, {"service_tier", "standard"}});
        return u;
    };
    const std::string sig = "undertow-local";   // thinking blocks carry an opaque signature field
    if (r->stream) {
        if (!c.send_all(http_head(c, 200, "text/event-stream", -1))) { r->cancelled = true; return; }
        auto ev = [&](const char* name, const Value& obj) { return c.send_all(std::string("event: ") + name + "\ndata: " + sj::dump(obj) + "\n\n"); };
        int block = -1;
        enum { NONE, THINK, TEXT, TOOL } cur = NONE;
        std::string reason = "end_turn", stop_seq;
        auto close = [&]() {
            bool ok = true;
            if (cur == THINK) ok = ev("content_block_delta", Value::obj({{"type", "content_block_delta"}, {"index", block}, {"delta", Value::obj({{"type", "signature_delta"}, {"signature", sig}})}}));
            if (cur != NONE) ok = ok && ev("content_block_stop", Value::obj({{"type", "content_block_stop"}, {"index", block}}));
            cur = NONE;
            return ok;
        };
        auto open = [&](int kind, Value cb) {
            ++block;
            cur = decltype(cur)(kind);
            return ev("content_block_start", Value::obj({{"type", "content_block_start"}, {"index", block}, {"content_block", cb}}));
        };
        bool ok = pump(c, *r, [&](const Event& e) {
            switch (e.kind) {
                case Event::Start:
                    return ev("message_start", Value::obj({{"type", "message_start"}, {"message", Value::obj({{"id", r->id}, {"type", "message"}, {"role", "assistant"},
                                {"model", r->model}, {"content", Value::array()}, {"stop_reason", Value()}, {"stop_sequence", Value()}, {"stop_details", Value()}, {"usage", usage(false)}})}})) &&
                           ev("ping", Value::obj({{"type", "ping"}}));
                case Event::Reason:
                    if (cur != THINK && (!close() || !open(THINK, Value::obj({{"type", "thinking"}, {"thinking", ""}, {"signature", ""}})))) return false;
                    if (r->hide_reasoning) return true;
                    return ev("content_block_delta", Value::obj({{"type", "content_block_delta"}, {"index", block}, {"delta", Value::obj({{"type", "thinking_delta"}, {"thinking", e.text}})}}));
                case Event::Text:
                    if (e.text.empty()) return true;
                    if (cur != TEXT && (!close() || !open(TEXT, Value::obj({{"type", "text"}, {"text", ""}})))) return false;
                    return ev("content_block_delta", Value::obj({{"type", "content_block_delta"}, {"index", block}, {"delta", Value::obj({{"type", "text_delta"}, {"text", e.text}})}}));
                case Event::ToolStart:
                    return close() && open(TOOL, Value::obj({{"type", "tool_use"}, {"id", e.id}, {"name", e.name}, {"input", Value::object()}}));
                case Event::ToolArgs:
                    return ev("content_block_delta", Value::obj({{"type", "content_block_delta"}, {"index", block}, {"delta", Value::obj({{"type", "input_json_delta"}, {"partial_json", e.text}})}}));
                case Event::ToolEnd:
                    return close();
                case Event::Fin:
                    reason = finish_anthropic(e.reason);
                    stop_seq = e.stop_seq;
                    return close();
                default: return true;
            }
        }, [&]() { return ev("ping", Value::obj({{"type", "ping"}})); });
        if (!ok) return;
        ev("message_delta", Value::obj({{"type", "message_delta"}, {"delta", Value::obj({{"stop_reason", reason}, {"stop_sequence", stop_seq.empty() ? Value() : Value(stop_seq)}})},
                                        {"usage", usage(true)}}));
        ev("message_stop", Value::obj({{"type", "message_stop"}}));
        return;
    }
    // non-streaming: blocks in the order they were generated
    Value content = Value::array();
    std::string reason = "end_turn", stop_seq, acc;
    enum { NONE, THINK, TEXT, TOOL } cur = NONE;
    std::string tid, tname;
    auto close = [&]() {
        if (cur == THINK) content.push(Value::obj({{"type", "thinking"}, {"thinking", acc}, {"signature", sig}}));
        else if (cur == TEXT) content.push(Value::obj({{"type", "text"}, {"text", acc}}));
        else if (cur == TOOL) {
            Value input;
            if (!sj::parse(acc, input) || !input.is_obj()) input = Value::object();
            content.push(Value::obj({{"type", "tool_use"}, {"id", tid}, {"name", tname}, {"input", input}}));
        }
        cur = NONE;
        acc.clear();
    };
    if (!pump(c, *r, [&](const Event& e) {
            switch (e.kind) {
                case Event::Reason: if (cur != THINK) { close(); cur = THINK; } if (!r->hide_reasoning) acc += e.text; break;
                case Event::Text: if (e.text.empty()) break; if (cur != TEXT) { close(); cur = TEXT; } acc += e.text; break;
                case Event::ToolStart: close(); cur = TOOL; tid = e.id; tname = e.name; break;
                case Event::ToolArgs: acc += e.text; break;
                case Event::ToolEnd: close(); break;
                case Event::Fin: close(); reason = finish_anthropic(e.reason); stop_seq = e.stop_seq; break;
                default: break;
            }
            return true;
        })) return;
    reply_json(c, 200, Value::obj({{"id", r->id}, {"type", "message"}, {"role", "assistant"}, {"model", r->model}, {"content", content},
                                   {"stop_reason", reason}, {"stop_sequence", stop_seq.empty() ? Value() : Value(stop_seq)}, {"stop_details", Value()},
                                   {"container", Value()}, {"usage", usage(true)}}));
}

// ------------------------------------------------------------------ Undertow: /v1/parallel, tokenizer
static void handle_parallel(Conn& c, const Value& j) {
    auto r = std::make_shared<Request>();
    r->api = Request::Parallel;
    r->id = rand_id("par-");
    parse_sampling(j, *r);
    const Value& n = j.has("n") ? j["n"] : j["branches"];
    r->n = n.is_num() ? std::max(1, int(n.as_int())) : 4;
    proto::Conversation conv;
    std::string param, err;
    Value jj = j;
    jj.erase("n");
    jj.erase("branches");
    err = parse_chat(jj, *r, conv, param);
    if (!err.empty()) { reply_error(c, Fmt::OpenAI, 400, err, param); return; }
    if (r->n > S->slots) { reply_error(c, Fmt::OpenAI, 400, "n is larger than the number of slots", "n"); return; }
    finish_conv(*r, conv);
    if (!(err = clip_prompt(*r, num(j["max_tokens"]) ? int(j["max_tokens"].as_int()) : 256)).empty()) { reply_error(c, Fmt::OpenAI, 400, err); return; }
    if (!submit(c, Fmt::OpenAI, r)) return;
    if (r->stream) {
        if (!c.send_all(http_head(c, 200, "text/event-stream", -1))) { r->cancelled = true; return; }
        if (!pump(c, *r, [&](const Event& e) {
                if (e.kind != Event::Text && e.kind != Event::Fin) return true;
                Value ch = Value::obj({{"id", r->id}, {"object", "parallel.chunk"}, {"index", e.index}, {"delta", e.kind == Event::Text ? e.text : std::string()},
                                       {"finish_reason", e.kind == Event::Fin ? Value(finish_openai(e.reason)) : Value()}});
                return c.send_all("data: " + sj::dump(ch) + "\n\n");
            })) return;
        c.send_all("data: [DONE]\n\n");
        return;
    }
    std::vector<Collected> col(size_t(r->n));
    if (!pump(c, *r, [&](const Event& e) { if (e.index >= 0 && e.index < r->n) col[size_t(e.index)].add(e); return true; })) return;
    Value choices = Value::array();
    int out = 0;
    for (int k = 0; k < r->n; ++k) {
        out += r->br[size_t(k)].gen;
        choices.push(Value::obj({{"index", k}, {"text", col[size_t(k)].content}, {"finish_reason", finish_openai(col[size_t(k)].reason)},
                                 {"completion_tokens", r->br[size_t(k)].gen}}));
    }
    reply_json(c, 200, Value::obj({{"id", r->id}, {"object", "parallel.completion"}, {"model", r->model}, {"choices", choices},
                                   {"usage", Value::obj({{"prompt_tokens", int(r->prompt.size())}, {"prefilled_once", true}, {"completion_tokens", out},
                                                         {"prompt_tokens_details", Value::obj({{"cached_tokens", r->cached_tokens}})}})}}));
}

// vLLM-style /tokenize: {"text"[, "allow_special"]} or a chat request ({"messages", "tools", ...}) or an
// Anthropic one ({"anthropic": true, ...}); returns the exact prompt ids the server would prefill.
static void handle_tokenize(Conn& c, const Value& j) {
    std::vector<int32_t> ids;
    if (j["text"].is_str() || j["prompt"].is_str()) {
        const std::string t = j["text"].is_str() ? j["text"].str : j["prompt"].str;
        if (j["allow_special"].as_bool(j["add_special_tokens"].as_bool())) S->render.scaffold(ids, t); else ids = S->tok.encode(t);
    } else {
        Request r;
        proto::Conversation conv;
        std::string param, err = j["anthropic"].as_bool() ? parse_anthropic(j, r, conv) : parse_chat(j, r, conv, param);
        if (!err.empty()) { reply_error(c, Fmt::OpenAI, 400, err, param); return; }
        r.effort = conv.effort;
        ids = S->render.render(conv, j["add_generation_prompt"].as_bool(true));
    }
    Value toks = Value::array();
    for (int32_t x : ids) toks.push(int(x));
    reply_json(c, 200, Value::obj({{"count", int(ids.size())}, {"max_model_len", S->ctx}, {"tokens", toks}}));
}
static void handle_detokenize(Conn& c, const Value& j) {
    std::string s;
    for (auto& x : j["tokens"].items) s += S->tok.decode_token(int32_t(x.as_int()));
    reply_json(c, 200, Value::obj({{"prompt", s}}));
}

static void handle_metrics(Conn& c, bool prometheus) {
    std::lock_guard<std::mutex> lk(g_metrics.m);
    const double t = now_s();
    int recent = 0;
    for (auto& w : g_metrics.window) if (w.first >= t - 5.0) recent += w.second;
    const long started = g_metrics.prefills;
    const double ttft = started ? 1000.0 * g_metrics.ttft_sum / double(started) : 0.0;
    if (prometheus) {
        std::ostringstream o;
        auto metric = [&](const char* name, const char* type, const char* help, double v) {
            o << "# HELP undertow_" << name << " " << help << "\n# TYPE undertow_" << name << " " << type << "\nundertow_" << name << " " << v << "\n";
        };
        metric("uptime_seconds", "gauge", "Seconds since start", t - g_metrics.t0);
        metric("slots", "gauge", "Decode slots", S->slots);
        metric("active_slots", "gauge", "Slots decoding now", g_metrics.active);
        metric("queued_requests", "gauge", "Requests waiting for a slot or in prefill", g_metrics.queued);
        metric("requests_total", "counter", "Requests accepted", double(g_metrics.requests));
        metric("requests_completed_total", "counter", "Requests completed", double(g_metrics.completed));
        metric("requests_cancelled_total", "counter", "Requests cancelled by the client", double(g_metrics.cancelled));
        metric("requests_rejected_total", "counter", "Requests rejected (queue full or draining)", double(g_metrics.rejected));
        metric("request_errors_total", "counter", "Requests answered with a client error", double(g_metrics.errors));
        metric("generated_tokens_total", "counter", "Generated tokens", double(g_metrics.tokens_out));
        metric("prompt_tokens_total", "counter", "Prompt tokens", double(g_metrics.prompt_tokens));
        metric("cached_prompt_tokens_total", "counter", "Prompt tokens restored from the prefix store", double(g_metrics.cached_tokens));
        metric("tool_calls_total", "counter", "Tool calls generated", double(g_metrics.tool_calls));
        metric("tokens_per_second", "gauge", "Aggregate generation rate over the last 5 s", recent / 5.0);
        metric("ttft_avg_seconds", "gauge", "Mean time to first token", ttft / 1000.0);
        metric("prefill_seconds_total", "counter", "Time spent in prefill", g_metrics.prefill_s);
        metric("decode_seconds_total", "counter", "Time spent in decode steps", g_metrics.decode_s);
        metric("batched_steps_total", "counter", "Batched decode steps", double(g_metrics.rows_steps));
        metric("speculative_steps_total", "counter", "MTP speculative steps", double(g_metrics.spec_steps));
        metric("footprint_bytes", "gauge", "Process physical footprint", g_metrics.fp_gib * 1073741824.0);
        metric("prefix_store_entries", "gauge", "Prefix store anchors", g_metrics.store_entries);
        metric("prefix_store_bytes", "gauge", "Prefix store size", g_metrics.store_mib * 1048576.0);
        metric("prefix_store_hits_total", "counter", "Prefix store hits", g_metrics.store_hits);
        reply_raw(c, 200, "text/plain; version=0.0.4", o.str());
        return;
    }
    Value by_api = Value::object();
    for (auto& [k, v] : g_metrics.by_api) by_api.set(k, v);
    reply_json(c, 200, Value::obj({{"uptime_s", t - g_metrics.t0}, {"slots", S->slots}, {"active_slots", g_metrics.active},
                                   {"queued", g_metrics.queued}, {"requests", g_metrics.requests}, {"requests_by_api", by_api},
                                   {"completed", g_metrics.completed}, {"cancelled", g_metrics.cancelled}, {"rejected", g_metrics.rejected},
                                   {"errors", g_metrics.errors}, {"tokens_out", g_metrics.tokens_out}, {"tool_calls", g_metrics.tool_calls},
                                   {"tokens_per_s_5s", recent / 5.0}, {"prompt_tokens", g_metrics.prompt_tokens},
                                   {"cached_prompt_tokens", g_metrics.cached_tokens}, {"prefills", started}, {"forks", g_metrics.forks},
                                   {"ttft_avg_ms", ttft}, {"prefill_s", g_metrics.prefill_s}, {"decode_s", g_metrics.decode_s},
                                   {"batched_steps", g_metrics.rows_steps}, {"speculative_steps", g_metrics.spec_steps},
                                   {"footprint_gib", g_metrics.fp_gib}, {"slots_state_mib", g_metrics.slots_mib},
                                   {"prefix_store_entries", g_metrics.store_entries}, {"prefix_store_mib", g_metrics.store_mib},
                                   {"prefix_store_hits", g_metrics.store_hits}}));
}

static Value models_list(bool anthropic) {
    const long created = long(g_metrics.t0) + 978307200;   // CFAbsoluteTime epoch -> Unix
    if (anthropic)
        return Value::obj({{"data", Value::arr({Value::obj({{"type", "model"}, {"id", S->model_name}, {"display_name", S->model_name},
                                                            {"created_at", "2026-01-01T00:00:00Z"}})})},
                           {"has_more", false}, {"first_id", S->model_name}, {"last_id", S->model_name}});
    return Value::obj({{"object", "list"}, {"data", Value::arr({Value::obj({{"id", S->model_name}, {"object", "model"}, {"created", created},
                                                                           {"owned_by", "undertow"}, {"context_length", S->ctx},
                                                                           {"max_model_len", S->ctx}, {"slots", S->slots}})})}});
}

// ------------------------------------------------------------------ connection
static bool read_request(int fd, HttpReq& q, int& err_code) {
    std::string buf;
    char tmp[65536];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, size_t(n));
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > (1u << 20) && hdr_end == std::string::npos) { err_code = 413; return false; }
    }
    std::istringstream hs(buf.substr(0, hdr_end));
    std::string line;
    std::getline(hs, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    {
        size_t a = line.find(' '), b = line.find(' ', a + 1);
        if (a == std::string::npos) { err_code = 400; return false; }
        q.method = line.substr(0, a);
        std::string target = line.substr(a + 1, b == std::string::npos ? std::string::npos : b - a - 1);
        size_t qm = target.find('?');
        q.path = target.substr(0, qm);
        if (qm != std::string::npos) q.query = target.substr(qm + 1);
        while (q.path.size() > 1 && q.path.back() == '/') q.path.pop_back();
    }
    while (std::getline(hs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string k = line.substr(0, colon), v = line.substr(colon + 1);
        std::transform(k.begin(), k.end(), k.begin(), ::tolower);
        size_t s = v.find_first_not_of(" \t");
        q.headers[k] = s == std::string::npos ? "" : v.substr(s);
    }
    std::string rest = buf.substr(hdr_end + 4);
    const long max_body = 64l << 20;
    if (q.header("expect") == "100-continue") { const char* cont = "HTTP/1.1 100 Continue\r\n\r\n"; ::send(fd, cont, strlen(cont), 0); }
    std::string te = q.header("transfer-encoding");
    std::transform(te.begin(), te.end(), te.begin(), ::tolower);
    if (te.find("chunked") != std::string::npos) {
        // de-chunk: size line, data, CRLF ... 0 CRLF CRLF
        size_t pos = 0;
        for (;;) {
            size_t eol;
            while ((eol = rest.find("\r\n", pos)) == std::string::npos) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                rest.append(tmp, size_t(n));
            }
            long sz = strtol(rest.c_str() + pos, nullptr, 16);
            if (sz < 0 || long(q.body.size()) + sz > max_body) { err_code = 413; return false; }
            size_t data = eol + 2;
            while (rest.size() < data + size_t(sz) + 2) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                rest.append(tmp, size_t(n));
            }
            if (sz == 0) break;
            q.body.append(rest, data, size_t(sz));
            pos = data + size_t(sz) + 2;
        }
        return true;
    }
    long clen = atol(q.header("content-length").c_str());
    if (clen > max_body) { err_code = 413; return false; }
    q.body = rest;
    while (long(q.body.size()) < clen) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        q.body.append(tmp, size_t(n));
    }
    if (long(q.body.size()) > clen && clen >= 0) q.body.resize(size_t(clen));
    return true;
}

static void handle_conn(int fd) {
    g_open++;
    @autoreleasepool {
        Conn c{fd};
        HttpReq q;
        int err_code = 0;
        const double t0 = now_s();
        if (!read_request(fd, q, err_code)) {
            if (err_code) reply_error(c, Fmt::OpenAI, err_code, err_code == 413 ? "request too large" : "malformed request");
            close(fd);
            g_open--;
            return;
        }
        c.request_id = q.header("x-request-id").empty() ? rand_id("req_") : q.header("x-request-id");
        const bool anth_path = q.path.rfind("/v1/messages", 0) == 0;
        const Fmt fmt = anth_path ? Fmt::Anthropic : Fmt::OpenAI;
        @try {
            if (q.method == "OPTIONS") {
                std::string h = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
                                "Access-Control-Allow-Headers: *\r\nAccess-Control-Max-Age: 86400\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                c.status = 204;
                c.send_all(h);
            } else if (!S->api_key.empty() && q.path != "/health" && [&] {
                           std::string auth = q.header("authorization");
                           if (auth.rfind("Bearer ", 0) == 0 && auth.substr(7) == S->api_key) return false;
                           if (q.header("x-api-key") == S->api_key || q.header("api-key") == S->api_key) return false;
                           return true;
                       }()) {
                reply_error(c, fmt, 401, anth_path ? "invalid x-api-key" : "Incorrect API key provided.");
            } else if (q.method == "GET" && q.path == "/health") {
                reply_json(c, g_draining ? 503 : 200, Value::obj({{"status", g_draining ? "draining" : "ok"}, {"model", S->model_name},
                                                                  {"slots", S->slots}, {"queued", g_queued.load()}}));
            } else if (q.method == "GET" && q.path == "/v1/models") {
                reply_json(c, 200, models_list(!q.header("anthropic-version").empty()));
            } else if (q.method == "GET" && q.path.rfind("/v1/models/", 0) == 0) {
                Value l = models_list(!q.header("anthropic-version").empty());
                Value m = l["data"][0];
                m.set("id", q.path.substr(11));
                reply_json(c, 200, m);
            } else if (q.method == "GET" && (q.path == "/v1/metrics" || q.path == "/metrics")) {
                handle_metrics(c, q.path == "/metrics" || q.query_param("format") == "prometheus");
            } else if ((q.method == "GET" || q.method == "DELETE") && q.path.rfind("/v1/responses/", 0) == 0) {
                handle_responses_get(c, q);
            } else if (q.method == "POST") {
                Value j;
                std::string perr;
                if (!sj::parse(q.body, j, &perr) || !j.is_obj()) reply_error(c, fmt, 400, "body must be a JSON object (" + perr + ")");
                else if (q.path == "/v1/chat/completions" || q.path == "/chat/completions") handle_chat(c, j);
                else if (q.path == "/v1/responses" || q.path == "/responses") handle_responses(c, j);
                else if (q.path == "/v1/messages") handle_messages(c, j);
                else if (q.path == "/v1/messages/count_tokens") handle_count_tokens(c, j);
                else if (q.path == "/v1/parallel") handle_parallel(c, j);
                else if (q.path == "/tokenize" || q.path == "/v1/tokenize") handle_tokenize(c, j);
                else if (q.path == "/detokenize" || q.path == "/v1/detokenize") handle_detokenize(c, j);
                else reply_error(c, fmt, 404, "unknown path " + q.path);
            } else reply_error(c, fmt, q.path.rfind("/v1/", 0) == 0 ? 405 : 404, "unknown route " + q.method + " " + q.path);
        } @catch (NSException* e) {
            fprintf(stderr, "request %s %s failed: %s\n", q.method.c_str(), q.path.c_str(), e.reason.UTF8String);
        }
        if (!S->quiet && q.path != "/health" && q.path != "/metrics")
            fprintf(stderr, "%s %s %d %.0fms\n", q.method.c_str(), q.path.c_str(), c.status, (now_s() - t0) * 1000.0);
        close(fd);
    }
    g_open--;
}

// ------------------------------------------------------------------ main
static int g_sigpipe[2] = {-1, -1};
static void on_signal(int) {
    g_draining = true;
    if (g_sigpipe[1] >= 0) { char b = 1; ssize_t w = write(g_sigpipe[1], &b, 1); (void)w; }
}

static bool read_file(const std::string& p, std::string& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) { fprintf(stderr, "usage: undertow_serve BUNDLE [options]\n"); return 2; }
        signal(SIGPIPE, SIG_IGN);
        NSSetUncaughtExceptionHandler([](NSException* e) {
            fprintf(stderr, "uncaught exception: %s: %s\n", e.name.UTF8String, e.reason.UTF8String);
            fflush(stderr);
        });
        std::string bundle = argv[1], metal = "engine/q4mob_kernels.metal", host = "127.0.0.1", default_sampling = "model";
        int port = 8088, cache = 1024, store_mib = 1024;
        bool mtp = true;
        S = new Server();
        if (const char* k = getenv("UNDERTOW_API_KEY")) S->api_key = k;
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
            if (a == "--metal") metal = next();
            else if (a == "--host") host = next();
            else if (a == "--port") port = atoi(next().c_str());
            else if (a == "--slots" || a == "--max-slots") S->slots = atoi(next().c_str());
            else if (a == "--ctx") S->ctx = atoi(next().c_str());
            else if (a == "--cache") cache = atoi(next().c_str());
            else if (a == "--no-mtp") mtp = false;
            else if (a == "--spec-max-b") S->spec_max_b = atoi(next().c_str());
            else if (a == "--prefix-store") store_mib = atoi(next().c_str());
            else if (a == "--model") S->model_name = next();
            else if (a == "--prefill-budget") S->prefill_budget = std::max(1, atoi(next().c_str()));
            else if (a == "--api-key") S->api_key = next();
            else if (a == "--max-queue") S->max_queue = std::max(1, atoi(next().c_str()));
            else if (a == "--reasoning-default") S->reasoning_default = next();
            else if (a == "--default-sampling") default_sampling = next();
            else if (a == "--drain-timeout") S->drain_timeout = atof(next().c_str());
            else if (a == "--quiet") S->quiet = true;
            else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
        }
        if (S->reasoning_default != "off" && S->reasoning_default != "low" && S->reasoning_default != "high" && S->reasoning_default != "xhigh") {
            fprintf(stderr, "--reasoning-default must be off, low, high or xhigh\n");
            return 2;
        }
        std::string err;
        std::string tik = bundle + "/tiktoken.model", hf = bundle + "/tokenizer.json";
        bool tok_ok = access(tik.c_str(), R_OK) == 0 ? S->tok.load(tik, err) : S->tok.load_hf_json(hf, err);
        if (!tok_ok) { fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 1; }
        // sampling defaults from the model's generation_config.json
        if (default_sampling == "model") {
            std::string gc;
            Value g;
            if (read_file(bundle + "/generation_config.json", gc) && sj::parse(gc, g)) {
                if (g["do_sample"].as_bool(true) && num(g["temperature"])) S->def_temperature = float(g["temperature"].num);
                if (num(g["top_p"])) S->def_top_p = float(g["top_p"].num);
                if (num(g["top_k"])) S->def_top_k = int(g["top_k"].as_int());
            }
        }
        S->eng.set_kv_q8(true);
        double tl = now_s();
        if (!S->eng.load(bundle, metal, S->ctx, err, cache, mtp)) { fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        S->slots = std::max(1, std::min(S->slots, S->eng.max_batch_rows()));   // one batched forward holds every slot
        if (S->eng.slots_init(S->slots, err) != S->slots) { fprintf(stderr, "slots: %s\n", err.c_str()); return 1; }
        for (int s = 0; s < S->slots; ++s) S->eng.slot_release(s);
        for (int s = S->slots - 1; s >= 0; --s) S->free_slots.push_back(s);
        S->eng.set_prefix_store_mib(store_mib);
        S->spec_on = mtp && S->eng.has_mtp() && S->spec_max_b > 0;

        // control tokens: the tokenizer's own names, then the bundle's tokenizer_config.json
        std::map<std::string, int32_t> cfg_special;
        int32_t first_special = INT32_MAX;
        {
            std::string tc;
            Value t;
            if (read_file(bundle + "/tokenizer_config.json", tc) && sj::parse(tc, t)) {
                const Value& d = t["added_tokens_decoder"];
                for (size_t i = 0; i < d.keys.size(); ++i) {
                    const int32_t id = int32_t(atoi(d.keys[i].c_str()));
                    cfg_special[d.items[i]["content"].as_str()] = id;
                    if (d.items[i]["special"].as_bool()) first_special = std::min(first_special, id);
                }
            }
        }
        auto special = [&](const char* s) {
            int32_t id = S->tok.special_id(s);
            if (id < 0) { auto it = cfg_special.find(s); if (it != cfg_special.end()) id = it->second; }
            return id;
        };
        proto::Specials& sp = S->sp;
        sp.eos = S->eng.eos_token_id();
        sp.im_end = S->eng.im_end_token_id() >= 0 ? S->eng.im_end_token_id() : special("<|im_end|>");
        sp.im_start = special("<|im_start|>");
        sp.think_open = special("<think>");
        sp.think_close = special("</think>");
        sp.tool_open = special("<tool_call>");
        sp.tool_close = special("</tool_call>");
        {   // tokenizers that do not name their special tokens: read them off the reference chat template
            const auto ref = S->tok.encode_chat_user("");
            const auto asst = S->tok.encode("assistant\n");
            if (sp.im_start < 0 && !ref.empty()) sp.im_start = ref[0];
            size_t k = ref.size();
            for (size_t i = 0; i + asst.size() <= ref.size(); ++i)
                if (std::equal(asst.begin(), asst.end(), ref.begin() + long(i))) k = i + asst.size();
            if (sp.think_open < 0 && k + 2 == ref.size()) { sp.think_open = ref[k]; sp.think_close = ref[k + 1]; }
        }
        sp.by_text = {{"<|im_start|>", sp.im_start}, {"<|im_end|>", sp.im_end}, {"<think>", sp.think_open}, {"</think>", sp.think_close},
                      {"<tool_call>", sp.tool_open}, {"</tool_call>", sp.tool_close}};
        S->render.sp = sp;
        S->render.encode = [](const std::string& t) { return S->tok.encode(t); };
        const int V = S->eng.vocab_size();
        S->special_mask.assign(size_t(V), 0);
        for (int32_t x : {sp.im_start, sp.im_end, sp.eos, sp.think_open, sp.think_close, sp.tool_open, sp.tool_close})
            if (x >= 0 && x < V) S->special_mask[size_t(x)] = 1;
        for (auto& [s, id] : cfg_special) if (id >= 0 && id < V && id >= first_special) S->special_mask[size_t(id)] = 1;
        for (int32_t x = 0; x < V; ++x) if (!S->special_mask[size_t(x)] && S->tok.decode_token(x).empty()) S->special_mask[size_t(x)] = 1;

        proto::Conversation probe;
        probe.msgs.push_back(proto::Msg{"user", {"Hello"}});
        const auto tmpl_a = S->render.render(probe), tmpl_b = S->tok.encode_chat_user("Hello");
        const bool tmpl_ok = tmpl_a == tmpl_b;
        if (!tmpl_ok) {
            std::string sa, sb;
            for (int32_t x : tmpl_a) sa += std::to_string(x) + " ";
            for (int32_t x : tmpl_b) sb += std::to_string(x) + " ";
            fprintf(stderr, "template differs:\n  server: %s\n  cli:    %s\n", sa.c_str(), sb.c_str());
        }
        if (std::find_if(tmpl_a.begin(), tmpl_a.end(), [](int32_t x) { return x < 0; }) != tmpl_a.end()) {
            fprintf(stderr, "chat template has unknown special tokens; refusing to serve\n");
            return 1;
        }
        printf("undertow_serve: loaded %.2fs model=%s slots=%d ctx=%d cache=%d spec=%s(max_b=%d) prefix_store=%d MiB "
               "template=%s tools=%s reasoning-default=%s sampling=%s(t=%.2f p=%.2f k=%d) auth=%s fp=%.2f GiB\n",
               now_s() - tl, S->model_name.c_str(), S->slots, S->ctx, cache, S->spec_on ? "mtp" : "off", S->spec_max_b, store_mib,
               tmpl_ok ? "matches-cli" : "DIFFERS", sp.tool_open >= 0 ? "qwen-xml" : "off", S->reasoning_default.c_str(),
               default_sampling.c_str(), S->def_temperature, S->def_top_p, S->def_top_k, S->api_key.empty() ? "off" : "key",
               S->eng.footprint_gib());
        fflush(stdout);

        int ls = socket(AF_INET, SOCK_STREAM, 0);
        int one = 1;
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(uint16_t(port));
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
        if (bind(ls, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(ls, 256) != 0) { perror("bind/listen"); return 1; }
        printf("undertow_serve: listening on http://%s:%d\n", host.c_str(), port);
        fflush(stdout);
        if (pipe(g_sigpipe) != 0) { perror("pipe"); return 1; }
        struct sigaction sa{};
        sa.sa_handler = on_signal;
        sigemptyset(&sa.sa_mask);
        sigaction(SIGTERM, &sa, nullptr);
        sigaction(SIGINT, &sa, nullptr);
        std::thread(engine_loop).detach();
        while (!g_draining) {
            pollfd fds[2] = {{ls, POLLIN, 0}, {g_sigpipe[0], POLLIN, 0}};
            if (poll(fds, 2, 1000) <= 0 || g_draining) continue;
            if (!(fds[0].revents & POLLIN)) continue;
            int fd = accept(ls, nullptr, nullptr);
            if (fd < 0) continue;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
            std::thread(handle_conn, fd).detach();
        }
        // drain: no new connections; requests in flight finish (or the timeout passes)
        close(ls);
        printf("undertow_serve: draining %d connection(s)\n", g_open.load());
        fflush(stdout);
        const double td = now_s();
        while (g_open.load() > 0 && now_s() - td < S->drain_timeout) usleep(50 * 1000);
        printf("undertow_serve: stopped (%d left)\n", g_open.load());
        fflush(stdout);
        _exit(0);
    }
}
