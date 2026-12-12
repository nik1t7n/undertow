// undertow_serve (D31): native HTTP server over the q4mob multi-slot engine.
// usage: undertow_serve BUNDLE [--metal PATH] [--host 127.0.0.1] [--port 8088] [--slots 10] [--ctx 8192]
//                       [--cache SLOTS] [--no-mtp] [--spec-max-b N] [--prefix-store MIB] [--prefill-budget T]
//                       [--model NAME]
// Endpoints: POST /v1/chat/completions (OpenAI, SSE), POST /v1/messages (Anthropic, SSE),
//            POST /v1/parallel (one prefill, K forked branches), GET /health, GET /v1/models, GET /v1/metrics.
//
// One engine thread owns the model and runs every slot. Each iteration it prefills one piece (prefill-budget
// tokens) of the waiting request with the shortest prompt, restoring a shared prefix from the prefix store when
// one matches, then decodes all live slots together in one batched forward, so a long prompt never stalls the
// streams already running. While a single greedy request is alone (spec-max-b), it decodes with MTP drafts
// instead (exact greedy, more tokens per expert read). Client threads only parse HTTP, wait on their request's
// event queue and stream text; a dropped client cancels its slots at once.
#import <Foundation/Foundation.h>
#include "q4mob_engine.h"
#include "q4mob_tokenizer.h"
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
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <random>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

static double now_s() { return CFAbsoluteTimeGetCurrent(); }

// ------------------------------------------------------------------ requests
struct Event { int index = 0; std::string text; bool fin = false; std::string reason; };

struct Branch {
    int slot = -1;
    int32_t cur = -1;                       // last generated token, not yet fed to the model
    std::array<int32_t, 7> drafts{};
    int nd = 0;
    std::string acc;                        // all generated text
    size_t sent = 0;                        // bytes of acc already streamed
    int gen = 0;
    bool done = false;
    std::string reason;
    std::mt19937_64 rng;
};

struct Request {
    enum Kind { OpenAI, Anthropic, Parallel } kind = OpenAI;
    std::string id, model;
    std::vector<int32_t> prompt;
    float temperature = 0.0f, top_p = 1.0f;
    int top_k = 0, max_tokens = 256, n = 1;
    uint64_t seed = 0;
    std::vector<std::string> stops;
    bool stream = false, include_usage = false, hinted = false;
    std::vector<Branch> br;
    int cached_tokens = 0;
    double t_arrive = 0, t_first = 0;
    std::atomic<bool> cancelled{false};
    std::mutex m;
    std::condition_variable cv;
    std::deque<Event> evs;
    bool finished = false;
    bool greedy() const { return temperature <= 0.0f; }
    void push(Event e) {
        { std::lock_guard<std::mutex> lk(m); if (e.fin && e.index < 0) finished = true; evs.push_back(std::move(e)); }
        cv.notify_all();
    }
};
using ReqPtr = std::shared_ptr<Request>;

// ------------------------------------------------------------------ metrics
struct Metrics {
    std::mutex m;
    long requests = 0, completed = 0, cancelled = 0, tokens_out = 0, prompt_tokens = 0, cached_tokens = 0;
    long rows_steps = 0, spec_steps = 0, prefills = 0, forks = 0;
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
    std::string model_name = "undertow";
    int slots = 10, ctx = 8192, spec_max_b = 1, prefill_budget = 128;
    bool spec_on = true;
    int32_t eos = -1, im_end = -1, im_start = -1, think_open = -1, think_close = -1;
    std::mutex qm;
    std::condition_variable qcv;
    std::deque<ReqPtr> pending;
    std::vector<ReqPtr> active;
    std::vector<ReqPtr> waiting;      // taken from `pending` by the engine thread, not started yet
    ReqPtr job;                       // request whose prompt is being prefilled piece by piece
    std::vector<int> free_slots;
};
static Server* S = nullptr;

static std::string rand_id(const char* pre) {
    static std::atomic<uint64_t> ctr{0};
    char b[64];
    snprintf(b, sizeof(b), "%s%llx%04llx", pre, (unsigned long long)(time(nullptr)), (unsigned long long)(ctr++ & 0xffff));
    return b;
}

// ------------------------------------------------------------------ chat template
static void append(std::vector<int32_t>& v, const std::vector<int32_t>& x) { v.insert(v.end(), x.begin(), x.end()); }
static std::vector<int32_t> chat_tokens(const std::vector<std::pair<std::string, std::string>>& msgs, std::string system) {
    if (S->tok.has_chat_format()) return S->tok.encode_chat(msgs, system);  // D32: the model's own template
    std::vector<int32_t> out;
    auto turn = [&](const std::string& role, const std::string& content) {
        out.push_back(S->im_start);
        append(out, S->tok.encode(role + "\n"));
        append(out, S->tok.encode(content));
        out.push_back(S->im_end);
        append(out, S->tok.encode("\n"));
    };
    if (system.empty()) system = "Reasoning effort is set to off.";
    turn("system", system);
    for (auto& m : msgs) turn(m.first, m.second);
    out.push_back(S->im_start);
    append(out, S->tok.encode("assistant\n"));
    if (S->think_open >= 0 && S->think_close >= 0) { out.push_back(S->think_open); out.push_back(S->think_close); }
    return out;
}

static std::string content_text(id c) {  // string, or an array of {type:"text", text}
    if ([c isKindOfClass:[NSString class]]) return [(NSString*)c UTF8String];
    std::string s;
    if ([c isKindOfClass:[NSArray class]])
        for (id part in (NSArray*)c)
            if ([part isKindOfClass:[NSDictionary class]] && [part[@"text"] isKindOfClass:[NSString class]]) s += [part[@"text"] UTF8String];
    return s;
}

// ------------------------------------------------------------------ sampling
static int32_t sample(const float* lg, int V, float temp, float top_p, int top_k, std::mt19937_64& rng) {
    // Exact temperature / top-k / top-p sampling. The nucleus is searched among the 4096 most likely tokens
    // first; only if they do not reach top_p does the full vocabulary get sorted, so the result is exact.
    float mx = lg[0];
    for (int i = 1; i < V; ++i) mx = std::max(mx, lg[i]);
    const float inv_t = 1.0f / std::max(temp, 1e-5f);
    std::vector<int32_t> idx(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) idx[size_t(i)] = i;
    auto by_logit = [&](int32_t a, int32_t b) { return lg[a] > lg[b]; };
    int K = (top_k > 0) ? std::min(top_k, V) : V;
    auto pick = [&](int M) -> int32_t {
        double z = 0;
        for (int i = 0; i < V; ++i) z += std::exp(double((lg[i] - mx) * inv_t));
        std::vector<double> p(static_cast<size_t>(M));
        double cum = 0, kept = 0;
        int cut = M;
        for (int i = 0; i < M; ++i) {
            p[size_t(i)] = std::exp(double((lg[idx[size_t(i)]] - mx) * inv_t)) / z;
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

// ------------------------------------------------------------------ engine thread
static void finish_branch(Request& r, int bi, const std::string& reason) {
    Branch& b = r.br[size_t(bi)];
    if (b.done) return;
    b.done = true;
    b.reason = reason;
    if (b.slot >= 0) { S->eng.slot_release(b.slot); S->free_slots.push_back(b.slot); b.slot = -1; }
    Event e; e.index = bi; e.fin = true; e.reason = reason;
    if (b.sent < b.acc.size() && reason != "stop_seq") e.text = b.acc.substr(b.sent);
    r.push(e);
    bool all = true;
    for (auto& x : r.br) all = all && x.done;
    if (all) {
        Event f; f.index = -1; f.fin = true;
        r.push(f);
        std::lock_guard<std::mutex> lk(g_metrics.m);
        if (r.cancelled) g_metrics.cancelled++; else g_metrics.completed++;
    }
}

static size_t utf8_safe_end(const std::string& s, size_t end) {  // do not cut a multi-byte character
    size_t i = end, back = 0;
    while (i > 0 && back < 4 && (uint8_t(s[i - 1]) & 0xC0) == 0x80) { --i; ++back; }
    if (i == 0) return end;
    uint8_t lead = uint8_t(s[i - 1]);
    size_t need = (lead >= 0xF0) ? 4 : (lead >= 0xE0) ? 3 : (lead >= 0xC0) ? 2 : 1;
    return (back + 1 >= need) ? end : i - 1;
}

static void on_token(Request& r, int bi, int32_t t) {
    Branch& b = r.br[size_t(bi)];
    if (b.done) return;
    if (t == S->eos || (S->im_end >= 0 && t == S->im_end)) { finish_branch(r, bi, "stop"); return; }
    b.gen++;
    b.cur = t;
    b.acc += S->tok.decode_token(t);
    {
        std::lock_guard<std::mutex> lk(g_metrics.m);
        g_metrics.tokens_out++;
        g_metrics.window.emplace_back(now_s(), 1);
    }
    // stop sequences: stream everything that can no longer turn into one
    size_t safe = b.acc.size();
    for (auto& st : r.stops) {
        if (st.empty()) continue;
        size_t from = b.sent > st.size() ? b.sent - st.size() : 0;
        size_t at = b.acc.find(st, from);
        if (at != std::string::npos) {
            if (at > b.sent) { Event e; e.index = bi; e.text = b.acc.substr(b.sent, at - b.sent); r.push(e); }
            b.sent = b.acc.size();
            finish_branch(r, bi, "stop_seq");
            return;
        }
        for (size_t k = std::min(st.size() - 1, b.acc.size()); k > 0; --k)
            if (b.acc.compare(b.acc.size() - k, k, st, 0, k) == 0) { safe = std::min(safe, b.acc.size() - k); break; }
    }
    safe = utf8_safe_end(b.acc, safe);
    if (safe > b.sent) { Event e; e.index = bi; e.text = b.acc.substr(b.sent, safe - b.sent); r.push(e); b.sent = safe; }
    if (b.gen >= r.max_tokens) { finish_branch(r, bi, "length"); return; }
    if (b.slot >= 0 && S->eng.slot_pos(b.slot) + 10 >= S->ctx) finish_branch(r, bi, "length");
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
    std::vector<int32_t> firsts(size_t(K), first);
    if (!r.greedy()) {
        const float* lg = S->eng.logits_row(0);
        for (int k = 0; k < K; ++k) firsts[size_t(k)] = sample(lg, S->eng.vocab_size(), r.temperature, r.top_p, r.top_k, r.br[size_t(k)].rng);
    }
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
    S->active.push_back(rp);
    for (int k = 0; k < K; ++k) on_token(r, k, firsts[size_t(k)]);
}

static double g_job_pf_s = 0;

static void begin_job(const ReqPtr& rp) {
    Request& r = *rp;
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
    // alone and greedy: prefill with MTP priming in one go (nobody is waiting), then decode speculatively
    const bool spec = S->spec_on && r.greedy() && K == 1 && live_branches() + K <= S->spec_max_b && S->waiting.empty();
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
            all_spec = all_spec && rp->greedy() && S->eng.slot_spec_ready(b.slot);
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
            for (int k = 0; k < e && !b.done; ++k) on_token(*it.r, it.bi, out[k]);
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
        int32_t t = out[k];
        if (!r.greedy()) t = sample(S->eng.logits_row(int(k)), S->eng.vocab_size(), r.temperature, r.top_p, r.top_k, r.br[size_t(items[k].bi)].rng);
        on_token(r, items[k].bi, t);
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
                if ((*it)->cancelled) { Event f; f.index = -1; f.fin = true; (*it)->push(f); it = S->waiting.erase(it); continue; }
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
struct Conn {
    int fd;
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

static std::string json_str(id obj) {
    NSData* d = [NSJSONSerialization dataWithJSONObject:obj options:0 error:nil];
    return d ? std::string((const char*)d.bytes, d.length) : std::string("{}");
}
static NSString* ns(const std::string& s) {
    NSString* r = [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
    return r ? r : @"";
}
static std::string http_head(int code, const char* ctype, long len) {
    const char* msg = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 404 ? "Not Found" : code == 503 ? "Service Unavailable" : "Error";
    char b[256];
    if (len >= 0) snprintf(b, sizeof(b), "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %ld\r\nConnection: close\r\n\r\n", code, msg, ctype, len);
    else snprintf(b, sizeof(b), "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n", code, msg, ctype);
    return b;
}
static void reply_json(Conn& c, int code, id obj) {
    std::string body = json_str(obj);
    c.send_all(http_head(code, "application/json", long(body.size())) + body);
}
static void reply_error(Conn& c, int code, const std::string& msg) {
    reply_json(c, code, @{@"error": @{@"message": ns(msg), @"type": @"invalid_request_error"}});
}

static std::string finish_openai(const std::string& r) { return r == "stop_seq" ? "stop" : r == "cancelled" ? "stop" : r; }
static std::string finish_anthropic(const std::string& r) {
    return r == "length" ? "max_tokens" : r == "stop_seq" ? "stop_sequence" : "end_turn";
}

// Waits for the request's events and streams / collects them. Returns false if the client went away.
static bool pump(Conn& c, Request& r, const std::function<bool(const Event&)>& on_ev) {
    for (;;) {
        std::deque<Event> evs;
        {
            std::unique_lock<std::mutex> lk(r.m);
            r.cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return !r.evs.empty(); });
            evs.swap(r.evs);
        }
        for (auto& e : evs) {
            if (e.fin && e.index < 0) return true;
            if (!on_ev(e)) { r.cancelled = true; S->qcv.notify_all(); return false; }
        }
        if (evs.empty() && c.hung_up()) { r.cancelled = true; S->qcv.notify_all(); return false; }
    }
}

static void submit(const ReqPtr& r) {
    r->t_arrive = now_s();
    { std::lock_guard<std::mutex> lk(g_metrics.m); g_metrics.requests++; }
    { std::lock_guard<std::mutex> lk(S->qm); S->pending.push_back(r); }
    S->qcv.notify_all();
}

static void parse_sampling(NSDictionary* j, Request& r, bool anthropic) {
    if ([j[@"temperature"] isKindOfClass:[NSNumber class]]) r.temperature = [j[@"temperature"] floatValue];
    if ([j[@"top_p"] isKindOfClass:[NSNumber class]]) r.top_p = [j[@"top_p"] floatValue];
    if ([j[@"top_k"] isKindOfClass:[NSNumber class]]) r.top_k = [j[@"top_k"] intValue];
    if ([j[@"seed"] isKindOfClass:[NSNumber class]]) r.seed = [j[@"seed"] unsignedLongLongValue];
    else r.seed = uint64_t(now_s() * 1e6);
    id mt = j[@"max_completion_tokens"] ?: j[@"max_tokens"];
    if ([mt isKindOfClass:[NSNumber class]]) r.max_tokens = std::max(1, [mt intValue]);
    if ([j[@"stream"] isKindOfClass:[NSNumber class]]) r.stream = [j[@"stream"] boolValue];
    id st = anthropic ? j[@"stop_sequences"] : j[@"stop"];
    if ([st isKindOfClass:[NSString class]]) r.stops.push_back([(NSString*)st UTF8String]);
    else if ([st isKindOfClass:[NSArray class]]) for (id x in (NSArray*)st) if ([x isKindOfClass:[NSString class]]) r.stops.push_back([(NSString*)x UTF8String]);
    if ([j[@"stream_options"] isKindOfClass:[NSDictionary class]]) r.include_usage = [j[@"stream_options"][@"include_usage"] boolValue];
    r.model = [j[@"model"] isKindOfClass:[NSString class]] ? [(NSString*)j[@"model"] UTF8String] : S->model_name;
}

static bool parse_messages(NSDictionary* j, Request& r, std::string& err) {
    std::vector<std::pair<std::string, std::string>> msgs;
    std::string system;
    if ([j[@"system"] isKindOfClass:[NSString class]] || [j[@"system"] isKindOfClass:[NSArray class]]) system = content_text(j[@"system"]);
    if ([j[@"messages"] isKindOfClass:[NSArray class]]) {
        for (id m in (NSArray*)j[@"messages"]) {
            if (![m isKindOfClass:[NSDictionary class]]) continue;
            std::string role = [m[@"role"] isKindOfClass:[NSString class]] ? [(NSString*)m[@"role"] UTF8String] : "user";
            std::string text = content_text(m[@"content"]);
            if (role == "system" || role == "developer") { system += (system.empty() ? "" : "\n") + text; continue; }
            msgs.emplace_back(role, text);
        }
    } else if ([j[@"prompt"] isKindOfClass:[NSString class]]) {
        msgs.emplace_back("user", [(NSString*)j[@"prompt"] UTF8String]);
    }
    if (msgs.empty()) { err = "messages (or prompt) is required"; return false; }
    r.prompt = chat_tokens(msgs, system);
    if (int(r.prompt.size()) + 16 >= S->ctx) { err = "prompt is longer than the context (" + std::to_string(S->ctx) + " tokens)"; return false; }
    r.max_tokens = std::min(r.max_tokens, S->ctx - int(r.prompt.size()) - 12);
    return true;
}

static void handle_openai(Conn& c, NSDictionary* j) {
    auto r = std::make_shared<Request>();
    r->kind = Request::OpenAI;
    r->id = rand_id("chatcmpl-");
    parse_sampling(j, *r, false);
    if ([j[@"n"] isKindOfClass:[NSNumber class]]) r->n = std::max(1, [j[@"n"] intValue]);
    std::string err;
    if (!parse_messages(j, *r, err)) { reply_error(c, 400, err); return; }
    if (r->n > S->slots) { reply_error(c, 400, "n is larger than the number of slots"); return; }
    submit(r);
    const long created = long(time(nullptr));
    NSString* rid = ns(r->id);
    NSString* model = ns(r->model);
    auto usage = [&]() {
        int out = 0;
        for (auto& b : r->br) out += b.gen;
        return @{@"prompt_tokens": @(r->prompt.size()), @"completion_tokens": @(out), @"total_tokens": @(int(r->prompt.size()) + out),
                 @"prompt_tokens_details": @{@"cached_tokens": @(r->cached_tokens)}};
    };
    if (r->stream) {
        if (!c.send_all(http_head(200, "text/event-stream", -1))) { r->cancelled = true; return; }
        std::vector<bool> role_sent(size_t(r->n), false);
        bool ok = pump(c, *r, [&](const Event& e) {
            NSMutableDictionary* delta = [NSMutableDictionary dictionary];
            if (!role_sent[size_t(e.index)]) { delta[@"role"] = @"assistant"; role_sent[size_t(e.index)] = true; }
            if (!e.text.empty()) delta[@"content"] = ns(e.text);
            id fr = e.fin ? (id)ns(finish_openai(e.reason)) : (id)[NSNull null];
            NSDictionary* ch = @{@"id": rid, @"object": @"chat.completion.chunk", @"created": @(created), @"model": model,
                                 @"choices": @[@{@"index": @(e.index), @"delta": delta, @"finish_reason": fr}]};
            return c.send_all("data: " + json_str(ch) + "\n\n");
        });
        if (!ok) return;
        if (r->include_usage)
            c.send_all("data: " + json_str(@{@"id": rid, @"object": @"chat.completion.chunk", @"created": @(created), @"model": model,
                                             @"choices": @[], @"usage": usage()}) + "\n\n");
        c.send_all("data: [DONE]\n\n");
        return;
    }
    std::vector<std::string> text(size_t(r->n));
    std::vector<std::string> fin(size_t(r->n), "stop");
    if (!pump(c, *r, [&](const Event& e) { text[size_t(e.index)] += e.text; if (e.fin) fin[size_t(e.index)] = finish_openai(e.reason); return true; })) return;
    NSMutableArray* choices = [NSMutableArray array];
    for (int k = 0; k < r->n; ++k)
        [choices addObject:@{@"index": @(k), @"message": @{@"role": @"assistant", @"content": ns(text[size_t(k)])}, @"finish_reason": ns(fin[size_t(k)])}];
    reply_json(c, 200, @{@"id": rid, @"object": @"chat.completion", @"created": @(created), @"model": model, @"choices": choices, @"usage": usage()});
}

static void handle_anthropic(Conn& c, NSDictionary* j) {
    auto r = std::make_shared<Request>();
    r->kind = Request::Anthropic;
    r->id = rand_id("msg_");
    parse_sampling(j, *r, true);
    std::string err;
    if (!parse_messages(j, *r, err)) { reply_error(c, 400, err); return; }
    submit(r);
    NSString* rid = ns(r->id);
    NSString* model = ns(r->model);
    if (r->stream) {
        if (!c.send_all(http_head(200, "text/event-stream", -1))) { r->cancelled = true; return; }
        auto ev = [&](const char* name, id obj) { return c.send_all(std::string("event: ") + name + "\ndata: " + json_str(obj) + "\n\n"); };
        bool started = false;
        std::string reason = "end_turn";
        bool ok = pump(c, *r, [&](const Event& e) {
            if (!started) {
                started = true;
                if (!ev("message_start", @{@"type": @"message_start", @"message": @{@"id": rid, @"type": @"message", @"role": @"assistant",
                        @"model": model, @"content": @[], @"stop_reason": [NSNull null], @"stop_sequence": [NSNull null],
                        @"usage": @{@"input_tokens": @(r->prompt.size()), @"output_tokens": @0, @"cache_read_input_tokens": @(r->cached_tokens)}}})) return false;
                if (!ev("content_block_start", @{@"type": @"content_block_start", @"index": @0, @"content_block": @{@"type": @"text", @"text": @""}})) return false;
            }
            if (!e.text.empty() && !ev("content_block_delta", @{@"type": @"content_block_delta", @"index": @0,
                                                                 @"delta": @{@"type": @"text_delta", @"text": ns(e.text)}})) return false;
            if (e.fin) reason = finish_anthropic(e.reason);
            return true;
        });
        if (!ok) return;
        ev("content_block_stop", @{@"type": @"content_block_stop", @"index": @0});
        ev("message_delta", @{@"type": @"message_delta", @"delta": @{@"stop_reason": ns(reason), @"stop_sequence": [NSNull null]},
                              @"usage": @{@"output_tokens": @(r->br.empty() ? 0 : r->br[0].gen)}});
        ev("message_stop", @{@"type": @"message_stop"});
        return;
    }
    std::string text, reason = "end_turn";
    if (!pump(c, *r, [&](const Event& e) { text += e.text; if (e.fin) reason = finish_anthropic(e.reason); return true; })) return;
    reply_json(c, 200, @{@"id": rid, @"type": @"message", @"role": @"assistant", @"model": model,
                         @"content": @[@{@"type": @"text", @"text": ns(text)}], @"stop_reason": ns(reason), @"stop_sequence": [NSNull null],
                         @"usage": @{@"input_tokens": @(r->prompt.size()), @"output_tokens": @(r->br.empty() ? 0 : r->br[0].gen),
                                     @"cache_read_input_tokens": @(r->cached_tokens)}});
}

static void handle_parallel(Conn& c, NSDictionary* j) {
    auto r = std::make_shared<Request>();
    r->kind = Request::Parallel;
    r->id = rand_id("par-");
    parse_sampling(j, *r, false);
    id n = j[@"n"] ?: j[@"branches"];
    r->n = [n isKindOfClass:[NSNumber class]] ? std::max(1, [n intValue]) : 4;
    std::string err;
    if (!parse_messages(j, *r, err)) { reply_error(c, 400, err); return; }
    if (r->n > S->slots) { reply_error(c, 400, "n is larger than the number of slots"); return; }
    submit(r);
    NSString* rid = ns(r->id);
    if (r->stream) {
        if (!c.send_all(http_head(200, "text/event-stream", -1))) { r->cancelled = true; return; }
        if (!pump(c, *r, [&](const Event& e) {
                NSDictionary* ch = @{@"id": rid, @"object": @"parallel.chunk", @"index": @(e.index), @"delta": ns(e.text),
                                     @"finish_reason": e.fin ? (id)ns(finish_openai(e.reason)) : (id)[NSNull null]};
                return c.send_all("data: " + json_str(ch) + "\n\n");
            })) return;
        c.send_all("data: [DONE]\n\n");
        return;
    }
    std::vector<std::string> text(size_t(r->n));
    std::vector<std::string> fin(size_t(r->n), "stop");
    if (!pump(c, *r, [&](const Event& e) { text[size_t(e.index)] += e.text; if (e.fin) fin[size_t(e.index)] = finish_openai(e.reason); return true; })) return;
    NSMutableArray* choices = [NSMutableArray array];
    int out = 0;
    for (int k = 0; k < r->n; ++k) {
        out += r->br[size_t(k)].gen;
        [choices addObject:@{@"index": @(k), @"text": ns(text[size_t(k)]), @"finish_reason": ns(fin[size_t(k)]),
                             @"completion_tokens": @(r->br[size_t(k)].gen)}];
    }
    reply_json(c, 200, @{@"id": rid, @"object": @"parallel.completion", @"model": ns(r->model), @"choices": choices,
                         @"usage": @{@"prompt_tokens": @(r->prompt.size()), @"prefilled_once": @YES, @"completion_tokens": @(out),
                                     @"prompt_tokens_details": @{@"cached_tokens": @(r->cached_tokens)}}});
}

static void handle_metrics(Conn& c) {
    std::lock_guard<std::mutex> lk(g_metrics.m);
    const double t = now_s();
    int recent = 0;
    for (auto& w : g_metrics.window) if (w.first >= t - 5.0) recent += w.second;
    const long started = g_metrics.prefills;
    reply_json(c, 200, @{@"uptime_s": @(t - g_metrics.t0), @"slots": @(S->slots), @"active_slots": @(g_metrics.active),
                         @"queued": @(g_metrics.queued), @"requests": @(g_metrics.requests), @"completed": @(g_metrics.completed),
                         @"cancelled": @(g_metrics.cancelled), @"tokens_out": @(g_metrics.tokens_out),
                         @"tokens_per_s_5s": @(recent / 5.0), @"prompt_tokens": @(g_metrics.prompt_tokens),
                         @"cached_prompt_tokens": @(g_metrics.cached_tokens), @"prefills": @(started), @"forks": @(g_metrics.forks),
                         @"ttft_avg_ms": @(started ? 1000.0 * g_metrics.ttft_sum / started : 0.0),
                         @"prefill_s": @(g_metrics.prefill_s), @"decode_s": @(g_metrics.decode_s),
                         @"batched_steps": @(g_metrics.rows_steps), @"speculative_steps": @(g_metrics.spec_steps),
                         @"footprint_gib": @(g_metrics.fp_gib), @"slots_state_mib": @(g_metrics.slots_mib),
                         @"prefix_store_entries": @(g_metrics.store_entries), @"prefix_store_mib": @(g_metrics.store_mib),
                         @"prefix_store_hits": @(g_metrics.store_hits)});
}

static void handle_conn(int fd) {
    @autoreleasepool {
        Conn c{fd};
        std::string buf;
        char tmp[16384];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) { close(fd); return; }
            buf.append(tmp, size_t(n));
            hdr_end = buf.find("\r\n\r\n");
            if (buf.size() > (1u << 20) && hdr_end == std::string::npos) { close(fd); return; }
        }
        std::string head = buf.substr(0, hdr_end);
        std::string method = head.substr(0, head.find(' '));
        size_t p1 = head.find(' ') + 1;
        std::string path = head.substr(p1, head.find(' ', p1) - p1);
        if (size_t q = path.find('?'); q != std::string::npos) path.resize(q);
        long clen = 0;
        {
            std::string lower = head;
            std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
            size_t k = lower.find("content-length:");
            if (k != std::string::npos) clen = atol(head.c_str() + k + 15);
        }
        std::string body = buf.substr(hdr_end + 4);
        while (long(body.size()) < clen && clen < (64l << 20)) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            body.append(tmp, size_t(n));
        }
        @try {
        if (method == "GET" && path == "/health") reply_json(c, 200, @{@"status": @"ok", @"model": ns(S->model_name)});
        else if (method == "GET" && path == "/v1/models")
            reply_json(c, 200, @{@"object": @"list", @"data": @[@{@"id": ns(S->model_name), @"object": @"model", @"owned_by": @"undertow",
                                                                  @"context_length": @(S->ctx), @"slots": @(S->slots)}]});
        else if (method == "GET" && path == "/v1/metrics") handle_metrics(c);
        else if (method == "POST") {
            NSData* d = [NSData dataWithBytes:body.data() length:body.size()];
            id j = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
            if (![j isKindOfClass:[NSDictionary class]]) reply_error(c, 400, "body must be a JSON object");
            else if (path == "/v1/chat/completions") handle_openai(c, j);
            else if (path == "/v1/messages") handle_anthropic(c, j);
            else if (path == "/v1/parallel") handle_parallel(c, j);
            else reply_error(c, 404, "unknown path " + path);
        } else reply_error(c, 404, "unknown path " + path);
        } @catch (NSException* e) {
            fprintf(stderr, "request %s %s failed: %s\n", method.c_str(), path.c_str(), e.reason.UTF8String);
        }
        close(fd);
    }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) { fprintf(stderr, "usage: undertow_serve BUNDLE [options]\n"); return 2; }
        signal(SIGPIPE, SIG_IGN);
        NSSetUncaughtExceptionHandler([](NSException* e) {
            fprintf(stderr, "uncaught exception: %s: %s\n", e.name.UTF8String, e.reason.UTF8String);
            fflush(stderr);
        });
        std::string bundle = argv[1], metal = "engine/q4mob_kernels.metal", host = "127.0.0.1";
        int port = 8088, cache = 1024, store_mib = 1024;
        bool mtp = true;
        S = new Server();
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
            if (a == "--metal") metal = next();
            else if (a == "--host") host = next();
            else if (a == "--port") port = atoi(next().c_str());
            else if (a == "--slots") S->slots = atoi(next().c_str());
            else if (a == "--ctx") S->ctx = atoi(next().c_str());
            else if (a == "--cache") cache = atoi(next().c_str());
            else if (a == "--no-mtp") mtp = false;
            else if (a == "--spec-max-b") S->spec_max_b = atoi(next().c_str());
            else if (a == "--prefix-store") store_mib = atoi(next().c_str());
            else if (a == "--model") S->model_name = next();
            else if (a == "--prefill-budget") S->prefill_budget = std::max(1, atoi(next().c_str()));
        }
        std::string err;
        std::string tik = bundle + "/tiktoken.model", hf = bundle + "/tokenizer.json";
        bool tok_ok = [[NSFileManager defaultManager] fileExistsAtPath:ns(tik)] ? S->tok.load(tik, err) : S->tok.load_hf_json(hf, err);
        if (!tok_ok) { fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 1; }
        S->eng.set_kv_q8(true);
        double tl = now_s();
        if (!S->eng.load(bundle, metal, S->ctx, err, cache, mtp)) { fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        S->slots = std::max(1, std::min(S->slots, S->eng.max_batch_rows()));   // one batched forward holds every slot
        if (S->eng.slots_init(S->slots, err) != S->slots) { fprintf(stderr, "slots: %s\n", err.c_str()); return 1; }
        for (int s = 0; s < S->slots; ++s) S->eng.slot_release(s);
        for (int s = S->slots - 1; s >= 0; --s) S->free_slots.push_back(s);
        S->eng.set_prefix_store_mib(store_mib);
        S->spec_on = mtp && S->eng.has_mtp() && S->spec_max_b > 0;
        S->eos = S->eng.eos_token_id();
        S->im_end = S->eng.im_end_token_id() >= 0 ? S->eng.im_end_token_id() : S->tok.special_id("<|im_end|>");
        S->im_start = S->tok.special_id("<|im_start|>");
        S->think_open = S->tok.special_id("<think>");
        S->think_close = S->tok.special_id("</think>");
        {   // tokenizers that do not name their special tokens: read them off the reference chat template
            const auto ref = S->tok.encode_chat_user("");
            const auto asst = S->tok.encode("assistant\n");
            if (S->im_start < 0 && !ref.empty()) S->im_start = ref[0];
            size_t k = ref.size();
            for (size_t i = 0; i + asst.size() <= ref.size(); ++i)
                if (std::equal(asst.begin(), asst.end(), ref.begin() + long(i))) k = i + asst.size();
            if (S->think_open < 0 && k + 2 == ref.size()) { S->think_open = ref[k]; S->think_close = ref[k + 1]; }
        }
        const auto tmpl_a = chat_tokens({{"user", "Hello"}}, ""), tmpl_b = S->tok.encode_chat_user("Hello");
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
               "template=%s fp=%.2f GiB\n", now_s() - tl, S->model_name.c_str(), S->slots, S->ctx, cache,
               S->spec_on ? "mtp" : "off", S->spec_max_b, store_mib, tmpl_ok ? "matches-cli" : "DIFFERS", S->eng.footprint_gib());
        fflush(stdout);

        int ls = socket(AF_INET, SOCK_STREAM, 0);
        int one = 1;
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(uint16_t(port));
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
        if (bind(ls, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(ls, 128) != 0) { perror("bind/listen"); return 1; }
        printf("undertow_serve: listening on http://%s:%d\n", host.c_str(), port);
        fflush(stdout);
        std::thread(engine_loop).detach();
        for (;;) {
            int fd = accept(ls, nullptr, nullptr);
            if (fd < 0) continue;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
            std::thread(handle_conn, fd).detach();
        }
    }
}
