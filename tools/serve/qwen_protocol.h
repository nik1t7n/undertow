// Qwen4 chat protocol for the server (D34): one conversation model shared by the OpenAI Chat, OpenAI Responses
// and Anthropic Messages front ends, rendered to token ids exactly like the model's own reference encoder
// (encoding_qwen4.py, Qwen4ChatEncoder.encode + to_tokens), and an incremental parser that turns generated
// token ids back into reasoning text, answer text and tool calls while they stream.
//
// Rendering rules taken from the reference encoder:
//   - a "Reasoning effort is set to <off|low|high|xhigh>." system turn always comes first; tool schemas are
//     appended to that turn ("# Tools ... <tools>{json}</tools> ... <tool_call>example</tool_call>");
//   - protocol delimiters are control tokens, every piece of client text is encoded as plain data, so text can
//     never inject a control token; each content part is its own segment;
//   - assistant history: <think>{reasoning.strip()}</think>{content trimmed}<tool_call>\n<function=NAME>\n
//     <parameter=K>\nV\n</parameter>\n...</function>\n</tool_call><|im_end|>\n (V raw for strings, Python
//     json.dumps otherwise);
//   - tool results: <|im_start|>tool\n{content}\n<|im_end|>\n, reordered to the order of the calls they answer;
//   - generation prompt: <|im_start|>assistant\n<think> plus </think> when reasoning is off.
// Output parsing uses the control token ids as boundaries (like parse_assistant_response_ids). Tool call bodies
// in the XML form above stream their arguments as JSON while they are generated; a JSON body
// ({"name":..., "arguments":...}, the Hermes / Qwen2.5 form) is also understood.
#pragma once
#include "json.h"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace proto {

struct ToolCall {
    std::string id, name;
    sj::Value args;           // object; for arguments that are not a JSON object: string with the raw text
};
struct Msg {
    std::string role;                        // system / user / assistant / tool
    std::vector<std::string> parts;          // content parts (each one is its own data segment)
    std::string reasoning;                   // assistant: reasoning text of that turn
    std::vector<ToolCall> calls;             // assistant: tool calls
    std::string tool_call_id;                // tool: the call it answers
    bool has_content() const { for (auto& p : parts) if (!p.empty()) return true; return false; }
    std::string text() const { std::string s; for (auto& p : parts) s += p; return s; }
};
struct Conversation {
    std::vector<Msg> msgs;
    std::vector<sj::Value> tools;            // normalized {"type":"function","function":{name, description, parameters}}
    std::string effort = "off";              // off / low / high / xhigh
};

struct Specials {
    int32_t im_start = -1, im_end = -1, eos = -1, think_open = -1, think_close = -1, tool_open = -1, tool_close = -1;
    std::vector<std::pair<std::string, int32_t>> by_text;   // control tokens recognized in scaffolding text
};

inline bool is_ws(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\f' || c == '\v'; }
inline std::string strip(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && is_ws(s[a])) ++a;
    while (b > a && is_ws(s[b - 1])) --b;
    return s.substr(a, b - a);
}
inline bool all_ws(const std::string& s) { for (char c : s) if (!is_ws(c)) return false; return true; }

// Reasoning-effort controls: the reference THINKING_MAPPING over (enable_thinking, reasoning_effort).
// Returns "" for a conflicting pair. effort "" means not given.
inline std::string effective_effort(int enable_thinking /* -1 unset, 0, 1 */, const std::string& effort) {
    if (enable_thinking < 0) return effort.empty() ? "high" : effort;
    if (enable_thinking == 0) return (effort.empty() || effort == "off") ? "off" : "";
    if (effort == "off") return "";
    return effort.empty() ? "high" : effort;
}
// OpenAI effort names onto the four Qwen4 levels.
inline std::string map_openai_effort(const std::string& e) {
    if (e == "none" || e == "minimal" || e == "off") return "off";
    if (e == "low") return "low";
    if (e == "medium" || e == "high") return "high";
    if (e == "xhigh" || e == "max") return "xhigh";
    return "";
}

// Tool schema lookup for the output parser: which parameters are strings (streamed raw, never JSON-decoded).
struct ToolIndex {
    std::map<std::string, std::map<std::string, std::string>> types;   // tool -> param -> JSON schema type
    std::string param_type(const std::string& tool, const std::string& p) const {
        auto t = types.find(tool);
        if (t == types.end()) return "";
        auto q = t->second.find(p);
        return q == t->second.end() ? "" : q->second;
    }
    static ToolIndex from(const std::vector<sj::Value>& tools) {
        ToolIndex ix;
        for (auto& t : tools) {
            const sj::Value& fn = t["function"];
            auto& m = ix.types[fn["name"].as_str()];
            const sj::Value& props = fn["parameters"]["properties"];
            for (size_t i = 0; i < props.keys.size(); ++i) {
                const sj::Value& ty = props.items[i]["type"];
                if (ty.is_str()) m[props.keys[i]] = ty.str;
                else if (ty.is_arr() && ty.size() == 1) m[props.keys[i]] = ty[0].as_str();
                else if (ty.is_arr()) m[props.keys[i]] = "mixed";
            }
        }
        return ix;
    }
};

// ------------------------------------------------------------------ rendering
class Renderer {
public:
    std::function<std::vector<int32_t>(const std::string&)> encode;   // plain text -> ids (no control tokens)
    Specials sp;

    std::vector<int32_t> render(const Conversation& c, bool add_generation_prompt = true) const {
        std::vector<int32_t> out;
        std::vector<Msg> msgs = reorder_tool_results(c.msgs);
        Msg eff;
        eff.role = "system";
        eff.parts.push_back("Reasoning effort is set to " + c.effort + ".");
        msgs.insert(msgs.begin(), eff);
        for (size_t i = 0; i < msgs.size(); ++i) {
            const Msg& m = msgs[i];
            if (m.role == "system") {
                scaffold(out, "<|im_start|>system\n");
                bool any = false;
                for (auto& p : m.parts) { data(out, p); any = any || !p.empty(); }
                if (i == 0 && !c.tools.empty()) {
                    if (any) scaffold(out, "\n\n");
                    tools_block(out, c.tools);
                }
                scaffold(out, "<|im_end|>\n");
            } else if (m.role == "user") {
                scaffold(out, "<|im_start|>user\n");
                for (auto& p : m.parts) data(out, p);
                scaffold(out, "<|im_end|>\n");
            } else if (m.role == "tool") {
                scaffold(out, "<|im_start|>tool\n");
                for (auto& p : m.parts) data(out, p);
                scaffold(out, "\n<|im_end|>\n");
            } else if (m.role == "assistant") {
                scaffold(out, "<|im_start|>assistant\n");
                // trim the outer whitespace of the content field (first and last non-empty data segment)
                std::vector<std::string> parts = m.parts;
                for (auto& p : parts) { if (p.empty()) continue; size_t a = 0; while (a < p.size() && is_ws(p[a])) ++a; p.erase(0, a); if (!p.empty()) break; }
                for (size_t k = parts.size(); k-- > 0;) {
                    auto& p = parts[k];
                    if (p.empty()) continue;
                    size_t b = p.size(); while (b > 0 && is_ws(p[b - 1])) --b; p.resize(b);
                    if (!p.empty()) break;
                }
                scaffold(out, "<think>");
                data(out, strip(m.reasoning));
                scaffold(out, "</think>");
                for (auto& p : parts) data(out, p);
                for (auto& tc : m.calls) {
                    scaffold(out, "<tool_call>\n");
                    data(out, call_body(tc));
                    scaffold(out, "</tool_call>");
                }
                scaffold(out, "<|im_end|>");
                scaffold(out, "\n");
            }
        }
        if (add_generation_prompt) {
            scaffold(out, "<|im_start|>assistant\n");
            scaffold(out, "<think>");
            if (c.effort == "off") scaffold(out, "</think>");
        }
        return out;
    }

    // Scaffolding text: control-token strings become control tokens, the rest is encoded as text.
    void scaffold(std::vector<int32_t>& out, const std::string& text) const {
        size_t i = 0, start = 0;
        while (i < text.size()) {
            bool hit = false;
            if (text[i] == '<')
                for (auto& [s, id] : sp.by_text)
                    if (id >= 0 && text.compare(i, s.size(), s) == 0) {
                        data(out, text.substr(start, i - start));
                        out.push_back(id);
                        i += s.size();
                        start = i;
                        hit = true;
                        break;
                    }
            if (!hit) ++i;
        }
        data(out, text.substr(start));
    }
    void data(std::vector<int32_t>& out, const std::string& text) const {
        if (text.empty()) return;
        auto ids = encode(text);
        out.insert(out.end(), ids.begin(), ids.end());
    }

    static std::string call_body(const ToolCall& tc) {
        std::string b = "<function=" + tc.name + ">\n";
        auto param = [&](const std::string& k, const sj::Value& v) {
            b += "<parameter=" + k + ">\n" + (v.is_str() ? v.str : sj::dump_py(v)) + "\n</parameter>\n";
        };
        if (tc.args.is_obj()) for (size_t i = 0; i < tc.args.keys.size(); ++i) param(tc.args.keys[i], tc.args.items[i]);
        else if (tc.args.is_str() && !tc.args.str.empty()) param("", tc.args);
        b += "</function>\n";
        return b;
    }

private:
    void tools_block(std::vector<int32_t>& out, const std::vector<sj::Value>& tools) const {
        scaffold(out, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                      "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (auto& t : tools) { data(out, sj::dump_py(t)); scaffold(out, "\n"); }
        scaffold(out, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        scaffold(out, "<tool_call>\n");
        data(out, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        scaffold(out, "</tool_call>");
    }
    // Each run of tool results follows the order of the calls it answers (when every id matches).
    static std::vector<Msg> reorder_tool_results(const std::vector<Msg>& in) {
        std::vector<Msg> out;
        std::map<std::string, int> pos;
        for (size_t i = 0; i < in.size();) {
            const Msg& m = in[i];
            if (m.role == "assistant") {
                pos.clear();
                for (size_t k = 0; k < m.calls.size(); ++k) if (!m.calls[k].id.empty() && !pos.count(m.calls[k].id)) pos[m.calls[k].id] = int(k);
            }
            if (m.role != "tool") { out.push_back(m); ++i; continue; }
            size_t j = i;
            bool ok = true;
            while (j < in.size() && in[j].role == "tool") { ok = ok && pos.count(in[j].tool_call_id); ++j; }
            std::vector<Msg> run(in.begin() + long(i), in.begin() + long(j));
            if (ok) std::stable_sort(run.begin(), run.end(), [&](const Msg& a, const Msg& b) { return pos[a.tool_call_id] < pos[b.tool_call_id]; });
            out.insert(out.end(), run.begin(), run.end());
            i = j;
        }
        return out;
    }
};

// ------------------------------------------------------------------ output parsing
struct OutEvent {
    enum Kind : uint8_t { Reasoning, Content, ToolStart, ToolArgs, ToolEnd };
    Kind k;
    std::string text;      // Reasoning / Content / ToolArgs
    int tool = -1;         // tool events: index of the call in this reply
    std::string id, name;  // ToolStart
};

inline size_t utf8_safe_end(const std::string& s, size_t end) {   // never cut a multi-byte character
    size_t i = end, back = 0;
    while (i > 0 && back < 4 && (uint8_t(s[i - 1]) & 0xC0) == 0x80) { --i; ++back; }
    if (i == 0) return end;
    const uint8_t lead = uint8_t(s[i - 1]);
    if (lead < 0xC0) return end;
    const size_t need = (lead >= 0xF0) ? 4 : (lead >= 0xE0) ? 3 : 2;
    return (back + 1 >= need) ? end : i - 1;
}
inline std::string json_inner(const std::string& s) { std::string q = sj::quote(s); return q.substr(1, q.size() - 2); }

// Holds leading whitespace (dropped) and trailing whitespace (released once more text follows).
struct WsTrim {
    bool started = false;
    std::string held;
    std::string push(const std::string& t) {
        std::string s = t;
        if (!started) {
            size_t a = 0;
            while (a < s.size() && is_ws(s[a])) ++a;
            s.erase(0, a);
            if (s.empty()) return "";
            started = true;
        }
        size_t b = s.size();
        while (b > 0 && is_ws(s[b - 1])) --b;
        if (b == 0) { held += s; return ""; }
        std::string out = held + s.substr(0, b);
        held = s.substr(b);
        return out;
    }
};

class OutputParser {
public:
    enum Mode : uint8_t { Reasoning, Content, Tool };

    OutputParser() = default;
    OutputParser(const Specials* sp, const ToolIndex* tools, bool start_in_reasoning, std::function<std::string()> new_id)
        : sp_(sp), tools_(tools), new_id_(std::move(new_id)), mode_(start_in_reasoning ? Reasoning : Content) {}

    Mode mode() const { return mode_; }
    int calls() const { return ncalls_; }
    bool content_started() const { return content_.started; }

    void on_token(int32_t t, const std::string& text, std::vector<OutEvent>& out) {
        if (mode_ == Tool) {
            if (t == sp_->tool_close) { end_call(out); mode_ = Content; return; }
            tb_ += text;
            advance(out, false);
            return;
        }
        if (t == sp_->think_open) { if (mode_ == Content && !content_.started && ncalls_ == 0) mode_ = Reasoning; return; }
        if (t == sp_->think_close) { if (mode_ == Reasoning) mode_ = Content; return; }
        if (t == sp_->tool_open && sp_->tool_open >= 0) {
            mode_ = Tool;
            tb_.clear(); pos_ = 0; phase_ = P_START; nparams_ = 0; started_call_ = false;
            return;
        }
        if (mode_ == Reasoning) {
            std::string r = reasoning_.push(text);
            if (!r.empty()) out.push_back({OutEvent::Reasoning, r});
            return;
        }
        std::string c = content_.push(text);
        if (!c.empty()) out.push_back({OutEvent::Content, c});
    }
    // End of the reply: closes an unfinished tool call.
    void finish(std::vector<OutEvent>& out) {
        if (mode_ == Tool) { end_call(out); mode_ = Content; }
    }

private:
    enum Phase : uint8_t { P_START, P_NAME, P_BODY, P_KEY, P_KEY_NL, P_VAL, P_END, P_JSON };
    const Specials* sp_ = nullptr;
    const ToolIndex* tools_ = nullptr;
    std::function<std::string()> new_id_;
    Mode mode_ = Content;
    WsTrim reasoning_, content_;
    int ncalls_ = 0;
    // current tool call
    std::string tb_;          // body text since <tool_call>
    size_t pos_ = 0;          // parsed up to here
    Phase phase_ = P_START;
    std::string name_, key_;
    int nparams_ = 0;
    bool started_call_ = false, string_val_ = false;
    size_t val_start_ = 0, val_sent_ = 0;

    static bool starts(const std::string& s, size_t at, const char* lit) {
        const size_t n = strlen(lit);
        return s.size() - at >= n && s.compare(at, n, lit) == 0;
    }
    static bool partial(const std::string& s, size_t at, const char* lit) {   // s[at:] is a strict prefix of lit
        const size_t n = strlen(lit), m = s.size() - at;
        return m < n && std::string(lit).compare(0, m, s, at, m) == 0;
    }
    void start_call(std::vector<OutEvent>& out, const std::string& name) {
        OutEvent e{OutEvent::ToolStart, ""};
        e.tool = ncalls_;
        e.id = new_id_ ? new_id_() : std::string();
        e.name = name;
        out.push_back(e);
        started_call_ = true;
    }
    void args(std::vector<OutEvent>& out, const std::string& s) {
        if (s.empty()) return;
        OutEvent e{OutEvent::ToolArgs, s};
        e.tool = ncalls_;
        out.push_back(e);
    }
    std::string value_json(const std::string& raw) const {
        const std::string ty = tools_ ? tools_->param_type(name_, key_) : "";
        if (ty == "string") return sj::quote(raw);
        sj::Value v;
        if (sj::parse(raw, v)) return sj::dump(v);
        return sj::quote(raw);
    }
    // Parses as much of the XML body as is complete; streams string values as they arrive.
    void advance(std::vector<OutEvent>& out, bool at_end) {
        for (;;) {
            switch (phase_) {
                case P_START: {
                    while (pos_ < tb_.size() && is_ws(tb_[pos_])) ++pos_;
                    if (pos_ >= tb_.size()) return;
                    if (tb_[pos_] == '{') { phase_ = P_JSON; return; }
                    if (starts(tb_, pos_, "<function=")) { pos_ += 10; phase_ = P_NAME; continue; }
                    if (partial(tb_, pos_, "<function=") && !at_end) return;
                    phase_ = P_JSON;   // not the XML form: keep the text, decide at the end
                    return;
                }
                case P_NAME: {
                    size_t gt = tb_.find('>', pos_);
                    if (gt == std::string::npos) return;
                    name_ = strip(tb_.substr(pos_, gt - pos_));
                    pos_ = gt + 1;
                    start_call(out, name_);
                    phase_ = P_BODY;
                    continue;
                }
                case P_BODY: {
                    while (pos_ < tb_.size() && is_ws(tb_[pos_])) ++pos_;
                    if (pos_ >= tb_.size()) return;
                    if (starts(tb_, pos_, "<parameter=")) { pos_ += 11; phase_ = P_KEY; continue; }
                    if (starts(tb_, pos_, "</function>")) {
                        pos_ += 11;
                        args(out, nparams_ ? "}" : "{}");
                        phase_ = P_END;
                        continue;
                    }
                    if ((partial(tb_, pos_, "<parameter=") || partial(tb_, pos_, "</function>")) && !at_end) return;
                    size_t lt = tb_.find('<', pos_ + 1);   // stray text: skip to the next tag
                    if (lt == std::string::npos) { pos_ = tb_.size(); return; }
                    pos_ = lt;
                    continue;
                }
                case P_KEY: {
                    size_t gt = tb_.find('>', pos_);
                    if (gt == std::string::npos) return;
                    key_ = strip(tb_.substr(pos_, gt - pos_));
                    pos_ = gt + 1;
                    phase_ = P_KEY_NL;
                    continue;
                }
                case P_KEY_NL: {
                    if (pos_ >= tb_.size() && !at_end) return;
                    if (pos_ < tb_.size() && tb_[pos_] == '\n') ++pos_;
                    string_val_ = tools_ && tools_->param_type(name_, key_) == "string";
                    args(out, std::string(nparams_ ? "," : "{") + sj::quote(key_) + ":" + (string_val_ ? "\"" : ""));
                    nparams_++;
                    val_start_ = val_sent_ = pos_;
                    phase_ = P_VAL;
                    continue;
                }
                case P_VAL: {
                    static const std::string kEnd = "\n</parameter>";
                    size_t at = tb_.find("</parameter>", val_start_);
                    if (at != std::string::npos || at_end) {
                        size_t end = (at == std::string::npos) ? tb_.size() : at;
                        if (end > val_start_ && tb_[end - 1] == '\n') --end;
                        if (at == std::string::npos) {   // cut off: drop a partial closing tag
                            size_t k = std::min(kEnd.size() - 1, tb_.size() - val_start_);
                            for (; k > 0; --k) if (tb_.compare(tb_.size() - k, k, kEnd, 0, k) == 0) { end = tb_.size() - k; break; }
                        }
                        if (string_val_) args(out, json_inner(tb_.substr(val_sent_, std::max(end, val_sent_) - val_sent_)) + "\"");
                        else args(out, value_json(tb_.substr(val_start_, end - val_start_)));
                        pos_ = (at == std::string::npos) ? tb_.size() : at + 12;
                        phase_ = P_BODY;
                        if (at == std::string::npos) return;
                        continue;
                    }
                    if (string_val_) {   // stream what can no longer be part of "\n</parameter>"
                        size_t safe = tb_.size();
                        for (const std::string& pat : {kEnd, kEnd.substr(1)})   // with or without the newline
                            for (size_t k = std::min(pat.size() - 1, tb_.size() - val_sent_); k > 0; --k)
                                if (tb_.compare(tb_.size() - k, k, pat, 0, k) == 0) { safe = std::min(safe, tb_.size() - k); break; }
                        safe = utf8_safe_end(tb_, safe);
                        if (safe > val_sent_) { args(out, json_inner(tb_.substr(val_sent_, safe - val_sent_))); val_sent_ = safe; }
                    }
                    return;
                }
                case P_END:
                case P_JSON:
                    return;
            }
        }
    }
    void end_call(std::vector<OutEvent>& out) {
        if (phase_ == P_JSON || phase_ == P_START) {
            sj::Value v;
            std::string body = strip(tb_);
            if (sj::parse(body, v) && v.is_obj() && v["name"].is_str()) {
                name_ = v["name"].str;
                start_call(out, name_);
                const sj::Value& a = v.has("arguments") ? v["arguments"] : v["parameters"];
                args(out, a.is_str() ? a.str : a.is_null() ? "{}" : sj::dump(a));
            } else if (!body.empty()) {   // not a tool call after all: keep the text as answer text
                std::string c = content_.push(body);
                if (!c.empty()) out.push_back({OutEvent::Content, c});
                return;
            } else return;
        } else if (phase_ != P_END) {
            advance(out, true);
            if (!started_call_) return;
            if (phase_ == P_BODY || phase_ == P_KEY || phase_ == P_KEY_NL) args(out, nparams_ ? "}" : "{}");
            else if (phase_ == P_NAME) return;
        }
        if (!started_call_) return;
        OutEvent e{OutEvent::ToolEnd, ""};
        e.tool = ncalls_;
        out.push_back(e);
        ncalls_++;
        started_call_ = false;
    }
};

}  // namespace proto
