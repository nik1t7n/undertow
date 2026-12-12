// JSON grammar for constrained decoding (D34).
// A JSON Schema (or "any JSON object") is compiled into a small node graph, and a byte-level pushdown matcher
// follows the generated text. Before a token is accepted, the server feeds the token's bytes to a copy of the
// matcher; a token that would break the grammar is never chosen, and end-of-turn is allowed only once the value
// is complete. So the reply is always valid JSON that matches the schema's structure.
//
// Covered: type (and type lists), properties / required / additionalProperties (missing = false when
// properties are listed, as strict structured outputs do), items / prefixItems-free arrays with min/maxItems,
// enum, const, anyOf / oneOf, single-entry allOf, nullable, local $ref (#/$defs, #/definitions, #).
// Not enforced (accepted as their base type): string pattern / format / length, numeric ranges.
// Whitespace between tokens is allowed but bounded, so a model cannot loop on newlines forever.
#pragma once
#include "json.h"
#include <map>
#include <string>
#include <vector>

namespace sj {

class JsonGrammar {
public:
    enum Kind : uint8_t { Union, Object, Array, String, Number, Integer, Literal };
    struct Node {
        Kind k = Union;
        std::vector<int> alts;                 // Union
        std::vector<std::string> names;        // Object properties, in schema order
        std::vector<int> props;                // node of each property
        std::vector<bool> required;
        bool additional = true;                // Object: keys outside `names` allowed (values: any JSON)
        int items = -1;                        // Array
        int min_items = 0, max_items = 1 << 30;
        std::vector<std::string> literals;     // Literal: exact compact JSON texts
    };
    std::vector<Node> nodes;
    int root = -1;
    int any = -1;          // any JSON value

    // json_object mode: the top level must be an object, anything inside it.
    static JsonGrammar any_object() {
        JsonGrammar g;
        g.build_any();
        g.root = g.add(Node{});
        g.nodes[size_t(g.root)].k = Object;
        return g;
    }
    // json_schema mode. Returns false (err set) for a schema it cannot use.
    static bool from_schema(const Value& schema, JsonGrammar& g, std::string& err) {
        g = JsonGrammar();
        g.build_any();
        g.doc = &schema;
        g.root = g.compile(schema, err, 0);
        g.doc = nullptr;
        return g.root >= 0;
    }

private:
    const Value* doc = nullptr;
    std::map<std::string, int> refs;

    int add(Node n) { nodes.push_back(std::move(n)); return int(nodes.size()) - 1; }
    int lit(std::vector<std::string> l) { Node n; n.k = Literal; n.literals = std::move(l); return add(n); }
    void build_any() {
        any = add(Node{});   // Union, filled below
        Node o; o.k = Object;
        Node a; a.k = Array;
        Node s; s.k = String;
        Node num; num.k = Number;
        const int io = add(o), ia = add(a), is = add(s), in = add(num), il = lit({"true", "false", "null"});
        nodes[size_t(ia)].items = any;
        nodes[size_t(any)].alts = {io, ia, is, in, il};
    }
    int type_node(const std::string& t, const Value& sc, std::string& err, int depth) {
        if (t == "string") { Node n; n.k = String; return add(n); }
        if (t == "number") { Node n; n.k = Number; return add(n); }
        if (t == "integer") { Node n; n.k = Integer; return add(n); }
        if (t == "boolean") return lit({"true", "false"});
        if (t == "null") return lit({"null"});
        if (t == "array") {
            Node n; n.k = Array;
            const int me = add(n);
            int it = any;
            if (sc["items"].is_obj()) { it = compile(sc["items"], err, depth + 1); if (it < 0) return -1; }
            nodes[size_t(me)].items = it;
            if (sc["minItems"].is_num()) nodes[size_t(me)].min_items = int(sc["minItems"].as_int());
            if (sc["maxItems"].is_num()) nodes[size_t(me)].max_items = int(sc["maxItems"].as_int());
            return me;
        }
        if (t == "object") {
            Node n; n.k = Object;
            const int me = add(n);
            const Value& props = sc["properties"];
            std::vector<std::string> names;
            std::vector<int> pn;
            std::vector<bool> req;
            if (props.is_obj())
                for (size_t i = 0; i < props.keys.size(); ++i) {
                    int c = compile(props.items[i], err, depth + 1);
                    if (c < 0) return -1;
                    names.push_back(props.keys[i]);
                    pn.push_back(c);
                    req.push_back(false);
                }
            if (sc["required"].is_arr())
                for (auto& r : sc["required"].items)
                    for (size_t i = 0; i < names.size(); ++i) if (names[i] == r.as_str()) req[i] = true;
            Node& me_n = nodes[size_t(me)];
            me_n.names = std::move(names);
            me_n.props = std::move(pn);
            me_n.required = std::move(req);
            const Value& ap = sc["additionalProperties"];
            me_n.additional = ap.is_bool() ? ap.b : ap.is_obj() ? true : me_n.names.empty();
            return me;
        }
        err = "unsupported type '" + t + "'";
        return -1;
    }
    int compile(const Value& sc, std::string& err, int depth) {
        if (depth > 64) { err = "schema nesting too deep"; return -1; }
        if (sc.is_bool()) return sc.b ? any : lit({});
        if (!sc.is_obj()) return any;
        if (sc["$ref"].is_str()) {
            const std::string ref = sc["$ref"].str;
            auto it = refs.find(ref);
            if (it != refs.end()) return it->second;
            const Value* target = resolve(ref);
            if (!target) { err = "unresolved $ref " + ref; return -1; }
            const int me = add(Node{});   // placeholder Union, so recursive schemas terminate
            refs[ref] = me;
            int c = compile(*target, err, depth + 1);
            if (c < 0) return -1;
            nodes[size_t(me)].alts = {c};
            return me;
        }
        int base = -1;
        if (sc.find("const")) base = lit({dump(sc["const"])});
        else if (sc["enum"].is_arr()) {
            std::vector<std::string> l;
            for (auto& x : sc["enum"].items) l.push_back(dump(x));
            base = lit(l);
        } else if (sc["anyOf"].is_arr() || sc["oneOf"].is_arr()) {
            const Value& list = sc["anyOf"].is_arr() ? sc["anyOf"] : sc["oneOf"];
            Node u;
            for (auto& x : list.items) { int c = compile(x, err, depth + 1); if (c < 0) return -1; u.alts.push_back(c); }
            base = add(u);
        } else if (sc["allOf"].is_arr() && sc["allOf"].size() == 1) {
            base = compile(sc["allOf"][0], err, depth + 1);
        } else if (sc["type"].is_str()) {
            base = type_node(sc["type"].str, sc, err, depth);
        } else if (sc["type"].is_arr()) {
            Node u;
            for (auto& t : sc["type"].items) { int c = type_node(t.as_str(), sc, err, depth); if (c < 0) return -1; u.alts.push_back(c); }
            base = add(u);
        } else if (sc.find("properties")) {
            base = type_node("object", sc, err, depth);
        } else if (sc.find("items")) {
            base = type_node("array", sc, err, depth);
        } else {
            base = any;
        }
        if (base < 0) return -1;
        if (sc["nullable"].as_bool()) { Node u; u.alts = {base, lit({"null"})}; base = add(u); }
        return base;
    }
    const Value* resolve(const std::string& ref) const {
        if (!doc || ref.empty() || ref[0] != '#') return nullptr;
        const Value* cur = doc;
        size_t i = 1;
        while (i < ref.size()) {
            if (ref[i] != '/') return nullptr;
            size_t j = ref.find('/', i + 1);
            std::string part = ref.substr(i + 1, (j == std::string::npos ? ref.size() : j) - i - 1);
            for (size_t k; (k = part.find("~1")) != std::string::npos;) part.replace(k, 2, "/");
            for (size_t k; (k = part.find("~0")) != std::string::npos;) part.replace(k, 2, "~");
            cur = cur->find(part);
            if (!cur) return nullptr;
            i = (j == std::string::npos) ? ref.size() : j;
        }
        return cur;
    }
};

// Byte-level matcher over a compiled grammar. Copyable: the server copies it to test candidate tokens.
class JsonMatcher {
public:
    static constexpr int kMaxWs = 48;   // consecutive whitespace bytes allowed

    JsonMatcher() = default;
    explicit JsonMatcher(const JsonGrammar* g) : g_(g) {
        State s;
        s.frames.push_back(Frame{F_VALUE, 0, g->root});
        states_.push_back(std::move(s));
    }
    bool valid() const { return g_ && !states_.empty(); }

    // Feeds bytes; false (and the matcher unchanged) if they cannot continue any valid document.
    bool feed(std::string_view bytes) {
        std::vector<State> cur = states_;
        for (char ch : bytes) {
            std::vector<State> nxt;
            for (auto& s : cur) step(s, uint8_t(ch), nxt, 0);
            if (nxt.empty()) return false;
            if (nxt.size() > 32) nxt.resize(32);
            cur.swap(nxt);
        }
        states_.swap(cur);
        return true;
    }
    bool accepts(std::string_view bytes) const { JsonMatcher m = *this; return m.feed(bytes); }
    // The document is complete (a top-level number or literal may still be open but is complete).
    bool can_end() const {
        for (auto& s : states_) if (completable(s)) return true;
        return false;
    }
    // Complete and nothing but whitespace could follow: end the turn now.
    bool finished() const {
        for (auto& s : states_) if (!s.frames.empty()) return false;
        return !states_.empty();
    }

private:
    enum FK : uint8_t { F_VALUE, F_OBJ, F_ARR, F_STR, F_NUM, F_LIT };
    enum OP : uint8_t { O_OPEN, O_KEY, O_AFTER_KEY, O_COLON, O_AFTER_VAL, O_COMMA };
    enum NP : uint8_t { N_SIGN, N_ZERO, N_INT, N_DOT, N_FRAC, N_E, N_ESIGN, N_EXP };
    struct Frame {
        uint8_t kind = F_VALUE, phase = 0;
        int node = -1;
        int count = 0;          // array items so far / literal position
        uint8_t esc = 0;        // string escape state: 0 none, 1 after '\', 2..5 hex digits seen + 1
        bool integer = false;   // number frame: integers only
        int val_node = -1;      // object: node of the value after the current key
        std::string key;        // object: key being read
        std::vector<uint8_t> seen;            // object: properties already present
        std::vector<int> cand;                // literal: candidate indices still matching
    };
    struct State { std::vector<Frame> frames; int ws = 0; };

    const JsonGrammar* g_ = nullptr;
    std::vector<State> states_;

    static bool is_ws(uint8_t c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
    static bool is_digit(uint8_t c) { return c >= '0' && c <= '9'; }
    static bool is_hex(uint8_t c) { return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
    static bool num_complete(uint8_t ph) { return ph == N_ZERO || ph == N_INT || ph == N_FRAC || ph == N_EXP; }

    bool lit_complete(const Frame& f) const {
        const auto& L = g_->nodes[size_t(f.node)].literals;
        for (int i : f.cand) if (int(L[size_t(i)].size()) == f.count) return true;
        return false;
    }
    bool completable(const State& s) const {
        for (size_t i = s.frames.size(); i-- > 0;) {
            const Frame& f = s.frames[i];
            if (f.kind == F_NUM && num_complete(f.phase)) continue;
            if (f.kind == F_LIT && lit_complete(f)) continue;
            return false;
        }
        return true;
    }
    bool ws_ok(State& s) { if (s.ws >= kMaxWs) return false; s.ws++; return true; }

    bool obj_can_close(const Frame& f) const {
        const auto& n = g_->nodes[size_t(f.node)];
        for (size_t i = 0; i < n.names.size(); ++i) if (n.required[i] && !(i < f.seen.size() && f.seen[i])) return false;
        return true;
    }
    bool obj_can_add(const Frame& f) const {
        const auto& n = g_->nodes[size_t(f.node)];
        if (n.additional) return true;
        for (size_t i = 0; i < n.names.size(); ++i) if (!(i < f.seen.size() && f.seen[i])) return true;
        return false;
    }
    bool key_prefix_ok(const Frame& f) const {
        const auto& n = g_->nodes[size_t(f.node)];
        if (n.additional) return true;
        for (size_t i = 0; i < n.names.size(); ++i)
            if (!(i < f.seen.size() && f.seen[i]) && n.names[i].compare(0, f.key.size(), f.key) == 0) return true;
        return false;
    }

    // Advances one state by one byte, appending every resulting state to out.
    void step(State s, uint8_t c, std::vector<State>& out, int depth) {
        if (depth > 16) return;
        if (s.frames.empty()) {   // complete: only (bounded) whitespace may follow
            if (is_ws(c) && ws_ok(s)) out.push_back(std::move(s));
            return;
        }
        Frame& f = s.frames.back();
        switch (f.kind) {
            case F_VALUE: {
                if (is_ws(c)) { if (ws_ok(s)) out.push_back(std::move(s)); return; }
                const auto& n = g_->nodes[size_t(f.node)];
                if (n.k == JsonGrammar::Union) {
                    for (int a : n.alts) { State t = s; t.frames.back().node = a; step(std::move(t), c, out, depth + 1); }
                    return;
                }
                s.ws = 0;
                switch (n.k) {
                    case JsonGrammar::Object:
                        if (c != '{') return;
                        f.kind = F_OBJ; f.phase = O_OPEN; f.seen.assign(n.names.size(), 0);
                        out.push_back(std::move(s));
                        return;
                    case JsonGrammar::Array:
                        if (c != '[') return;
                        f.kind = F_ARR; f.phase = O_OPEN; f.count = 0;
                        out.push_back(std::move(s));
                        return;
                    case JsonGrammar::String:
                        if (c != '"') return;
                        f.kind = F_STR; f.esc = 0;
                        out.push_back(std::move(s));
                        return;
                    case JsonGrammar::Number:
                    case JsonGrammar::Integer:
                        f.kind = F_NUM; f.integer = (n.k == JsonGrammar::Integer);
                        if (c == '-') f.phase = N_SIGN;
                        else if (c == '0') f.phase = N_ZERO;
                        else if (c >= '1' && c <= '9') f.phase = N_INT;
                        else return;
                        out.push_back(std::move(s));
                        return;
                    case JsonGrammar::Literal: {
                        f.kind = F_LIT; f.cand.clear();
                        for (size_t i = 0; i < n.literals.size(); ++i)
                            if (!n.literals[i].empty() && uint8_t(n.literals[i][0]) == c) f.cand.push_back(int(i));
                        if (f.cand.empty()) return;
                        f.count = 1;
                        out.push_back(std::move(s));
                        return;
                    }
                    default: return;
                }
            }
            case F_STR: {
                s.ws = 0;
                if (f.esc == 0) {
                    if (c == '"') { s.frames.pop_back(); out.push_back(std::move(s)); return; }
                    if (c == '\\') { f.esc = 1; out.push_back(std::move(s)); return; }
                    if (c < 0x20) return;
                    out.push_back(std::move(s));
                    return;
                }
                if (f.esc == 1) {
                    if (c == 'u') f.esc = 2;
                    else if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') f.esc = 0;
                    else return;
                    out.push_back(std::move(s));
                    return;
                }
                if (!is_hex(c)) return;
                f.esc = (f.esc >= 5) ? 0 : uint8_t(f.esc + 1);
                out.push_back(std::move(s));
                return;
            }
            case F_NUM: {
                uint8_t ph = f.phase, np = 255;
                if (is_digit(c)) {
                    if (ph == N_SIGN) np = (c == '0') ? N_ZERO : N_INT;
                    else if (ph == N_INT) np = N_INT;
                    else if (ph == N_DOT || ph == N_FRAC) np = N_FRAC;
                    else if (ph == N_E || ph == N_ESIGN || ph == N_EXP) np = N_EXP;
                } else if (c == '.' && !f.integer && (ph == N_ZERO || ph == N_INT)) np = N_DOT;
                else if ((c == 'e' || c == 'E') && !f.integer && (ph == N_ZERO || ph == N_INT || ph == N_FRAC)) np = N_E;
                else if ((c == '+' || c == '-') && ph == N_E) np = N_ESIGN;
                if (np != 255) { s.ws = 0; f.phase = np; out.push_back(std::move(s)); return; }
                if (!num_complete(ph)) return;
                s.frames.pop_back();   // the number ended: the byte belongs to the parent
                step(std::move(s), c, out, depth + 1);
                return;
            }
            case F_LIT: {
                const auto& L = g_->nodes[size_t(f.node)].literals;
                const bool complete = lit_complete(f);
                std::vector<int> keep;
                for (int i : f.cand)
                    if (int(L[size_t(i)].size()) > f.count && uint8_t(L[size_t(i)][size_t(f.count)]) == c) keep.push_back(i);
                if (complete) {   // the literal may also have ended here
                    State t = s;
                    t.frames.pop_back();
                    step(std::move(t), c, out, depth + 1);
                }
                if (!keep.empty()) { s.ws = 0; f.cand = std::move(keep); f.count++; out.push_back(std::move(s)); }
                return;
            }
            case F_OBJ: {
                const auto& n = g_->nodes[size_t(f.node)];
                switch (f.phase) {
                    case O_OPEN:
                    case O_COMMA:
                        if (is_ws(c)) { if (ws_ok(s)) out.push_back(std::move(s)); return; }
                        s.ws = 0;
                        if (c == '"') {
                            if (f.phase == O_COMMA || obj_can_add(f)) { f.phase = O_KEY; f.key.clear(); f.esc = 0; out.push_back(std::move(s)); }
                            return;
                        }
                        if (c == '}' && f.phase == O_OPEN && obj_can_close(f)) { s.frames.pop_back(); out.push_back(std::move(s)); }
                        return;
                    case O_KEY:
                        s.ws = 0;
                        if (f.esc == 0 && c == '"') {
                            int idx = -1;
                            for (size_t i = 0; i < n.names.size(); ++i) if (n.names[i] == f.key) { idx = int(i); break; }
                            if (idx >= 0) {
                                if (f.seen[size_t(idx)]) return;   // duplicate key
                                f.seen[size_t(idx)] = 1;
                                f.val_node = n.props[size_t(idx)];
                            } else if (n.additional) f.val_node = g_->any;
                            else return;
                            f.phase = O_AFTER_KEY;
                            out.push_back(std::move(s));
                            return;
                        }
                        if (f.esc == 0 && c < 0x20) return;
                        if (f.esc == 0 && c == '\\') f.esc = 1;
                        else if (f.esc == 1) f.esc = (c == 'u') ? 2 : 0;
                        else if (f.esc >= 2) { if (!is_hex(c)) return; f.esc = (f.esc >= 5) ? 0 : uint8_t(f.esc + 1); }
                        f.key.push_back(char(c));
                        if (!key_prefix_ok(f)) return;
                        out.push_back(std::move(s));
                        return;
                    case O_AFTER_KEY:
                        if (is_ws(c)) { if (ws_ok(s)) out.push_back(std::move(s)); return; }
                        if (c != ':') return;
                        s.ws = 0; f.phase = O_COLON;
                        out.push_back(std::move(s));
                        return;
                    case O_COLON: {
                        if (is_ws(c)) { if (ws_ok(s)) out.push_back(std::move(s)); return; }
                        const int vn = f.val_node;
                        f.phase = O_AFTER_VAL;
                        s.frames.push_back(Frame{F_VALUE, 0, vn});
                        step(std::move(s), c, out, depth + 1);
                        return;
                    }
                    case O_AFTER_VAL:
                        if (is_ws(c)) { if (ws_ok(s)) out.push_back(std::move(s)); return; }
                        s.ws = 0;
                        if (c == ',' && obj_can_add(f)) { f.phase = O_COMMA; out.push_back(std::move(s)); return; }
                        if (c == '}' && obj_can_close(f)) { s.frames.pop_back(); out.push_back(std::move(s)); }
                        return;
                }
                return;
            }
            case F_ARR: {
                const auto& n = g_->nodes[size_t(f.node)];
                if (is_ws(c)) { if (ws_ok(s)) out.push_back(std::move(s)); return; }
                if (f.phase == O_OPEN || f.phase == O_COMMA) {
                    if (c == ']' && f.phase == O_OPEN) {
                        if (n.min_items == 0) { s.ws = 0; s.frames.pop_back(); out.push_back(std::move(s)); }
                        return;
                    }
                    if (f.count >= n.max_items) return;
                    f.count++;
                    f.phase = O_AFTER_VAL;
                    s.frames.push_back(Frame{F_VALUE, 0, n.items});
                    step(std::move(s), c, out, depth + 1);
                    return;
                }
                s.ws = 0;
                if (c == ',' && f.count < n.max_items) { f.phase = O_COMMA; out.push_back(std::move(s)); return; }
                if (c == ']' && f.count >= n.min_items) { s.frames.pop_back(); out.push_back(std::move(s)); }
                return;
            }
        }
    }
};

}  // namespace sj
