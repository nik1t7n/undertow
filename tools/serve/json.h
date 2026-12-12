// sj: a small ordered JSON value for the server (D34).
// Objects keep their key order (tool schemas, JSON schemas and argument objects are rendered into prompts and
// re-emitted to clients in the order the client wrote them), numbers keep their source text, and two writers
// exist: compact (wire format) and Python json.dumps style (", " / ": "), which the Qwen chat protocol uses
// for tool schemas and non-string tool arguments. Invalid UTF-8 is written as U+FFFD, so every reply is valid.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sj {

struct Value {
    enum Type : uint8_t { Null, Bool, Number, String, Array, Object };
    Type type = Null;
    bool b = false;
    double num = 0;
    std::string str;                 // String payload, or the number's text
    std::vector<Value> items;        // Array elements, or Object values (parallel to keys)
    std::vector<std::string> keys;   // Object keys

    Value() = default;
    Value(std::nullptr_t) {}
    Value(bool v) : type(Bool), b(v) {}
    Value(int v) : type(Number), num(v), str(std::to_string(v)) {}
    Value(long v) : type(Number), num(double(v)), str(std::to_string(v)) {}
    Value(long long v) : type(Number), num(double(v)), str(std::to_string(v)) {}
    Value(unsigned v) : type(Number), num(v), str(std::to_string(v)) {}
    Value(unsigned long v) : type(Number), num(double(v)), str(std::to_string(v)) {}
    Value(unsigned long long v) : type(Number), num(double(v)), str(std::to_string(v)) {}
    Value(double v) : type(Number), num(v), str(fmt_double(v)) {}
    Value(float v) : Value(double(v)) {}
    Value(const char* s) : type(String), str(s ? s : "") {}
    Value(std::string s) : type(String), str(std::move(s)) {}
    Value(std::string_view s) : type(String), str(s) {}

    static Value object() { Value v; v.type = Object; return v; }
    static Value array() { Value v; v.type = Array; return v; }
    static Value obj(std::initializer_list<std::pair<const char*, Value>> kv) {
        Value v = object();
        for (auto& p : kv) { v.keys.emplace_back(p.first); v.items.push_back(p.second); }
        return v;
    }
    static Value arr(std::initializer_list<Value> xs) {
        Value v = array();
        for (auto& x : xs) v.items.push_back(x);
        return v;
    }
    static Value number_text(const std::string& text) {   // a number kept exactly as written
        Value v; v.type = Number; v.str = text; v.num = strtod(text.c_str(), nullptr); return v;
    }

    bool is_null() const { return type == Null; }
    bool is_bool() const { return type == Bool; }
    bool is_num() const { return type == Number; }
    bool is_str() const { return type == String; }
    bool is_arr() const { return type == Array; }
    bool is_obj() const { return type == Object; }
    size_t size() const { return items.size(); }

    const Value* find(std::string_view k) const {
        if (type != Object) return nullptr;
        for (size_t i = 0; i < keys.size(); ++i) if (keys[i] == k) return &items[i];
        return nullptr;
    }
    Value* find(std::string_view k) {
        if (type != Object) return nullptr;
        for (size_t i = 0; i < keys.size(); ++i) if (keys[i] == k) return &items[i];
        return nullptr;
    }
    const Value& operator[](std::string_view k) const {
        static const Value none;
        const Value* v = find(k);
        return v ? *v : none;
    }
    const Value& operator[](size_t i) const {
        static const Value none;
        return i < items.size() ? items[i] : none;
    }
    bool has(std::string_view k) const { const Value* v = find(k); return v && !v->is_null(); }
    Value& set(std::string_view k, Value v) {
        if (type != Object) { *this = object(); }
        if (Value* old = find(k)) { *old = std::move(v); return *old; }
        keys.emplace_back(k);
        items.push_back(std::move(v));
        return items.back();
    }
    void erase(std::string_view k) {
        for (size_t i = 0; i < keys.size(); ++i)
            if (keys[i] == k) { keys.erase(keys.begin() + long(i)); items.erase(items.begin() + long(i)); return; }
    }
    Value& push(Value v) {
        if (type != Array) { *this = array(); }
        items.push_back(std::move(v));
        return items.back();
    }

    std::string as_str(const std::string& def = "") const { return type == String ? str : def; }
    double as_num(double def = 0) const { return type == Number ? num : type == Bool ? (b ? 1 : 0) : def; }
    long long as_int(long long def = 0) const { return type == Number ? (long long)std::llround(num) : def; }
    bool as_bool(bool def = false) const { return type == Bool ? b : type == Number ? num != 0 : def; }

    static std::string fmt_double(double v) {
        if (!std::isfinite(v)) return "null";
        if (v == std::floor(v) && std::fabs(v) < 1e15) {
            char b[32];
            snprintf(b, sizeof(b), "%.1f", v);   // 3.0 stays a float, as Python writes it
            return b;
        }
        char b[40];
        for (int prec = 15; prec <= 17; ++prec) {   // shortest text that reads back to the same double
            snprintf(b, sizeof(b), "%.*g", prec, v);
            if (strtod(b, nullptr) == v) break;
        }
        return b;
    }
};

// ------------------------------------------------------------------ writer
inline void escape_to(std::string& out, std::string_view s) {
    out.push_back('"');
    const size_t n = s.size();
    for (size_t i = 0; i < n;) {
        const uint8_t c = uint8_t(s[i]);
        if (c < 0x80) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                default:
                    if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); out += b; }
                    else out.push_back(char(c));
            }
            ++i;
            continue;
        }
        // validate one UTF-8 sequence; anything malformed becomes U+FFFD
        size_t len = (c >= 0xF0 && c <= 0xF4) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC2 && c <= 0xDF) ? 2 : 0;
        bool ok = len > 0 && i + len <= n;
        for (size_t k = 1; ok && k < len; ++k) ok = (uint8_t(s[i + k]) & 0xC0) == 0x80;
        if (ok && len == 3) {
            const uint8_t c1 = uint8_t(s[i + 1]);
            ok = !(c == 0xE0 && c1 < 0xA0) && !(c == 0xED && c1 >= 0xA0);
        }
        if (ok && len == 4) {
            const uint8_t c1 = uint8_t(s[i + 1]);
            ok = !(c == 0xF0 && c1 < 0x90) && !(c == 0xF4 && c1 >= 0x90);
        }
        if (ok) { out.append(s.data() + i, len); i += len; }
        else { out += "\xEF\xBF\xBD"; ++i; }
    }
    out.push_back('"');
}

inline void dump_to(std::string& out, const Value& v, bool py) {
    switch (v.type) {
        case Value::Null: out += "null"; break;
        case Value::Bool: out += v.b ? "true" : "false"; break;
        case Value::Number: out += v.str.empty() ? Value::fmt_double(v.num) : v.str; break;
        case Value::String: escape_to(out, v.str); break;
        case Value::Array:
            out.push_back('[');
            for (size_t i = 0; i < v.items.size(); ++i) {
                if (i) out += py ? ", " : ",";
                dump_to(out, v.items[i], py);
            }
            out.push_back(']');
            break;
        case Value::Object:
            out.push_back('{');
            for (size_t i = 0; i < v.items.size(); ++i) {
                if (i) out += py ? ", " : ",";
                escape_to(out, v.keys[i]);
                out += py ? ": " : ":";
                dump_to(out, v.items[i], py);
            }
            out.push_back('}');
            break;
    }
}
inline std::string dump(const Value& v) { std::string s; dump_to(s, v, false); return s; }
inline std::string dump_py(const Value& v) { std::string s; dump_to(s, v, true); return s; }   // Python json.dumps
inline std::string quote(std::string_view s) { std::string o; escape_to(o, s); return o; }

// ------------------------------------------------------------------ parser
struct Parser {
    const char* p;
    const char* e;
    std::string err;
    int depth = 0;

    void ws() { while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
    bool fail(const char* m) { if (err.empty()) err = m; return false; }

    static void put_utf8(std::string& o, uint32_t cp) {
        if (cp < 0x80) o.push_back(char(cp));
        else if (cp < 0x800) { o.push_back(char(0xC0 | (cp >> 6))); o.push_back(char(0x80 | (cp & 0x3F))); }
        else if (cp < 0x10000) {
            o.push_back(char(0xE0 | (cp >> 12))); o.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            o.push_back(char(0x80 | (cp & 0x3F)));
        } else {
            o.push_back(char(0xF0 | (cp >> 18))); o.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
            o.push_back(char(0x80 | ((cp >> 6) & 0x3F))); o.push_back(char(0x80 | (cp & 0x3F)));
        }
    }
    bool hex4(uint32_t& v) {
        if (e - p < 4) return fail("short \\u escape");
        v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else return fail("bad \\u escape");
        }
        return true;
    }
    bool string(std::string& o) {
        ++p;   // opening quote
        while (p < e) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= e) break;
                char x = *p++;
                switch (x) {
                    case '"': o.push_back('"'); break;
                    case '\\': o.push_back('\\'); break;
                    case '/': o.push_back('/'); break;
                    case 'b': o.push_back('\b'); break;
                    case 'f': o.push_back('\f'); break;
                    case 'n': o.push_back('\n'); break;
                    case 'r': o.push_back('\r'); break;
                    case 't': o.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp;
                        if (!hex4(cp)) return false;
                        if (cp >= 0xD800 && cp < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                            const char* save = p;
                            p += 2;
                            uint32_t lo;
                            if (hex4(lo) && lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            else { p = save; err.clear(); cp = 0xFFFD; }
                        } else if (cp >= 0xD800 && cp < 0xE000) cp = 0xFFFD;
                        put_utf8(o, cp);
                        break;
                    }
                    default: return fail("bad escape");
                }
            } else if (uint8_t(c) < 0x20) {
                return fail("control character in string");
            } else o.push_back(c);
        }
        return fail("unterminated string");
    }
    bool number(Value& v) {
        const char* s = p;
        if (p < e && *p == '-') ++p;
        if (p < e && *p == '0') ++p;
        else if (p < e && *p >= '1' && *p <= '9') while (p < e && *p >= '0' && *p <= '9') ++p;
        else return fail("bad number");
        if (p < e && *p == '.') {
            ++p;
            if (!(p < e && *p >= '0' && *p <= '9')) return fail("bad number");
            while (p < e && *p >= '0' && *p <= '9') ++p;
        }
        if (p < e && (*p == 'e' || *p == 'E')) {
            ++p;
            if (p < e && (*p == '+' || *p == '-')) ++p;
            if (!(p < e && *p >= '0' && *p <= '9')) return fail("bad number");
            while (p < e && *p >= '0' && *p <= '9') ++p;
        }
        v = Value::number_text(std::string(s, size_t(p - s)));
        return true;
    }
    bool lit(const char* w, size_t n) {
        if (size_t(e - p) < n || memcmp(p, w, n) != 0) return fail("bad literal");
        p += n;
        return true;
    }
    bool value(Value& v) {
        if (++depth > 512) return fail("nesting too deep");
        ws();
        if (p >= e) return fail("unexpected end");
        bool ok = true;
        switch (*p) {
            case '{': {
                ++p;
                v = Value::object();
                ws();
                if (p < e && *p == '}') { ++p; break; }
                for (;;) {
                    ws();
                    if (p >= e || *p != '"') { ok = fail("expected key"); break; }
                    std::string k;
                    if (!string(k)) { ok = false; break; }
                    ws();
                    if (p >= e || *p != ':') { ok = fail("expected ':'"); break; }
                    ++p;
                    Value x;
                    if (!value(x)) { ok = false; break; }
                    if (Value* old = v.find(k)) *old = std::move(x);   // duplicate key: the last one wins
                    else { v.keys.push_back(std::move(k)); v.items.push_back(std::move(x)); }
                    ws();
                    if (p < e && *p == ',') { ++p; continue; }
                    if (p < e && *p == '}') { ++p; break; }
                    ok = fail("expected ',' or '}'");
                    break;
                }
                break;
            }
            case '[': {
                ++p;
                v = Value::array();
                ws();
                if (p < e && *p == ']') { ++p; break; }
                for (;;) {
                    Value x;
                    if (!value(x)) { ok = false; break; }
                    v.items.push_back(std::move(x));
                    ws();
                    if (p < e && *p == ',') { ++p; continue; }
                    if (p < e && *p == ']') { ++p; break; }
                    ok = fail("expected ',' or ']'");
                    break;
                }
                break;
            }
            case '"': v = Value(""); v.str.clear(); ok = string(v.str); break;
            case 't': ok = lit("true", 4); v = Value(true); break;
            case 'f': ok = lit("false", 5); v = Value(false); break;
            case 'n': ok = lit("null", 4); v = Value(); break;
            default: ok = number(v);
        }
        --depth;
        return ok;
    }
};

// Parses a whole document (surrounding whitespace allowed). On failure returns false with err set.
inline bool parse(std::string_view text, Value& out, std::string* err = nullptr) {
    Parser ps{text.data(), text.data() + text.size(), {}};
    bool ok = ps.value(out);
    if (ok) { ps.ws(); if (ps.p != ps.e) ok = ps.fail("trailing characters"); }
    if (!ok && err) *err = ps.err + " at offset " + std::to_string(ps.p - text.data());
    return ok;
}

}  // namespace sj
