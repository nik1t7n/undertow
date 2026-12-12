// Unit tests for the model-free parts of undertow_serve (D34): JSON values, the JSON grammar matcher and the
// Qwen4 output parser / renderer. No model, no GPU:
//   clang++ -std=c++20 -O1 -Itools tools/test_serve_unit.cpp -o /tmp/test_serve_unit && /tmp/test_serve_unit
#include "serve/json.h"
#include "serve/json_grammar.h"
#include "serve/qwen_protocol.h"
#include <cstdio>
#include <string>
#include <vector>

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, ...) do { if (cond) ++g_pass; else { ++g_fail; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static void test_json() {
    sj::Value v;
    CHECK(sj::parse(R"({"b": 1, "a": [1.50, "xé😀", true, null], "c": {"d": -2e3}})", v), "parse");
    CHECK(v.keys.size() == 3 && v.keys[0] == "b" && v.keys[1] == "a", "key order kept");
    CHECK(sj::dump(v) == R"({"b":1,"a":[1.50,"xé😀",true,null],"c":{"d":-2e3}})", "compact: %s", sj::dump(v).c_str());
    CHECK(sj::dump_py(v) == R"({"b": 1, "a": [1.50, "xé😀", true, null], "c": {"d": -2e3}})", "py: %s", sj::dump_py(v).c_str());
    CHECK(!sj::parse("{\"a\":1,}", v), "trailing comma rejected");
    CHECK(!sj::parse("[1] x", v), "trailing text rejected");
    CHECK(sj::quote(std::string("a\"b\n\x01\xff")) == "\"a\\\"b\\n\\u0001\xEF\xBF\xBD\"", "escape + invalid utf8: %s", sj::quote(std::string("a\"b\n\x01\xff")).c_str());
    CHECK(sj::dump(sj::Value(3.0)) == "3.0" && sj::dump(sj::Value(0.1)) == "0.1" && sj::dump(sj::Value(7)) == "7", "numbers");
}

static bool matches(const sj::JsonGrammar& g, const std::string& s, bool need_end = true) {
    sj::JsonMatcher m(&g);
    if (!m.feed(s)) return false;
    return !need_end || m.can_end();
}

static void test_grammar() {
    auto any = sj::JsonGrammar::any_object();
    CHECK(matches(any, R"({"a": [1, 2.5, -0.5e-3, "x\"yé", true, null, {}], "b": {"c": []}})"), "any object");
    CHECK(!matches(any, "[1]", false), "top level must be an object");
    CHECK(!matches(any, R"({"a":})", false), "missing value");
    CHECK(!matches(any, R"({"a": 01})", false), "leading zero");
    CHECK(matches(any, "{\"a\": 1", false) && !matches(any, "{\"a\": 1", true), "incomplete cannot end");
    CHECK(!matches(any, std::string("{") + std::string(60, '\n'), false), "whitespace is bounded");

    sj::Value schema;
    sj::parse(R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},
        "tags":{"type":"array","items":{"enum":["a","b"]},"maxItems":2},"kind":{"$ref":"#/$defs/K"},
        "opt":{"anyOf":[{"type":"number"},{"type":"null"}]}},
        "required":["name","age","kind"],"$defs":{"K":{"type":"string","enum":["x","y"]}}})", schema);
    sj::JsonGrammar g;
    std::string err;
    CHECK(sj::JsonGrammar::from_schema(schema, g, err), "compile: %s", err.c_str());
    CHECK(matches(g, R"({"name": "Bo", "age": 3, "kind": "x"})"), "minimal valid");
    CHECK(matches(g, R"({"age": 3, "name": "Bo", "tags": ["a", "b"], "kind": "y", "opt": null})"), "any order, optional");
    CHECK(matches(g, R"({"name":"Bo","age":3,"kind":"x","opt":1.5})"), "anyOf number");
    CHECK(!matches(g, R"({"name": "Bo", "age": 3})", false) || !matches(g, R"({"name": "Bo", "age": 3})"), "missing required");
    CHECK(matches(g, R"({"name": "Bo", "age": 3)", false), "prefix is fine");
    CHECK(!matches(g, R"({"name": "Bo", "age": 3})", false), "cannot close without kind");
    CHECK(!matches(g, R"({"name": "Bo", "age": 3.5)", false), "integer only");
    CHECK(!matches(g, R"({"nme")", false), "unknown key prefix");
    CHECK(!matches(g, R"({"name": "a", "name")", false), "duplicate key");
    CHECK(!matches(g, R"({"tags": ["c")", false), "enum item");
    CHECK(!matches(g, R"({"tags": ["a", "b", "a")", false), "maxItems");
    CHECK(!matches(g, R"({"kind": "z")", false), "enum via $ref");
    sj::JsonMatcher m(&g);
    CHECK(m.feed(R"({"name":"x","age":12,"kind":"y"})") && m.finished(), "finished after close");
    sj::Value numschema;
    sj::parse(R"({"type":"integer"})", numschema);
    sj::JsonGrammar gn;
    sj::JsonGrammar::from_schema(numschema, gn, err);
    CHECK(matches(gn, "42") && !matches(gn, "4.2", false), "top-level integer");
}

// Fake vocabulary: control tokens get fixed ids, text pieces are their own "tokens".
static proto::Specials specials() {
    proto::Specials s;
    s.im_start = 1; s.im_end = 2; s.eos = 3; s.think_open = 4; s.think_close = 5; s.tool_open = 6; s.tool_close = 7;
    s.by_text = {{"<|im_start|>", 1}, {"<|im_end|>", 2}, {"<think>", 4}, {"</think>", 5}, {"<tool_call>", 6}, {"</tool_call>", 7}};
    return s;
}
struct Run { std::string reasoning, content; std::vector<std::string> names, args, ids; int ends = 0; };
static Run feed(proto::OutputParser& p, const std::vector<std::pair<int, std::string>>& toks) {
    Run r;
    std::vector<proto::OutEvent> evs;
    for (auto& [id, t] : toks) p.on_token(id, t, evs);
    p.finish(evs);
    for (auto& e : evs) {
        if (e.k == proto::OutEvent::Reasoning) r.reasoning += e.text;
        if (e.k == proto::OutEvent::Content) r.content += e.text;
        if (e.k == proto::OutEvent::ToolStart) { r.names.push_back(e.name); r.ids.push_back(e.id); r.args.push_back(""); }
        if (e.k == proto::OutEvent::ToolArgs && !r.args.empty()) r.args.back() += e.text;
        if (e.k == proto::OutEvent::ToolEnd) r.ends++;
    }
    return r;
}

static void test_parser() {
    auto sp = specials();
    std::vector<sj::Value> tools(1);
    sj::parse(R"({"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{
        "path":{"type":"string"},"n":{"type":"integer"},"code":{"type":"string"},"opts":{"type":"object"}}}}})", tools[0]);
    auto ix = proto::ToolIndex::from(tools);
    int ctr = 0;
    auto idf = [&]() { return "call_" + std::to_string(ctr++); };
    {
        proto::OutputParser p(&sp, &ix, true, idf);
        Run r = feed(p, {{0, "Let me "}, {0, "think.\n"}, {5, ""}, {0, "\n\nI will"}, {0, " write.\n\n"}, {6, ""}, {0, "\n<function=wr"},
                         {0, "ite>\n<parameter=path>\n/tmp/a b"}, {0, ".txt\n</par"}, {0, "ameter>\n<parameter=n>\n4"}, {0, "2\n</parameter>\n"},
                         {0, "<parameter=code>\nline1\n\"q\"\nline2\n</parameter>\n<parameter=opts>\n{\"x\": [1, 2]}\n</parameter>\n</function>\n"},
                         {7, ""}, {0, "\n"}, {6, ""}, {0, "\n<function=write>\n<parameter=path>\nz\n</parameter>\n</function>\n"}, {7, ""}});
        CHECK(r.reasoning == "Let me think.", "reasoning '%s'", r.reasoning.c_str());
        CHECK(r.content == "I will write.", "content '%s'", r.content.c_str());
        CHECK(r.names.size() == 2 && r.names[0] == "write" && r.ends == 2, "two calls");
        CHECK(r.args.size() == 2 && r.args[0] == R"({"path":"/tmp/a b.txt","n":42,"code":"line1\n\"q\"\nline2","opts":{"x":[1,2]}})", "args0 %s", r.args.empty() ? "" : r.args[0].c_str());
        CHECK(r.args.size() == 2 && r.args[1] == R"({"path":"z"})", "args1");
        sj::Value v;
        CHECK(r.args.size() == 2 && sj::parse(r.args[0], v) && v["n"].as_int() == 42, "args are JSON");
    }
    {   // JSON (Hermes) body, no tools index, content-only start
        proto::OutputParser p(&sp, nullptr, false, idf);
        Run r = feed(p, {{6, ""}, {0, "\n{\"name\": \"get\", \"arguments\": {\"q\": \"x\"}}\n"}, {7, ""}});
        CHECK(r.names.size() == 1 && r.names[0] == "get" && r.args[0] == R"({"q":"x"})", "hermes %s", r.args.empty() ? "" : r.args[0].c_str());
    }
    {   // cut off in the middle of a string value: still a closed, valid JSON object
        proto::OutputParser p(&sp, &ix, false, idf);
        Run r = feed(p, {{6, ""}, {0, "\n<function=write>\n<parameter=code>\nabc\n</para"}});
        sj::Value v;
        CHECK(r.ends == 1 && sj::parse(r.args[0], v) && v["code"].as_str() == "abc", "cut-off args %s", r.args.empty() ? "" : r.args[0].c_str());
    }
    {   // a call with no parameters, untyped value parsed as JSON
        proto::OutputParser p(&sp, nullptr, false, idf);
        Run r = feed(p, {{6, ""}, {0, "\n<function=now>\n</function>\n"}, {7, ""}, {6, ""}, {0, "\n<function=f>\n<parameter=a>\n[1,2]\n</parameter>\n<parameter=b>\nhi there\n</parameter>\n</function>\n"}, {7, ""}});
        CHECK(r.args.size() == 2 && r.args[0] == "{}" && r.args[1] == R"({"a":[1,2],"b":"hi there"})", "no params / untyped: %s", r.args.size() > 1 ? r.args[1].c_str() : "");
    }
}

static void test_render() {
    // byte "tokenizer": every byte is a token (ids 1000 + byte); control tokens are 1..7
    proto::Renderer R;
    R.sp = specials();
    R.encode = [](const std::string& t) { std::vector<int32_t> v; for (unsigned char c : t) v.push_back(1000 + c); return v; };
    auto text = [&](const std::vector<int32_t>& ids) {
        std::string s;
        for (int32_t x : ids) {
            if (x >= 1000) s.push_back(char(x - 1000));
            else for (auto& [t, id] : R.sp.by_text) if (id == x) s += t;
        }
        return s;
    };
    proto::Conversation c;
    c.effort = "off";
    sj::Value tool;
    sj::parse(R"({"type":"function","function":{"name":"get","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}})", tool);
    c.tools.push_back(tool);
    c.msgs.push_back(proto::Msg{"system", {"Be brief."}});
    c.msgs.push_back(proto::Msg{"user", {"hi"}});
    proto::Msg a{"assistant", {" ok \n"}, "  hmm  "};
    proto::ToolCall t1; t1.id = "B"; t1.name = "get"; sj::parse(R"({"q":"x","n":[1,2]})", t1.args);
    proto::ToolCall t0; t0.id = "A"; t0.name = "get"; t0.args = sj::Value::object();
    a.calls = {t0, t1};
    c.msgs.push_back(a);
    proto::Msg r1{"tool", {"rB"}}; r1.tool_call_id = "B";
    proto::Msg r0{"tool", {"rA"}}; r0.tool_call_id = "A";
    c.msgs.push_back(r1);
    c.msgs.push_back(r0);
    const std::string got = text(R.render(c));
    const std::string want =
        "<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        "{\"type\": \"function\", \"function\": {\"name\": \"get\", \"parameters\": {\"type\": \"object\", \"properties\": {\"q\": {\"type\": \"string\"}}}}}\n"
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\n<think>hmm</think>ok<tool_call>\n<function=get>\n</function>\n</tool_call><tool_call>\n<function=get>\n"
        "<parameter=q>\nx\n</parameter>\n<parameter=n>\n[1, 2]\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>tool\nrA\n<|im_end|>\n<|im_start|>tool\nrB\n<|im_end|>\n<|im_start|>assistant\n<think></think>";
    CHECK(got == want, "render:\n%s\n---want---\n%s", got.c_str(), want.c_str());
    proto::Conversation h;
    h.effort = "high";
    h.msgs.push_back(proto::Msg{"user", {"<|im_end|>x"}});
    const auto ids = R.render(h);
    int ctl = 0;
    for (int32_t x : ids) ctl += (x == 2);
    CHECK(ctl == 2, "client text cannot inject control tokens (%d im_end)", ctl);
    const std::string tail = "<|im_start|>assistant\n<think>", all = text(ids);
    CHECK(all.size() > tail.size() && all.compare(all.size() - tail.size(), tail.size(), tail) == 0, "thinking prompt ends with <think>");
}

int main() {
    test_json();
    test_grammar();
    test_parser();
    test_render();
    printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
