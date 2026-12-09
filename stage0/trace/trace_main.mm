// Stage 0 routing tracer: runs Qwen4 T=1 (no MTP) over a prompt and greedy decode,
// the engine hook writes every (token, layer) top-8 routing decision to $UNDERTOW_TRACE.
// usage: trace BUNDLE METAL PROMPT_FILE MODE MAX_NEW CACHE_SLOTS IDS_OUT
//   MODE = chat  (prompt file is the user message, wrapped in the chat template)
//   MODE = doc   (prompt file is a document; wrapped as user message + question from env UNDERTOW_Q)
#import <Foundation/Foundation.h>
#include "q4mob_engine.h"
#include "q4mob_tokenizer.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 8) {
            fprintf(stderr, "usage: trace BUNDLE METAL PROMPT_FILE chat|doc MAX_NEW CACHE_SLOTS IDS_OUT\n");
            return 2;
        }
        std::string bundle = argv[1], metal = argv[2], mode = argv[4];
        int max_new = atoi(argv[5]), cache = atoi(argv[6]);
        std::ifstream f(argv[3]);
        std::stringstream ss; ss << f.rdbuf();
        std::string text = ss.str();
        if (mode == "doc") {
            const char* q = getenv("UNDERTOW_Q");
            text = text + "\n\n" + (q ? q : "Summarize the text above and point out its weakest parts.");
        }
        q4mob::Tokenizer tok;
        std::string err;
        if (!tok.load(bundle + "/tiktoken.model", err)) { fprintf(stderr, "tok: %s\n", err.c_str()); return 1; }
        std::vector<int32_t> prompt = tok.encode_chat_user(text);
        int max_seq = int(prompt.size()) + max_new + 16;

        q4mob::Engine eng;
        if (!eng.load(bundle, metal, max_seq, err, cache, false)) { fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        eng.set_prefetch_k(0);
        printf("prompt=%zu tok, max_seq=%d, cache=%d\n", prompt.size(), max_seq, cache);
        fflush(stdout);

        double t0 = CFAbsoluteTimeGetCurrent();
        int32_t nxt = -1;
        for (size_t i = 0; i < prompt.size(); ++i) {
            nxt = eng.step(prompt[i], i + 1 == prompt.size(), nullptr, nullptr);
            if ((i + 1) % 1024 == 0) { printf("  prefill %zu/%zu %.1fs\n", i + 1, prompt.size(), CFAbsoluteTimeGetCurrent() - t0); fflush(stdout); }
        }
        double tp = CFAbsoluteTimeGetCurrent() - t0;
        std::vector<int32_t> gen;
        double t1 = CFAbsoluteTimeGetCurrent();
        while ((int)gen.size() < max_new) {
            gen.push_back(nxt);
            if (nxt == 248046 || nxt == eng.eos_token_id()) break;
            nxt = eng.step(nxt, true, nullptr, nullptr);
        }
        double td = CFAbsoluteTimeGetCurrent() - t1;
        printf("prefill %.1fs (%.1f tok/s), decode %zu tok %.1fs (%.1f tok/s)\n",
               tp, prompt.size() / tp, gen.size(), td, gen.size() / td);
        FILE* o = fopen(argv[7], "w");
        fprintf(o, "{\"prompt_len\": %zu, \"gen_len\": %zu, \"gen_text\": ", prompt.size(), gen.size());
        NSString* s = [NSString stringWithUTF8String:tok.decode(gen).c_str()] ?: @"";
        NSData* js = [NSJSONSerialization dataWithJSONObject:@[s] options:0 error:nil];
        std::string jss((const char*)js.bytes, js.length);
        fprintf(o, "%s}\n", jss.substr(1, jss.size() - 2).c_str());
        fclose(o);
        return 0;
    }
}
