// undertow CLI (Stage 1): greedy generation on a q4mob bundle with full telemetry.
// usage: undertow_cli BUNDLE [--metal PATH] [--prompt-file F | --ids a,b,c] [--max-new N] [--cache SLOTS]
//                     [--mtp] [--spec] [--dflash DIR] [--max-drafts D] [--prefetch K] [--json OUT]
//                     [--batch N (--ids-list "a,b;c,d" | --prompts-file F, one prompt per line) [--batch-ref]
//                      [--shared-prefix F] [--fork] [--spec-slots (with --mtp)] [--prefix-store MIB]]
// Prints generated ids (for exact parity checks across machines and cache settings) and one RESULT line.
#import <Foundation/Foundation.h>
#include "q4mob_engine.h"
#include "q4mob_tokenizer.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <array>
#include <mach/mach.h>
#include <sstream>
#include <string>
#include <sys/sysctl.h>
#include <vector>

static double swap_used_mib() {
    xsw_usage u{}; size_t sz = sizeof(u);
    sysctlbyname("vm.swapusage", &u, &sz, nullptr, 0);
    return u.xsu_used / 1048576.0;
}
static uint64_t swapouts() {
    vm_statistics64_data_t s{}; mach_msg_type_number_t c = HOST_VM_INFO64_COUNT;
    host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&s, &c);
    return s.swapouts;
}
static const char* thermal() {
    switch ([NSProcessInfo processInfo].thermalState) {
        case NSProcessInfoThermalStateNominal: return "nominal";
        case NSProcessInfoThermalStateFair: return "fair";
        case NSProcessInfoThermalStateSerious: return "serious";
        default: return "critical";
    }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) { fprintf(stderr, "usage: undertow_cli BUNDLE [options]\n"); return 2; }
        std::string bundle = argv[1], metal = "engine/q4mob_kernels.metal", prompt_file, ids_arg, json_out, lora_path, dflash_dir;
        int max_new = 128, cache = 1024, max_drafts = 0, prefk = -1, tail_skip = -1;  // 0 / -1 = online-tuned; -1 = exact
        float lora_scale = 0.0f;
        bool mtp = false, spec_ngram = false, kv_q8 = true, prefix_cache = false, repeat_prefix = false;
        int batch = 0;                 // D30: --batch N runs N independent slots through decode_batch
        bool batch_ref = false;        // --batch-ref: first decode every slot alone, then all together, compare
        std::string prompts_file, ids_list;
        std::string shared_prefix_file;  // D31: --shared-prefix F, text put in front of every batch prompt
        bool spec_slots = false;         // D31: --spec-slots, every slot decodes with MTP drafts, slots take turns
        bool fork_mode = false;          // D31: --fork, slot 0 is prefilled once and copied into the other slots
        int prefix_store_mib = 1024;     // D31: --prefix-store MIB (0 = off)
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
            if (a == "--metal") metal = next();
            else if (a == "--prompt-file") prompt_file = next();
            else if (a == "--ids") ids_arg = next();
            else if (a == "--max-new") max_new = atoi(next().c_str());
            else if (a == "--cache") cache = atoi(next().c_str());
            else if (a == "--mtp") mtp = true;
            else if (a == "--spec") spec_ngram = true;
            else if (a == "--dflash") dflash_dir = next();
            else if (a == "--max-drafts") max_drafts = atoi(next().c_str());
            else if (a == "--prefetch") prefk = atoi(next().c_str());
            else if (a == "--turbo") tail_skip = atoi(next().c_str());
            else if (a == "--kv-quant") { std::string q = next(); kv_q8 = (q == "q8" || q == "1"); }
            else if (a == "--prefix-cache") prefix_cache = true;
            else if (a == "--repeat-prefix") { prefix_cache = true; repeat_prefix = true; }
            else if (a == "--lora") lora_path = next();
            else if (a == "--lora-scale") lora_scale = float(atof(next().c_str()));
            else if (a == "--json") json_out = next();
            else if (a == "--batch") batch = atoi(next().c_str());
            else if (a == "--batch-ref") batch_ref = true;
            else if (a == "--prompts-file") prompts_file = next();
            else if (a == "--ids-list") ids_list = next();
            else if (a == "--shared-prefix") shared_prefix_file = next();
            else if (a == "--spec-slots") spec_slots = true;
            else if (a == "--fork") fork_mode = true;
            else if (a == "--prefix-store") prefix_store_mib = atoi(next().c_str());
        }
        std::string err;
        q4mob::Tokenizer tok;
        bool has_tok = false;
        NSFileManager* fm = [NSFileManager defaultManager];
        std::string tik_path = bundle + "/tiktoken.model";
        std::string hf_path = bundle + "/tokenizer.json";
        if ([fm fileExistsAtPath:[NSString stringWithUTF8String:tik_path.c_str()]]) {
            if (!tok.load(tik_path, err)) { fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 1; }
            has_tok = true;
        } else if ([fm fileExistsAtPath:[NSString stringWithUTF8String:hf_path.c_str()]]) {
            if (!tok.load_hf_json(hf_path, err)) { fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 1; }
            has_tok = true;
        } else if (ids_arg.empty() && ids_list.empty()) {
            fprintf(stderr, "tokenizer: neither tiktoken.model nor tokenizer.json found in %s\n", bundle.c_str());
            return 1;
        }
        auto parse_ids = [](const std::string& txt) {
            std::vector<int32_t> v;
            const char* p = txt.c_str();
            while (*p) { char* e; long x = strtol(p, &e, 10); if (e == p) break; v.push_back(int32_t(x)); p = (*e == ',') ? e + 1 : e; }
            return v;
        };
        std::vector<std::vector<int32_t>> batch_prompts;  // D30: one prompt per slot (cycled when fewer than N)
        if (batch > 0) {
            if (!ids_list.empty()) {
                std::stringstream ss(ids_list); std::string part;
                while (std::getline(ss, part, ';')) if (!part.empty()) batch_prompts.push_back(parse_ids(part));
            } else if (!prompts_file.empty()) {
                std::string pre;
                if (!shared_prefix_file.empty()) { std::ifstream pf(shared_prefix_file); std::stringstream ps; ps << pf.rdbuf(); pre = ps.str() + "\n\n"; }
                std::ifstream f(prompts_file); std::string line;
                while (std::getline(f, line)) if (!line.empty()) batch_prompts.push_back(tok.encode_chat_user(pre + line));
            }
            if (fork_mode) batch_prompts.resize(1);
            if (batch_prompts.empty()) { fprintf(stderr, "--batch needs --ids-list or --prompts-file\n"); return 2; }
        }
        std::vector<int32_t> prompt;
        if (batch > 0) {
            for (int k = 0; k < batch; ++k) {
                const auto& bp = batch_prompts[size_t(k) % batch_prompts.size()];
                if (bp.size() > prompt.size()) prompt = bp;  // longest prompt sizes max_seq
            }
        } else if (!ids_arg.empty()) {
            const char* p = ids_arg.c_str();
            while (*p) { char* e; long v = strtol(p, &e, 10); if (e == p) break; prompt.push_back(int32_t(v)); p = (*e == ',') ? e + 1 : e; }
        } else {
            std::ifstream f(prompt_file); std::stringstream ss; ss << f.rdbuf();
            prompt = tok.encode_chat_user(ss.str());
        }
        double sw0 = swap_used_mib(); uint64_t so0 = swapouts();
        q4mob::Engine eng;
        eng.set_kv_q8(kv_q8);
        if (prefix_cache) eng.set_prefix_cache_enabled(true);
        double tl = CFAbsoluteTimeGetCurrent();
        if (!eng.load(bundle, metal, int(prompt.size()) + max_new + 16, err, cache, mtp)) { fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        if (!lora_path.empty()) {
            double tlo = CFAbsoluteTimeGetCurrent();
            int merged = eng.load_lora(lora_path, err, lora_scale);
            if (merged < 0) { fprintf(stderr, "lora: %s\n", err.c_str()); return 1; }
            printf("lora merged=%d tensors in %.0fms (%s)\n", merged, (CFAbsoluteTimeGetCurrent() - tlo) * 1000.0, lora_path.c_str());
        }
        if (!dflash_dir.empty()) {
            double tdf = CFAbsoluteTimeGetCurrent();
            if (!eng.load_dflash(dflash_dir, err)) { fprintf(stderr, "dflash: %s\n", err.c_str()); return 1; }
            printf("dflash loaded in %.0fms: block=%d resident=%.1f MiB (%s)\n", (CFAbsoluteTimeGetCurrent() - tdf) * 1000.0,
                   eng.dflash_block_size(), eng.dflash_resident_mib(), dflash_dir.c_str());
        }
        eng.set_prefetch_k(prefk);
        if (tail_skip >= 0) eng.set_tail_skip_rank(tail_skip);
        printf("loaded %.2fs arch=%s (%dL h=%d E=%d k=%d) prompt=%zu cache=%d (active %d [%dH+%dC] warm=%d %.0fms) kv=%s mtp=%d prefK=%d fp=%.3f GiB\n",
               CFAbsoluteTimeGetCurrent() - tl, eng.arch_name().c_str(),
               eng.num_layers(), eng.hidden_size(), eng.num_experts(), eng.top_k(),
               prompt.size(), cache, eng.cache_active_slots(),
               eng.cache_hot_slots(), eng.cache_cold_slots(), eng.warm_loaded_slots(), eng.warm_load_ms(),
               eng.kv_q8() ? "q8" : "bf16", mtp, prefk, eng.footprint_gib());
        fflush(stdout);

        if (batch > 0) {
            // D30 batch mode: N slots, each prefilled alone, then decoded together one token per slot per step.
            if (eng.slots_init(batch, err) != batch) { fprintf(stderr, "slots: %s\n", err.c_str()); return 1; }
            eng.set_prefix_store_mib(prefix_store_mib);
            auto is_stop = [&](int32_t t) { return t == eng.eos_token_id() || (eng.im_end_token_id() >= 0 && t == eng.im_end_token_id()); };
            struct Run { std::vector<uint64_t> hash; std::vector<std::vector<int32_t>> ids; double dec_s = 0, pf_s = 0; int steps = 0; q4mob::StepTiming t; std::vector<double> ttft; };
            std::vector<int32_t> oracle_b;
            int forced_n = 0, forced_ok = 0;
            if (const char* of = getenv("UNDERTOW_ORACLE")) {
                std::ifstream f(of); std::string line;
                while (std::getline(f, line)) if (line.rfind("GEN_IDS:", 0) == 0) { std::stringstream ls(line.substr(8)); int v; while (ls >> v) oracle_b.push_back(v); }
            }
            auto run = [&](const std::vector<int>& group) {  // prefill each slot of the group, then batched decode
                Run r; r.ids.resize(size_t(batch)); r.ttft.resize(size_t(batch), 0);
                double tp0 = CFAbsoluteTimeGetCurrent();
                std::vector<int32_t> cur(size_t(batch), -1);
                std::vector<std::array<int32_t, 7>> drafts; drafts.resize(size_t(batch));
                std::vector<int> nd(size_t(batch), 0);
                for (size_t gi = 0; gi < group.size(); ++gi) {
                    const int s = group[gi];
                    eng.slot_reset(s);
                    double ts = CFAbsoluteTimeGetCurrent();
                    if (fork_mode && gi > 0) {  // copy the first slot's prefilled state instead of prefilling again
                        eng.slot_fork(group[0], &s, 1);
                        cur[size_t(s)] = cur[size_t(group[0])];
                        drafts[size_t(s)] = drafts[size_t(group[0])]; nd[size_t(s)] = nd[size_t(group[0])];
                    } else {
                        cur[size_t(s)] = eng.slot_prefill(s, batch_prompts[size_t(s) % batch_prompts.size()], nullptr,
                                                          spec_slots ? drafts[size_t(s)].data() : nullptr,
                                                          spec_slots ? &nd[size_t(s)] : nullptr);
                    }
                    r.ttft[size_t(s)] = (CFAbsoluteTimeGetCurrent() - ts) * 1000.0;
                    r.ids[size_t(s)].push_back(cur[size_t(s)]);
                }
                r.pf_s = CFAbsoluteTimeGetCurrent() - tp0;
                double td0 = CFAbsoluteTimeGetCurrent();
                for (;;) {
                    std::vector<int> act; std::vector<int32_t> tk;
                    for (int s : group) {
                        const auto& v = r.ids[size_t(s)];
                        if ((int)v.size() < max_new && !is_stop(v.back())) { act.push_back(s); tk.push_back(v.back()); }
                    }
                    if (act.empty()) break;
                    if (spec_slots) {  // slots take turns, each verifying its own MTP drafts (exact greedy)
                        for (int s : act) {
                            int32_t o[8], nx[7]; int nnd = 0, nacc = 0;
                            q4mob::StepTiming st;
                            auto& v = r.ids[size_t(s)];
                            int e = eng.slot_spec_step(s, v.back(), drafts[size_t(s)].data(), nd[size_t(s)], o, nx, nnd, nacc, &st);
                            if (e <= 0) { fprintf(stderr, "slot %d: spec step refused\n", s); return r; }
                            r.t.expert_io_ms += st.expert_io_ms; r.t.total_ms += st.total_ms;
                            r.t.cache_hits += st.cache_hits; r.t.cache_total += st.cache_total;
                            for (int k = 0; k < e && (int)v.size() < max_new; ++k) { v.push_back(o[k]); if (is_stop(o[k])) break; }
                            for (int k = 0; k < 7; ++k) drafts[size_t(s)][size_t(k)] = nx[k];
                            nd[size_t(s)] = nnd;
                        }
                        r.steps++;
                        continue;
                    }
                    std::vector<int32_t> out(act.size(), -1);
                    q4mob::StepTiming st;
                    eng.decode_batch(act.data(), tk.data(), int(act.size()), out.data(), &st);
                    r.t.expert_io_ms += st.expert_io_ms; r.t.gpu_busy_ms += st.gpu_busy_ms; r.t.total_ms += st.total_ms;
                    r.t.cache_hits += st.cache_hits; r.t.cache_total += st.cache_total; r.t.route_ms += st.route_ms;
                    r.t.unique_experts += st.unique_experts; r.t.embed_ms += st.embed_ms; r.t.ple_ms += st.ple_ms;
                    r.steps++;
                    for (size_t k = 0; k < act.size(); ++k) {
                        auto& v = r.ids[size_t(act[k])];
                        v.push_back(out[k]);
                        // diagnostic (UNDERTOW_ORACLE): slot 0 is fed the reference continuation, its argmax is scored
                        if (act[k] == 0 && v.size() < oracle_b.size()) { forced_n++; forced_ok += (out[k] == oracle_b[v.size() - 1]); v.back() = oracle_b[v.size() - 1]; }
                    }
                }
                r.dec_s = CFAbsoluteTimeGetCurrent() - td0;
                r.hash.resize(size_t(batch), 0);
                for (int s : group) r.hash[size_t(s)] = eng.slot_logit_hash(s);
                return r;
            };
            std::vector<int> all;
            for (int s = 0; s < batch; ++s) all.push_back(s);
            std::vector<Run> solo;
            double solo_tok_s = 0; int solo_n = 0;
            if (batch_ref) {
                eng.set_prefix_store_mib(0);  // the reference never touches the prefix store
                for (int s = 0; s < batch; ++s) {
                    solo.push_back(run({s}));
                    int n = int(solo.back().ids[size_t(s)].size()) - 1;
                    if (n > 0) { solo_tok_s += n / std::max(1e-9, solo.back().dec_s); solo_n++; }
                }
            }
            eng.set_prefix_store_mib(prefix_store_mib);
            Run R = run(all);
            int total_dec = 0, match = 0, first_div_min = -1;
            for (int s = 0; s < batch; ++s) {
                const auto& v = R.ids[size_t(s)];
                total_dec += int(v.size()) - 1;
                printf("SLOT %d pos=%d ttft=%.1f ms prefix_hit=%d GEN_IDS:", s, eng.slot_pos(s), R.ttft[size_t(s)], eng.slot_prefix_hit(s));
                for (int32_t g : v) printf(" %d", g);
                printf("\n");
                if (has_tok && s < 3) printf("SLOT %d TEXT: %s\n", s, tok.decode(v).c_str());
                if (batch_ref) {
                    const auto& ref = solo[size_t(s)].ids[size_t(s)];
                    if (getenv("UNDERTOW_ROWS_HASH"))
                        printf("SLOT %d LOGITS %s\n", s, solo[size_t(s)].hash[size_t(s)] == R.hash[size_t(s)] ? "bitwise-equal" : "DIFFER");
                    if (ref == v) match++;
                    else {
                        size_t d = 0; while (d < ref.size() && d < v.size() && ref[d] == v[d]) ++d;
                        printf("SLOT %d DIVERGES at token %zu (solo len %zu, batch len %zu)\n", s, d, ref.size(), v.size());
                        if (first_div_min < 0 || int(d) < first_div_min) first_div_min = int(d);
                    }
                }
            }
            const double per_step = R.steps ? 1.0 / R.steps : 0;
            printf("BATCH_RESULT B=%d steps=%d tokens=%d aggregate=%.2f tok/s per_slot=%.2f tok/s step=%.1f ms "
                   "io=%.1f busy=%.1f route=%.1f emb+ple=%.1f ms/step uniq=%.1f/layer hit=%.1f%% prefill_all=%.2f s fp=%.3f GiB "
                   "slots_state=%.1f MiB swap_delta=%.0f MiB swapouts=%llu thermal=%s",
                   batch, R.steps, total_dec, total_dec / std::max(1e-9, R.dec_s),
                   total_dec / std::max(1e-9, R.dec_s) / batch, R.dec_s * 1000.0 * per_step,
                   R.t.expert_io_ms * per_step, R.t.gpu_busy_ms * per_step, R.t.route_ms * per_step,
                   (R.t.embed_ms + R.t.ple_ms) * per_step,
                   R.steps ? double(R.t.unique_experts) / R.steps / eng.num_layers() : 0.0,
                   R.t.cache_total ? 100.0 * R.t.cache_hits / R.t.cache_total : 0.0, R.pf_s,
                   eng.footprint_gib(), eng.slots_state_mib(), swap_used_mib() - sw0,
                   (unsigned long long)(swapouts() - so0), thermal());
            if (batch_ref) printf(" solo_avg=%.2f tok/s parity=%d/%d", solo_n ? solo_tok_s / solo_n : 0.0, match, batch);
            printf(" store_hits=%d store_saved=%ld tok store=%d/%.0f MiB mode=%s", eng.prefix_store_hits(),
                   eng.prefix_store_saved_tokens(), eng.prefix_store_entries(), eng.prefix_store_mib(),
                   spec_slots ? "spec-slots" : (fork_mode ? "fork" : "rows"));
            printf("\n");
            {   // elastic memory: release every slot and drop the store, then measure the footprint again
                const double fp_live = eng.footprint_gib();
                for (int s = 0; s < batch; ++s) eng.slot_release(s);
                const double fp_rel = eng.footprint_gib();
                eng.clear_prefix_store();
                printf("ELASTIC fp_live=%.3f GiB after_release=%.3f GiB after_store_clear=%.3f GiB\n", fp_live, fp_rel, eng.footprint_gib());
            }
            if (!oracle_b.empty()) printf("FORCED slot0 argmax agrees with the reference on %d/%d steps\n", forced_ok, forced_n);
            if (batch_ref) printf("PARITY %s %d/%d slots identical alone vs together%s\n", match == batch ? "PASS" : "FAIL",
                                  match, batch, first_div_min >= 0 ? " (see DIVERGES)" : "");
            return (batch_ref && match != batch) ? 3 : 0;
        }

        std::vector<int32_t> gen;
        q4mob::StepTiming pt, dt, st;
        auto acc = [&](const q4mob::StepTiming& x) {
            dt.expert_io_ms += x.expert_io_ms; dt.gpu_ms += x.gpu_ms; dt.gpu_busy_ms += x.gpu_busy_ms; dt.mtp_ms += x.mtp_ms;
            dt.draft_ms += x.draft_ms;
            dt.cache_hits += x.cache_hits; dt.cache_total += x.cache_total; dt.prefetch_hits += x.prefetch_hits;
            dt.prefetch_issued += x.prefetch_issued; dt.syncs += x.syncs;
        };
        int steps = 0, drafted = 0, accepted = 0;
        uint64_t ssd_b0 = 0, ssd_r0 = 0, ssd_c0 = 0, ssd_b1 = 0, ssd_r1 = 0, ssd_c1 = 0;  // D33 SSD counters over decode
        double t0 = CFAbsoluteTimeGetCurrent(), t_prefill = 0, t_decode = 0;
        auto is_eos = [&](int32_t t) { return t == eng.eos_token_id() || (eng.im_end_token_id() >= 0 && t == eng.im_end_token_id()); };
        std::vector<int32_t> oracle;  // UNDERTOW_ORACLE=file with a GEN_IDS line of a reference run
        if (const char* of = getenv("UNDERTOW_ORACLE")) {
            std::ifstream f(of); std::string line;
            while (std::getline(f, line)) if (line.rfind("GEN_IDS:", 0) == 0) { std::stringstream ls(line.substr(8)); int v; while (ls >> v) oracle.push_back(v); }
        }
        const bool use_spec = mtp || spec_ngram || eng.has_dflash();
        if (use_spec) {
            int32_t drafts[7] = {-1, -1, -1, -1, -1, -1, -1};
            int nd = 0;
            int eff_max_d = (spec_ngram && !mtp && max_drafts <= 0) ? 7 : max_drafts;
            int32_t cur = eng.prefill_and_spec(prompt, drafts, nd, eff_max_d, &pt);
            t_prefill = CFAbsoluteTimeGetCurrent() - t0;
            gen.push_back(cur);
            eng.ssd_counters(ssd_b0, ssd_r0, ssd_c0);
            double td0 = CFAbsoluteTimeGetCurrent();
            while ((int)gen.size() < max_new && !is_eos(cur)) {
                int32_t out[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
                int32_t nxt[7] = {-1, -1, -1, -1, -1, -1, -1};
                int nnd = 0, nacc = 0;
                drafted += nd;
                int emitted = eng.step_spec_n(cur, drafts, nd, out, nxt, nnd, nacc, eff_max_d, &st);
                acc(st);
                steps++; accepted += nacc;
                bool stop = false;
                for (int k = 0; k < emitted && (int)gen.size() < max_new; ++k) {
                    gen.push_back(out[k]); cur = out[k];
                    if (is_eos(cur)) { stop = true; break; }
                }
                if (stop) break;
                for (int k = 0; k < 7; ++k) drafts[k] = nxt[k];
                nd = nnd;
                if (!oracle.empty()) {  // diagnostic: drafts = the reference continuation, so every step is all-accept
                    nd = 0;
                    int lim = std::min(7, eff_max_d > 0 ? eff_max_d : 3);
                    for (int k = 0; k < lim && gen.size() + k < oracle.size(); ++k) drafts[nd++] = oracle[gen.size() + k];
                }
            }
            t_decode = CFAbsoluteTimeGetCurrent() - td0;
        } else {
            int32_t nxt = -1;
            if (getenv("UNDERTOW_BATCHED_PREFILL")) {  // diagnostic: T=4 chunked prefill, then T=1 decode
                int32_t d[3]; int n = 0;
                nxt = eng.prefill_and_draft_n(prompt, d, n, 0, &pt);
            } else {
                for (size_t i = 0; i < prompt.size(); ++i) nxt = eng.step(prompt[i], i + 1 == prompt.size(), nullptr, &pt);
            }
            t_prefill = CFAbsoluteTimeGetCurrent() - t0;
            gen.push_back(nxt);
            eng.ssd_counters(ssd_b0, ssd_r0, ssd_c0);
            double td0 = CFAbsoluteTimeGetCurrent();
            const char* top_at = getenv("UNDERTOW_TOP5_AT");  // print top-5 logits for generated index N
            while ((int)gen.size() < max_new && !is_eos(nxt)) {
                q4mob::StepCheckpoints ck;
                bool want = top_at && (int)gen.size() == atoi(top_at);
                nxt = eng.step(nxt, true, want ? &ck : nullptr, &st);
                if (want) { printf("TOP5@%zu:", gen.size()); for (auto& kv : ck.top5) printf(" (%d %.4f)", kv.first, kv.second); printf("\n"); }
                acc(st);
                gen.push_back(nxt);
                steps++;
            }
            t_decode = CFAbsoluteTimeGetCurrent() - td0;
        }
        eng.ssd_counters(ssd_b1, ssd_r1, ssd_c1);
        int dec_n = int(gen.size()) - 1;
        double per = dec_n > 0 ? 1.0 / dec_n : 0;
        printf("GEN_IDS:");
        for (int32_t g : gen) printf(" %d", g);
        printf("\nTEXT: %s\n", has_tok ? tok.decode(gen).c_str() : "(no tokenizer)");
        printf("SSD decode: %.1f MB/tok %.1f reads/tok cold_reads=%.0f%% %.2f GB/s\n", (ssd_b1 - ssd_b0) * per / 1e6,
               (ssd_r1 - ssd_r0) * per, ssd_r1 > ssd_r0 ? 100.0 * double(ssd_c1 - ssd_c0) / double(ssd_r1 - ssd_r0) : 0.0,
               (ssd_b1 - ssd_b0) / 1e9 / std::max(1e-9, t_decode));
        printf("RESULT prefill=%.2f tok/s decode=%.2f tok/s steps=%d tok/step=%.2f draft_acc=%.1f%% io=%.1f gpu=%.1f busy=%.1f "
               "mtp=%.1f ms/tok hit=%.1f%% pref=%.1f%% fp=%.3f GiB kv_res=%.3f GiB pool_res=%.3f GiB slots=%d (%dH+%dC) "
               "fh=%d pfx_hits=%d shrinks=%d grows=%d swap_delta=%.0f MiB "
               "swapouts=%llu thermal=%s policy=%s ws=%.0f prefK=%d drafts=%d tuner_moves=%d "
               "[pf_io=%.1f pf_busy=%.1f pf_mtp=%.1f ms/tok pf_hit=%.1f%%] dflash=%.2f ms/step\n",
               prompt.size() / std::max(1e-9, t_prefill), dec_n / std::max(1e-9, t_decode), steps,
               steps ? double(dec_n) / steps : 0.0, drafted ? 100.0 * accepted / drafted : 0.0,
               dt.expert_io_ms * per, dt.gpu_ms * per, dt.gpu_busy_ms * per, dt.mtp_ms * per,
               dt.cache_total ? 100.0 * dt.cache_hits / dt.cache_total : 0.0,
               dt.prefetch_issued ? 100.0 * dt.prefetch_hits / dt.prefetch_issued : 0.0,
               eng.footprint_gib(), eng.kv_res_gib(), eng.pool_res_gib(),
               eng.cache_active_slots(), eng.cache_hot_slots(), eng.cache_cold_slots(),
               eng.draft_vocab_size(), eng.prefix_cache_hits(),
               eng.governor_shrinks(), eng.governor_grows(),
               swap_used_mib() - sw0, (unsigned long long)(swapouts() - so0), thermal(),
               eng.cache_lru() ? "lru" : "lfu", eng.cache_working_set(), eng.prefetch_k_now(),
               eng.mtp_drafts_now(), eng.tuner_moves(),
               prompt.size() ? pt.expert_io_ms / prompt.size() : 0.0,
               prompt.size() ? pt.gpu_busy_ms / prompt.size() : 0.0,
               prompt.size() ? pt.mtp_ms / prompt.size() : 0.0,
               pt.cache_total ? 100.0 * pt.cache_hits / pt.cache_total : 0.0,
               steps ? dt.draft_ms / steps : 0.0);

        if (repeat_prefix && mtp) {
            eng.reset_state();
            int32_t d2[3] = {-1, -1, -1};
            int nd2 = 0;
            q4mob::StepTiming pt2;
            double tr0 = CFAbsoluteTimeGetCurrent();
            int32_t first2 = eng.prefill_and_draft_n(prompt, d2, nd2, max_drafts, &pt2);
            double t_rep_ms = (CFAbsoluteTimeGetCurrent() - tr0) * 1000.0;
            printf("REPEAT_PREFIX ttft=%.1f ms (vs %.1f ms = %.1fx) first_tok=%d (match=%d) draft0=%d pfx_hits=%d saved=%d\n",
                   t_rep_ms, t_prefill * 1000.0, (t_prefill * 1000.0) / std::max(0.1, t_rep_ms),
                   first2, int(first2 == gen[0]), nd2 > 0 ? d2[0] : -1,
                   eng.prefix_cache_hits(), eng.prefix_cache_saved_tokens());
        }
        return 0;
    }
}
