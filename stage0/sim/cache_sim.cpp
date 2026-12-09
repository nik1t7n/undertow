// Stage 0 expert-cache simulator over recorded routing traces (T=1 tracer format:
// u8 layer, u8 T=1, 8 x u8 expert ids, 8 x f32 weights). Policies:
//   lru     plain global LRU over (layer, expert)
//   lfu     the q4mob engine policy: frequency table with >>=1 decay every 64 tokens,
//           a miss is admitted only if its frequency strictly beats the coldest slot, else staging
//   static  oracle: the N most frequent experts of the whole trace pinned (upper bound for a frozen set)
// usage: cache_sim SKIP_TOKENS trace.bin [trace.bin ...]   (SKIP_TOKENS: warmup excluded from the hit rate)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <list>
#include <unordered_map>
#include <vector>

constexpr int L = 40, E = 256, K = 8;
struct Tok { uint8_t e[L][K]; };

static std::vector<Tok> load(const char* p) {
    std::vector<Tok> out;
    FILE* f = fopen(p, "rb");
    if (!f) return out;
    Tok t{};
    uint8_t hdr[2], ids[8];
    float w[8];
    while (fread(hdr, 1, 2, f) == 2 && fread(ids, 1, 8, f) == 8 && fread(w, 4, 8, f) == 8) {
        for (int k = 0; k < K; ++k) t.e[hdr[0]][k] = ids[k];
        if (hdr[0] == L - 1) out.push_back(t);
    }
    fclose(f);
    return out;
}

static double run_lru(const std::vector<Tok>& tr, int slots, size_t skip) {
    std::list<int> order;
    std::unordered_map<int, std::list<int>::iterator> pos;
    long h = 0, n = 0;
    for (size_t i = 0; i < tr.size(); ++i)
        for (int l = 0; l < L; ++l)
            for (int k = 0; k < K; ++k) {
                int key = l * E + tr[i].e[l][k];
                auto it = pos.find(key);
                bool hit = it != pos.end();
                if (i >= skip) { n++; h += hit; }
                if (hit) { order.erase(it->second); }
                else if ((int)pos.size() >= slots) { pos.erase(order.back()); order.pop_back(); }
                order.push_front(key);
                pos[key] = order.begin();
            }
    return 100.0 * h / std::max(1L, n);
}

static double run_lfu(const std::vector<Tok>& tr, int slots, size_t skip) {
    std::vector<uint16_t> freq(L * E, 0);
    std::vector<uint32_t> last(L * E, 0);
    std::vector<int> slot_key(slots, -1);
    std::vector<int> where(L * E, -1);
    long h = 0, n = 0;
    uint32_t steps = 0;
    for (size_t i = 0; i < tr.size(); ++i) {
        steps++;
        if ((steps & 63u) == 0) for (auto& f : freq) f >>= 1;
        for (int l = 0; l < L; ++l)
            for (int k = 0; k < K; ++k) {
                int key = l * E + tr[i].e[l][k];
                if (freq[key] < 65000) freq[key]++;
                last[key] = steps;
                bool hit = where[key] >= 0;
                if (i >= skip) { n++; h += hit; }
                if (hit || slots == 0) continue;
                int victim = -1;
                uint16_t bf = 65535;
                uint32_t bl = UINT32_MAX;
                for (int s = 0; s < slots; ++s) {
                    int ck = slot_key[s];
                    if (ck < 0) { victim = s; bf = 0; break; }
                    if (freq[ck] < bf || (freq[ck] == bf && last[ck] < bl)) { bf = freq[ck]; bl = last[ck]; victim = s; }
                }
                if (victim >= 0 && (slot_key[victim] < 0 || freq[key] > bf)) {
                    if (slot_key[victim] >= 0) where[slot_key[victim]] = -1;
                    slot_key[victim] = key;
                    where[key] = victim;
                }
            }
    }
    return 100.0 * h / std::max(1L, n);
}

static double run_static(const std::vector<Tok>& tr, int slots, size_t skip) {
    std::vector<long> cnt(L * E, 0);
    for (size_t i = skip; i < tr.size(); ++i)
        for (int l = 0; l < L; ++l)
            for (int k = 0; k < K; ++k) cnt[l * E + tr[i].e[l][k]]++;
    std::vector<long> s = cnt;
    std::sort(s.begin(), s.end(), std::greater<long>());
    long tot = 0, top = 0;
    for (size_t j = 0; j < s.size(); ++j) { tot += s[j]; if ((int)j < slots) top += s[j]; }
    return 100.0 * top / std::max(1L, tot);
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: cache_sim SKIP trace.bin...\n"); return 2; }
    size_t skip = strtoul(argv[1], nullptr, 10);
    std::vector<Tok> tr;
    for (int a = 2; a < argc; ++a) { auto t = load(argv[a]); tr.insert(tr.end(), t.begin(), t.end()); }
    printf("tokens=%zu skip=%zu\n%7s %8s %8s %8s %9s\n", tr.size(), skip, "slots", "lru%", "lfu%", "static%", "GiB");
    for (int s : {128, 256, 512, 1024, 1536, 2048, 3072, 4096}) {
        printf("%7d %8.1f %8.1f %8.1f %9.2f\n", s, run_lru(tr, s, skip), run_lfu(tr, s, skip), run_static(tr, s, skip),
               s * 1769472.0 / 1073741824.0);
        fflush(stdout);
    }
    return 0;
}
