// Memory Budget Governor: sizes the expert cache from the machine's live memory state.
//
// Why live and not a fixed budget: Stage 0 measured on a 16 GiB M5 under normal desktop load that a 3.3 GiB
// footprint caused no swap, 4.1 GiB caused +267 MiB and 5.8 GiB +680 MiB. The safe size depends on what else
// runs, so the pool follows the OS instead of a number chosen at start.
//
// What hurts the user's other apps is eviction: the OS pushing their pages out of RAM (into the compressor or to
// swap) to make room for ours. So the governor measures eviction directly, as the growth of memory held in the
// compressor plus swapouts (host_statistics64), and treats macOS's pressure level only as a coarse alarm. Gross
// compressions are not used: on a busy desktop they churn at 100-650 MB/s with as much decompressed (pages going
// round trip), unrelated to the cache size, while the net change in the compressor sits near zero at rest. Stage 1 used "level above normal" as the shrink signal and the
// cache collapsed to the minimum for good: on a busy 16 GiB machine the level sat at "warn" for a whole run while
// nothing was being paged (Stage 4 trace, D9), so the engine ran 25% slower without helping anyone.
//
// Policy (additive increase, multiplicative decrease, the growth step is the unit of everything):
// - Critical level, or eviction well above what the system did while we held still, shrinks the pool by 25%.
// - Growth is a probe: take one step (default 128 slots), watch a window; if the system paged more than a quarter
//   of the step's bytes out of RAM during the window beyond its own baseline, the step cost someone else memory, so it is
//   given back and that size becomes a ceiling. The ceiling is retried after a back-off that doubles each failure,
//   because the other apps' needs change.
// - The engine applies the target between tokens (no DMA or GPU work in flight then) and returns freed slot pages
//   to the OS with madvise(MADV_FREE_REUSABLE), so the footprint really drops.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <thread>

namespace undertow {

struct MemorySample {
    int pressure_level = 1;        // 1 normal, 2 warn, 4 critical
    uint64_t swapouts = 0;         // cumulative pages
    uint64_t compressed = 0;       // pages currently held in the compressor (uncompressed size)
    double reclaimable_gib = 0;    // free + speculative + purgeable + file-backed
};

inline MemorySample sample_memory() {
    MemorySample m;
    int lvl = 1; size_t sz = sizeof(lvl);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &lvl, &sz, nullptr, 0) == 0) m.pressure_level = lvl;
    vm_statistics64_data_t s{}; mach_msg_type_number_t c = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&s, &c) == KERN_SUCCESS) {
        m.swapouts = s.swapouts;
        m.compressed = s.total_uncompressed_pages_in_compressor;
        double pg = double(vm_page_size) / 1073741824.0;
        m.reclaimable_gib = (double(s.free_count) + s.speculative_count + s.purgeable_count + s.external_page_count) * pg;
    }
    return m;
}

class MemoryGovernor {
public:
    struct Config {
        int cap_slots = 2048;          // never above (user --ram cap)
        int min_slots = 128;           // never below (keeps the LFU regime alive)
        double slot_gib = 1769472.0 / 1073741824.0;
        int period_ms = 250;
        int grow_step = 128;
        int window_ticks = 8;          // 2 s: settle time after a step, and the paging window
    };

    MemoryGovernor(const Config& cfg, int initial_slots) : cfg_(cfg), target_(clamp(initial_slots)) {}
    ~MemoryGovernor() { stop(); }

    void start() {
        stop_ = false;
        thr_ = std::thread([this] { loop(); });
    }
    void stop() {
        stop_ = true;
        if (thr_.joinable()) thr_.join();
    }
    int target() const { return target_.load(std::memory_order_relaxed); }
    int shrinks() const { return shrinks_.load(); }
    int grows() const { return grows_.load(); }

    // Initial size: what fits in memory the OS can hand out without paging (free + file cache it can drop),
    // keeping one growth step of it untouched; the probes take it from there.
    static int initial_slots(const Config& cfg) {
        MemorySample m = sample_memory();
        int fit = int(m.reclaimable_gib / cfg.slot_gib) - cfg.grow_step;
        if (m.pressure_level >= 4) fit = cfg.min_slots;
        return std::max(cfg.min_slots, std::min(cfg.cap_slots, fit));
    }

private:
    int clamp(int v) const { return std::max(cfg_.min_slots, std::min(cfg_.cap_slots, v)); }

    void loop() {
        const double page_gib = double(vm_page_size) / 1073741824.0;
        const double step_gib = cfg_.grow_step * cfg_.slot_gib;
        const double tolerated_gib = step_gib / 4;   // paging per window that a step is allowed to cause
        MemorySample prev = sample_memory();
        // The system's own eviction per window, learned while we hold still. It starts at zero, not at the first
        // window, because the first window holds our own model load (3 GB evicted on the M5) and would make every
        // later step look free.
        double base = 0;
        double win = 0;              // eviction accumulated in the current window
        int ticks = -cfg_.window_ticks;  // skip the load window
        int probe_from = -1;         // size before the step being probed, -1 when not probing
        int ceiling = cfg_.cap_slots, backoff = 1, retry_in = 0;
        while (!stop_) {
            std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.period_ms));
            MemorySample m = sample_memory();
            const double paged = (double(m.compressed) - double(prev.compressed) + double(m.swapouts - prev.swapouts)) * page_gib;
            prev = m;
            win += paged;
            int t = target_.load();
            if (trace_) fprintf(stderr, "GOV lvl=%d paged=%.0fMB base=%.0fMB target=%d ceil=%d\n", m.pressure_level,
                                paged * 1024, base * 1024, t, ceiling);
            if (m.pressure_level >= 4) {  // critical: give back a quarter now, no window
                shrink_to(t - std::max(cfg_.grow_step, t / 4), ceiling, backoff, retry_in);
                probe_from = -1; win = 0; ticks = 0;
                continue;
            }
            if (++ticks == 0) { win = 0; continue; }   // end of the load window
            if (ticks < cfg_.window_ticks) continue;
            const double excess = win - std::max(0.0, base);
            if (probe_from >= 0) {
                if (excess > tolerated_gib) {          // the step cost others memory: give it back, remember
                    target_ = probe_from; ceiling = probe_from;
                    retry_in = backoff; backoff = std::min(backoff * 2, 64);
                    shrinks_++;
                } else {
                    backoff = 1;
                }
                probe_from = -1;
            } else if (excess > 2 * step_gib) {  // others are growing: yield a quarter
                shrink_to(t - std::max(cfg_.grow_step, t / 4), ceiling, backoff, retry_in);
            } else {
                base = 0.8 * base + 0.2 * win;  // learn the baseline only while holding still
                if (win < -step_gib) { ceiling = cfg_.cap_slots; backoff = 1; retry_in = 0; }  // others freed memory
                if (retry_in > 0 && --retry_in == 0) ceiling = cfg_.cap_slots;
                if (t < std::min(ceiling, cfg_.cap_slots)) {
                    probe_from = t;
                    target_ = clamp(t + cfg_.grow_step);
                    grows_++;
                }
            }
            win = 0; ticks = 0;
        }
    }

    void shrink_to(int nt, int& ceiling, int& backoff, int& retry_in) {
        nt = clamp(nt);
        if (nt < target_.load()) { target_ = nt; shrinks_++; }
        ceiling = std::max(cfg_.min_slots, nt);
        retry_in = backoff;  // only a failed probe doubles the back-off; one pressure episode shrinks several times
    }

    Config cfg_;
    std::atomic<int> target_;
    std::atomic<int> shrinks_{0}, grows_{0};
    std::atomic<bool> stop_{false};
    std::thread thr_;
    bool trace_ = getenv("UNDERTOW_GOV_TRACE") != nullptr;
};

}  // namespace undertow
