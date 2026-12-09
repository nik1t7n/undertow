// Memory Budget Governor: sizes the expert cache from the machine's live memory state.
//
// Why live and not a fixed budget: Stage 0 measured on a 16 GiB M5 under normal desktop load that a 3.3 GiB
// footprint caused no swap, 4.1 GiB caused +267 MiB and 5.8 GiB +680 MiB. The safe size depends on what else
// runs, so the pool follows the OS signals instead of a number chosen at start.
//
// Signals (macOS): kern.memorystatus_vm_pressure_level (1 normal, 2 warn, 4 critical) and the system swapout
// counter. Policy: any pressure above normal or fresh swapouts -> shrink by 25% and hold growth for a cooldown;
// sustained calm with enough reclaimable memory -> grow in small steps up to the user cap.
// The engine applies the target between tokens (no DMA or GPU work in flight then) and returns freed slot pages
// to the OS with madvise(MADV_FREE_REUSABLE), so the footprint really drops.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <thread>

namespace undertow {

struct MemorySample {
    int pressure_level = 1;        // 1 normal, 2 warn, 4 critical
    uint64_t swapouts = 0;         // cumulative pages
    double reclaimable_gib = 0;    // free + speculative + purgeable + file-backed
};

inline MemorySample sample_memory() {
    MemorySample m;
    int lvl = 1; size_t sz = sizeof(lvl);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &lvl, &sz, nullptr, 0) == 0) m.pressure_level = lvl;
    vm_statistics64_data_t s{}; mach_msg_type_number_t c = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&s, &c) == KERN_SUCCESS) {
        m.swapouts = s.swapouts;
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
        double headroom_gib = 1.5;     // reclaimable memory to keep free before growing
        int period_ms = 250;
        int grow_step = 128;
        int calm_ticks_to_grow = 8;    // 2 s of calm before each growth step
        int cooldown_ticks = 40;       // 10 s without growth after a shrink
        uint64_t swapout_pages_trigger = 64;  // 1 MiB of fresh swapouts in one period counts as pressure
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

    // Initial size from the state right now: what fits in reclaimable memory above the headroom.
    static int initial_slots(const Config& cfg) {
        MemorySample m = sample_memory();
        int fit = int((m.reclaimable_gib - cfg.headroom_gib) / cfg.slot_gib);
        if (m.pressure_level > 1) fit /= 2;
        return std::max(cfg.min_slots, std::min(cfg.cap_slots, fit));
    }

private:
    int clamp(int v) const { return std::max(cfg_.min_slots, std::min(cfg_.cap_slots, v)); }

    void loop() {
        MemorySample prev = sample_memory();
        int calm = 0, cooldown = 0;
        while (!stop_) {
            std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.period_ms));
            MemorySample m = sample_memory();
            bool pressure = m.pressure_level > 1 || (m.swapouts - prev.swapouts) > cfg_.swapout_pages_trigger;
            prev = m;
            int t = target_.load();
            if (pressure) {
                int nt = clamp(t - std::max(cfg_.grow_step, t / 4));
                if (nt < t) { target_ = nt; shrinks_++; }
                calm = 0;
                cooldown = cfg_.cooldown_ticks;
                continue;
            }
            if (cooldown > 0) { cooldown--; continue; }
            if (++calm >= cfg_.calm_ticks_to_grow && t < cfg_.cap_slots &&
                m.reclaimable_gib - cfg_.grow_step * cfg_.slot_gib > cfg_.headroom_gib) {
                target_ = clamp(t + cfg_.grow_step);
                grows_++;
                calm = 0;
            }
        }
    }

    Config cfg_;
    std::atomic<int> target_;
    std::atomic<int> shrinks_{0}, grows_{0};
    std::atomic<bool> stop_{false};
    std::thread thr_;
};

}  // namespace undertow
