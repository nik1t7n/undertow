// Stage 0 trace replay on the local Mac: the real q4mob engine (real Metal kernels, real LFU pool,
// real MTLIO from an experts-sized file) with router decisions replaced by recorded Qwen4 routing
// (SPILLWAY_REPLAY). Weight values are irrelevant to timing; output tokens are meaningless.
// usage: replay BUNDLE METAL STEPS CACHE_SLOTS PREFETCH_K
#import <Foundation/Foundation.h>
#include "q4mob_engine.h"
#include <cstdio>
#include <mach/mach.h>
#include <sys/sysctl.h>

static double swap_used_mib() {
    xsw_usage u{}; size_t sz = sizeof(u);
    sysctlbyname("vm.swapusage", &u, &sz, nullptr, 0);
    return u.xsu_used / 1048576.0;
}
struct Vm { double compressed_gib, file_gib, free_gib; uint64_t swapouts; };
static Vm vm() {
    vm_statistics64_data_t s{}; mach_msg_type_number_t c = HOST_VM_INFO64_COUNT;
    host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&s, &c);
    double pg = vm_page_size / 1073741824.0;
    return {s.compressor_page_count * pg, s.external_page_count * pg, s.free_count * pg, s.swapouts};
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
        if (argc < 6) { fprintf(stderr, "usage: replay BUNDLE METAL STEPS CACHE PREFK\n"); return 2; }
        int steps = atoi(argv[3]), cache = atoi(argv[4]), prefk = atoi(argv[5]);
        Vm v0 = vm(); double sw0 = swap_used_mib();
        q4mob::Engine eng;
        std::string err;
        if (!eng.load(argv[1], argv[2], 4096, err, cache, false)) { fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        eng.set_prefetch_k(prefk);
        printf("cache=%d prefK=%d resident=%.3f GiB footprint=%.3f GiB\n", cache, prefk, eng.resident_gib(), eng.footprint_gib());
        double sum_io = 0, sum_gpu = 0, sum_tot = 0, sum_busy = 0, sum_route = 0; long sum_sync = 0; long hits = 0, tot = 0, ph = 0, pi = 0;
        double win_io = 0, win_gpu = 0, win_t0 = CFAbsoluteTimeGetCurrent(); long win_h = 0, win_n = 0;
        double t0 = CFAbsoluteTimeGetCurrent();
        int32_t tok = 1000;
        const int warm = std::min(200, steps / 4);
        double meas_t0 = 0; int meas_n = 0;
        for (int i = 0; i < steps; ++i) {
            if (eng.pos() + 2 >= eng.max_seq()) eng.reset_state();
            q4mob::StepTiming tm;
            eng.step(tok, true, nullptr, &tm);
            tok = 1000 + (i * 7919) % 200000;
            if (i == warm) { meas_t0 = CFAbsoluteTimeGetCurrent(); }
            if (i >= warm) {
                meas_n++; sum_busy += tm.gpu_busy_ms; sum_route += tm.route_ms; sum_sync += tm.syncs; sum_io += tm.expert_io_ms; sum_gpu += tm.gpu_ms; sum_tot += tm.total_ms;
                hits += tm.cache_hits; tot += tm.cache_total; ph += tm.prefetch_hits; pi += tm.prefetch_issued;
            }
            win_io += tm.expert_io_ms; win_gpu += tm.gpu_ms; win_h += tm.cache_hits; win_n += tm.cache_total;
            if ((i + 1) % 200 == 0) {
                double dt = CFAbsoluteTimeGetCurrent() - win_t0;
                printf("  [%5d] %.1f tok/s io=%.1f gpu=%.1f hit=%.1f%% fp=%.2f GiB slots=%d thermal=%s\n", i + 1, 200 / dt,
                       win_io / 200, win_gpu / 200, 100.0 * win_h / std::max(1L, win_n), eng.footprint_gib(), eng.cache_active_slots(), thermal());
                fflush(stdout);
                win_io = win_gpu = 0; win_h = win_n = 0; win_t0 = CFAbsoluteTimeGetCurrent();
            }
        }
        double dt = CFAbsoluteTimeGetCurrent() - meas_t0;
        Vm v1 = vm(); double sw1 = swap_used_mib();
        printf("RESULT cache=%d prefK=%d steps=%d tok/s=%.2f io=%.1f gpu=%.1f total=%.1f ms hit=%.1f%% pref=%.1f%% fp=%.3f GiB "
               "busy=%.1f route=%.2f syncs=%.0f swap_delta=%.0f MiB swapouts_delta=%llu compressed=%.2f->%.2f GiB filecache=%.2f->%.2f GiB thermal=%s wall=%.0fs slots_end=%d shrinks=%d grows=%d\n",
               cache, prefk, meas_n, meas_n / dt, sum_io / meas_n, sum_gpu / meas_n, sum_tot / meas_n,
               100.0 * hits / std::max(1L, tot), 100.0 * ph / std::max(1L, pi), eng.footprint_gib(),
               sum_busy / meas_n, sum_route / meas_n, double(sum_sync) / meas_n, sw1 - sw0, (unsigned long long)(v1.swapouts - v0.swapouts), v0.compressed_gib, v1.compressed_gib,
               v0.file_gib, v1.file_gib, thermal(), CFAbsoluteTimeGetCurrent() - t0, eng.cache_active_slots(), eng.governor_shrinks(), eng.governor_grows());
        return 0;
    }
}
