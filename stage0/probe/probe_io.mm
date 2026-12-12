// Stage 0 silicon probe for the local Mac.
//   probe_io mkfile PATH BYTES        write incompressible data with F_NOCACHE (the experts-sized test file)
//   probe_io pread  PATH              random aligned pread(F_NOCACHE): block sizes x thread counts
//   probe_io mtlio  PATH              MTLIOCommandQueue NVMe->GPU buffer: block sizes x loads per command buffer
//   probe_io membw                    Metal read bandwidth over a 2.25 GiB buffer
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <string>
#include <vector>

static double now() { return CFAbsoluteTimeGetCurrent(); }
static const size_t kBlocks[] = {983040, 1114112, 1769472, 2654208};  // D33: fmt 2, fmt 1, Q4, 1.5x Q4

static uint64_t g_rng = 0x2545F4914F6CDD1Dull;
static uint64_t rnd() { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return g_rng; }

static size_t file_size(const char* p) { struct stat st; return stat(p, &st) == 0 ? size_t(st.st_size) : 0; }

static int cmd_mkfile(const char* path, size_t bytes) {
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) { perror("open"); return 1; }
    fcntl(fd, F_NOCACHE, 1);
    const size_t chunk = 64u << 20;
    std::vector<uint8_t> buf(chunk);
    arc4random_buf(buf.data(), chunk);
    double t0 = now();
    for (size_t off = 0; off < bytes; off += chunk) {
        uint64_t* q = reinterpret_cast<uint64_t*>(buf.data());
        for (size_t i = 0; i < chunk / 8; i += 512) q[i] ^= rnd();  // every 4 KiB page differs per chunk
        size_t n = std::min(chunk, bytes - off);
        if (pwrite(fd, buf.data(), n, off_t(off)) != ssize_t(n)) { perror("pwrite"); return 1; }
    }
    fsync(fd);
    close(fd);
    double dt = now() - t0;
    printf("mkfile %.2f GiB in %.1f s (%.2f GB/s write)\n", bytes / 1073741824.0, dt, bytes / dt / 1e9);
    return 0;
}

static int cmd_pread(const char* path) {
    size_t fsz = file_size(path);
    printf("pread F_NOCACHE random aligned reads, file %.2f GiB\n", fsz / 1073741824.0);
    printf("%10s %7s %9s %9s %9s\n", "block", "threads", "GB/s", "p50 ms", "p99 ms");
    for (size_t bs : kBlocks) {
        for (int th : {1, 4, 8, 16}) {
            const size_t total = size_t(1) << 30;
            const size_t n_reads = total / bs;
            const size_t n_slots = fsz / bs;
            std::atomic<size_t> next{0};
            std::vector<std::vector<double>> lat(th);
            double t0 = now();
            std::vector<std::thread> ts;
            for (int t = 0; t < th; ++t) {
                ts.emplace_back([&, t] {
                    int fd = open(path, O_RDONLY);
                    fcntl(fd, F_NOCACHE, 1);
                    void* buf = nullptr;
                    posix_memalign(&buf, 16384, bs);
                    uint64_t r = 0x9E3779B97F4A7C15ull * (t + 1);
                    while (next.fetch_add(1) < n_reads) {
                        r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                        off_t off = off_t((r % n_slots) * bs);
                        double a = now();
                        pread(fd, buf, bs, off);
                        lat[t].push_back((now() - a) * 1e3);
                    }
                    free(buf);
                    close(fd);
                });
            }
            for (auto& x : ts) x.join();
            double dt = now() - t0;
            std::vector<double> all;
            for (auto& v : lat) all.insert(all.end(), v.begin(), v.end());
            std::sort(all.begin(), all.end());
            printf("%10zu %7d %9.2f %9.2f %9.2f\n", bs, th, n_reads * bs / dt / 1e9,
                   all[all.size() / 2], all[size_t(all.size() * 0.99)]);
        }
    }
    return 0;
}

static int cmd_mtlio(const char* path) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (getenv("PROBE_GLOBAL_NOCACHE")) {
        static int gfd = open(path, O_RDONLY);
        printf("F_GLOBAL_NOCACHE -> %d\n", fcntl(gfd, F_GLOBAL_NOCACHE, 1));
    }
    NSError* err = nil;
    id<MTLIOFileHandle> fh = [dev newIOFileHandleWithURL:[NSURL fileURLWithPath:@(path)] error:&err];
    if (!fh) { fprintf(stderr, "io handle: %s\n", err.localizedDescription.UTF8String); return 1; }
    MTLIOCommandQueueDescriptor* d = [MTLIOCommandQueueDescriptor new];
    d.type = MTLIOCommandQueueTypeConcurrent;
    d.priority = MTLIOPriorityHigh;
    id<MTLIOCommandQueue> q = [dev newIOCommandQueueWithDescriptor:d error:&err];
    size_t fsz = file_size(path);
    printf("MTLIOCommandQueue NVMe -> GPU buffer, file %.2f GiB (%s)\n", fsz / 1073741824.0, dev.name.UTF8String);
    printf("%10s %8s %9s %12s\n", "block", "per_cb", "GB/s", "cb ms p50");
    const int kSlots = 64;
    for (size_t bs : kBlocks) {
        id<MTLBuffer> dst = [dev newBufferWithLength:bs * kSlots options:MTLResourceStorageModeShared];
        size_t n_slots = fsz / bs;
        for (int per_cb : {1, 2, 4, 8, 16, 32}) {
            const size_t total = size_t(1) << 30;
            size_t n_cb = std::max<size_t>(1, total / (bs * per_cb));
            std::vector<double> cbms;
            double t0 = now();
            for (size_t c = 0; c < n_cb; ++c) {
                double a = now();
                id<MTLIOCommandBuffer> cb = [q commandBuffer];
                for (int k = 0; k < per_cb; ++k)
                    [cb loadBuffer:dst offset:size_t(k) * bs size:bs sourceHandle:fh sourceHandleOffset:(rnd() % n_slots) * bs];
                [cb commit];
                [cb waitUntilCompleted];
                cbms.push_back((now() - a) * 1e3);
            }
            double dt = now() - t0;
            std::sort(cbms.begin(), cbms.end());
            printf("%10zu %8d %9.2f %12.2f\n", bs, per_cb, n_cb * per_cb * bs / dt / 1e9, cbms[cbms.size() / 2]);
        }
    }
    return 0;
}

static const char* kBwSrc = R"(
#include <metal_stdlib>
using namespace metal;
kernel void rd(device const uint4* a [[buffer(0)]], device uint* out [[buffer(1)]],
               constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    uint4 acc = 0;
    for (uint i = gid; i < n; i += gsz) acc ^= a[i];
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678u) out[0] = 1;
}
)";

static int cmd_membw() {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kBwSrc) options:nil error:&err];
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rd"] error:&err];
    const size_t bytes = size_t(2304) << 20;  // 2.25 GiB, the resident skeleton size
    id<MTLBuffer> a = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> o = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> cq = [dev newCommandQueue];
    uint32_t n = uint32_t(bytes / 16);
    printf("Metal read bandwidth, %s, buffer %.2f GiB, recommendedMaxWorkingSet %.2f GiB\n",
           dev.name.UTF8String, bytes / 1073741824.0, dev.recommendedMaxWorkingSetSize / 1073741824.0);
    for (uint32_t grid : {65536u, 262144u, 1048576u}) {
        std::vector<double> v;
        for (int it = 0; it < 12; ++it) {
            id<MTLCommandBuffer> cb = [cq commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:ps];
            [e setBuffer:a offset:0 atIndex:0];
            [e setBuffer:o offset:0 atIndex:1];
            [e setBytes:&n length:4 atIndex:2];
            [e dispatchThreads:MTLSizeMake(grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (it >= 2) v.push_back(cb.GPUEndTime - cb.GPUStartTime);
        }
        std::sort(v.begin(), v.end());
        printf("  grid %7u: %.1f GB/s (best %.1f) -> %.2f ms per 2.25 GiB pass\n", grid,
               bytes / v[v.size() / 2] / 1e9, bytes / v[0] / 1e9, v[v.size() / 2] * 1e3);
    }
    return 0;
}

#include <sys/mman.h>
// How much of the file sits in the OS page cache right now (mincore over a read-only mapping).
static int cmd_incore(const char* path) {
    size_t fsz = file_size(path);
    int fd = open(path, O_RDONLY);
    void* m = mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd, 0);
    long pg = sysconf(_SC_PAGESIZE);
    size_t n = (fsz + pg - 1) / pg;
    std::vector<char> v(n);
    mincore(m, fsz, v.data());
    size_t in = 0;
    for (char c : v) in += (c & 1);
    printf("incore %.3f GiB of %.2f GiB\n", in * double(pg) / 1073741824.0, fsz / 1073741824.0);
    munmap(m, fsz);
    close(fd);
    return 0;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc >= 3 && std::string(argv[1]) == "incore") return cmd_incore(argv[2]);
        if (argc < 2) { fprintf(stderr, "usage: probe_io mkfile|pread|mtlio|membw ...\n"); return 2; }
        std::string c = argv[1];
        if (c == "mkfile" && argc >= 4) return cmd_mkfile(argv[2], strtoull(argv[3], nullptr, 10));
        if (c == "pread" && argc >= 3) return cmd_pread(argv[2]);
        if (c == "mtlio" && argc >= 3) return cmd_mtlio(argv[2]);
        if (c == "membw") return cmd_membw();
        fprintf(stderr, "bad args\n");
        return 2;
    }
}
