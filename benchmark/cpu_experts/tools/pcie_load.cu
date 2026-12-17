// PCIe host-read load generator, to measure DRAM contention against CPU expert reads.
//   memcpy : cudaMemcpyAsync H2D from pinned host memory, CHUNK_MB per copy
//   smcopy : a kernel reads mapped pinned host memory (zero-copy, like the server's fill_kernel) and writes VRAM
// RATE_GBPS > 0 paces the copies (sleep between chunks) to an average rate; 0 = flat out.
// Prints achieved GB/s. usage: pcie_load MODE SECONDS RATE_GBPS [CHUNK_MB] [HOST_MB]
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

__global__ void smcopy(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) dst[i] = src[i];
}

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: pcie_load memcpy|smcopy SECONDS RATE_GBPS [CHUNK_MB] [HOST_MB]\n"); return 2; }
    const std::string mode = argv[1];
    const double secs = std::atof(argv[2]), rate = std::atof(argv[3]);
    const size_t chunk = size_t(argc > 4 ? std::atof(argv[4]) * 1048576.0 : 6.0 * 1048576.0) & ~size_t(15);
    const size_t host = size_t(argc > 5 ? std::atol(argv[5]) : 1024) << 20;
    void* h = nullptr; void* d = nullptr;
    CK(cudaHostAlloc(&h, host, cudaHostAllocMapped));
    std::memset(h, 1, host);
    CK(cudaMalloc(&d, chunk));
    void* hd = nullptr; CK(cudaHostGetDevicePointer(&hd, h, 0));
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const size_t nchunks = host / chunk;
    size_t i = 0; double moved = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= secs) break;
        if (rate > 0 && moved / 1e9 > rate * el) { std::this_thread::sleep_for(std::chrono::microseconds(50)); continue; }
        const size_t off = (i++ % nchunks) * chunk;
        if (mode == "memcpy") CK(cudaMemcpyAsync(d, static_cast<char*>(h) + off, chunk, cudaMemcpyHostToDevice, s));
        else smcopy<<<92, 256, 0, s>>>(reinterpret_cast<const uint4*>(static_cast<char*>(hd) + off), static_cast<uint4*>(d), chunk / 16);
        CK(cudaStreamSynchronize(s));
        moved += double(chunk);
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("pcie %s target %.1f GB/s chunk %.1f MB: achieved %.2f GB/s over %.1fs\n", mode.c_str(), rate, chunk / 1048576.0, moved / dt / 1e9, dt);
    return 0;
}
