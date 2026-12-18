// RTX 3070 (sm_86) achievable memory bandwidth roofline & CUDA device property query.
// Measures streaming read (ca/__ldg and cs/__ldcs), streaming copy (r+w), and D2D cudaMemcpy
// from 1 MiB to 1 GiB in the live CUDA P2 state.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            std::fprintf(stderr, "CUDA error at %s:%d: %s (%d)\n", __FILE__, __LINE__,       \
                         cudaGetErrorString(err__), static_cast<int>(err__));                \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

namespace {

constexpr int k_threads = 256;
constexpr int k_unroll = 4;

__global__ void init_kernel(uint4* __restrict__ dst, std::size_t n_vec) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_vec; i += stride) {
        const uint32_t v = static_cast<uint32_t>(i * 2654435761u + 1u);
        dst[i] = make_uint4(v, v ^ 0x55555555u, v + 7u, v ^ 0xAAAAAAAAu);
    }
}

template <bool k_evict_first>
__global__ void __launch_bounds__(k_threads)
stream_read_kernel(const uint4* __restrict__ src, std::size_t n_vec, uint32_t* __restrict__ sink) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t grid_stride = static_cast<std::size_t>(gridDim.x) * k_threads;
    const std::size_t step = grid_stride * k_unroll;

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    std::size_t i = tid;
    for (; i + grid_stride * (k_unroll - 1) < n_vec; i += step) {
        uint4 v[k_unroll];
#pragma unroll
        for (int u = 0; u < k_unroll; ++u) {
            const uint4* p = src + i + static_cast<std::size_t>(u) * grid_stride;
            v[u] = k_evict_first ? __ldcs(p) : __ldg(p);
        }
#pragma unroll
        for (int u = 0; u < k_unroll; ++u) {
            a0 ^= v[u].x;
            a1 ^= v[u].y;
            a2 ^= v[u].z;
            a3 ^= v[u].w;
        }
    }
    for (; i < n_vec; i += grid_stride) {
        const uint4 v = k_evict_first ? __ldcs(src + i) : __ldg(src + i);
        a0 ^= v.x;
        a1 ^= v.y;
        a2 ^= v.z;
        a3 ^= v.w;
    }

    const uint32_t acc = (a0 ^ a1) ^ (a2 ^ a3);
    if (blockIdx.x == 0 && threadIdx.x == 0 && acc == 0xDEADBEEFu) {
        sink[0] = acc;
    }
}

__global__ void __launch_bounds__(k_threads)
stream_copy_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, std::size_t n_vec) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t grid_stride = static_cast<std::size_t>(gridDim.x) * k_threads;
    const std::size_t step = grid_stride * k_unroll;

    std::size_t i = tid;
    for (; i + grid_stride * (k_unroll - 1) < n_vec; i += step) {
        uint4 v[k_unroll];
#pragma unroll
        for (int u = 0; u < k_unroll; ++u) {
            v[u] = __ldcs(src + i + static_cast<std::size_t>(u) * grid_stride);
        }
#pragma unroll
        for (int u = 0; u < k_unroll; ++u) {
            __stcs(dst + i + static_cast<std::size_t>(u) * grid_stride, v[u]);
        }
    }
    for (; i < n_vec; i += grid_stride) {
        __stcs(dst + i, __ldcs(src + i));
    }
}

int get_attr(cudaDeviceAttr attr, int dev) {
    int val = 0;
    const cudaError_t err = cudaDeviceGetAttribute(&val, attr, dev);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    return val;
}

std::string json_escape(const std::string& s) {
    std::ostringstream o;
    for (char c : s) {
        if (c == '"' || c == '\\') o << '\\' << c;
        else if (static_cast<unsigned char>(c) >= 0x20) o << c;
    }
    return o.str();
}

struct DeviceInfo {
    cudaDeviceProp prop{};
    int driver_ver = 0;
    int runtime_ver = 0;
    int sm_clock_khz = 0;
    int mem_clock_khz = 0;
    int bus_width_bits = 0;
    int max_smem_optin = 0;
    int reserved_smem = 0;
    int host_native_atomic = 0;
    int kernel_exec_timeout = 0;
    int persisting_l2_max = 0;
    int access_policy_max_win = 0;
    int async_engine_count = 0;
    int coop_launch = 0;
    int concurrent_kernels = 0;
    int unified_addressing = 0;
    int can_map_host = 0;
    int max_blocks_per_sm = 0;
    int regs_per_sm = 0;
    int regs_per_block = 0;
    int max_threads_per_sm = 0;
    int max_threads_per_block = 0;
};

DeviceInfo query_device(int dev) {
    DeviceInfo d{};
    CUDA_CHECK(cudaGetDeviceProperties(&d.prop, dev));
    CUDA_CHECK(cudaDriverGetVersion(&d.driver_ver));
    CUDA_CHECK(cudaRuntimeGetVersion(&d.runtime_ver));
    d.sm_clock_khz = get_attr(cudaDevAttrClockRate, dev);
    d.mem_clock_khz = get_attr(cudaDevAttrMemoryClockRate, dev);
    d.bus_width_bits = get_attr(cudaDevAttrGlobalMemoryBusWidth, dev);
    d.max_smem_optin = get_attr(cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    d.reserved_smem = get_attr(cudaDevAttrReservedSharedMemoryPerBlock, dev);
    d.host_native_atomic = get_attr(cudaDevAttrHostNativeAtomicSupported, dev);
    d.kernel_exec_timeout = get_attr(cudaDevAttrKernelExecTimeout, dev);
    d.persisting_l2_max = get_attr(cudaDevAttrMaxPersistingL2CacheSize, dev);
    d.access_policy_max_win = get_attr(cudaDevAttrMaxAccessPolicyWindowSize, dev);
    d.async_engine_count = get_attr(cudaDevAttrAsyncEngineCount, dev);
    d.coop_launch = get_attr(cudaDevAttrCooperativeLaunch, dev);
    d.concurrent_kernels = get_attr(cudaDevAttrConcurrentKernels, dev);
    d.unified_addressing = get_attr(cudaDevAttrUnifiedAddressing, dev);
    d.can_map_host = get_attr(cudaDevAttrCanMapHostMemory, dev);
    d.max_blocks_per_sm = get_attr(cudaDevAttrMaxBlocksPerMultiprocessor, dev);
    d.regs_per_sm = get_attr(cudaDevAttrMaxRegistersPerMultiprocessor, dev);
    d.regs_per_block = get_attr(cudaDevAttrMaxRegistersPerBlock, dev);
    d.max_threads_per_sm = get_attr(cudaDevAttrMaxThreadsPerMultiProcessor, dev);
    d.max_threads_per_block = get_attr(cudaDevAttrMaxThreadsPerBlock, dev);
    return d;
}

void print_device_info(const DeviceInfo& d) {
    const double peak_gbps =
        (d.mem_clock_khz > 0 && d.bus_width_bits > 0)
            ? (static_cast<double>(d.mem_clock_khz) * 2.0 * d.bus_width_bits / 8.0 / 1e6)
            : 0.0;
    std::printf("=== CUDA Device Properties ===\n");
    std::printf("name:                        %s\n", d.prop.name);
    std::printf("compute_capability:          %d.%d\n", d.prop.major, d.prop.minor);
    std::printf("cuda_driver_version:         %d\n", d.driver_ver);
    std::printf("cuda_runtime_version:        %d\n", d.runtime_ver);
    std::printf("pci_bus_device:              %04x:%02x:%02x.0\n", d.prop.pciDomainID,
                d.prop.pciBusID, d.prop.pciDeviceID);
    std::printf("multiProcessorCount:         %d\n", d.prop.multiProcessorCount);
    std::printf("totalGlobalMem:              %zu bytes (%.2f MiB)\n", d.prop.totalGlobalMem,
                static_cast<double>(d.prop.totalGlobalMem) / (1024.0 * 1024.0));
    std::printf("l2CacheSize:                 %d bytes (%.2f MiB)\n", d.prop.l2CacheSize,
                static_cast<double>(d.prop.l2CacheSize) / (1024.0 * 1024.0));
    std::printf("persistingL2CacheMaxSize:    %d bytes (%.2f MiB)\n", d.persisting_l2_max,
                static_cast<double>(d.persisting_l2_max) / (1024.0 * 1024.0));
    std::printf("accessPolicyMaxWindowSize:   %d bytes (%.2f MiB)\n", d.access_policy_max_win,
                static_cast<double>(d.access_policy_max_win) / (1024.0 * 1024.0));
    std::printf("sharedMemPerMultiprocessor:  %zu bytes\n", d.prop.sharedMemPerMultiprocessor);
    std::printf("sharedMemPerBlock:           %zu bytes\n", d.prop.sharedMemPerBlock);
    std::printf("sharedMemPerBlockOptin:      %d bytes\n", d.max_smem_optin);
    std::printf("reservedSharedMemPerBlock:   %d bytes\n", d.reserved_smem);
    std::printf("regsPerMultiprocessor:       %d\n", d.regs_per_sm);
    std::printf("regsPerBlock:                %d\n", d.regs_per_block);
    std::printf("maxThreadsPerMultiProcessor: %d (%d warps)\n", d.max_threads_per_sm,
                d.max_threads_per_sm / std::max(1, d.prop.warpSize));
    std::printf("maxBlocksPerMultiProcessor:  %d\n", d.max_blocks_per_sm);
    std::printf("maxThreadsPerBlock:          %d\n", d.max_threads_per_block);
    std::printf("warpSize:                    %d\n", d.prop.warpSize);
    std::printf("clockRate_khz:               %d (%.1f MHz)\n", d.sm_clock_khz,
                d.sm_clock_khz / 1000.0);
    std::printf("memoryClockRate_khz:         %d (%.1f MHz)\n", d.mem_clock_khz,
                d.mem_clock_khz / 1000.0);
    std::printf("memoryBusWidth_bits:         %d\n", d.bus_width_bits);
    std::printf("theoretical_bw_gbps:         %.2f GB/s (reported clock)\n", peak_gbps);
    std::printf("asyncEngineCount:            %d\n", d.async_engine_count);
    std::printf("concurrentKernels:           %d\n", d.concurrent_kernels);
    std::printf("cooperativeLaunch:           %d\n", d.coop_launch);
    std::printf("hostNativeAtomicSupported:   %d\n", d.host_native_atomic);
    std::printf("kernelExecTimeoutEnabled:    %d\n", d.kernel_exec_timeout);
    std::printf("unifiedAddressing:           %d\n", d.unified_addressing);
    std::printf("canMapHostMemory:            %d\n", d.can_map_host);
    std::printf("\n");
}

struct BenchRow {
    std::string op;
    std::size_t size_bytes = 0;
    std::size_t bytes_moved = 0;
    int inner_iters = 0;
    int trials = 0;
    double med_us = 0.0;
    double min_us = 0.0;
    double max_us = 0.0;
    double med_gbps = 0.0;
    double max_gbps = 0.0;
};

template <class LaunchFn>
BenchRow run_bench(const std::string& op, std::size_t size_bytes, std::size_t bytes_moved,
                   int trials, cudaStream_t stream, LaunchFn&& launch) {
    // Choose inner_iters so each trial runs ~20-50 ms (eliminates event/launch jitter on L2 sizes)
    const double est_gbps = (size_bytes <= (4u << 20)) ? 1000.0 : 400.0;
    const double est_s = static_cast<double>(bytes_moved) / (est_gbps * 1e9);
    int inner = static_cast<int>(0.025 / std::max(est_s, 1e-7));
    inner = std::clamp(inner, 4, 4096);

    // Warmup
    for (int i = 0; i < std::min(inner, 64); ++i) launch();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    std::vector<double> us_per_iter;
    us_per_iter.reserve(static_cast<std::size_t>(trials));
    for (int t = 0; t < trials; ++t) {
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int i = 0; i < inner; ++i) launch();
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaGetLastError());
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        us_per_iter.push_back((static_cast<double>(ms) * 1000.0) / static_cast<double>(inner));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    std::sort(us_per_iter.begin(), us_per_iter.end());
    const double med_us = us_per_iter[us_per_iter.size() / 2];
    const double min_us = us_per_iter.front();
    const double max_us = us_per_iter.back();

    BenchRow r{};
    r.op = op;
    r.size_bytes = size_bytes;
    r.bytes_moved = bytes_moved;
    r.inner_iters = inner;
    r.trials = trials;
    r.med_us = med_us;
    r.min_us = min_us;
    r.max_us = max_us;
    r.med_gbps = static_cast<double>(bytes_moved) / (med_us * 1e3);
    r.max_gbps = static_cast<double>(bytes_moved) / (min_us * 1e3);
    return r;
}

void write_json(const std::string& path, const DeviceInfo& d, const std::vector<BenchRow>& rows) {
    std::ofstream f(path);
    if (!f) {
        std::fprintf(stderr, "Failed to open JSON output path: %s\n", path.c_str());
        std::exit(1);
    }
    f << std::fixed << std::setprecision(4);
    f << "{\n";
    f << "  \"device\": {\n";
    f << "    \"name\": \"" << json_escape(d.prop.name) << "\",\n";
    f << "    \"major\": " << d.prop.major << ",\n";
    f << "    \"minor\": " << d.prop.minor << ",\n";
    f << "    \"cuda_driver_version\": " << d.driver_ver << ",\n";
    f << "    \"cuda_runtime_version\": " << d.runtime_ver << ",\n";
    f << "    \"multiProcessorCount\": " << d.prop.multiProcessorCount << ",\n";
    f << "    \"totalGlobalMem\": " << d.prop.totalGlobalMem << ",\n";
    f << "    \"l2CacheSize\": " << d.prop.l2CacheSize << ",\n";
    f << "    \"persistingL2CacheMaxSize\": " << d.persisting_l2_max << ",\n";
    f << "    \"accessPolicyMaxWindowSize\": " << d.access_policy_max_win << ",\n";
    f << "    \"sharedMemPerMultiprocessor\": " << d.prop.sharedMemPerMultiprocessor << ",\n";
    f << "    \"sharedMemPerBlock\": " << d.prop.sharedMemPerBlock << ",\n";
    f << "    \"sharedMemPerBlockOptin\": " << d.max_smem_optin << ",\n";
    f << "    \"reservedSharedMemPerBlock\": " << d.reserved_smem << ",\n";
    f << "    \"regsPerMultiprocessor\": " << d.regs_per_sm << ",\n";
    f << "    \"regsPerBlock\": " << d.regs_per_block << ",\n";
    f << "    \"maxThreadsPerMultiProcessor\": " << d.max_threads_per_sm << ",\n";
    f << "    \"maxBlocksPerMultiProcessor\": " << d.max_blocks_per_sm << ",\n";
    f << "    \"maxThreadsPerBlock\": " << d.max_threads_per_block << ",\n";
    f << "    \"warpSize\": " << d.prop.warpSize << ",\n";
    f << "    \"clockRate_khz\": " << d.sm_clock_khz << ",\n";
    f << "    \"memoryClockRate_khz\": " << d.mem_clock_khz << ",\n";
    f << "    \"memoryBusWidth_bits\": " << d.bus_width_bits << ",\n";
    f << "    \"asyncEngineCount\": " << d.async_engine_count << ",\n";
    f << "    \"concurrentKernels\": " << d.concurrent_kernels << ",\n";
    f << "    \"cooperativeLaunch\": " << d.coop_launch << ",\n";
    f << "    \"hostNativeAtomicSupported\": " << d.host_native_atomic << ",\n";
    f << "    \"kernelExecTimeoutEnabled\": " << d.kernel_exec_timeout << ",\n";
    f << "    \"unifiedAddressing\": " << d.unified_addressing << ",\n";
    f << "    \"canMapHostMemory\": " << d.can_map_host << "\n";
    f << "  },\n";
    f << "  \"benchmarks\": [\n";
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        f << "    {\"op\": \"" << r.op << "\", \"size_bytes\": " << r.size_bytes
          << ", \"bytes_moved\": " << r.bytes_moved << ", \"inner_iters\": " << r.inner_iters
          << ", \"trials\": " << r.trials << ", \"med_us\": " << r.med_us
          << ", \"min_us\": " << r.min_us << ", \"max_us\": " << r.max_us
          << ", \"med_gbps\": " << r.med_gbps << ", \"max_gbps\": " << r.max_gbps << "}"
          << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    f << "  ]\n";
    f << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    bool query_only = false;
    int device_id = 0;
    int trials = 9;
    std::string json_path;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--query-only") {
            query_only = true;
        } else if (arg == "--device" && i + 1 < argc) {
            device_id = std::atoi(argv[++i]);
        } else if (arg == "--trials" && i + 1 < argc) {
            trials = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--json" && i + 1 < argc) {
            json_path = argv[++i];
        } else if (arg == "-h" || arg == "--help") {
            std::printf("Usage: %s [--query-only] [--device N] [--trials N] [--json PATH]\n",
                        argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    CUDA_CHECK(cudaSetDevice(device_id));
    const DeviceInfo info = query_device(device_id);
    print_device_info(info);

    std::vector<BenchRow> rows;
    if (!query_only) {
        const std::vector<std::size_t> sizes_mib = {
            1, 2, 3, 4, 6, 8, 16, 32, 64, 128, 256, 512, 1024,
        };
        const std::size_t max_bytes = sizes_mib.back() << 20;
        uint4* d_src = nullptr;
        uint4* d_dst = nullptr;
        uint32_t* d_sink = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, max_bytes));
        CUDA_CHECK(cudaMalloc(&d_dst, max_bytes));
        CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_sink, 0, sizeof(uint32_t)));

        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreate(&stream));

        int max_blocks_ca = 0, max_blocks_cs = 0, max_blocks_cp = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks_ca, stream_read_kernel<false>, k_threads, 0));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks_cs, stream_read_kernel<true>, k_threads, 0));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks_cp, stream_copy_kernel, k_threads, 0));
        const int wave_ca = std::max(1, max_blocks_ca) * info.prop.multiProcessorCount;
        const int wave_cs = std::max(1, max_blocks_cs) * info.prop.multiProcessorCount;
        const int wave_cp = std::max(1, max_blocks_cp) * info.prop.multiProcessorCount;
        std::printf("occupancy_wave_blocks:       ca=%d (%d/SM), cs=%d (%d/SM), copy=%d (%d/SM)\n\n",
                    wave_ca, max_blocks_ca, wave_cs, max_blocks_cs, wave_cp, max_blocks_cp);

        const int init_blocks = wave_cp;
        init_kernel<<<init_blocks, k_threads, 0, stream>>>(d_src, max_bytes / sizeof(uint4));
        init_kernel<<<init_blocks, k_threads, 0, stream>>>(d_dst, max_bytes / sizeof(uint4));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::printf("%-18s %8s %10s %10s %10s %10s %8s\n", "Op", "SizeMiB", "Med(us)", "Min(us)",
                    "Med GB/s", "Max GB/s", "Iters");
        std::printf("----------------------------------------------------------------------------\n");

        auto clamp_blocks = [](int target_wave, std::size_t n_vec) {
            const std::size_t needed = (n_vec + k_threads * k_unroll - 1) / (k_threads * k_unroll);
            return std::max(1, static_cast<int>(std::min<std::size_t>(
                                   static_cast<std::size_t>(target_wave), needed)));
        };

        for (std::size_t mib : sizes_mib) {
            const std::size_t bytes = mib << 20;
            const std::size_t n_vec = bytes / sizeof(uint4);
            const int blk_ca_1w = clamp_blocks(wave_ca, n_vec);
            const int blk_cs_1w = clamp_blocks(wave_cs, n_vec);
            const int blk_cs_2w = clamp_blocks(wave_cs * 2, n_vec);
            const int blk_cp_1w = clamp_blocks(wave_cp, n_vec);

            auto record = [&](BenchRow r) {
                std::printf("%-18s %8zu %10.2f %10.2f %10.2f %10.2f %8d\n", r.op.c_str(), mib,
                            r.med_us, r.min_us, r.med_gbps, r.max_gbps, r.inner_iters);
                std::fflush(stdout);
                rows.push_back(std::move(r));
            };

            record(run_bench("read_uint4_ca", bytes, bytes, trials, stream, [&]() {
                stream_read_kernel<false><<<blk_ca_1w, k_threads, 0, stream>>>(d_src, n_vec, d_sink);
            }));
            record(run_bench("read_uint4_cs", bytes, bytes, trials, stream, [&]() {
                stream_read_kernel<true><<<blk_cs_1w, k_threads, 0, stream>>>(d_src, n_vec, d_sink);
            }));
            record(run_bench("read_uint4_cs_2w", bytes, bytes, trials, stream, [&]() {
                stream_read_kernel<true><<<blk_cs_2w, k_threads, 0, stream>>>(d_src, n_vec, d_sink);
            }));
            record(run_bench("copy_uint4_cs", bytes, bytes * 2u, trials, stream, [&]() {
                stream_copy_kernel<<<blk_cp_1w, k_threads, 0, stream>>>(d_src, d_dst, n_vec);
            }));
            record(run_bench("d2d_memcpy", bytes, bytes * 2u, trials, stream, [&]() {
                CUDA_CHECK(cudaMemcpyAsync(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice, stream));
            }));
        }

        CUDA_CHECK(cudaStreamDestroy(stream));
        CUDA_CHECK(cudaFree(d_sink));
        CUDA_CHECK(cudaFree(d_dst));
        CUDA_CHECK(cudaFree(d_src));
    }

    if (!json_path.empty()) {
        write_json(json_path, info, rows);
        std::printf("\nWrote JSON: %s\n", json_path.c_str());
    }
    return 0;
}
