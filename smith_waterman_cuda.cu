/**
 * Smith-Waterman DNA Sequence Alignment on GPU (CUDA C++)
 * --------------------------------------------------------
 * Mapping strategy:
 *   - Grid:   1 thread block per database DNA strand (gridDim.x = num_strands)
 *   - Block:  Threads collaborate diagonally (anti-diagonal wavefront k = i + j)
 *   - Memory: 3 rolling 1D anti-diagonal buffers in shared memory -> O(m) space
 *             instead of O(m * n) per strand. Query is also cached in shared memory.
 *
 * Compile (RTX 3050 Laptop GPU, Compute Capability sm_86):
 *   nvcc -O3 -arch=sm_86 smith_waterman_cuda.cu -o sw_cuda
 *
 * Compile (Google Colab T4 GPU, Compute Capability sm_75):
 *   nvcc -O3 -arch=sm_75 smith_waterman_cuda.cu -o sw_cuda
 *
 * Run:
 *   ./sw_cuda [query_len] [target_len] [num_strands] [block_size]
 *   Example: ./sw_cuda 128 256 100000 128
 */

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define MATCH_SCORE     3
#define MISMATCH_SCORE -3
#define GAP_PENALTY    -2

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

/**
 * Sequential CPU reference implementation (score-only, O(n) rolling rows).
 * Used for both baseline timing and GPU correctness verification.
 */
int smith_waterman_cpu_single(const char* query, int m,
                              const char* target, int n) {
    std::vector<int> prev(n + 1, 0);
    std::vector<int> curr(n + 1, 0);
    int max_score = 0;

    for (int i = 1; i <= m; ++i) {
        char qi = query[i - 1];
        curr[0] = 0;
        for (int j = 1; j <= n; ++j) {
            int sub  = (qi == target[j - 1]) ? MATCH_SCORE : MISMATCH_SCORE;
            int diag = prev[j - 1] + sub;
            int up   = prev[j] + GAP_PENALTY;
            int left = curr[j - 1] + GAP_PENALTY;

            int val = diag;
            if (up > val)   val = up;
            if (left > val) val = left;
            if (val < 0)    val = 0;

            curr[j] = val;
            if (val > max_score) max_score = val;
        }
        std::swap(prev, curr);
    }
    return max_score;
}

/**
 * CUDA anti-diagonal wavefront kernel.
 *   - One block compares the query (length m) against one database strand (length n).
 *   - Dynamic shared memory layout:
 *       [0 .. m]          : buffer A (rolling anti-diagonal)
 *       [m+1 .. 2m+1]     : buffer B (rolling anti-diagonal)
 *       [2m+2 .. 3m+2]    : buffer C (rolling anti-diagonal)
 *       [3m+3 .. 3m+2+B]  : block_max reduction array (size blockDim.x)
 *       followed by char[m] for the cached query string.
 */
__global__ void smith_waterman_wavefront_kernel(const char* __restrict__ d_query,
                                                int m,
                                                const char* __restrict__ d_db,
                                                int n,
                                                int num_strands,
                                                int* __restrict__ d_scores) {
    int bid = blockIdx.x;
    if (bid >= num_strands) return;

    int tid = threadIdx.x;
    const char* target = d_db + static_cast<size_t>(bid) * n;

    extern __shared__ int smem[];
    int stride = m + 1;
    int* prev2 = smem;
    int* prev1 = smem + stride;
    int* curr  = smem + 2 * stride;
    int* block_max = smem + 3 * stride;
    char* s_query = reinterpret_cast<char*>(block_max + blockDim.x);

    // Load query into shared memory (coalesced across block)
    for (int idx = tid; idx < m; idx += blockDim.x) {
        s_query[idx] = d_query[idx];
    }

    // Initialize rolling buffers (safety for boundary indices)
    for (int idx = tid; idx < stride; idx += blockDim.x) {
        prev2[idx] = 0;
        prev1[idx] = 0;
        curr[idx]  = 0;
    }
    __syncthreads();

    int thread_max = 0;
    int total_diags = m + n;

    // Anti-diagonal wavefront sweep: k = i + j, from 2 to m + n
    for (int k = 2; k <= total_diags; ++k) {
        int i_start = (k - n > 1) ? (k - n) : 1;
        int i_end   = (m < k - 1) ? m : (k - 1);

        // Threads evaluate independent cells along anti-diagonal k in parallel
        for (int i = i_start + tid; i <= i_end; i += blockDim.x) {
            int j = k - i;

            int sub = (s_query[i - 1] == target[j - 1]) ? MATCH_SCORE : MISMATCH_SCORE;

            // Explicit boundary guards prevent reading stale reused buffer slots
            int diag = ((i > 1) && (j > 1)) ? (prev2[i - 1] + sub) : sub;
            int up   = (i > 1) ? (prev1[i - 1] + GAP_PENALTY) : GAP_PENALTY;
            int left = (j > 1) ? (prev1[i]     + GAP_PENALTY) : GAP_PENALTY;

            int val = diag;
            if (up > val)   val = up;
            if (left > val) val = left;
            if (val < 0)    val = 0;

            curr[i] = val;
            if (val > thread_max) thread_max = val;
        }

        // Single barrier per wavefront guarantees all reads/writes finish before rotate
        __syncthreads();

        // Rotate rolling buffers locally in registers
        int* tmp = prev2;
        prev2 = prev1;
        prev1 = curr;
        curr  = tmp;
    }

    // Block-level parallel reduction for maximum alignment score
    block_max[tid] = thread_max;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (block_max[tid + s] > block_max[tid]) {
                block_max[tid] = block_max[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_scores[bid] = block_max[0];
    }
}

int main(int argc, char** argv) {
    int m           = (argc > 1) ? atoi(argv[1]) : 128;    // Query DNA length
    int n           = (argc > 2) ? atoi(argv[2]) : 256;    // Each DB strand length
    int num_strands = (argc > 3) ? atoi(argv[3]) : 50000;  // Number of DB strands
    int block_size  = (argc > 4) ? atoi(argv[4]) : 128;    // Threads per block

    // Ensure power-of-two block size for simple binary tree reduction
    if ((block_size & (block_size - 1)) != 0 || block_size < 32 || block_size > 1024) {
        fprintf(stderr, "block_size must be a power of 2 in [32, 1024]\n");
        return EXIT_FAILURE;
    }

    // Print GPU device info
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d, %d SMs, %.2f GB VRAM)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("Config: query_len=%d, target_len=%d, strands=%d, block_size=%d\n",
           m, n, num_strands, block_size);

    // Dynamic shared memory size check
    size_t smem_bytes = static_cast<size_t>(3 * (m + 1) + block_size) * sizeof(int)
                      + static_cast<size_t>(m) * sizeof(char);
    printf("Shared memory per block: %zu bytes\n", smem_bytes);
    if (smem_bytes > prop.sharedMemPerBlock) {
        fprintf(stderr, "Query too long for default shared memory limit (%zu > %zu)\n",
                smem_bytes, prop.sharedMemPerBlock);
        return EXIT_FAILURE;
    }

    // Generate synthetic DNA dataset (deterministic seed)
    static const char bases[4] = {'A', 'C', 'G', 'T'};
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 3);

    std::vector<char> h_query(m);
    for (int i = 0; i < m; ++i) h_query[i] = bases[dist(rng)];

    size_t db_bytes = static_cast<size_t>(num_strands) * n;
    std::vector<char> h_db(db_bytes);
    for (size_t i = 0; i < db_bytes; ++i) h_db[i] = bases[dist(rng)];

    // CPU reference benchmark (measure subset if N is huge, verify first verify_n)
    int verify_n = std::min(num_strands, 2000);
    std::vector<int> h_cpu_scores(verify_n, 0);
    auto cpu_start = std::chrono::high_resolution_clock::now();
    for (int s = 0; s < verify_n; ++s) {
        h_cpu_scores[s] = smith_waterman_cpu_single(
            h_query.data(), m, h_db.data() + static_cast<size_t>(s) * n, n);
    }
    auto cpu_end = std::chrono::high_resolution_clock::now();
    double cpu_verify_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();
    double cpu_est_total_ms = cpu_verify_ms * (static_cast<double>(num_strands) / verify_n);

    // Allocate device memory
    char *d_query = nullptr, *d_db = nullptr;
    int* d_scores = nullptr;
    CUDA_CHECK(cudaMalloc(&d_query, m * sizeof(char)));
    CUDA_CHECK(cudaMalloc(&d_db, db_bytes * sizeof(char)));
    CUDA_CHECK(cudaMalloc(&d_scores, static_cast<size_t>(num_strands) * sizeof(int)));

    std::vector<int> h_gpu_scores(num_strands, 0);

    cudaEvent_t ev_total_s, ev_kern_s, ev_kern_e, ev_total_e;
    CUDA_CHECK(cudaEventCreate(&ev_total_s));
    CUDA_CHECK(cudaEventCreate(&ev_kern_s));
    CUDA_CHECK(cudaEventCreate(&ev_kern_e));
    CUDA_CHECK(cudaEventCreate(&ev_total_e));

    // Time end-to-end GPU execution (H2D + Kernel + D2H)
    CUDA_CHECK(cudaEventRecord(ev_total_s));
    CUDA_CHECK(cudaMemcpy(d_query, h_query.data(), m * sizeof(char), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_db, h_db.data(), db_bytes * sizeof(char), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(ev_kern_s));
    smith_waterman_wavefront_kernel<<<num_strands, block_size, smem_bytes>>>(
        d_query, m, d_db, n, num_strands, d_scores);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_kern_e));

    CUDA_CHECK(cudaMemcpy(h_gpu_scores.data(), d_scores,
                          static_cast<size_t>(num_strands) * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev_total_e));
    CUDA_CHECK(cudaEventSynchronize(ev_total_e));

    float gpu_kernel_ms = 0.0f, gpu_total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_kernel_ms, ev_kern_s, ev_kern_e));
    CUDA_CHECK(cudaEventElapsedTime(&gpu_total_ms, ev_total_s, ev_total_e));

    // Correctness check against CPU reference
    int mismatches = 0;
    for (int s = 0; s < verify_n; ++s) {
        if (h_cpu_scores[s] != h_gpu_scores[s]) {
            if (mismatches < 5) {
                fprintf(stderr, "Mismatch at strand %d: CPU=%d, GPU=%d\n",
                        s, h_cpu_scores[s], h_gpu_scores[s]);
            }
            ++mismatches;
        }
    }

    int best_score = *std::max_element(h_gpu_scores.begin(), h_gpu_scores.end());
    double total_cells = static_cast<double>(num_strands) * m * n;
    double cpu_gcups = (static_cast<double>(verify_n) * m * n) / (cpu_verify_ms * 1e6);
    double gpu_kern_gcups = total_cells / (gpu_kernel_ms * 1e6);
    double gpu_total_gcups = total_cells / (gpu_total_ms * 1e6);

    printf("\n=== RESULTS ===\n");
    printf("Correctness check: %d / %d matched (%d mismatches)\n",
           verify_n - mismatches, verify_n, mismatches);
    printf("Best alignment score in DB: %d\n", best_score);
    printf("CPU time (%d strands): %.2f ms  -> est. %d strands: %.2f ms (%.3f GCUPS)\n",
           verify_n, cpu_verify_ms, num_strands, cpu_est_total_ms, cpu_gcups);
    printf("GPU kernel time: %.3f ms (%.2f GCUPS) | Speedup vs CPU: %.1fx\n",
           gpu_kernel_ms, gpu_kern_gcups, cpu_est_total_ms / gpu_kernel_ms);
    printf("GPU total time (H2D+Kernel+D2H): %.3f ms (%.2f GCUPS) | End-to-end speedup: %.1fx\n",
           gpu_total_ms, gpu_total_gcups, cpu_est_total_ms / gpu_total_ms);

    // Cleanup
    CUDA_CHECK(cudaEventDestroy(ev_total_s));
    CUDA_CHECK(cudaEventDestroy(ev_kern_s));
    CUDA_CHECK(cudaEventDestroy(ev_kern_e));
    CUDA_CHECK(cudaEventDestroy(ev_total_e));
    CUDA_CHECK(cudaFree(d_query));
    CUDA_CHECK(cudaFree(d_db));
    CUDA_CHECK(cudaFree(d_scores));
    return (mismatches == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}

