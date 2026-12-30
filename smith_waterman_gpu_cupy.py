"""
Real GPU Execution of Smith-Waterman Anti-Diagonal Wavefront Kernel via CuPy (NVRTC).
------------------------------------------------------------------------------------
Compiles and runs the exact CUDA C++ kernel from smith_waterman_cuda.cu directly on
the local NVIDIA GPU without requiring nvcc or Visual Studio Build Tools.
"""

import json
import os
import random
import time
import numpy as np

os.environ.setdefault("CUPY_CACHE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cupy_cache"))
import cupy as cp

MATCH = 3
MISMATCH = -3
GAP = -2

CUDA_KERNEL_SRC = r"""
extern "C" __global__
void smith_waterman_wavefront_kernel(const unsigned char* __restrict__ d_query,
                                     int m,
                                     const unsigned char* __restrict__ d_db,
                                     int n,
                                     int num_strands,
                                     int* __restrict__ d_scores) {
    const int MATCH_SCORE    = 3;
    const int MISMATCH_SCORE = -3;
    const int GAP_PENALTY    = -2;

    int bid = blockIdx.x;
    if (bid >= num_strands) return;

    int tid = threadIdx.x;
    const unsigned char* target = d_db + static_cast<size_t>(bid) * n;

    extern __shared__ int smem[];
    int stride = m + 1;
    int* prev2 = smem;
    int* prev1 = smem + stride;
    int* curr  = smem + 2 * stride;
    int* block_max = smem + 3 * stride;
    unsigned char* s_query = reinterpret_cast<unsigned char*>(block_max + blockDim.x);

    // Load query into shared memory
    for (int idx = tid; idx < m; idx += blockDim.x) {
        s_query[idx] = d_query[idx];
    }

    // Zero-initialize rolling buffers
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

        for (int i = i_start + tid; i <= i_end; i += blockDim.x) {
            int j = k - i;
            int sub = (s_query[i - 1] == target[j - 1]) ? MATCH_SCORE : MISMATCH_SCORE;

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

        __syncthreads();

        int* tmp = prev2;
        prev2 = prev1;
        prev1 = curr;
        curr  = tmp;
    }

    // Block-level parallel max reduction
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
"""


def sw_cpu_single(query_bytes: bytes, target_bytes: bytes) -> int:
    """Sequential CPU score-only Smith-Waterman reference."""
    m = len(query_bytes)
    n = len(target_bytes)
    prev = [0] * (n + 1)
    curr = [0] * (n + 1)
    max_score = 0
    for i in range(1, m + 1):
        qi = query_bytes[i - 1]
        curr[0] = 0
        for j in range(1, n + 1):
            sub = MATCH if qi == target_bytes[j - 1] else MISMATCH
            val = prev[j - 1] + sub
            up = prev[j] + GAP
            left = curr[j - 1] + GAP
            if up > val:
                val = up
            if left > val:
                val = left
            if val < 0:
                val = 0
            curr[j] = val
            if val > max_score:
                max_score = val
        prev, curr = curr, prev
    return max_score


def run_gpu_pair(kernel, q_str: str, t_str: str) -> int:
    q = np.frombuffer(q_str.encode("ascii"), dtype=np.uint8)
    t = np.frombuffer(t_str.encode("ascii"), dtype=np.uint8)
    m, n = len(q), len(t)
    block = 32 if min(m, n) <= 32 else 64
    smem = (3 * (m + 1) + block) * 4 + m
    d_q = cp.asarray(q)
    d_t = cp.asarray(t)
    d_s = cp.zeros(1, dtype=np.int32)
    kernel((1,), (block,), (d_q, np.int32(m), d_t, np.int32(n), np.int32(1), d_s), shared_mem=smem)
    cp.cuda.Stream.null.synchronize()
    return int(d_s.get()[0])


def main():
    dev = cp.cuda.Device(0)
    props = cp.cuda.runtime.getDeviceProperties(0)
    gpu_name = props["name"].decode("utf-8", errors="ignore")
    sm_count = int(props["multiProcessorCount"])
    total_vram_gb = props["totalGlobalMem"] / (1024 ** 3)
    cc_major, cc_minor = dev.compute_capability[0], dev.compute_capability[1]
    cuda_rt = cp.cuda.runtime.runtimeGetVersion()
    cuda_ver = f"{cuda_rt // 1000}.{(cuda_rt % 1000) // 10}"

    print(f"GPU: {gpu_name} (SM {cc_major}.{cc_minor}, {sm_count} SMs, {total_vram_gb:.2f} GB VRAM, CUDA RT {cuda_ver})")
    print("Compiling CUDA C++ wavefront kernel via NVRTC...")
    kernel = cp.RawKernel(CUDA_KERNEL_SRC, "smith_waterman_wavefront_kernel", options=("--std=c++11",))
    print("Kernel compiled successfully!\n")

    # 1. Verify worked textbook example on GPU
    ex_q, ex_t = "GGTTGACTA", "TGTTACGG"
    gpu_ex = run_gpu_pair(kernel, ex_q, ex_t)
    cpu_ex = sw_cpu_single(ex_q.encode("ascii"), ex_t.encode("ascii"))
    print(f"=== WORKED EXAMPLE ON GPU ===")
    print(f"{ex_q} vs {ex_t} -> CPU={cpu_ex}, GPU={gpu_ex} ({'MATCH' if cpu_ex == gpu_ex else 'MISMATCH'})")

    # 2. Verify edge cases + 250 random pairs on GPU
    rng = random.Random(42)
    bases = "ACGT"
    cases = [
        ("A", "A"), ("A", "C"), ("AAAA", "TTTT"), ("ACGTACGT", "ACGTACGT"),
        ("ACGT", "G"), ("G", "ACGT"), ("ACGTACGTACGT", "TGCATGCA"),
    ]
    for _ in range(250):
        m = rng.randint(1, 64)
        n = rng.randint(1, 96)
        cases.append(("".join(rng.choices(bases, k=m)), "".join(rng.choices(bases, k=n))))

    pair_mismatches = 0
    for q_s, t_s in cases:
        if run_gpu_pair(kernel, q_s, t_s) != sw_cpu_single(q_s.encode("ascii"), t_s.encode("ascii")):
            pair_mismatches += 1
    print(f"\n=== PAIRWISE GPU CORRECTNESS ===")
    print(f"GPU vs CPU Reference: {len(cases) - pair_mismatches}/{len(cases)} matched ({pair_mismatches} mismatches)")

    # 3. Real Database Benchmarks on RTX 3050
    configs = [
        (64,  128,   50_000,  64, 150),
        (128, 256,   50_000, 128, 100),
        (128, 256,  100_000, 128, 100),
        (64,  128, 1_000_000, 64, 100),
        (256, 512,   20_000, 256,  50),
    ]

    np_rng = np.random.default_rng(42)
    ascii_bases = np.array([ord('A'), ord('C'), ord('G'), ord('T')], dtype=np.uint8)
    results = []

    print("\n=== REAL RTX 3050 BENCHMARKS (Python CPU Baseline vs CUDA Wavefront GPU) ===")
    for m, n, num_strands, block_size, verify_n in configs:
        smem_bytes = (3 * (m + 1) + block_size) * 4 + m
        h_query = ascii_bases[np_rng.integers(0, 4, size=m, dtype=np.uint8)]
        h_db = ascii_bases[np_rng.integers(0, 4, size=(num_strands, n), dtype=np.uint8)]

        # Warmup GPU once (also verifies allocations)
        d_q_w = cp.asarray(h_query)
        d_db_w = cp.asarray(h_db)
        d_scores_w = cp.empty(num_strands, dtype=np.int32)
        kernel((num_strands,), (block_size,),
               (d_q_w, np.int32(m), d_db_w, np.int32(n), np.int32(num_strands), d_scores_w),
               shared_mem=smem_bytes)
        cp.cuda.Stream.null.synchronize()

        # Check batch correctness against CPU on first verify_n strands
        gpu_verify_scores = d_scores_w[:verify_n].get()
        q_bytes = h_query.tobytes()
        t_cpu_s = time.perf_counter()
        cpu_verify_scores = [sw_cpu_single(q_bytes, h_db[s].tobytes()) for s in range(verify_n)]
        cpu_verify_ms = (time.perf_counter() - t_cpu_s) * 1000.0
        batch_mismatches = sum(int(gpu_verify_scores[s]) != cpu_verify_scores[s] for s in range(verify_n))

        # Timed steady-state runs (median of 5): measure H2D, Kernel, D2H inside the same pass
        del d_q_w, d_db_w, d_scores_w
        cp.get_default_memory_pool().free_all_blocks()

        h2d_times, kern_times, d2h_times, total_times = [], [], [], []
        best_score = 0
        for _ in range(5):
            ev_s = cp.cuda.Event()
            ev_ks = cp.cuda.Event()
            ev_ke = cp.cuda.Event()
            ev_e = cp.cuda.Event()

            ev_s.record()
            d_q = cp.asarray(h_query)
            d_db = cp.asarray(h_db)
            d_scores = cp.empty(num_strands, dtype=np.int32)
            ev_ks.record()
            kernel((num_strands,), (block_size,),
                   (d_q, np.int32(m), d_db, np.int32(n), np.int32(num_strands), d_scores),
                   shared_mem=smem_bytes)
            ev_ke.record()
            h_scores = d_scores.get()
            ev_e.record()
            ev_e.synchronize()

            h2d_times.append(cp.cuda.get_elapsed_time(ev_s, ev_ks))
            kern_times.append(cp.cuda.get_elapsed_time(ev_ks, ev_ke))
            d2h_times.append(cp.cuda.get_elapsed_time(ev_ke, ev_e))
            total_times.append(cp.cuda.get_elapsed_time(ev_s, ev_e))
            best_score = int(h_scores.max())
            del d_q, d_db, d_scores

        gpu_h2d_ms = float(np.median(h2d_times))
        gpu_kernel_ms = float(np.median(kern_times))
        gpu_d2h_ms = float(np.median(d2h_times))
        gpu_total_ms = float(np.median(total_times))
        cp.get_default_memory_pool().free_all_blocks()

        total_cells = float(num_strands) * m * n
        cpu_est_total_ms = cpu_verify_ms * (num_strands / verify_n)
        cpu_mcups = (float(verify_n) * m * n) / (cpu_verify_ms * 1e3)
        gpu_kern_gcups = total_cells / (gpu_kernel_ms * 1e6)
        gpu_total_gcups = total_cells / (gpu_total_ms * 1e6)
        kern_speedup = cpu_est_total_ms / gpu_kernel_ms
        total_speedup = cpu_est_total_ms / gpu_total_ms

        rec = {
            "m": m, "n": n, "num_strands": num_strands, "block_size": block_size,
            "smem_bytes": smem_bytes, "verify_n": verify_n, "batch_mismatches": batch_mismatches,
            "best_score": best_score,
            "cpu_verify_ms": round(cpu_verify_ms, 2),
            "cpu_est_total_ms": round(cpu_est_total_ms, 2),
            "cpu_mcups": round(cpu_mcups, 2),
            "gpu_h2d_ms": round(gpu_h2d_ms, 3),
            "gpu_kernel_ms": round(gpu_kernel_ms, 3),
            "gpu_d2h_ms": round(gpu_d2h_ms, 3),
            "gpu_total_ms": round(gpu_total_ms, 3),
            "gpu_kern_gcups": round(gpu_kern_gcups, 2),
            "gpu_total_gcups": round(gpu_total_gcups, 2),
            "kern_speedup_vs_pycpu": round(kern_speedup, 1),
            "total_speedup_vs_pycpu": round(total_speedup, 1),
        }
        results.append(rec)

        print(
            f"m={m:>3}, n={n:>3}, N={num_strands:>9,}, B={block_size:>3} | "
            f"Verify={verify_n - batch_mismatches}/{verify_n} | best={best_score} | "
            f"H2D={gpu_h2d_ms:>6.2f} ms | Kernel={gpu_kernel_ms:>7.3f} ms ({gpu_kern_gcups:>5.2f} GCUPS) | "
            f"D2H={gpu_d2h_ms:>5.2f} ms | Total={gpu_total_ms:>7.3f} ms ({gpu_total_gcups:>5.2f} GCUPS) | "
            f"PyCPU est={cpu_est_total_ms/1000:>6.1f} s ({cpu_mcups:.2f} MCUPS) | "
            f"Speedup={kern_speedup:,.0f}x / {total_speedup:,.0f}x"
        )

    payload = {
        "gpu": gpu_name,
        "compute_capability": f"sm_{cc_major}{cc_minor}",
        "sm_count": sm_count,
        "vram_gb": round(total_vram_gb, 2),
        "cuda_runtime": cuda_ver,
        "pairwise_verified": f"{len(cases) - pair_mismatches}/{len(cases)}",
        "worked_example_gpu_score": gpu_ex,
        "benchmarks": results,
    }
    with open("benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("\nSaved raw results to benchmark_results.json")


if __name__ == "__main__":
    main()

