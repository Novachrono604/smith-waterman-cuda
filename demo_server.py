"""
Live Examiner Demo Server for Smith-Waterman CUDA on RTX 3050.
---------------------------------------------------------------
Serves demo_app.html and exposes JSON API endpoints backed by the real
CuPy NVRTC CUDA anti-diagonal wavefront kernel.

Run:
    python demo_server.py
Open:
    http://localhost:8050
"""

import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np

os.environ.setdefault(
    "CUPY_CACHE_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cupy_cache"),
)
import cupy as cp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PORT = 8050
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

    for (int idx = tid; idx < m; idx += blockDim.x) {
        s_query[idx] = d_query[idx];
    }
    for (int idx = tid; idx < stride; idx += blockDim.x) {
        prev2[idx] = 0;
        prev1[idx] = 0;
        curr[idx]  = 0;
    }
    __syncthreads();

    int thread_max = 0;
    int total_diags = m + n;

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

# Initialize GPU & compile kernel once on server startup
DEV = cp.cuda.Device(0)
PROPS = cp.cuda.runtime.getDeviceProperties(0)
GPU_NAME = PROPS["name"].decode("utf-8", errors="ignore")
SM_COUNT = int(PROPS["multiProcessorCount"])
VRAM_GB = round(PROPS["totalGlobalMem"] / (1024 ** 3), 2)
CC_STR = f"sm_{DEV.compute_capability[0]}{DEV.compute_capability[1]}"
CUDA_RT = cp.cuda.runtime.runtimeGetVersion()
CUDA_VER = f"{CUDA_RT // 1000}.{(CUDA_RT % 1000) // 10}"
KERNEL = cp.RawKernel(CUDA_KERNEL_SRC, "smith_waterman_wavefront_kernel", options=("--std=c++11",))
ASCII_BASES = np.array([ord("A"), ord("C"), ord("G"), ord("T")], dtype=np.uint8)


def sw_cpu_single(query_bytes: bytes, target_bytes: bytes) -> int:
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


def run_live_gpu_search(query_str: str, m: int, n: int, num_strands: int, block_size: int):
    rng = np.random.default_rng()

    clean_q = "".join(c for c in query_str.upper() if c in "ACGT")
    if len(clean_q) >= 4:
        m = len(clean_q)
        h_query = np.frombuffer(clean_q.encode("ascii"), dtype=np.uint8).copy()
        if m <= 32:
            block_size = 32
        elif m <= 64:
            block_size = 64
        elif m <= 128:
            block_size = 128
        else:
            block_size = 256
    else:
        h_query = ASCII_BASES[rng.integers(0, 4, size=m, dtype=np.uint8)]
        clean_q = h_query.tobytes().decode("ascii")

    # Clamp safe limits for instant live examiner demo on 4 GB VRAM
    m = max(4, min(m, 512))
    n = max(8, min(n, 512))
    num_strands = max(100, min(num_strands, 1_000_000))
    if block_size not in (32, 64, 128, 256, 512):
        block_size = 128

    h_db = ASCII_BASES[rng.integers(0, 4, size=(num_strands, n), dtype=np.uint8)]
    # Plant a realistic high-similarity DNA match in one random strand so top hit pops out!
    planted_idx = int(rng.integers(0, num_strands))
    embed_len = min(m, n)
    start_pos = int(rng.integers(0, max(1, n - embed_len + 1)))
    planted = h_query[:embed_len].copy()
    # Mutate ~10% of positions so it's a realistic biological hit
    if embed_len >= 10:
        mut_count = max(1, embed_len // 10)
        mut_pos = rng.choice(embed_len, size=mut_count, replace=False)
        for p in mut_pos:
            choices = [b for b in ASCII_BASES if b != planted[p]]
            planted[p] = choices[int(rng.integers(0, 3))]
    h_db[planted_idx, start_pos:start_pos + embed_len] = planted

    smem_bytes = (3 * (m + 1) + block_size) * 4 + m

    # Warmup + timed CUDA event pass (H2D, Kernel, D2H)
    ev_s, ev_ks, ev_ke, ev_e = cp.cuda.Event(), cp.cuda.Event(), cp.cuda.Event(), cp.cuda.Event()
    ev_s.record()
    d_q = cp.asarray(h_query)
    d_db = cp.asarray(h_db)
    d_scores = cp.empty(num_strands, dtype=np.int32)
    ev_ks.record()
    KERNEL(
        (num_strands,),
        (block_size,),
        (d_q, np.int32(m), d_db, np.int32(n), np.int32(num_strands), d_scores),
        shared_mem=smem_bytes,
    )
    ev_ke.record()
    h_scores = d_scores.get()
    ev_e.record()
    ev_e.synchronize()

    h2d_ms = float(cp.cuda.get_elapsed_time(ev_s, ev_ks))
    kern_ms = float(cp.cuda.get_elapsed_time(ev_ks, ev_ke))
    d2h_ms = float(cp.cuda.get_elapsed_time(ev_ke, ev_e))
    total_ms = float(cp.cuda.get_elapsed_time(ev_s, ev_e))

    del d_q, d_db, d_scores
    cp.get_default_memory_pool().free_all_blocks()

    # Exact correctness check on 60 strands (including the planted match!)
    check_indices = list(range(min(59, num_strands)))
    if planted_idx not in check_indices:
        check_indices.append(planted_idx)
    q_bytes = h_query.tobytes()
    t_cpu0 = time.perf_counter()
    mismatches = 0
    for idx in check_indices:
        cpu_sc = sw_cpu_single(q_bytes, h_db[idx].tobytes())
        if cpu_sc != int(h_scores[idx]):
            mismatches += 1
    cpu_check_ms = (time.perf_counter() - t_cpu0) * 1000.0
    cpu_est_total_s = (cpu_check_ms / 1000.0) * (num_strands / len(check_indices))
    cpu_mcups = (len(check_indices) * m * n) / (cpu_check_ms * 1e3)

    total_cells = float(num_strands) * m * n
    kern_gcups = total_cells / (kern_ms * 1e6)
    total_gcups = total_cells / (total_ms * 1e6)
    speedup_kern = (cpu_est_total_s * 1000.0) / kern_ms
    speedup_total = (cpu_est_total_s * 1000.0) / total_ms

    # Top-5 matching strands
    top_k = min(5, num_strands)
    top_idx = np.argpartition(h_scores, -top_k)[-top_k:]
    top_idx = top_idx[np.argsort(h_scores[top_idx])[::-1]]
    top_hits = []
    for idx in top_idx:
        seq = h_db[int(idx)].tobytes().decode("ascii")
        top_hits.append({
            "strand_id": int(idx),
            "score": int(h_scores[int(idx)]),
            "is_planted": int(idx) == planted_idx,
            "preview": seq if len(seq) <= 72 else seq[:72] + "...",
        })

    return {
        "m": m,
        "n": n,
        "num_strands": num_strands,
        "block_size": block_size,
        "smem_bytes": smem_bytes,
        "query_preview": clean_q if len(clean_q) <= 72 else clean_q[:72] + "...",
        "total_cells": int(total_cells),
        "verified": len(check_indices) - mismatches,
        "verify_total": len(check_indices),
        "mismatches": mismatches,
        "h2d_ms": round(h2d_ms, 3),
        "kernel_ms": round(kern_ms, 3),
        "d2h_ms": round(d2h_ms, 3),
        "total_ms": round(total_ms, 3),
        "kern_gcups": round(kern_gcups, 2),
        "total_gcups": round(total_gcups, 2),
        "cpu_est_total_s": round(cpu_est_total_s, 1),
        "cpu_mcups": round(cpu_mcups, 2),
        "speedup_kern": round(speedup_kern, 0),
        "speedup_total": round(speedup_total, 0),
        "best_score": int(h_scores[top_idx[0]]),
        "planted_idx": planted_idx,
        "top_hits": top_hits,
    }


class DemoHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[{time.strftime('%H:%M:%S')}] {fmt % args}")

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, filename, content_type):
        path = os.path.join(BASE_DIR, filename)
        if not os.path.isfile(path):
            self.send_error(404, "File not found")
            return
        with open(path, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        route = urlparse(self.path).path
        if route in ("/", "/index.html", "/demo_app.html"):
            self._send_file("demo_app.html", "text/html; charset=utf-8")
        elif route == "/anti_diagonal_wavefront.html":
            self._send_file("anti_diagonal_wavefront.html", "text/html; charset=utf-8")
        elif route == "/api/health":
            self._send_json({
                "status": "ok",
                "gpu": GPU_NAME,
                "sm_count": SM_COUNT,
                "vram_gb": VRAM_GB,
                "compute_capability": CC_STR,
                "cuda_runtime": CUDA_VER,
            })
        elif route == "/api/results":
            res_path = os.path.join(BASE_DIR, "benchmark_results.json")
            if os.path.isfile(res_path):
                with open(res_path, "r", encoding="utf-8") as f:
                    self._send_json(json.load(f))
            else:
                self._send_json({"benchmarks": []})
        else:
            self.send_error(404, "Not found")

    def do_POST(self):
        route = urlparse(self.path).path
        if route == "/api/benchmark":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                out = run_live_gpu_search(
                    query_str=str(payload.get("query", "")),
                    m=int(payload.get("m", 64)),
                    n=int(payload.get("n", 128)),
                    num_strands=int(payload.get("num_strands", 50000)),
                    block_size=int(payload.get("block_size", 64)),
                )
                self._send_json(out)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
        else:
            self.send_error(404, "Not found")


def main():
    # Pre-warm kernel compilation on startup so first live demo click is instant
    d_q = cp.asarray(ASCII_BASES[:4])
    d_db = cp.asarray(ASCII_BASES[:4])
    d_s = cp.zeros(1, dtype=np.int32)
    KERNEL((1,), (32,), (d_q, np.int32(4), d_db, np.int32(4), np.int32(1), d_s), shared_mem=200)
    cp.cuda.Stream.null.synchronize()

    server = ThreadingHTTPServer(("127.0.0.1", PORT), DemoHandler)
    print(f"GPU Ready: {GPU_NAME} ({SM_COUNT} SMs, {CC_STR}, {VRAM_GB} GB VRAM, CUDA {CUDA_VER})")
    print(f"Examiner Demo Live at: http://localhost:{PORT}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down demo server.")
        server.server_close()


if __name__ == "__main__":
    main()

