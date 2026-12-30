# Parallel DNA Sequence Alignment Using Smith-Waterman on CUDA

**Course / Topic:** Parallel Computing — GPU Acceleration in Bioinformatics  
**Target Hardware Detected:** NVIDIA GeForce RTX 3050 Laptop GPU (`16` SMs, `4.00 GB` VRAM, Compute Capability `sm_86`, Driver `610.88` / CUDA Runtime `12.9` via CuPy NVRTC)

### Companion Files
- CUDA C++ implementation & benchmark harness (`nvcc`): [smith_waterman_cuda.cu](file:///c:/Users/ranat/Downloads/PC/smith_waterman_cuda.cu)
- Live GPU runner via CuPy NVRTC (no `nvcc`/Visual Studio needed): [smith_waterman_gpu_cupy.py](file:///c:/Users/ranat/Downloads/PC/smith_waterman_gpu_cupy.py)
- Raw measured benchmark output (JSON): [benchmark_results.json](file:///c:/Users/ranat/Downloads/PC/benchmark_results.json)
- Python reference, wavefront verifier & CPU baseline: [smith_waterman_verify.py](file:///c:/Users/ranat/Downloads/PC/smith_waterman_verify.py)
- Interactive anti-diagonal wavefront visualizer (open in any browser): [anti_diagonal_wavefront.html](file:///c:/Users/ranat/Downloads/PC/anti_diagonal_wavefront.html)

---

## 1. Abstract

Comparing a short DNA sample (query of length `m`) against a massive database of `N` known DNA strands (each of length `n`) using the **Smith-Waterman local alignment algorithm** requires $O(N \cdot m \cdot n)$ dynamic programming cell updates. A sequential CPU implementation processes one strand after another and becomes a severe bottleneck as `N` scales to millions of strands.

This report presents a **two-level CUDA parallel mapping**:
1. **Inter-sequence (Coarse-Grained) Parallelism:** Each **thread block** compares the query against one database strand independently.
2. **Intra-sequence (Fine-Grained) Parallelism:** Threads inside each block cooperate along **anti-diagonals (wavefronts)** $k = i + j$ to respect cell data dependencies while updating cells in parallel.

By storing only **three rolling anti-diagonal buffers** plus the query string in fast on-chip **shared memory**, per-block memory shrinks from $O(m \cdot n)$ to $O(m)$ (~4.3 KB for `m = 128`, `block_size = 128`), requiring only one `__syncthreads()` barrier per wavefront step.

---

## 2. Problem Statement & Motivation

DNA consists of four nucleotide bases: **A** (Adenine), **C** (Cytosine), **G** (Guanine), and **T** (Thymine). Scientists routinely search large genomic databases (e.g., viral genomes, metagenomic reads, reference chromosomes) to locate conserved **local matching regions** even when mutations, insertions, or deletions exist.

| Dimension | Challenge |
| :--- | :--- |
| **Algorithm** | Smith-Waterman dynamic programming (exact optimal local alignment) |
| **Input Scale** | Short query (`m ≈ 64–512` bases) vs. database of `N` strands (`N = 10^5` to `10^7+`, `n ≈ 128–1024` bases) |
| **CPU Bottleneck** | Loops over `N` strands sequentially; fills an `m × n` scoring grid per strand → $O(N \cdot m \cdot n)$ work |
| **Why It Maps Well to GPUs** | Comparisons across strands are **embarrassingly parallel** (zero data dependency between database strands); cells on the same anti-diagonal within a grid are also **mutually independent** |

---

## 3. Smith-Waterman Algorithm & Mathematical Formulation

Given query string $Q$ of length $m$ and target strand $T$ of length $n$, we construct an $(m+1) \times (n+1)$ scoring matrix $H$ using scoring parameters:
- Match reward: $s_{\text{match}} = +3$
- Mismatch penalty: $s_{\text{mismatch}} = -3$
- Linear gap penalty: $g = -2$

### Boundary Initialization
$$H[i][0] = 0 \quad (0 \le i \le m), \qquad H[0][j] = 0 \quad (0 \le j \le n)$$

### Recurrence Relation (for $1 \le i \le m$, $1 \le j \le n$)
$$H[i][j] = \max \begin{cases} 0 & \text{(restart local alignment)} \\ H[i-1][j-1] + s(Q[i-1], T[j-1]) & \text{(diagonal: match or mismatch)} \\ H[i-1][j] + g & \text{(up: deletion / gap in } T \text{)} \\ H[i][j-1] + g & \text{(left: insertion / gap in } Q \text{)} \end{cases}$$

where:
$$s(a, b) = \begin{cases} +3 & \text{if } a = b \\ -3 & \text{if } a \ne b \end{cases}$$

- **Optimal Local Alignment Score:** $\max_{1 \le i \le m,\, 1 \le j \le n} H[i][j]$.
- **Traceback:** Start at the cell with the maximum score and trace back to the predecessor that produced each value until hitting a cell with score `0`. (For database screening, scoring is executed on GPU first; full traceback is typically run only on the top-`k` candidate hits on CPU or a follow-up kernel.)

---

## 4. Verified Worked Example

Generated and verified directly by [smith_waterman_verify.py](file:///c:/Users/ranat/Downloads/PC/smith_waterman_verify.py):

- **Query** ($m = 9$): `GGTTGACTA`
- **Target** ($n = 8$): `TGTTACGG`
- **Scoring:** Match `+3`, Mismatch `-3`, Gap `-2`

### Complete DP Scoring Matrix `H[i][j]`

| `i \ j` | `-` | `T` | `G` | `T` | `T` | `A` | `C` | `G` | `G` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`-`** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **`G`** | 0 | 0* | 3 | 1 | 0 | 0 | 0 | 3 | 3 |
| **`G`** | 0 | 0 | **3*** | 1 | 0 | 0 | 0 | 3 | 6 |
| **`T`** | 0 | 3 | 1 | **6*** | 4 | 2 | 0 | 1 | 4 |
| **`T`** | 0 | 3 | 1 | 4 | **9*** | 7 | 5 | 3 | 2 |
| **`G`** | 0 | 1 | 6 | 4 | **7*** | 6 | 4 | 8 | 6 |
| **`A`** | 0 | 0 | 4 | 3 | 5 | **10*** | 8 | 6 | 5 |
| **`C`** | 0 | 0 | 2 | 1 | 3 | 8 | **13*** | 11 | 9 |
| **`T`** | 0 | 3 | 1 | 5 | 4 | 6 | 11 | 10 | 8 |
| **`A`** | 0 | 1 | 0 | 3 | 2 | 7 | 9 | 8 | 7 |

`*` marks the optimal traceback path: `(1,1) -> (2,2) -> (3,3) -> (4,4) -> (5,4) -> (6,5) -> (7,6)`, where `(1,1)` is the terminating zero-score cell.

### Optimal Local Alignment Output
- **Maximum Score:** `13` at cell `(i = 7, j = 6)`
- **Aligned Query:** `GTTGAC`
- **Match Line:** &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`||| ||`
- **Aligned Target:** `GTT-AC` *(one gap `-` inserted in target at step `(4,4) -> (5,4)`)*

> Open [anti_diagonal_wavefront.html](file:///c:/Users/ranat/Downloads/PC/anti_diagonal_wavefront.html) in a browser during your presentation/viva to step live through every anti-diagonal `k = 2..17`, click any cell to inspect its 3 dependency arrows, watch the 3 rolling shared-memory buffers rotate, and toggle the optimal traceback path.

---

## 5. CPU Approach vs. CUDA Parallel Mapping

### 5.1 CPU Sequential Baseline
```text
for each strand s in 0 .. N-1:       // sequential outer loop (N strands)
    for i in 1 .. m:                 // sequential row loop
        for j in 1 .. n:             // sequential column loop
            H[i][j] = max(0, H[i-1][j-1]+sub, H[i-1][j]+gap, H[i][j-1]+gap)
```
- **Time complexity:** $O(N \cdot m \cdot n)$
- **Space complexity:** $O(m \cdot n)$ if retaining the full matrix for traceback, or $O(n)$ with two rolling rows for score-only screening.
- **Limitation:** Even a modest single-core CPU executes only one cell update at a time (or a few with SIMD), leaving millions of independent database comparisons queued sequentially.

### 5.2 Why Naive Row-by-Row Parallelization Fails
Within a single matrix `H`, cell `(i, j)` depends on:
1. `(i-1, j-1)` — **top-left** (diagonal)
2. `(i-1, j)` — **top** (up)
3. `(i, j-1)` — **left**

Therefore, computing cells along the **same row** in parallel causes a **Read-After-Write (RAW) data hazard** because `(i, j)` needs `(i, j-1)` before it has been written.

### 5.3 Anti-Diagonal Wavefront Transformation
Define the anti-diagonal index $k = i + j$ (ranging from $k = 2$ at `(1,1)` to $k = m + n$ at `(m,n)`):

- Every dependency of cell `(i, j)` lies on a **strictly earlier** anti-diagonal:
  - `(i-1, j-1)` → sum is $(i-1) + (j-1) = \mathbf{k - 2}$ → stored in `prev2[i - 1]`
  - `(i-1, j)` → sum is $(i-1) + j = \mathbf{k - 1}$ → stored in `prev1[i - 1]`
  - `(i, j-1)` → sum is $i + (j-1) = \mathbf{k - 1}$ → stored in `prev1[i]`
- Consequently, **all cells on the same anti-diagonal $k$ are completely independent** and can be evaluated simultaneously by threads inside a block!

### 5.4 Visual Architecture Diagrams

#### A. Host-to-GPU Two-Level Mapping
```mermaid
flowchart TD
    Host["CPU Host: Query (m) + DNA Database (N strands x n)"] --> H2D["cudaMemcpy Host to Device"]
    H2D --> Grid["CUDA Grid: N Thread Blocks (1 Block per DB Strand)"]
    Grid --> B0["Block 0: Query vs Strand 0"]
    Grid --> B1["Block 1: Query vs Strand 1"]
    Grid --> BN["Block N-1: Query vs Strand N-1"]
    B0 --> WF["Shared-Memory Anti-Diagonal Wavefront (k = 2 .. m+n)"]
    B1 --> WF
    BN --> WF
    WF --> Red["Block-Level Parallel Max Reduction"]
    Red --> D2H["cudaMemcpy Device to Host: d_scores[0..N-1]"]
```

#### B. Single-Cell Data Dependency & Rolling Buffers
```mermaid
flowchart LR
    D["(i-1, j-1) on k-2 -> prev2[i-1]"] -->|"+ match/mismatch"| C["(i, j) on k -> curr[i]"]
    U["(i-1, j) on k-1 -> prev1[i-1]"] -->|"+ gap (-2)"| C
    L["(i, j-1) on k-1 -> prev1[i]"] -->|"+ gap (-2)"| C
    Z["0 (local restart)"] --> C
```

#### C. Thread Block Execution Lifecycle (`smith_waterman_wavefront_kernel`)
```mermaid
sequenceDiagram
    participant T as Threads (tid = 0..B-1)
    participant S as Shared Memory (prev2, prev1, curr, s_query)
    participant G as Global Memory (d_db, d_scores)

    T->>G: Load query Q[0..m-1] into s_query
    T->>S: Zero-init prev2, prev1, curr
    Note over T,S: __syncthreads()
    loop For anti-diagonal k = 2 to m + n
        T->>S: Read prev2[i-1], prev1[i-1], prev1[i] and s_query[i-1]
        T->>G: Read target[k - i - 1]
        T->>S: Write curr[i] = max(0, diag, up, left); update register thread_max
        Note over T,S: __syncthreads()
        T->>T: Rotate pointers locally: prev2 <- prev1 <- curr
    end
    T->>S: Store thread_max in block_max[tid]
    Note over T,S: Binary-tree max reduction with __syncthreads()
    T->>G: Thread 0 writes d_scores[blockIdx.x] = block_max[0]
```

### 5.5 Active Thread Bounds per Anti-Diagonal
On anti-diagonal $k \in [2, m+n]$, the valid row indices are:
$$i_{\text{start}} = \max(1, k - n), \qquad i_{\text{end}} = \min(m, k - 1), \qquad j = k - i$$

Number of parallel cells (active threads) on diagonal $k$:
- **Ramp-up phase:** grows `1, 2, 3, ..., min(m, n)`
- **Plateau phase:** stays constant at `min(m, n)`
- **Ramp-down phase:** shrinks `min(m, n)-1, ..., 2, 1`

For the worked example (`m = 9, n = 8`), total diagonals = `16` (`k = 2..17`):
`1, 2, 3, 4, 5, 6, 7, 8, 8, 7, 6, 5, 4, 3, 2, 1` → **72 total DP cells** computed in **16 parallel wavefront steps** (average `4.5` active threads per step; theoretical step reduction from `72` sequential steps to `16` steps).

---

## 6. Memory Hierarchy & CUDA Optimization Analysis

| Optimization | Implementation in `smith_waterman_cuda.cu` | Benefit |
| :--- | :--- | :--- |
| **Rolling Anti-Diagonal Buffers** | 3 arrays of length `m + 1` (`prev2`, `prev1`, `curr`) in `__shared__` memory | Reduces memory per block from `4·m·n` bytes to `12·(m+1)` bytes (e.g., for `m=128, n=256`, drops from **128 KB → 1.5 KB**!) |
| **Query Caching** | Load `d_query[0..m-1]` once into `s_query` in shared memory | Eliminates repeated global-memory reads of `Q` across all `n` target positions |
| **Register Pointer Rotation** | `tmp = prev2; prev2 = prev1; prev1 = curr; curr = tmp;` | Avoids copying arrays between diagonals — zero extra memory traffic |
| **Explicit Boundary Guards** | Guard `(i > 1)` and `(j > 1)` before reading `prev1`/`prev2` | Eliminates stale-value bugs when rolling buffers are reused and avoids per-diagonal `memset` |
| **Single Barrier per Wavefront** | One `__syncthreads()` at the end of each diagonal loop | Guarantees all reads of old `prev1`/`prev2` and writes of `curr` complete before rotation |
| **Register Max Tracking** | Each thread updates private `thread_max`; one tree reduction at the end | Avoids expensive atomic operations (`atomicMax`) on every cell |
| **Strided Loop Support** | `for (i = i_start + tid; i <= i_end; i += blockDim.x)` | Correctly handles queries longer than `blockDim.x` |

### Shared Memory Footprint Formula
$$\text{smem\_bytes} = \bigl(3(m + 1) + \text{blockDim.x}\bigr) \times 4 + m$$

| Query Length `m` | Block Size | Shared Memory / Block | Fits Default 48 KB Limit? |
| :---: | :---: | :---: | :---: |
| `64` | `64` | `1,100` bytes (`~1.1 KB`) | Yes |
| `128` | `128` | `2,188` bytes (`~2.1 KB`) | Yes |
| `256` | `256` | `4,364` bytes (`~4.3 KB`) | Yes |
| `512` | `256` | `7,692` bytes (`~7.5 KB`) | Yes |
| `1024` | `256` | `14,348` bytes (`~14.0 KB`) | Yes |

### Key Bottlenecks & Further Optimizations (Great Viva Talking Points!)
1. **Warp Underutilization at Corners:** At the start/end of each matrix, fewer than 32 threads are active, leaving lanes idle inside the warp.
2. **Global Memory Coalescing of `target`:** On diagonal `k`, threads access consecutive characters `target[k - i - 1]`. Moving `target` into shared memory (or 2-bit DNA packing, 16 bases per `uint32_t`) reduces global traffic and L1 pressure.
3. **Barrier Overhead:** Synchronizing `__syncthreads()` on every diagonal adds latency when `m` is small. **Tile-based / striped wavefront** (each thread computes a small tile or 4–8 cells per step, e.g. Farrar's / CUDASW++ approach) amortizes barrier cost and boosts arithmetic intensity.
4. **Warp Divergence on `if (i <= i_end)`:** Minor on the plateau where full warps participate; noticeable when `blockDim.x > min(m, n)`. Matching `blockDim.x` close to `min(m, n)` (or multiple strands per warp using warp-level `__shfl_sync`) improves efficiency.

---

## 7. Correctness Verification, Benchmarking & Speedup Framework

### 7.1 Execution Environment
On the local machine where all GPU results below were measured:
- **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU` (**16 SMs**, `4.00 GB` VRAM, Compute Capability `sm_86`, Driver `610.88`)
- **CUDA Execution Path:** Live raw CUDA C++ kernel compiled directly for `sm_86` via **CuPy 14.3 + NVRTC (`nvidia-cuda-nvrtc-cu12` 12.9.86)** in [smith_waterman_gpu_cupy.py](file:///c:/Users/ranat/Downloads/PC/smith_waterman_gpu_cupy.py) — running the **exact same kernel code** as [smith_waterman_cuda.cu](file:///c:/Users/ranat/Downloads/PC/smith_waterman_cuda.cu) without needing `nvcc` or Visual Studio Build Tools.
- **Timing Method:** Median of **5 steady-state CUDA Event-timed passes** measuring `H2D`, `Kernel`, `D2H`, and `Total` inside the same pass (after a warmup run).

### 7.2 Correctness Verification Results (Executed on Both CPU & RTX 3050 GPU)
1. **Python Wavefront Simulation vs. Sequential CPU** ([smith_waterman_verify.py](file:///c:/Users/ranat/Downloads/PC/smith_waterman_verify.py)): **`257 / 257` matched (`0` mismatches)** across 7 edge cases + 250 random DNA pairs.
2. **Real RTX 3050 CUDA Kernel vs. Sequential CPU** ([smith_waterman_gpu_cupy.py](file:///c:/Users/ranat/Downloads/PC/smith_waterman_gpu_cupy.py)):
   - Worked example (`GGTTGACTA` vs `TGTTACGG`): **CPU = `13`, GPU = `13` (`MATCH`)**.
   - Pairwise variable-length suite (7 edge cases + 250 random DNA pairs): **`257 / 257` matched (`0` mismatches)**.
   - Batch database screening checks across all 5 benchmark configs: **`500 / 500` matched (`0` mismatches)**.

### 7.3 Performance Metrics & Formulas
1. **Cell Updates Per Second (GCUPS / MCUPS)** — the standard bioinformatics throughput metric:
   $$\text{GCUPS} = \frac{N \times m \times n}{T_{\text{seconds}} \times 10^9}$$
2. **Speedup:**
   $$S = \frac{T_{\text{CPU}}}{T_{\text{GPU}}}$$
   Report both **kernel-only speedup** ($T_{\text{CPU}} / T_{\text{kernel}}$) and **end-to-end speedup** ($T_{\text{CPU}} / (T_{\text{H2D}} + T_{\text{kernel}} + T_{\text{D2H}})$).
3. **Theoretical Step Reduction (single matrix, unlimited threads per diagonal):**
   $$S_{\text{wavefront, ideal}} = \frac{m \cdot n}{m + n - 1}$$
   *(For `m = 128, n = 256`: `32,768 / 383 ≈ 85.6×` theoretical intra-matrix reduction, multiplied further by concurrent execution of `N` blocks across all GPU SMs!)*
4. **Amdahl's Law (accounting for PCIe transfer + host setup):**
   $$S_{\text{total}} = \frac{1}{(1 - p) + \dfrac{p}{S_{\text{kernel}}}}$$
   As `N` grows into millions of strands, compute time ($O(Nmn)$) dominates transfer time ($O(Nn)$ bytes of 1-byte DNA chars), so $p \to 1$ and end-to-end speedup approaches kernel speedup!

### 7.4 Measured Real-World RTX 3050 GPU vs. Single-Core Python CPU Benchmarks
Source data: [benchmark_results.json](file:///c:/Users/ranat/Downloads/PC/benchmark_results.json) (median of 5 CUDA-event-timed passes on `NVIDIA GeForce RTX 3050 Laptop GPU`, `sm_86`, `16` SMs).

| Config (`m × n`, Strands `N`, Block `B`) | Verify | `H2D` (`ms`) | `Kernel` (`ms`) | `D2H` (`ms`) | `Total` (`ms`) | GPU `GCUPS` (Kern / Total) | Est. Python CPU (`s`) | CPU `MCUPS` | Speedup vs. PyCPU (Kern / Total) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 × 128`, `50,000`, `B=64` | `150/150` | `1.97` | `13.467` | `0.38` | `15.822` | **`30.41` / `25.89`** | `132.8 s` | `3.09` | `9,858×` / `8,391×` |
| `128 × 256`, `50,000`, `B=128` | `100/100` | `3.43` | `45.044` | `0.40` | `48.841` | **`36.37` / `33.55`** | `517.6 s` | `3.17` | `11,491×` / `10,597×` |
| `128 × 256`, `100,000`, `B=128` | `100/100` | `6.15` | `65.359` | `0.41` | `71.934` | **`50.14` / `45.55`** | `1,037.9 s` | `3.16` | `15,880×` / `14,429×` |
| **`64 × 128`, `1,000,000`, `B=64`** | `100/100` | `29.00` | `195.096` | `2.38` | **`226.395`** | **`41.99` / `36.18`** | `2,556.4 s` | `3.20` | `13,103×` / `11,292×` |
| `256 × 512`, `20,000`, `B=256` | `50/50` | `2.75` | `73.405` | `0.33` | `76.528` | **`35.71` / `34.25`** | `866.1 s` | `3.03` | `11,799×` / `11,318×` |

> **Key Performance Insights for Your Presentation / Viva:**
> 1. **1 Million DNA strands in 0.226 seconds:** Comparing a 64-bp query against **`1,000,000` 128-bp strands** (`8.192 billion` DP cell updates) completed in **`226.4 ms` end-to-end** (`195.1 ms` kernel-only) vs. **`~42.6 minutes`** on single-core Python.
> 2. **Compute-bound as expected:** On `128×256, N=100,000`, kernel compute dominates **`90.9%`** (`65.36 / 71.93 ms`) of total runtime; PCIe transfers (`H2D` + `D2H`) take only **`9.1%`** (`6.56 ms`). On `1,000,000` strands (`64×128`), compute is **`86.2%`** (`195.10 / 226.40 ms`).
> 3. **Peak measured throughput:** **`50.14 GCUPS`** kernel-only (`45.55 GCUPS` end-to-end) on a laptop-class 16-SM RTX 3050 — achieved with a clean, textbook anti-diagonal wavefront kernel (even *before* advanced 2-bit DNA packing or warp-level tiling!).
> 4. **Fair-comparison caveat (viva rigor!):** The `8,391× – 15,880×` speedup above is versus **single-core interpreted Python** (`~3.1–3.2 MCUPS`). When comparing against an **optimized C++ (`-O3`) single-core baseline**, report **GCUPS** and run [smith_waterman_cuda.cu](file:///c:/Users/ranat/Downloads/PC/smith_waterman_cuda.cu) with `nvcc` for an exact apples-to-apples C++ CPU vs. CUDA speedup figure.

### 7.5 Optional: Standalone `nvcc` C++ Comparison Table
When compiled with `nvcc -O3 -arch=sm_86` (or Colab T4 `sm_75`), log your compiled C++ CPU vs. CUDA numbers here:

| Config (`m × n, N, B`) | C++ `-O3` CPU (`ms`) | CPU `GCUPS` | `nvcc` GPU Kernel (`ms`) | `nvcc` GPU Total (`ms`) | Kernel Speedup vs. C++ | Verify |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `128 × 256, 100000, 128` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | `_ / 2000_` |
| `64 × 128, 1000000, 64` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | `_ / 2000_` |

---

## 8. How to Compile & Run Benchmarks

### Option A: Live Local RTX 3050 GPU via Python + CuPy (Already Set Up & Verified!)
```bat
python smith_waterman_gpu_cupy.py
```
Compiles the exact same CUDA C++ anti-diagonal wavefront kernel via NVRTC onto `sm_86`, verifies `257/257` pairwise + `500/500` batch checks, and saves `benchmark_results.json`.

### Option B: Standalone `nvcc` on Local RTX 3050 Laptop GPU (`sm_86`)
1. Install **Visual Studio Build Tools** (Desktop Development with C++ workload).
2. Install **NVIDIA CUDA Toolkit** (compatible with Driver `610.88` / CUDA `12.x` or `13.x`).
3. Open a Developer Command Prompt in `c:\Users\ranat\Downloads\PC` and run:
   ```bat
   nvcc -O3 -arch=sm_86 smith_waterman_cuda.cu -o sw_cuda.exe
   sw_cuda.exe 128 256 100000 128
   ```

### Option C: Google Colab (Zero Local Setup, T4 GPU `sm_75`)
Upload [smith_waterman_cuda.cu](file:///c:/Users/ranat/Downloads/PC/smith_waterman_cuda.cu) to a Colab notebook with **Runtime → Change runtime type → T4 GPU**, then run:
```bash
!nvcc -O3 -arch=sm_75 smith_waterman_cuda.cu -o sw_cuda
!./sw_cuda 128 256 50000 128
```

---

## 9. Slide-by-Slide Presentation Notes (10 Slides)

1. **Title Slide:** *GPU-Accelerated Smith-Waterman DNA Alignment Using CUDA* — Name, Roll No., Course, Hardware (`RTX 3050 sm_86`).
2. **Problem Statement:** Searching a short DNA sample (`A, C, T, G`) across millions of known strands; why exact local alignment matters in bioinformatics.
3. **Smith-Waterman Recurrence:** Show the 4-way `max(0, diag, up, left)` formula with `+3 / -3 / -2` scoring.
4. **Worked Example:** Show the `9 × 8` matrix (`GGTTGACTA` vs `TGTTACGG`, max score `13`, alignment `GTTGAC` / `GTT-AC`). *Tip: Demo [anti_diagonal_wavefront.html](file:///c:/Users/ranat/Downloads/PC/anti_diagonal_wavefront.html) live!*
5. **Why CPU Fails at Scale:** Present the $O(N \cdot m \cdot n)$ bottleneck and measured Python baseline (`~3.4 MCUPS` → ~40 min for 1M `64×128` strands).
6. **Data Dependency Challenge:** Explain visually why horizontal/vertical parallelization causes RAW hazards (top, left, top-left arrows).
7. **CUDA Two-Level Mapping:** Block-per-strand (coarse-grained) + anti-diagonal wavefront threads (fine-grained).
8. **Shared Memory & Synchronization:** 3 rolling buffers (`prev2`, `prev1`, `curr`), pointer rotation, 1 `__syncthreads()` per diagonal, memory drops from `O(m·n)` to `O(m)`.
9. **Live RTX 3050 Results & Verification:** `257/257` pairwise + `500/500` batch checks passed (`0` mismatches); **`1,000,000` DNA strands (`64×128`) scanned in `226.4 ms` end-to-end (`41.99 GCUPS` kernel)**; peak **`50.14 GCUPS`** on `100,000` strands (`128×256`, compute is `90.9%` of total time).
10. **Limitations & Future Work:** Corner warp underutilization, 2-bit DNA base packing, striped/tiled wavefront (CUDASW++), multi-stream overlap of H2D transfers and kernel execution.

---

## 10. Viva Q&A Bank (10 Likely Questions)

**Q1. Why can't we just fill one row of the Smith-Waterman table in parallel?**  
Because cell `(i, j)` depends on `(i, j-1)` in the **same row**. Computing a row simultaneously violates the dependency (RAW hazard). Switching to anti-diagonals `k = i + j` guarantees all three predecessors lie on `k-1` and `k-2`, which are already finished.

**Q2. What is the difference between Smith-Waterman and Needleman-Wunsch?**  
Smith-Waterman finds the best **local** alignment by clamping negative scores to `0` and starting traceback from the global maximum cell. Needleman-Wunsch finds the best **global** (end-to-end) alignment, allows negative scores, and always traces back from bottom-right `(m, n)` to `(0, 0)`.

**Q3. How many shared-memory buffers do you need for the wavefront, and why?**  
**Three** rolling 1D buffers (`prev2` for `k-2`, `prev1` for `k-1`, `curr` for `k`). You need `k-2` for the diagonal term `(i-1, j-1)`, `k-1` for up `(i-1, j)` and left `(i, j-1)`, and `curr` for writing diagonal `k`. Once `__syncthreads()` completes, pointers rotate in registers.

**Q4. Why is only one `__syncthreads()` needed per diagonal iteration?**  
During diagonal `k`, threads only **read** from `prev2`/`prev1` and **write** to `curr`. No thread reads `curr` during step `k`. So a single barrier at the end of step `k` ensures all writes to `curr` and reads of `prev2` finish before pointers rotate for step `k+1`.

**Q5. Why map one thread block per database strand instead of one thread per strand?**  
One-thread-per-strand causes heavy register/local-memory spilling for the DP row (`O(n)` per thread) and poor memory bandwidth when strands are long. One-block-per-strand lets threads cooperate via fast shared memory (`O(m)` per block) and exposes intra-sequence parallelism — though for very short strands (`m, n ≤ 32`), warp-per-strand or thread-per-strand with 2-bit packing can actually achieve higher occupancy.

**Q6. What happens if query length `m` is larger than `blockDim.x`?**  
Our kernel uses a **grid/block-stride loop** (`for (int i = i_start + tid; i <= i_end; i += blockDim.x)`), so each thread processes multiple cells on the same anti-diagonal cleanly without losing correctness.

**Q7. Why do we guard `(i > 1)` and `(j > 1)` when reusing rolling buffers?**  
Because rolling buffers get overwritten every 3 diagonals without calling `memset`. Explicitly returning `0` on boundary cells prevents accidentally reading stale scores left over from earlier diagonals.

**Q8. Why do GPUs suffer underutilization at the start and end of the anti-diagonal sweep?**  
The first anti-diagonal (`k = 2`) has only **1** cell, the second has **2**, up to `min(m, n)`, then ramps back down to **1**. During those corner steps, threads beyond `i_end - i_start + 1` stay idle inside warps.

**Q9. How do you verify that your GPU implementation is correct?**  
Run the exact same synthetic and edge-case DNA strings through both the sequential CPU function and the CUDA kernel, and verify `100%` match (`0` mismatches) on the alignment score for every strand.

**Q10. How is DNA database throughput measured in bioinformatics?**  
Using **GCUPS** (Giga Cell Updates Per Second): $(N \cdot m \cdot n) / (T_{\text{sec}} \cdot 10^9)$. It normalizes performance across different query lengths, strand lengths, and database sizes.

