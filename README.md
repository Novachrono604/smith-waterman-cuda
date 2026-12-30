# Smith-Waterman DNA Sequence Alignment on CUDA

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Novachrono604/smith-waterman-cuda/blob/main/Smith_Waterman_CUDA_Colab.ipynb)

**BMS Institute of Technology and Management — Parallel Computing (BCS702) CCA 1**  
**Author:** Biswajit Thakur (`1BY23CS043`)  
**Guide:** Dr. Mohammed Khurram J

## Overview
Two-level CUDA parallel implementation of the **Smith-Waterman local DNA sequence alignment** algorithm:
- **Inter-sequence parallelism:** 1 thread block per database DNA strand.
- **Intra-sequence parallelism:** threads inside each block sweep anti-diagonal wavefronts (`k = i + j`) using **3 rolling shared-memory buffers** (`O(m)` memory instead of `O(m·n)` — up to **99.2% memory reduction** at `256×512`).

## Key Verified Results (`NVIDIA GeForce RTX 3050 Laptop GPU`, `sm_86`, 16 SMs)
- **Correctness:** `257 / 257` pairwise + `500 / 500` batch checks matched (`0` mismatches)
- **Scale:** **`1,000,000` DNA strands (`64×128`)** — `8.192B` DP cell updates — in **`226.4 ms` end-to-end** (`195.1 ms` kernel-only)
- **Peak Throughput:** **`50.14 GCUPS`** kernel-only (`45.55 GCUPS` end-to-end) at `128×256, N=100,000`

## Repository Contents
| File | Description |
| :--- | :--- |
| `index.html` | Interactive GitHub Pages demo (Anti-Diagonal Wavefront Visualizer, Browser DB Search, Measured RTX 3050 Benchmarks) |
| `Smith_Waterman_CUDA_CCA1_Report.pdf` | Final 13-page BMSIT BCS702 CCA 1 submission report |
| `smith_waterman_cuda.cu` | Standalone CUDA C++ implementation (`nvcc -O3 -arch=sm_86`) |
| `smith_waterman_gpu_cupy.py` | Live GPU runner via CuPy + NVRTC (no `nvcc`/Visual Studio needed) |
| `smith_waterman_verify.py` | Pure-Python DP reference, wavefront simulator & verifier |
| `demo_server.py` / `demo_app.html` | Local live GPU examiner web server (`python demo_server.py` → `http://localhost:8050`) |
| `benchmark_results.json` | Raw measured steady-state RTX 3050 benchmark timings |
| `anti_diagonal_wavefront.html` | Standalone offline wavefront visualizer |

## Run Locally on an NVIDIA GPU
```bash
# Option 1: Live Python + CuPy NVRTC (no nvcc required)
pip install cupy-cuda12x nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12
python smith_waterman_gpu_cupy.py

# Option 2: Start live examiner web dashboard on http://localhost:8050
python demo_server.py

# Option 3: Compile standalone CUDA C++ (RTX 3050 = sm_86, Colab T4 = sm_75)
nvcc -O3 -arch=sm_86 smith_waterman_cuda.cu -o sw_cuda
./sw_cuda 128 256 100000 128
```
