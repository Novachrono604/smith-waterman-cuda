"""Builds Smith_Waterman_CUDA_Colab.ipynb directly from workspace source files."""

import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "smith_waterman_cuda.cu"), "r", encoding="utf-8") as f:
    cu_src = f.read()

with open(os.path.join(BASE_DIR, "smith_waterman_verify.py"), "r", encoding="utf-8") as f:
    verify_src = f.read()


def md_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code_cell(text):
    lines = text.splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines],
    }


nb = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "accelerator": "GPU",
        "colab": {
            "name": "Smith_Waterman_CUDA_Colab.ipynb",
            "provenance": [],
            "gpuType": "T4",
        },
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "cells": [
        md_cell(
            """# Smith-Waterman DNA Sequence Alignment on CUDA (Google Colab T4)

**BMS Institute of Technology and Management — Parallel Computing (BCS702) CCA 1**  
**Author:** Biswajit Thakur (`1BY23CS043`)  
**Guide:** Dr. Mohammed Khurram J

### Before Running
1. Go to **Runtime → Change runtime type → Hardware accelerator → T4 GPU**.
2. Click **Runtime → Run all** (or run each cell top to bottom).

This notebook compiles and executes the **real standalone CUDA C++ anti-diagonal wavefront kernel** with `nvcc -O3` against a compiled **C++ `-O3` CPU baseline**, verifies exact score correctness, plots benchmark results, and optionally launches a **public HTTPS web demo** running on Colab's GPU."""
        ),
        md_cell("## 1. Check Assigned NVIDIA GPU & CUDA Compiler (`nvcc`)"),
        code_cell("!nvidia-smi\n!nvcc --version"),
        md_cell("## 2. Write Standalone CUDA C++ Source (`smith_waterman_cuda.cu`)"),
        code_cell("%%writefile smith_waterman_cuda.cu\n" + cu_src),
        md_cell(
            """## 3. Auto-Detect GPU Architecture & Compile with `nvcc -O3`
Automatically detects the assigned Colab GPU's compute capability (e.g., `sm_75` for T4, `sm_89` for L4, `sm_80` for A100)."""
        ),
        code_cell(
            """import subprocess

cc_raw = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
).decode().strip().splitlines()[0]
arch = "sm_" + cc_raw.replace(".", "")
print(f"Detected GPU compute capability: {cc_raw} -> compiling with -arch={arch}")

cmd = f"nvcc -O3 -arch={arch} smith_waterman_cuda.cu -o sw_cuda"
print("Running:", cmd)
res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
print(res.stdout)
if res.returncode != 0:
    print(res.stderr)
    raise RuntimeError("nvcc compilation failed")
print("Compilation successful!")"""
        ),
        md_cell(
            """## 4. Run Real Benchmarks (`nvcc` C++ CPU Baseline vs. CUDA GPU)
Note: Here we get an **apples-to-apples comparison** between compiled C++ (`-O3`) on the CPU and the CUDA anti-diagonal wavefront kernel on the Colab GPU, including **1,000,000 DNA strands**."""
        ),
        code_cell(
            """import re
import subprocess
import matplotlib.pyplot as plt

configs = [
    (64,  128,   50000,  64),
    (128, 256,   50000, 128),
    (128, 256,  100000, 128),
    (64,  128, 1000000,  64),
    (256, 512,   20000, 256),
]

labels, kern_gcups, total_gcups, kern_speedups = [], [], [], []

for m, n, N, B in configs:
    print("=" * 72)
    out = subprocess.check_output(["./sw_cuda", str(m), str(n), str(N), str(B)]).decode()
    print(out.strip())
    k_match = re.search(r"GPU kernel time: ([0-9.]+) ms \\(([0-9.]+) GCUPS\\) \\| Speedup vs CPU: ([0-9.]+)x", out)
    t_match = re.search(r"GPU total time .*?: ([0-9.]+) ms \\(([0-9.]+) GCUPS\\)", out)
    if k_match and t_match:
        labels.append(f"{m}x{n}\\nN={N//1000}k" if N < 1000000 else f"{m}x{n}\\nN=1M")
        kern_gcups.append(float(k_match.group(2)))
        total_gcups.append(float(t_match.group(2)))
        kern_speedups.append(float(k_match.group(3)))

if kern_gcups:
    x = range(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.2))
    b1 = ax.bar([i - w/2 for i in x], kern_gcups, width=w, label="Kernel-Only GCUPS", color="#1d4ed8")
    b2 = ax.bar([i + w/2 for i in x], total_gcups, width=w, label="End-to-End GCUPS (w/ PCIe)", color="#059669")
    ax.bar_label(b1, fmt="%.1f", padding=3, fontsize=9)
    ax.bar_label(b2, fmt="%.1f", padding=3, fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Throughput (GCUPS)")
    ax.set_title("Measured Colab GPU Smith-Waterman Throughput (GCUPS)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()"""
        ),
        md_cell("## 5. Worked Example (`GGTTGACTA` vs `TGTTACGG`) & Wavefront Parallelism Check"),
        code_cell(verify_src),
        md_cell(
            """## 6. (Optional) Launch Public Interactive Web Demo from Colab GPU
Run the cell below to start `demo_server.py` on Colab's NVIDIA GPU and expose it via a **temporary public `trycloudflare.com` HTTPS URL** for your examiner."""
        ),
        code_cell(
            """# Clone repo for demo_server.py and demo_app.html
!git clone --depth 1 https://github.com/Novachrono604/smith-waterman-cuda.git /content/sw_repo 2>/dev/null || true
!python3 -c "import cupy" 2>/dev/null || pip install -q cupy-cuda12x
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
!chmod +x /usr/local/bin/cloudflared

import subprocess, time, re, os

# Start demo_server.py in background (uses Colab's pre-installed CuPy + GPU)
env = os.environ.copy()
server_proc = subprocess.Popen(
    ["python3", "demo_server.py"],
    cwd="/content/sw_repo",
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    env=env,
)
time.sleep(5)

# Start Cloudflare Quick Tunnel
tunnel_proc = subprocess.Popen(
    ["cloudflared", "tunnel", "--url", "http://127.0.0.1:8050"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)

url = None
t0 = time.time()
while time.time() - t0 < 25:
    line = tunnel_proc.stdout.readline()
    m = re.search(r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com", line)
    if m:
        url = m.group(0)
        break

if url:
    print("\\nLIVE COLAB GPU DEMO URL:", url)
    print("Keep this cell/runtime running while the examiner tests the link.")
else:
    print("Could not capture trycloudflare URL; check tunnel logs.")"""
        ),
    ],
}

out_path = os.path.join(BASE_DIR, "Smith_Waterman_CUDA_Colab.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(f"Wrote {out_path} ({os.path.getsize(out_path):,} bytes, {len(nb['cells'])} cells)")
