"""Generates the polished BMSIT BCS702 CCA 1 Report HTML and renders it to PDF via Chrome."""

import json
import os
import subprocess
import html as html_mod

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "benchmark_results.json"), "r", encoding="utf-8") as f:
    BENCH_DATA = json.load(f)

BENCH = BENCH_DATA["benchmarks"]


def build_worked_dp_svg():
    query = "GGTTGACTA"   # m = 9
    target = "TGTTACGG"   # n = 8
    match, mismatch, gap = 3, -3, -2
    m, n = len(query), len(target)
    H = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sub = match if query[i - 1] == target[j - 1] else mismatch
            H[i][j] = max(0, H[i - 1][j - 1] + sub, H[i - 1][j] + gap, H[i][j - 1] + gap)

    tb = {(1, 1), (2, 2), (3, 3), (4, 4), (5, 4), (6, 5), (7, 6)}
    # Highlight anti-diagonal k = 10 as active wavefront example
    k_wave = 10
    cw, ch = 36, 30
    ox, oy = 46, 38
    w = ox + (n + 1) * cw + 14
    h = oy + (m + 1) * ch + 36

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:440px;display:block;margin:0 auto;" xmlns="http://www.w3.org/2000/svg">',
        '<defs>',
        '<marker id="da" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0.5 L5,3 L0,5.5 Z" fill="#1d4ed8"/></marker>',
        '<marker id="ta" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0.5 L5,3 L0,5.5 Z" fill="#047857"/></marker>',
        '</defs>',
    ]
    # Column headers
    for j in range(n + 1):
        ch_lbl = "-" if j == 0 else target[j - 1]
        x = ox + j * cw + cw / 2
        parts.append(f'<text x="{x}" y="{oy - 14}" text-anchor="middle" font-size="11" font-weight="700" fill="#1e293b" font-family="Consolas,monospace">{ch_lbl}</text>')
        parts.append(f'<text x="{x}" y="{oy - 4}" text-anchor="middle" font-size="8.5" fill="#64748b" font-family="Consolas,monospace">{j}</text>')
    # Row headers
    for i in range(m + 1):
        ch_lbl = "-" if i == 0 else query[i - 1]
        y = oy + i * ch + ch / 2 + 4
        parts.append(f'<text x="{ox - 20}" y="{y}" text-anchor="middle" font-size="11" font-weight="700" fill="#1e293b" font-family="Consolas,monospace">{ch_lbl}</text>')
        parts.append(f'<text x="{ox - 8}" y="{y}" text-anchor="middle" font-size="8.5" fill="#64748b" font-family="Consolas,monospace">{i}</text>')

    for i in range(m + 1):
        for j in range(n + 1):
            x = ox + j * cw
            y = oy + i * ch
            d = i + j
            fill = "#f8fafc"
            stroke = "#cbd5e1"
            sw = "0.9"
            txt_fill = "#1e293b"
            fw = "400"
            if i == 0 or j == 0:
                fill = "#f1f5f9"
                txt_fill = "#64748b"
            elif (i, j) in tb:
                fill = "#d1fae5"
                stroke = "#059669"
                sw = "1.7"
                txt_fill = "#065f46"
                fw = "700"
            elif d == k_wave:
                fill = "#dbeafe"
                stroke = "#2563eb"
                sw = "1.6"
                txt_fill = "#1e40af"
                fw = "700"
            elif d == k_wave - 1:
                fill = "#fef3c7"
                stroke = "#d97706"
                sw = "1.1"
            elif d == k_wave - 2:
                fill = "#ede9fe"
                stroke = "#7c3aed"
                sw = "1.1"
            parts.append(f'<rect x="{x+1}" y="{y+1}" width="{cw-2}" height="{ch-2}" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
            parts.append(f'<text x="{x+cw/2}" y="{y+ch/2+3.5}" text-anchor="middle" font-size="10.5" font-weight="{fw}" fill="{txt_fill}" font-family="Consolas,monospace">{H[i][j]}</text>')

    # Highlight 3 dependency arrows into cell (7, 3) on k=10 -> wait, (5,5) is on k=10!
    ci, cj = 6, 4  # (6,4) is on k=10, value 5
    cx, cy = ox + cj * cw + cw / 2, oy + ci * ch + ch / 2
    for si, sj in [(5, 3), (5, 4), (6, 3)]:
        sx, sy = ox + sj * cw + cw / 2, oy + si * ch + ch / 2
        dx, dy = cx - sx, cy - sy
        dist = (dx * dx + dy * dy) ** 0.5
        parts.append(f'<line x1="{sx+dx/dist*9:.1f}" y1="{sy+dy/dist*9:.1f}" x2="{cx-dx/dist*11:.1f}" y2="{cy-dy/dist*11:.1f}" stroke="#1d4ed8" stroke-width="1.3" marker-end="url(#da)"/>')

    # Legend bar (cleanly spaced so nothing clips at right edge)
    ly = oy + (m + 1) * ch + 14
    leg = [
        ("#dbeafe", "#2563eb", "curr (k=10)"),
        ("#fef3c7", "#d97706", "prev1 (k=9)"),
        ("#ede9fe", "#7c3aed", "prev2 (k=8)"),
        ("#d1fae5", "#059669", "Traceback (13)"),
    ]
    lx = 12
    for bg, bd, lbl in leg:
        parts.append(f'<rect x="{lx}" y="{ly-8}" width="10" height="10" rx="2" fill="{bg}" stroke="{bd}" stroke-width="1.2"/>')
        parts.append(f'<text x="{lx+13}" y="{ly+0.5}" font-size="8.6" fill="#334155" font-family="Arial,sans-serif">{lbl}</text>')
        lx += 82 if "Trace" not in lbl else 96

    parts.append('</svg>')
    return "\n".join(parts)


def build_wavefront_util_svg():
    # m=9, n=8 -> k=2..17
    m, n = 9, 8
    bars = [(k, min(m, k - 1) - max(1, k - n) + 1) for k in range(2, m + n + 1)]
    w, h = 500, 178
    pl, pr, pt, pb = 42, 16, 20, 34
    pw, ph = w - pl - pr, h - pt - pb
    max_c = 8
    slot = pw / len(bars)
    bw = slot * 0.72
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="display:block;margin:0 auto;" xmlns="http://www.w3.org/2000/svg">']
    for t in range(0, 9, 2):
        y = pt + ph - (t / max_c) * ph
        parts.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{w-pr}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="{"none" if t==0 else "3 3"}"/>')
        parts.append(f'<text x="{pl-6}" y="{y+3.5:.1f}" text-anchor="end" font-size="9.5" fill="#475569" font-family="Arial,sans-serif">{t}</text>')
    for idx, (k, c) in enumerate(bars):
        bh = (c / max_c) * ph
        x = pl + idx * slot + (slot - bw) / 2
        y = pt + ph - bh
        color = "#1e40af" if c == 8 else ("#3b82f6" if k <= 8 else "#60a5fa")
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2.5" fill="{color}"/>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{y-4:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#1e293b" font-family="Consolas,monospace">{c}</text>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{pt+ph+13}" text-anchor="middle" font-size="8.5" fill="#475569" font-family="Consolas,monospace">{k}</text>')
    parts.append(f'<text x="{pl+pw/2}" y="{h-4}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#334155" font-family="Arial,sans-serif">Anti-diagonal index k = i + j (Ramp-up → Peak → Ramp-down)</text>')
    parts.append(f'<text x="12" y="{pt+ph/2}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#334155" font-family="Arial,sans-serif" transform="rotate(-90 12 {pt+ph/2})">Active Threads</text>')
    parts.append('</svg>')
    return "\n".join(parts)


def build_memory_compare_svg():
    # Naive full m*n int matrix vs 3 rolling anti-diagonal buffers (3*(m+1)*4 + m)
    cases = [
        ("64×128", 64, 128),
        ("128×256", 128, 256),
        ("256×512", 256, 512),
    ]
    w, h = 500, 175
    pl, pr, pt, pb = 54, 24, 24, 34
    pw, ph = w - pl - pr, h - pt - pb
    max_kb = 550
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="display:block;margin:0 auto;" xmlns="http://www.w3.org/2000/svg">']
    for t in [0, 100, 200, 300, 400, 500]:
        y = pt + ph - (t / max_kb) * ph
        parts.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{w-pr}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="{"none" if t==0 else "3 3"}"/>')
        parts.append(f'<text x="{pl-6}" y="{y+3.5:.1f}" text-anchor="end" font-size="9" fill="#475569" font-family="Arial,sans-serif">{t}</text>')
    slot = pw / len(cases)
    bw = 38
    for i, (lbl, m, n) in enumerate(cases):
        naive_kb = (m * n * 4) / 1024
        # Exact match to kernel smem_bytes formula: (3*(m+1) + block_size)*4 + m (with block_size = m)
        roll_kb = ((3 * (m + 1) + m) * 4 + m) / 1024
        cx = pl + i * slot + slot / 2
        hn = (naive_kb / max_kb) * ph
        hr = max(3, (roll_kb / max_kb) * ph)
        parts.append(f'<rect x="{cx-bw-4:.1f}" y="{pt+ph-hn:.1f}" width="{bw}" height="{hn:.1f}" rx="3" fill="#dc2626" opacity="0.82"/>')
        parts.append(f'<text x="{cx-bw/2-4:.1f}" y="{pt+ph-hn-4:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#991b1b" font-family="Consolas,monospace">{naive_kb:.0f} KB</text>')
        parts.append(f'<rect x="{cx+4:.1f}" y="{pt+ph-hr:.1f}" width="{bw}" height="{hr:.1f}" rx="2" fill="#059669"/>')
        parts.append(f'<text x="{cx+bw/2+4:.1f}" y="{pt+ph-hr-4:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#065f46" font-family="Consolas,monospace">{roll_kb:.1f} KB</text>')
        parts.append(f'<text x="{cx:.1f}" y="{pt+ph+14}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1e293b" font-family="Consolas,monospace">{lbl}</text>')
        saved = (1 - roll_kb / naive_kb) * 100
        parts.append(f'<text x="{cx:.1f}" y="{pt+ph+26}" text-anchor="middle" font-size="8.2" fill="#059669" font-family="Arial,sans-serif">-{saved:.1f}% saved</text>')
    # Legend
    parts.append('<rect x="190" y="4" width="10" height="10" rx="2" fill="#dc2626" opacity="0.82"/><text x="204" y="12.5" font-size="9" fill="#334155" font-family="Arial,sans-serif">Full DP Matrix (O(m·n))</text>')
    parts.append('<rect x="330" y="4" width="10" height="10" rx="2" fill="#059669"/><text x="344" y="12.5" font-size="9" fill="#334155" font-family="Arial,sans-serif">3 Rolling Buffers + Query (O(m))</text>')
    parts.append(f'<text x="12" y="{pt+ph/2}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#334155" font-family="Arial,sans-serif" transform="rotate(-90 12 {pt+ph/2})">Memory / Block (KB)</text>')
    parts.append('</svg>')
    return "\n".join(parts)


def build_pipeline_svg():
    return '''
<svg viewBox="0 0 680 186" width="100%" style="display:block;margin:0 auto;" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <marker id="arw" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
      <path d="M0,0.5 L6,3.5 L0,6.5 Z" fill="#334155"/>
    </marker>
  </defs>
  <!-- Host boxes -->
  <rect x="8" y="20" width="128" height="62" rx="7" fill="#fef3c7" stroke="#d97706" stroke-width="1.4"/>
  <text x="72" y="42" text-anchor="middle" font-size="10.5" font-weight="700" fill="#78350f" font-family="Arial,sans-serif">CPU Host Input</text>
  <text x="72" y="57" text-anchor="middle" font-size="9" fill="#78350f" font-family="Consolas,monospace">Query Q (m bp)</text>
  <text x="72" y="70" text-anchor="middle" font-size="9" fill="#78350f" font-family="Consolas,monospace">DB: N × n bp</text>

  <line x1="136" y1="51" x2="174" y2="51" stroke="#334155" stroke-width="1.5" marker-end="url(#arw)"/>
  <text x="155" y="43" text-anchor="middle" font-size="8" font-weight="700" fill="#475569" font-family="Arial,sans-serif">H2D</text>

  <!-- GPU Grid container -->
  <rect x="178" y="8" width="330" height="170" rx="9" fill="#eff6ff" stroke="#2563eb" stroke-width="1.6" stroke-dasharray="5 3"/>
  <text x="343" y="25" text-anchor="middle" font-size="10" font-weight="700" fill="#1e40af" font-family="Arial,sans-serif">NVIDIA RTX 3050 GPU (sm_86, 16 SMs) — N Thread Blocks</text>

  <rect x="192" y="36" width="96" height="66" rx="6" fill="#dbeafe" stroke="#2563eb" stroke-width="1.2"/>
  <text x="240" y="53" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e3a8a" font-family="Arial,sans-serif">Block 0</text>
  <text x="240" y="67" text-anchor="middle" font-size="8.3" fill="#1e3a8a" font-family="Consolas,monospace">Q vs Strand 0</text>
  <text x="240" y="81" text-anchor="middle" font-size="8" fill="#1d4ed8" font-family="Arial,sans-serif">3 rolling smem</text>
  <text x="240" y="93" text-anchor="middle" font-size="8" fill="#1d4ed8" font-family="Arial,sans-serif">wavefronts k=2..m+n</text>

  <rect x="298" y="36" width="96" height="66" rx="6" fill="#dbeafe" stroke="#2563eb" stroke-width="1.2"/>
  <text x="346" y="53" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e3a8a" font-family="Arial,sans-serif">Block 1</text>
  <text x="346" y="67" text-anchor="middle" font-size="8.3" fill="#1e3a8a" font-family="Consolas,monospace">Q vs Strand 1</text>
  <text x="346" y="81" text-anchor="middle" font-size="8" fill="#1d4ed8" font-family="Arial,sans-serif">3 rolling smem</text>
  <text x="346" y="93" text-anchor="middle" font-size="8" fill="#1d4ed8" font-family="Arial,sans-serif">wavefronts k=2..m+n</text>

  <rect x="404" y="36" width="92" height="66" rx="6" fill="#dbeafe" stroke="#2563eb" stroke-width="1.2"/>
  <text x="450" y="53" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e3a8a" font-family="Arial,sans-serif">Block N-1</text>
  <text x="450" y="67" text-anchor="middle" font-size="8.3" fill="#1e3a8a" font-family="Consolas,monospace">Q vs Strand N-1</text>
  <text x="450" y="81" text-anchor="middle" font-size="8" fill="#1d4ed8" font-family="Arial,sans-serif">3 rolling smem</text>
  <text x="450" y="93" text-anchor="middle" font-size="8" fill="#1d4ed8" font-family="Arial,sans-serif">wavefronts k=2..m+n</text>

  <!-- Reduction box -->
  <rect x="210" y="122" width="268" height="42" rx="6" fill="#d1fae5" stroke="#059669" stroke-width="1.3"/>
  <text x="344" y="140" text-anchor="middle" font-size="9.5" font-weight="700" fill="#065f46" font-family="Arial,sans-serif">Block-Level Binary-Tree Max Reduction</text>
  <text x="344" y="154" text-anchor="middle" font-size="8.3" fill="#065f46" font-family="Consolas,monospace">d_scores[blockIdx.x] = max(thread_max)</text>

  <line x1="240" y1="102" x2="275" y2="122" stroke="#334155" stroke-width="1.2" marker-end="url(#arw)"/>
  <line x1="346" y1="102" x2="346" y2="122" stroke="#334155" stroke-width="1.2" marker-end="url(#arw)"/>
  <line x1="450" y1="102" x2="415" y2="122" stroke="#334155" stroke-width="1.2" marker-end="url(#arw)"/>

  <!-- Output -->
  <line x1="508" y1="143" x2="544" y2="143" stroke="#334155" stroke-width="1.5" marker-end="url(#arw)"/>
  <text x="526" y="135" text-anchor="middle" font-size="8" font-weight="700" fill="#475569" font-family="Arial,sans-serif">D2H</text>

  <rect x="548" y="106" width="124" height="66" rx="7" fill="#fce7f3" stroke="#be185d" stroke-width="1.4"/>
  <text x="610" y="127" text-anchor="middle" font-size="10" font-weight="700" fill="#831843" font-family="Arial,sans-serif">Host Scores</text>
  <text x="610" y="142" text-anchor="middle" font-size="8.8" fill="#831843" font-family="Consolas,monospace">scores[0 .. N-1]</text>
  <text x="610" y="157" text-anchor="middle" font-size="8.2" fill="#9d174d" font-family="Arial,sans-serif">Top-k + CPU verify</text>

  <!-- Timing bar hint -->
  <rect x="8" y="108" width="128" height="58" rx="6" fill="#f8fafc" stroke="#94a3b8" stroke-width="1"/>
  <text x="72" y="126" text-anchor="middle" font-size="9" font-weight="700" fill="#334155" font-family="Arial,sans-serif">CUDA Event Timers</text>
  <text x="72" y="140" text-anchor="middle" font-size="8" fill="#475569" font-family="Consolas,monospace">H2D | Kernel | D2H</text>
  <text x="72" y="153" text-anchor="middle" font-size="8" fill="#475569" font-family="Arial,sans-serif">Measured in 1 pass</text>
</svg>
'''


def build_gcups_svg():
    w, h = 650, 226
    pl, pr, pt, pb = 50, 18, 28, 48
    pw, ph = w - pl - pr, h - pt - pb
    max_g = 60
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="display:block;margin:0 auto;" xmlns="http://www.w3.org/2000/svg">']
    for t in range(0, 61, 10):
        y = pt + ph - (t / max_g) * ph
        parts.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{w-pr}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="{"none" if t==0 else "3 3"}"/>')
        parts.append(f'<text x="{pl-7}" y="{y+3.5:.1f}" text-anchor="end" font-size="9.5" fill="#475569" font-family="Arial,sans-serif">{t}</text>')

    slot = pw / len(BENCH)
    bw = 34
    for i, b in enumerate(BENCH):
        cx = pl + i * slot + slot / 2
        hk = (b["gpu_kern_gcups"] / max_g) * ph
        ht = (b["gpu_total_gcups"] / max_g) * ph
        parts.append(f'<rect x="{cx-bw-2.5:.1f}" y="{pt+ph-hk:.1f}" width="{bw}" height="{hk:.1f}" rx="3.5" fill="#1d4ed8"/>')
        parts.append(f'<text x="{cx-bw/2-2.5:.1f}" y="{pt+ph-hk-5:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#1e3a8a" font-family="Consolas,monospace">{b["gpu_kern_gcups"]:.1f}</text>')
        parts.append(f'<rect x="{cx+2.5:.1f}" y="{pt+ph-ht:.1f}" width="{bw}" height="{ht:.1f}" rx="3.5" fill="#059669" opacity="0.9"/>')
        parts.append(f'<text x="{cx+bw/2+2.5:.1f}" y="{pt+ph-ht-5:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#065f46" font-family="Consolas,monospace">{b["gpu_total_gcups"]:.1f}</text>')
        n_lbl = f'{b["num_strands"]//1000:,}k' if b["num_strands"] < 1_000_000 else "1M"
        parts.append(f'<text x="{cx:.1f}" y="{pt+ph+15}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1e293b" font-family="Consolas,monospace">{b["m"]}×{b["n"]}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{pt+ph+29}" text-anchor="middle" font-size="8.5" fill="#475569" font-family="Arial,sans-serif">N={n_lbl}, B={b["block_size"]}</text>')

    parts.append('<rect x="370" y="6" width="11" height="11" rx="2" fill="#1d4ed8"/><text x="385" y="15" font-size="9.5" fill="#334155" font-family="Arial,sans-serif">Kernel-Only GCUPS</text>')
    parts.append('<rect x="495" y="6" width="11" height="11" rx="2" fill="#059669"/><text x="510" y="15" font-size="9.5" fill="#334155" font-family="Arial,sans-serif">End-to-End GCUPS (w/ PCIe)</text>')
    parts.append(f'<text x="14" y="{pt+ph/2}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#334155" font-family="Arial,sans-serif" transform="rotate(-90 14 {pt+ph/2})">Throughput (GCUPS)</text>')
    parts.append('</svg>')
    return "\n".join(parts)


def build_breakdown_svg():
    w, h = 650, 178
    pl, pr, pt = 148, 20, 26
    pw = w - pl - pr
    row_h = 26
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="display:block;margin:0 auto;" xmlns="http://www.w3.org/2000/svg">']
    parts.append('<rect x="148" y="4" width="10" height="10" rx="2" fill="#d97706"/><text x="162" y="12.5" font-size="9" fill="#334155" font-family="Arial,sans-serif">H2D Transfer (PCIe)</text>')
    parts.append('<rect x="278" y="4" width="10" height="10" rx="2" fill="#2563eb"/><text x="292" y="12.5" font-size="9" fill="#334155" font-family="Arial,sans-serif">GPU Wavefront Kernel</text>')
    parts.append('<rect x="424" y="4" width="10" height="10" rx="2" fill="#059669"/><text x="438" y="12.5" font-size="9" fill="#334155" font-family="Arial,sans-serif">D2H Scores (PCIe)</text>')

    for i, b in enumerate(BENCH):
        y = pt + i * row_h
        n_lbl = f'{b["num_strands"]//1000}k' if b["num_strands"] < 1_000_000 else "1M"
        lbl = f'{b["m"]}×{b["n"]}, N={n_lbl}'
        tot = b["gpu_h2d_ms"] + b["gpu_kernel_ms"] + b["gpu_d2h_ms"]
        p_h2d = b["gpu_h2d_ms"] / tot
        p_k = b["gpu_kernel_ms"] / tot
        p_d2h = b["gpu_d2h_ms"] / tot
        wh, wk, wd = p_h2d * pw, p_k * pw, max(2, p_d2h * pw)
        parts.append(f'<text x="{pl-10}" y="{y+13.5}" text-anchor="end" font-size="9.2" font-weight="600" fill="#1e293b" font-family="Consolas,monospace">{lbl}</text>')
        parts.append(f'<rect x="{pl}" y="{y+2}" width="{wh:.1f}" height="17" fill="#d97706"/>')
        parts.append(f'<rect x="{pl+wh:.1f}" y="{y+2}" width="{wk:.1f}" height="17" fill="#2563eb"/>')
        parts.append(f'<rect x="{pl+wh+wk:.1f}" y="{y+2}" width="{wd:.1f}" height="17" fill="#059669"/>')
        parts.append(f'<text x="{pl+wh+wk/2:.1f}" y="{y+13.5}" text-anchor="middle" font-size="8.8" font-weight="700" fill="#ffffff" font-family="Consolas,monospace">Kernel: {p_k*100:.1f}% ({b["gpu_kernel_ms"]:.1f} ms)</text>')
    parts.append('</svg>')
    return "\n".join(parts)


# Read real CUDA code excerpt cleanly so zero typos occur!
with open(os.path.join(BASE_DIR, "smith_waterman_cuda.cu"), "r", encoding="utf-8") as f:
    cu_lines = f.read().splitlines()

# Kernel lines (lines 78..164 approx -> extract cleanly by marker)
k_start = next(i for i, l in enumerate(cu_lines) if "__global__ void smith_waterman_wavefront_kernel" in l)
k_end = next(i for i, l in enumerate(cu_lines[k_start:], k_start) if l.strip() == "int main(int argc, char** argv) {") - 1
kernel_code = html_mod.escape("\n".join(cu_lines[k_start:k_end]).rstrip())

m_start = next(i for i, l in enumerate(cu_lines) if l.strip() == "int main(int argc, char** argv) {")
host_code = html_mod.escape("\n".join(cu_lines[m_start:]).rstrip())

# Build benchmark table rows
bench_rows = []
for b in BENCH:
    n_fmt = f'{b["num_strands"]:,}'
    cpu_s = b["cpu_est_total_ms"] / 1000.0
    hl = ' style="background:#eff6ff;font-weight:700;"' if b["num_strands"] == 1_000_000 else ""
    bench_rows.append(f'''
      <tr{hl}>
        <td class="mono">{b["m"]}&times;{b["n"]}, {n_fmt}, B={b["block_size"]}</td>
        <td class="num">{b["gpu_h2d_ms"]:.2f}</td>
        <td class="num"><strong>{b["gpu_kernel_ms"]:.3f}</strong></td>
        <td class="num">{b["gpu_d2h_ms"]:.2f}</td>
        <td class="num"><strong>{b["gpu_total_ms"]:.3f}</strong></td>
        <td class="num">{b["gpu_kern_gcups"]:.2f} / {b["gpu_total_gcups"]:.2f}</td>
        <td class="num">{cpu_s:,.1f} s ({b["cpu_mcups"]:.2f} MCUPS)</td>
        <td class="num">{round(b["kern_speedup_vs_pycpu"]):,}&times; / {round(b["total_speedup_vs_pycpu"]):,}&times;</td>
      </tr>''')
bench_rows_html = "\n".join(bench_rows)


def render_html(toc_pages):
    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>BMSIT BCS702 CCA 1 Report — Biswajit Thakur (1BY23CS043)</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 14mm 15mm 15mm 15mm;
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Georgia, serif;
      font-size: 9pt;
      color: #475569;
    }}
  }}
  @page front {{
    margin: 15mm 15mm 15mm 15mm;
    @bottom-center {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", Georgia, serif;
    font-size: 9.4pt;
    line-height: 1.34;
    color: #111827;
    margin: 0;
  }}
  .front-page {{ page: front; page-break-after: always; }}
  .cover {{
    border: 2px solid #1e293b;
    padding: 34px 28px 30px;
    text-align: center;
    min-height: 256mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .inst {{ font-size: 14.5pt; font-weight: 700; letter-spacing: 0.02em; color: #0f172a; }}
  .inst-sub {{ font-size: 10.5pt; color: #334155; margin-top: 4px; }}
  .rule {{ border: 0; border-top: 2px solid #1e3a8a; border-bottom: 1px solid #1e3a8a; height: 5px; width: 65%; margin: 18px auto; }}
  .crest-placeholder {{
    width: 96px; height: 96px; margin: 14px auto; border: 2px solid #1e3a8a; border-radius: 50%;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    background: #eff6ff; color: #1e3a8a; font-weight: 700;
  }}
  .report-tag {{ font-size: 12.5pt; margin-top: 8px; color: #1e293b; }}
  .report-title {{ font-size: 15pt; font-weight: 700; color: #0f172a; margin: 10px 8px; line-height: 1.35; }}
  .degree {{ font-size: 11.5pt; margin: 18px 0 4px; }}
  .author-row {{
    display: flex; justify-content: space-around; margin: 14px auto 8px; width: 78%;
    font-size: 12.5pt; font-weight: 700;
  }}
  .guide {{ margin-top: 20px; font-size: 11pt; line-height: 1.5; }}
  .dept {{ font-size: 11.5pt; font-weight: 700; color: #0f172a; margin-top: 18px; }}

  h1.sec {{
    font-size: 13.5pt; font-weight: 700; color: #0f172a;
    border-bottom: 1.5px solid #1e3a8a; padding-bottom: 3px; margin: 13px 0 7px;
    page-break-after: avoid;
  }}
  h1.sec.top {{ margin-top: 0; }}
  h2.sub {{ font-size: 10.8pt; font-weight: 700; color: #1e3a8a; margin: 9px 0 4px; page-break-after: avoid; }}
  p {{ margin: 0 0 6px; text-align: justify; }}
  ul, ol {{ margin: 3px 0 7px 19px; padding: 0; }}
  li {{ margin-bottom: 3px; text-align: justify; }}
  .callout {{
    background: #eff6ff; border-left: 3.5px solid #1e40af; padding: 9px 13px; margin: 10px 0;
    font-size: 10.2pt; page-break-inside: avoid;
  }}
  .math {{
    background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 5px; padding: 8px 14px;
    margin: 8px 0; text-align: center; font-family: "Times New Roman", serif; font-size: 10.8pt;
    page-break-inside: avoid;
  }}
  table {{
    width: 100%; border-collapse: collapse; margin: 8px 0 11px; font-size: 9.2pt;
    page-break-inside: avoid;
  }}
  th, td {{ border: 1px solid #94a3b8; padding: 3px 5px; vertical-align: middle; text-align: left; }}
  th {{ background: #dbeafe; color: #0f172a; font-weight: 700; }}
  td.num, th.num {{ text-align: right; font-family: Consolas, monospace; font-size: 8.7pt; }}
  td.mono {{ font-family: Consolas, monospace; font-size: 8.6pt; }}
  table.eval {{ font-size: 9.4pt; margin-top: 18px; table-layout: fixed; }}
  table.eval th, table.eval td {{ text-align: center; padding: 9px 5px; word-wrap: normal; }}
  table.eval th {{ background: #dbeafe; font-size: 8.9pt; }}
  table.toc {{ font-size: 10.6pt; margin-top: 18px; }}
  table.toc td, table.toc th {{ padding: 8px 10px; }}
  table.toc td:first-child, table.toc th:first-child {{ text-align: center; width: 58px; }}
  table.toc td:last-child, table.toc th:last-child {{ text-align: center; width: 86px; font-weight: 700; }}
  .code-block {{
    background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 5px;
    padding: 5px 8px; font-family: Consolas, "Courier New", monospace;
    font-size: 5.5pt; line-height: 1.15; white-space: pre; overflow: hidden;
    margin: 4px 0 6px; color: #0f172a;
  }}
  .fig {{ margin: 10px 0 12px; page-break-inside: avoid; text-align: center; }}
  .fig-cap {{ font-size: 9.2pt; font-style: italic; color: #334155; margin-top: 4px; }}
  .pb {{ page-break-before: always; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; page-break-inside: avoid; }}
  code {{ font-family: Consolas, monospace; font-size: 9pt; background: #f1f5f9; padding: 0.5px 3px; border-radius: 3px; }}
  .cite {{ color: #1e40af; font-weight: 600; }}
  .small {{ font-size: 9.4pt; color: #334155; }}
</style>
</head>
<body>

<!-- ==================== FRONT PAGE 1: COVER ==================== -->
<div class="front-page">
  <div class="cover">
    <div>
      <div class="inst">BMS INSTITUTE OF TECHNOLOGY AND MANAGEMENT</div>
      <div class="inst-sub">Autonomous Institute under VTU, Belagavi, Karnataka &ndash; 590 018</div>
      <div class="inst-sub">Yelahanka, Bengaluru, Karnataka &ndash; 560 119</div>

      <div class="crest-placeholder">
        <div style="font-size:15pt;letter-spacing:0.06em;">BMSIT</div>
        <div style="font-size:7.5pt;letter-spacing:0.08em;margin-top:2px;">&amp; M</div>
      </div>

      <hr class="rule" />

      <div class="report-tag">Parallel Computing (BCS702) &mdash; CCA 1 Report</div>
      <div style="margin-top:6px;font-size:11pt;">On</div>
      <div class="report-title">&ldquo;Bio-Informatics: DNA Sequence Alignment<br/>Using Smith-Waterman Algorithm on CUDA&rdquo;</div>
    </div>

    <div>
      <div class="degree">BACHELOR OF ENGINEERING<br/>in<br/>COMPUTER SCIENCE AND ENGINEERING</div>
      <div style="margin-top:14px;font-size:10.5pt;">Submitted by</div>
      <div class="author-row">
        <span>Biswajit Thakur</span>
        <span style="font-family:Consolas,monospace;">1BY23CS043</span>
      </div>

      <div class="guide">
        Under the Guidance of<br/>
        <strong>Dr. Mohammed Khurram J</strong><br/>
        Assistant Professor
      </div>
    </div>

    <div>
      <hr class="rule" style="width:45%;" />
      <div class="dept">DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING</div>
      <div class="inst-sub">Avalahalli, Yelahanka, Bengaluru, Karnataka &ndash; 560 119</div>
      <div class="inst-sub" style="font-weight:700;margin-top:4px;">2026&ndash;27</div>
    </div>
  </div>
</div>

<!-- ==================== FRONT PAGE 2: EVALUATION SHEET ==================== -->
<div class="front-page" style="padding-top:18mm;">
  <h1 style="text-align:center;font-size:16pt;margin-bottom:8px;">Evaluation Sheet</h1>
  <p style="text-align:center;color:#475569;font-size:10pt;margin-bottom:20px;">
    Parallel Computing (BCS702) &mdash; Continuous Comprehensive Assessment 1 (CCA 1)
  </p>
  <table class="eval">
    <colgroup>
      <col style="width:14%;"/>
      <col style="width:14%;"/>
      <col style="width:12%;"/>
      <col style="width:12%;"/>
      <col style="width:11%;"/>
      <col style="width:11%;"/>
      <col style="width:11%;"/>
      <col style="width:7.5%;"/>
      <col style="width:7.5%;"/>
    </colgroup>
    <thead>
      <tr>
        <th>Name</th>
        <th>USN</th>
        <th>Understanding of Concepts<br/>(4 M)</th>
        <th>Problem-Solving Approach<br/>(4 M)</th>
        <th>Algorithm Explanation<br/>(4 M)</th>
        <th>Self-Learning Reflection<br/>(4 M)</th>
        <th>Presentation &amp; Clarity<br/>(4 M)</th>
        <th>Total<br/>(20 M)</th>
        <th>CCA 1<br/>(10 M)</th>
      </tr>
    </thead>
    <tbody>
      <tr style="height:64px;">
        <td><strong>Biswajit Thakur</strong></td>
        <td style="font-family:Consolas,monospace;font-size:8.9pt;"><strong>1BY23CS043</strong></td>
        <td></td><td></td><td></td><td></td><td></td><td></td><td></td>
      </tr>
    </tbody>
  </table>

  <div style="margin-top:34px;border:1px solid #cbd5e1;border-radius:6px;padding:16px 20px;font-size:10pt;">
    <div style="font-weight:700;margin-bottom:10px;color:#1e3a8a;">Project Summary &amp; Demonstration Record</div>
    <p style="margin-bottom:5px;"><strong>Topic:</strong> Bio-Informatics &mdash; Parallel DNA Sequence Alignment (Smith-Waterman Algorithm)</p>
    <p style="margin-bottom:5px;"><strong>Hardware Verified:</strong> NVIDIA GeForce RTX 3050 Laptop GPU (16 SMs, sm_86, 4.00 GB VRAM, CUDA 12.9)</p>
    <p style="margin-bottom:0;"><strong>Live Demo:</strong> Self-contained interactive web dashboard (<code>demo_server.py</code> + <code>demo_app.html</code>) &amp; standalone CUDA C++ source (<code>smith_waterman_cuda.cu</code>)</p>
  </div>

  <div style="display:flex;justify-content:space-between;margin-top:90px;padding:0 16px;font-size:10.5pt;">
    <div style="text-align:center;">
      <div style="border-top:1px solid #334155;width:180px;padding-top:6px;">Student Signature</div>
      <div class="small">Biswajit Thakur (1BY23CS043)</div>
    </div>
    <div style="text-align:center;">
      <div style="border-top:1px solid #334155;width:180px;padding-top:6px;">Faculty Evaluator</div>
      <div class="small">Dr. Mohammed Khurram J</div>
    </div>
  </div>
</div>

<!-- ==================== FRONT PAGE 3: TABLE OF CONTENTS ==================== -->
<div class="front-page" style="padding-top:14mm;">
  <h1 style="font-size:16pt;border-bottom:2px solid #1e3a8a;padding-bottom:6px;">TABLE OF CONTENTS</h1>
  <table class="toc">
    <thead>
      <tr>
        <th>Sl. No.</th>
        <th>Contents</th>
        <th>Page No.</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>1</td><td>Problem Statement</td><td>{toc_pages[0]}</td></tr>
      <tr><td>2</td><td>Objectives</td><td>{toc_pages[1]}</td></tr>
      <tr><td>3</td><td>Brief Methodology / Approach</td><td>{toc_pages[2]}</td></tr>
      <tr><td>4</td><td>CUDA-Based Implementation</td><td>{toc_pages[3]}</td></tr>
      <tr><td>5</td><td>Algorithm Explanation</td><td>{toc_pages[4]}</td></tr>
      <tr><td>6</td><td>Output / Results &amp; Correctness Verification</td><td>{toc_pages[5]}</td></tr>
      <tr><td>7</td><td>Performance Comparison &amp; Hardware Benchmarks</td><td>{toc_pages[6]}</td></tr>
      <tr><td>8</td><td>Brief Self-Learning / Reflection</td><td>{toc_pages[7]}</td></tr>
      <tr><td>9</td><td>Conclusion</td><td>{toc_pages[8]}</td></tr>
      <tr><td>10</td><td>References</td><td>{toc_pages[9]}</td></tr>
    </tbody>
  </table>

  <h2 class="sub" style="margin-top:26px;">List of Figures</h2>
  <ul style="font-size:10pt;line-height:1.7;">
    <li><strong>Figure 1:</strong> Two-level CUDA parallel pipeline for Smith-Waterman database screening</li>
    <li><strong>Figure 2:</strong> Verified 9&times;8 DP matrix showing active wavefront <em>k</em> = 10, dependency arrows, and traceback</li>
    <li><strong>Figure 3:</strong> Active threads per anti-diagonal wavefront (ramp-up, plateau, and ramp-down profile)</li>
    <li><strong>Figure 4:</strong> Per-block memory footprint: full <em>O</em>(<em>m</em>&middot;<em>n</em>) matrix vs. three rolling buffers <em>O</em>(<em>m</em>)</li>
    <li><strong>Figure 5:</strong> Measured NVIDIA RTX 3050 throughput (Kernel-Only vs. End-to-End GCUPS)</li>
    <li><strong>Figure 6:</strong> End-to-end execution breakdown: PCIe transfers (H2D/D2H) vs. GPU kernel compute</li>
  </ul>
</div>

<!-- ==================== BODY SECTION 1: PROBLEM STATEMENT ==================== -->
<h1 class="sec top">1. Problem Statement</h1>
<p>
  Deoxyribonucleic acid (DNA) sequences are encoded as strings over the four-letter alphabet
  <code>{{A, C, T, G}}</code> representing Adenine, Cytosine, Thymine, and Guanine. In modern bioinformatics—such as
  viral genome identification, metagenomic read mapping, and protein-coding region discovery—scientists frequently
  search a massive reference database of known DNA strands to locate the <strong>best matching local section</strong>
  of a newly sequenced short DNA sample, even when substitutions, insertions, or deletions (mutations) are present
  <span class="cite">[1]</span>.
</p>

<h2 class="sub">1.1 The Problem</h2>
<p>
  Consider comparing one short query DNA strand <em>Q</em> against a database containing <em>N</em> known strands
  <em>T<sub>0</sub>, T<sub>1</sub>, &hellip;, T<sub>N&minus;1</sub></em>:
</p>
<table>
  <thead>
    <tr><th>Input</th><th>Representation</th><th>Typical Scale</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Query Sample (<em>Q</em>)</strong></td><td>Short DNA string over <code>{{A, C, T, G}}</code></td><td>64 to 512 base pairs (<em>m</em>)</td></tr>
    <tr><td><strong>Reference Database (<em>T</em>)</strong></td><td>Array of <em>N</em> DNA strands, each of length <em>n</em></td><td>10<sup>5</sup> to 10<sup>7</sup>+ strands (128&ndash;1024 bp)</td></tr>
  </tbody>
</table>
<p>
  The exact optimal local alignment algorithm is <strong>Smith-Waterman</strong> <span class="cite">[1]</span>, a dynamic
  programming (DP) method that fills an (<em>m</em>+1)&times;(<em>n</em>+1) scoring grid <em>H</em> for every comparison.
  For a database of <em>N</em> = 1,000,000 strands with <em>m</em> = 64 and <em>n</em> = 128, the total number of DP cell
  updates is <strong>8.192 billion</strong> (<em>O</em>(<em>N</em>&middot;<em>m</em>&middot;<em>n</em>)). A sequential CPU
  implementation loops through the database one strand at a time, turning database screening into a severe bottleneck.
</p>

<h2 class="sub">1.2 Why This Is a Parallel Computing Problem</h2>
<p>
  Smith-Waterman database screening exhibits <strong>two natural levels of parallelism</strong> that map cleanly to the
  CUDA GPU execution model <span class="cite">[2], [3]</span>:
</p>
<div class="callout">
  <strong>To design, implement, and benchmark a CUDA-based parallel Smith-Waterman aligner in which:</strong>
  (1) each <strong>thread block</strong> compares the query sample against one specific DNA strand from the database
  independently (<em>inter-sequence parallelism</em>), and (2) <strong>threads within each block</strong> collaborate
  along <strong>anti-diagonals (wavefronts)</strong> to fill the scoring grid in parallel while respecting cell data
  dependencies (<em>intra-sequence parallelism</em>).
</div>

<h2 class="sub">1.3 Key Parallelization Challenges &amp; Assumptions</h2>
<ul>
  <li><strong>Data dependencies (RAW hazards):</strong> Cell <em>H</em>[<em>i</em>][<em>j</em>] depends on its top-left
    <code>(i&minus;1, j&minus;1)</code>, top <code>(i&minus;1, j)</code>, and left <code>(i, j&minus;1)</code> neighbors,
    preventing naive row-by-row parallelization.</li>
  <li><strong>On-chip memory limits:</strong> Storing full <code>m&times;n</code> matrices per block exhausts fast
    shared memory (48 KB default per block on Ampere GPUs) and destroys occupancy.</li>
  <li><strong>Synchronization overhead:</strong> Threads in a block must synchronize between consecutive anti-diagonals
    without introducing race conditions when rolling buffers are reused.</li>
  <li><strong>Warp underutilization at corners:</strong> Early and late anti-diagonals contain fewer than 32 cells,
    leaving warp lanes temporarily idle.</li>
  <li><strong>Assumptions:</strong> Linear gap penalty (match <code>+3</code>, mismatch <code>&minus;3</code>, gap
    <code>&minus;2</code>); score-only screening phase on GPU (full traceback can be run selectively on top-<em>k</em> hits);
    sequences stored as 1-byte ASCII characters <code>{{A, C, T, G}}</code> fitting within GPU global memory.</li>
</ul>

<!-- ==================== SECTION 2: OBJECTIVES ==================== -->
<h1 class="sec">2. Objectives</h1>
<ol>
  <li>To formulate the Smith-Waterman local DNA sequence alignment algorithm mathematically and verify it on a worked
    textbook example with optimal traceback.</li>
  <li>To analyze the sequential CPU baseline complexity <em>O</em>(<em>N</em>&middot;<em>m</em>&middot;<em>n</em>) and
    identify the Read-After-Write (RAW) hazards that prevent naive row-wise parallelization.</li>
  <li>To transform the DP grid traversal into an <strong>anti-diagonal wavefront</strong> sweep (<em>k</em> = <em>i</em> + <em>j</em>)
    so that all cells on the same diagonal execute concurrently inside a thread block.</li>
  <li>To optimize per-block memory from <em>O</em>(<em>m</em>&middot;<em>n</em>) down to <em>O</em>(<em>m</em>) using
    <strong>three rolling buffers in CUDA shared memory</strong>, cached query storage, and register pointer rotation.</li>
  <li>To implement both a standalone CUDA C++ program (<code>smith_waterman_cuda.cu</code>) and a live GPU runner
    (<code>smith_waterman_gpu_cupy.py</code>) using CuPy + NVRTC for real execution on an RTX 3050 Laptop GPU.</li>
  <li>To rigorously verify GPU correctness against the sequential CPU reference across edge cases, randomized pairs, and
    large database batches with zero mismatches.</li>
  <li>To benchmark real GPU kernel time, PCIe transfer overhead (H2D/D2H), throughput in <strong>GCUPS</strong>, and speedup
    up to <strong>1,000,000 DNA strands</strong>, and present findings via a live interactive examiner dashboard.</li>
</ol>

<!-- ==================== SECTION 3: METHODOLOGY ==================== -->
<h1 class="sec pb top">3. Brief Methodology / Approach</h1>
<p>
  Our architecture implements a clean two-level parallel pipeline (Figure 1). Instead of forcing threads to compete over a
  single matrix or spilling large DP tables to global memory, each thread block owns exactly one strand comparison and
  sweeps the DP matrix diagonally inside high-bandwidth on-chip shared memory <span class="cite">[3], [4]</span>.
</p>

<div class="fig" style="margin:4px 0 5px;">
  {build_pipeline_svg().replace('width="100%"', 'width="64%"')}
  <div class="fig-cap">Figure 1: Two-level CUDA parallel pipeline mapping N database strands to N thread blocks and diagonal wavefronts inside each block.</div>
</div>

<h2 class="sub">3.1 Step-by-Step Execution Flow</h2>
<ol>
  <li><strong>Data Preparation (Host):</strong> Generate or accept query DNA sequence <em>Q</em> (length <em>m</em>) and
    a contiguous database buffer of <em>N</em> strands (<code>N &times; n</code> bytes) for coalesced storage.</li>
  <li><strong>Host-to-Device Transfer (H2D):</strong> Allocate GPU buffers and transfer <code>d_query</code> and
    <code>d_db</code> over PCIe while recording CUDA start event <code>ev_s</code>.</li>
  <li><strong>Shared-Memory Initialization:</strong> Inside each block, threads cooperatively load <code>d_query</code>
    into <code>s_query</code> and zero-initialize three rolling arrays: <code>prev2</code>, <code>prev1</code>, and
    <code>curr</code> (each of length <code>m + 1</code>).</li>
  <li><strong>Anti-Diagonal Wavefront Sweep:</strong> Loop <code>k = 2</code> to <code>m + n</code>. All active threads
    independently evaluate their assigned cells <code>(i, k&minus;i)</code>, track their personal <code>thread_max</code>
    in a register, synchronize once with <code>__syncthreads()</code>, and locally rotate the three buffer pointers.</li>
  <li><strong>Block-Level Max Reduction:</strong> After all diagonals complete, perform a binary-tree max reduction in
    shared memory (<code>block_max[]</code>) so thread 0 writes the single best alignment score to <code>d_scores[blockIdx.x]</code>.</li>
  <li><strong>D2H Transfer &amp; Verification:</strong> Copy <code>d_scores</code> back to the host, record CUDA event
    timings (<code>H2D</code>, <code>Kernel</code>, <code>D2H</code>, <code>Total</code>), and cross-check scores against
    the sequential CPU reference.</li>
</ol>

<h2 class="sub">3.2 Key Design Decisions</h2>
<table style="font-size:8.0pt;margin:2px 0 4px;">
  <thead>
    <tr><th style="width:24%;padding:2.5px 5px;">Design Aspect</th><th style="width:30%;padding:2.5px 5px;">Choice</th><th style="padding:2.5px 5px;">Technical Rationale</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Grid Mapping</strong></td><td>1 thread block per DB strand</td><td>Database comparisons are completely independent; no cross-block synchronization is needed.</td></tr>
    <tr><td><strong>Block Mapping</strong></td><td>1 thread per cell on anti-diagonal <em>k</em> (strided loop)</td><td>Eliminates RAW hazards while supporting queries longer than <code>blockDim.x</code>.</td></tr>
    <tr><td><strong>DP Storage</strong></td><td>3 rolling arrays in <code>__shared__</code> memory</td><td>Reduces memory per block from <em>O</em>(<em>m</em>&middot;<em>n</em>) to <em>O</em>(<em>m</em>) with zero global-memory DP traffic.</td></tr>
    <tr><td><strong>Buffer Rotation</strong></td><td>Local pointer swap after barrier</td><td>Zero memory-copy overhead between anti-diagonal iterations.</td></tr>
    <tr><td><strong>Barrier Placement</strong></td><td>Single <code>__syncthreads()</code> per diagonal</td><td>Step <em>k</em> only reads <code>prev1/prev2</code> and writes <code>curr</code>, so one barrier suffices.</td></tr>
    <tr><td><strong>Max Tracking</strong></td><td>Register + binary-tree reduction</td><td>Avoids atomic contention from calling <code>atomicMax</code> on every DP cell.</td></tr>
    <tr><td><strong>Boundary Handling</strong></td><td>Explicit <code>(i&gt;1)</code> / <code>(j&gt;1)</code> guards</td><td>Prevents reading stale values from reused buffer slots without calling <code>memset</code>.</td></tr>
  </tbody>
</table>

<div style="page-break-inside:avoid;">
  <h2 class="sub" style="margin:6px 0 3px;">3.3 Experimental Hardware &amp; Software Specification</h2>
  <p style="margin-bottom:4px;">
    Unlike emulation-only studies, every GPU result reported in Sections 6 and 7 was measured directly on real CUDA hardware
    using <strong>CuPy 14.3 + NVRTC</strong> (runtime compilation of the exact CUDA C++ kernel onto <code>sm_86</code>,
    since standalone <code>nvcc</code> / Visual Studio Build Tools were not installed locally):
  </p>
  <table style="font-size:8.0pt;margin:2px 0 0;">
    <thead>
      <tr><th style="width:24%;padding:2.5px 5px;">Component</th><th style="padding:2.5px 5px;">Specification</th></tr>
    </thead>
    <tbody>
      <tr><td><strong>CPU (Baseline Host)</strong></td><td>AMD Ryzen 5 5600H with Radeon Graphics (6 physical cores / 12 logical threads)</td></tr>
      <tr><td><strong>System Memory</strong></td><td>22.9 GB usable RAM (24 GB installed)</td></tr>
      <tr><td><strong>GPU (CUDA Device)</strong></td><td>NVIDIA GeForce RTX 3050 Laptop GPU &mdash; <strong>16 SMs</strong>, 4.00 GB VRAM, Compute Capability <code>sm_86</code> (Ampere)</td></tr>
      <tr><td><strong>Driver &amp; CUDA Stack</strong></td><td>NVIDIA Driver 610.88 &middot; CUDA Runtime 12.9 &middot; <code>nvidia-cuda-nvrtc-cu12</code> 12.9.86</td></tr>
      <tr><td><strong>OS &amp; Libraries</strong></td><td>Windows 11 &middot; Python 3.11.9 &middot; CuPy 14.3.0 &middot; NumPy 2.4.6</td></tr>
    </tbody>
  </table>
</div>

<!-- ==================== SECTION 4: IMPLEMENTATION ==================== -->
<h1 class="sec pb top">4. CUDA-Based Implementation</h1>
<p>
  The complete CUDA C++ implementation resides in <code>smith_waterman_cuda.cu</code>. Table 3 summarizes how every
  CUDA programming abstraction maps onto the bioinformatics problem <span class="cite">[2], [5]</span>.
</p>
<table>
  <thead>
    <tr><th style="width:24%;">CUDA Concept</th><th>Role in Smith-Waterman Aligner</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Grid (<code>gridDim.x</code>)</strong></td><td>Set to <code>num_strands</code> (<em>N</em>); block <code>bid = blockIdx.x</code> processes strand <em>T<sub>bid</sub></em>.</td></tr>
    <tr><td><strong>Block (<code>blockDim.x</code>)</strong></td><td>Power-of-two threads (64, 128, or 256) collaborating across each anti-diagonal wavefront.</td></tr>
    <tr><td><strong>Shared Memory</strong></td><td>Stores 3 rolling anti-diagonals (<code>prev2, prev1, curr</code>), <code>block_max</code>, and cached <code>s_query</code>.</td></tr>
    <tr><td><strong>Global Memory</strong></td><td>Holds <code>d_query</code>, contiguous database <code>d_db</code> (<code>N&times;n</code> bytes), and output <code>d_scores[N]</code>.</td></tr>
    <tr><td><strong>Barrier (<code>__syncthreads</code>)</strong></td><td>One barrier per diagonal step and during the binary-tree max reduction.</td></tr>
    <tr><td><strong>Timing (<code>cudaEvent_t</code>)</strong></td><td>Records <code>H2D</code>, <code>Kernel</code>, <code>D2H</code>, and <code>Total</code> elapsed GPU times cleanly in one pass.</td></tr>
  </tbody>
</table>

<h2 class="sub">4.1 Device Kernel: <code>smith_waterman_wavefront_kernel</code></h2>
<div class="code-block" style="font-size:4.9pt;line-height:1.10;padding:4px 7px;">{kernel_code}</div>

<h2 class="sub pb" style="margin-top:0;">4.2 Host Driver Code (<code>main</code>) with Timing &amp; Verification</h2>
<div class="code-block" style="font-size:4.75pt;line-height:1.08;padding:4px 7px;">{host_code}</div>
<p class="small">
  <strong>Compilation:</strong> On RTX 3050 (Ampere): <code>nvcc -O3 -arch=sm_86 smith_waterman_cuda.cu -o sw_cuda</code>.
  On Google Colab T4: <code>nvcc -O3 -arch=sm_75 smith_waterman_cuda.cu -o sw_cuda</code>.
  On this workstation (without MSVC/<code>nvcc</code>), <code>smith_waterman_gpu_cupy.py</code> compiles the identical kernel via NVRTC.
</p>

<!-- ==================== SECTION 5: ALGORITHM EXPLANATION ==================== -->
<h1 class="sec pb top">5. Algorithm Explanation</h1>

<h2 class="sub">5.1 Mathematical Formulation</h2>
<p>
  Given query <em>Q</em> of length <em>m</em> and target strand <em>T</em> of length <em>n</em>, we use linear scoring
  parameters: match reward <code>s_match = +3</code>, mismatch penalty <code>s_mismatch = &minus;3</code>, and gap penalty
  <code>g = &minus;2</code>. Boundaries are initialized to zero (<code>H[i][0] = H[0][j] = 0</code>), and each interior cell
  for <code>1 &le; i &le; m</code>, <code>1 &le; j &le; n</code> obeys <span class="cite">[1]</span>:
</p>
<div class="math">
  <em>H</em>[<em>i</em>][<em>j</em>] = max(&nbsp; 0,&nbsp;&nbsp;
  <em>H</em>[<em>i&minus;1</em>][<em>j&minus;1</em>] + <em>s</em>(<em>Q</em>[<em>i&minus;1</em>], <em>T</em>[<em>j&minus;1</em>]),&nbsp;&nbsp;
  <em>H</em>[<em>i&minus;1</em>][<em>j</em>] + <em>g</em>,&nbsp;&nbsp;
  <em>H</em>[<em>i</em>][<em>j&minus;1</em>] + <em>g</em> &nbsp;)
</div>
<p>
  Clamping negative values to <code>0</code> differentiates Smith-Waterman (<strong>local</strong> alignment) from
  Needleman-Wunsch (global end-to-end alignment), allowing an optimal matching region to start and end anywhere inside
  the sequences.
</p>

<h2 class="sub">5.2 Sequential CPU vs. Parallel CUDA Wavefront Pseudocode</h2>
<div class="two-col">
  <div class="code-block" style="font-size:7.6pt;"><strong>SEQUENTIAL CPU BASELINE</strong>
for s in 0 .. N-1:
  H[0..m][0..n] = 0
  best = 0
  for i in 1 .. m:
    for j in 1 .. n:
      sub  = (Q[i-1]==T_s[j-1]) ? +3 : -3
      diag = H[i-1][j-1] + sub
      up   = H[i-1][j] - 2
      left = H[i][j-1] - 2
      H[i][j] = max(0, diag, up, left)
      best = max(best, H[i][j])
  scores[s] = best</div>
  <div class="code-block" style="font-size:7.6pt;"><strong>PARALLEL CUDA WAVEFRONT (1 BLOCK / STRAND)</strong>
bid = blockIdx.x; tid = threadIdx.x
load Q into shared s_query; zero prev2, prev1, curr
__syncthreads(); tmax = 0
for k in 2 .. m + n:               // anti-diagonal
  i_s = max(1, k-n); i_e = min(m, k-1)
  for i = i_s + tid; i &lt;= i_e; i += blockDim.x:
    j = k - i; sub = (s_query[i-1]==T_bid[j-1]) ? +3:-3
    val = max(0, prev2[i-1]+sub, prev1[i-1]-2, prev1[i]-2)
    curr[i] = val; tmax = max(tmax, val)
  __syncthreads(); rotate(prev2, prev1, curr)
scores[bid] = block_reduce_max(tmax)</div>
</div>

<h2 class="sub">5.3 Worked Example &amp; Anti-Diagonal Dependency Proof</h2>
<p>
  Consider the classic bioinformatics example <code>Q = GGTTGACTA</code> (<em>m</em> = 9) vs.
  <code>T = TGTTACGG</code> (<em>n</em> = 8) with scoring <code>(+3, &minus;3, &minus;2)</code>. Figure 2 shows the exact DP
  table verified by both our Python reference and the RTX 3050 CUDA kernel.
</p>
<div class="fig">
  {build_worked_dp_svg()}
  <div class="fig-cap">Figure 2: Verified 9&times;8 Smith-Waterman DP matrix. Blue highlights anti-diagonal k = 10 computed concurrently; arrows show the three predecessors of cell (6, 4) lying strictly on k&minus;2 (purple) and k&minus;1 (amber). Green marks the optimal traceback path.</div>
</div>
<p>
  <strong>Optimal Local Alignment Result:</strong> Maximum score is <strong>13</strong> at cell <code>(7, 6)</code>. Tracing
  back stops at zero-score cell <code>(1, 1)</code>, yielding aligned substring <code>GTTGAC</code> vs. <code>GTT-AC</code>
  (one gap inserted in target between <code>(4, 4)</code> and <code>(5, 4)</code>).
</p>

<h2 class="sub">5.4 Why the Parallel Wavefront Is Correct</h2>
<ul>
  <li><strong>Zero RAW hazards within a diagonal:</strong> For any cell <code>(i, j)</code> on diagonal <code>k = i + j</code>,
    its diagonal predecessor <code>(i&minus;1, j&minus;1)</code> lies on <code>k &minus; 2</code> (in <code>prev2[i&minus;1]</code>),
    while up <code>(i&minus;1, j)</code> and left <code>(i, j&minus;1)</code> lie on <code>k &minus; 1</code> (in
    <code>prev1[i&minus;1]</code> and <code>prev1[i]</code>).</li>
  <li><strong>Single-barrier safety:</strong> During iteration <code>k</code>, threads only <em>read</em> from
    <code>prev2/prev1</code> and <em>write</em> to <code>curr</code>. One <code>__syncthreads()</code> before rotating pointers
    ensures every thread completes its reads/writes before buffer roles change for step <code>k + 1</code>.</li>
  <li><strong>No stale buffer leakage:</strong> Explicit boundary checks (<code>i &gt; 1</code>, <code>j &gt; 1</code>)
    guarantee boundary transitions never consume leftover values from three iterations prior.</li>
</ul>

<h2 class="sub">5.5 Work-Span Complexity &amp; GPU Memory Footprint</h2>
<table>
  <thead>
    <tr><th>Algorithm</th><th>Total Work</th><th>Parallel Span (Depth)</th><th>Memory / Alignment</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Sequential CPU (full grid)</strong></td><td><em>O</em>(<em>N</em>&middot;<em>m</em>&middot;<em>n</em>)</td><td><em>O</em>(<em>N</em>&middot;<em>m</em>&middot;<em>n</em>)</td><td><em>O</em>(<em>m</em>&middot;<em>n</em>)</td></tr>
    <tr><td><strong>Sequential CPU (rolling rows)</strong></td><td><em>O</em>(<em>N</em>&middot;<em>m</em>&middot;<em>n</em>)</td><td><em>O</em>(<em>N</em>&middot;<em>m</em>&middot;<em>n</em>)</td><td><em>O</em>(<em>n</em>)</td></tr>
    <tr><td><strong>CUDA Wavefront Kernel</strong></td><td><em>O</em>(<em>N</em>&middot;<em>m</em>&middot;<em>n</em>)</td><td><strong><em>O</em>(<em>m</em> + <em>n</em>)</strong> (across <em>N</em> blocks)</td><td><strong><em>O</em>(<em>m</em>)</strong> in shared memory</td></tr>
  </tbody>
</table>
<p>
  Dynamic shared memory required per block is <code>(3(m + 1) + blockDim.x) &times; 4 + m</code> bytes: only
  <strong>1,100 B</strong> (<em>m</em>=64, <em>B</em>=64), <strong>2,188 B</strong> (<em>m</em>=128, <em>B</em>=128), and
  <strong>4,364 B</strong> (<em>m</em>=256, <em>B</em>=256)—well below the 48 KB per-block limit on Ampere GPUs, allowing high
  resident block occupancy per SM <span class="cite">[2], [5]</span>.
</p>

<!-- ==================== SECTION 6: OUTPUT / RESULTS ==================== -->
<h1 class="sec pb top">6. Output / Results &amp; Correctness Verification</h1>

<h2 class="sub">6.1 GPU vs. CPU Correctness Verification</h2>
<p>
  Before trusting any performance measurement, the compiled RTX 3050 CUDA kernel was verified against the exact sequential
  CPU reference (<code>smith_waterman_gpu_cupy.py</code>) across three independent test tiers:
</p>
<table>
  <thead>
    <tr><th>Verification Suite</th><th>Test Cases</th><th>CPU Score / Result</th><th>GPU Score / Result</th><th>Mismatches</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Worked Textbook Example</strong> (<code>GGTTGACTA</code> vs <code>TGTTACGG</code>)</td><td>1 pair</td><td><code>13</code></td><td><code>13</code></td><td><strong>0 / 1</strong></td></tr>
    <tr><td><strong>Edge &amp; Random Pairwise Suite</strong> (7 edge + 250 random)</td><td>257 pairs</td><td>Exact reference</td><td>Exact match</td><td><strong>0 / 257</strong></td></tr>
    <tr><td><strong>Batch Database Screening</strong> (all 5 configs, Tab 2 demo)</td><td>500 strands</td><td>Exact reference</td><td>Exact match</td><td><strong>0 / 500</strong></td></tr>
    <tr><td><strong>Live Examiner API Check</strong> (incl. planted mutated match)</td><td>60 strands/run</td><td>Exact reference</td><td>Top-1 hit located</td><td><strong>0 / 60</strong></td></tr>
  </tbody>
</table>

<h2 class="sub">6.2 Anti-Diagonal Parallelism Profile (Corner Underutilization)</h2>
<p>
  Figure 3 plots the exact number of active parallel cells across diagonals <code>k = 2 .. 17</code> for the worked example
  (<em>m</em> = 9, <em>n</em> = 8). Seventy-two total DP cells collapse into just <strong>16 parallel wavefront steps</strong>
  (average 4.5 active threads/step), while exposing the classic ramp-up and ramp-down triangle at matrix corners.
</p>
<div class="fig">
  {build_wavefront_util_svg()}
  <div class="fig-cap">Figure 3: Active threads per anti-diagonal wavefront for Q (m=9) vs. T (n=8). Full parallelism peaks at min(m, n) = 8 on k = 9 and k = 10.</div>
</div>

<h2 class="sub pb" style="margin-top:0;">6.3 Shared-Memory Savings: Full Matrix vs. Rolling Buffers</h2>
<p>
  Because the GPU kernel keeps only three rolling anti-diagonals plus the query string on-chip, per-block memory shrinks
  dramatically as sequence length grows (Figure 4):
</p>
<div class="fig">
  {build_memory_compare_svg()}
  <div class="fig-cap">Figure 4: Per-block memory reduction achieved by three rolling anti-diagonal buffers compared to a full 32-bit DP matrix (up to 99.2% reduction at 256&times;512).</div>
</div>
<p>
  At <code>m = 256, n = 512</code>, a full 32-bit scoring matrix requires <strong>512 KB</strong>—more than 10&times; the
  default 48 KB shared-memory limit per block! Rolling buffers reduce this to <strong>4.3 KB</strong>, fitting comfortably
  on-chip for high multi-block occupancy across all 16 SMs.
</p>
<table>
  <thead>
    <tr><th>Configuration (<em>m&times;n</em>, Block <em>B</em>)</th><th class="num">Full DP Matrix (KB)</th><th class="num">Rolling Shared Mem (Bytes)</th><th class="num">Memory Saved</th><th class="num">Fits 48 KB Limit?</th></tr>
  </thead>
  <tbody>
    <tr><td class="mono">64&times;128, B=64</td><td class="num">32.0 KB</td><td class="num">1,100 B (1.1 KB)</td><td class="num">96.6%</td><td class="num"><strong>Yes</strong></td></tr>
    <tr><td class="mono">128&times;256, B=128</td><td class="num">128.0 KB</td><td class="num">2,188 B (2.1 KB)</td><td class="num">98.3%</td><td class="num"><strong>Yes</strong></td></tr>
    <tr><td class="mono">256&times;512, B=256</td><td class="num">512.0 KB</td><td class="num">4,364 B (4.3 KB)</td><td class="num">99.2%</td><td class="num"><strong>Yes</strong></td></tr>
    <tr><td class="mono">1024&times;1024, B=256</td><td class="num">4,096.0 KB</td><td class="num">14,348 B (14.0 KB)</td><td class="num">99.7%</td><td class="num"><strong>Yes</strong></td></tr>
  </tbody>
</table>

<!-- ==================== SECTION 7: PERFORMANCE COMPARISON ==================== -->
<h1 class="sec pb top">7. Performance Comparison &amp; Hardware Benchmarks</h1>
<p>
  All GPU measurements below were recorded on the <strong>NVIDIA GeForce RTX 3050 Laptop GPU</strong> (16 SMs, <code>sm_86</code>,
  CUDA 12.9) using the <strong>median of 5 steady-state CUDA-event-timed passes</strong>, capturing <code>H2D</code>,
  <code>Kernel</code>, <code>D2H</code>, and <code>Total</code> inside the same pass (raw output saved in
  <code>benchmark_results.json</code>). Throughput uses the standard bioinformatics metric:
  <code>GCUPS = (N &times; m &times; n) / (T_sec &times; 10<sup>9</sup>)</code> <span class="cite">[4]</span>.
</p>

<table style="font-size:8.4pt;margin:5px 0 6px;">
  <thead>
    <tr>
      <th>Config (<em>m&times;n</em>, <em>N</em>, <em>B</em>)</th>
      <th class="num">H2D<br/>(ms)</th>
      <th class="num">Kernel<br/>(ms)</th>
      <th class="num">D2H<br/>(ms)</th>
      <th class="num">Total<br/>(ms)</th>
      <th class="num">GPU GCUPS<br/>(Kern / Total)</th>
      <th class="num">Est. Python CPU</th>
      <th class="num">Speedup vs. PyCPU<br/>(Kern / Total)</th>
    </tr>
  </thead>
  <tbody>
    {bench_rows_html}
  </tbody>
</table>

<div class="fig" style="margin:2px 0 4px;">
  {build_gcups_svg().replace('width="100%"', 'width="58%"')}
  <div class="fig-cap">Figure 5: Measured RTX 3050 throughput (GCUPS). Peak performance reaches 50.14 GCUPS kernel-only (45.55 GCUPS end-to-end) at 128&times;256, N=100,000.</div>
</div>

<div class="fig" style="margin:2px 0 4px;">
  {build_breakdown_svg().replace('width="100%"', 'width="60%"')}
  <div class="fig-cap">Figure 6: End-to-end GPU runtime breakdown. Kernel compute dominates 85&ndash;96% of total execution time, confirming the problem is compute-bound at scale.</div>
</div>

<h2 class="sub" style="margin:5px 0 2px;">7.1 Key Performance Observations</h2>
<ul style="font-size:8.7pt;line-height:1.26;margin:2px 0 4px 18px;">
  <li><strong>One million DNA strands in 0.226 seconds:</strong> Scanning <code>1,000,000</code> 128-bp strands against a
    64-bp query (<strong>8.192 billion DP cell updates</strong>) completed in <strong>226.40 ms end-to-end</strong>
    (195.10 ms kernel-only)—compared to an estimated <strong>2,556.4 s (~42.6 minutes)</strong> on single-core Python.</li>
  <li><strong>Peak throughput &amp; SM saturation:</strong> Increasing <code>N</code> from 50,000 to 100,000 at
    <code>128&times;256</code> lifted throughput from <strong>36.37 to 50.14 GCUPS</strong> (+37.9%) as the 16 SMs stayed
    more evenly saturated across waves of blocks.</li>
  <li><strong>PCIe overhead stays small at scale:</strong> On <code>128&times;256, N=100,000</code>, kernel compute accounts
    for <strong>90.9%</strong> (65.36 / 71.93 ms) while H2D+D2H transfers consume only <strong>9.1%</strong> (6.56 ms).
    On <code>1,000,000</code> strands, compute is <strong>86.2%</strong> of total runtime.</li>
  <li><strong>Fairness caveat (apples-to-apples note):</strong> The <strong>8,391&times;&ndash;15,880&times;</strong> speedups
    above compare against a <em>single-core interpreted Python CPU baseline</em> (3.03&ndash;3.20 MCUPS). For a strict
    comparison against optimized <strong>C++ (<code>-O3</code>)</strong> CPU code, throughput should be compared directly in
    <strong>GCUPS</strong>; the standalone <code>smith_waterman_cuda.cu</code> harness includes a built-in C++ CPU baseline
    for that exact comparison once compiled with <code>nvcc</code>.</li>
</ul>

<h2 class="sub" style="margin:5px 0 2px;">7.2 Approach Comparison Summary</h2>
<table style="font-size:8.2pt;margin:2px 0 0;">
  <thead>
    <tr><th>Approach</th><th>Total Work</th><th>Parallelism</th><th>Evidence in This Report</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Sequential Python CPU</strong></td><td><em>O</em>(<em>N</em>&middot;<em>m</em>&middot;<em>n</em>)</td><td>None (1 core)</td><td>Measured (3.03&ndash;3.20 MCUPS)</td></tr>
    <tr><td><strong>Standalone C++ (<code>-O3</code>)</strong></td><td><em>O</em>(<em>N</em>&middot;<em>m</em>&middot;<em>n</em>)</td><td>1 core (SIMD possible)</td><td>Source provided (<code>smith_waterman_cuda.cu</code>)</td></tr>
    <tr><td><strong>CUDA Wavefront GPU</strong></td><td><em>O</em>(<em>N</em>&middot;<em>m</em>&middot;<em>n</em>)</td><td><em>N</em> blocks &times; anti-diagonal threads</td><td><strong>Measured on RTX 3050 (up to 50.14 GCUPS)</strong></td></tr>
  </tbody>
</table>

<!-- ==================== SECTION 8: SELF-LEARNING / REFLECTION ==================== -->
<h1 class="sec pb top" style="margin-bottom:5px;">8. Brief Self-Learning / Reflection</h1>
<p style="margin-bottom:4px;font-size:9.1pt;line-height:1.28;">
  Building, verifying, and actually executing this Smith-Waterman aligner on a real NVIDIA GPU taught me several practical
  lessons that go well beyond textbook parallel-computing theory:
</p>
<ul>
  <li><strong>Data dependencies dictate the parallel decomposition:</strong> Initially, parallelizing rows of the DP table
    seemed natural, but inspecting the recurrence revealed the horizontal RAW hazard. Reformulating the problem along
    anti-diagonals (<code>k = i + j</code>) unlocked parallel execution cleanly with only one barrier per step.</li>
  <li><strong>Memory hierarchy matters as much as raw compute:</strong> Replacing an <em>O</em>(<em>m</em>&middot;<em>n</em>)
    matrix with three rolling shared-memory buffers cut memory by 98&ndash;99% and kept the entire working set inside fast
    on-chip SRAM instead of slow global DRAM.</li>
  <li><strong>Subtle bugs hide in rolling-buffer reuse:</strong> Without explicit boundary guards (<code>i &gt; 1</code>,
    <code>j &gt; 1</code>), reused slots silently carried stale values from three diagonals earlier. Automated verification
    against a simple reference implementation (257 pairwise + 500 batch checks) immediately gave high confidence.</li>
  <li><strong>Real hardware exposes power &amp; warm-up effects:</strong> During initial runs on the laptop RTX 3050, idle
    <code>P8</code> power-saving clocks briefly caused cold kernel launches to run noticeably slower than warmed steady-state
    passes. Warming the GPU and measuring <code>H2D</code>, <code>Kernel</code>, and <code>D2H</code> inside one event-timed
    pass produced physically consistent, reproducible benchmarks.</li>
  <li><strong>Be honest about baselines:</strong> Comparing a CUDA kernel against interpreted Python exaggerates speedup
    because of Python loop overhead. Reporting raw <strong>GCUPS</strong> and explicitly distinguishing Python vs. C++
    <code>-O3</code> baselines makes performance claims scientifically honest.</li>
</ul>

<h2 class="sub" style="margin:6px 0 3px;">8.1 Difficulties Encountered &amp; Interactive Examiner Demo</h2>
<p>
  The local workstation did not have Visual Studio Build Tools or the standalone <code>nvcc</code> compiler installed.
  Rather than stopping at a simulation, I configured <strong>CuPy 14.3 + NVRTC</strong> to runtime-compile the exact CUDA
  C++ wavefront kernel directly onto <code>sm_86</code>. To make the project engaging for demonstration, I also built a
  self-contained 3-tab live web dashboard (<code>demo_server.py</code> + <code>demo_app.html</code> at
  <code>http://localhost:8050</code>) featuring an editable wavefront visualizer, a live RTX 3050 database search (planting a
  mutated target DNA match and verifying 60 strands on CPU live), and interactive benchmark charts.
</p>

<h2 class="sub" style="margin:6px 0 3px;">8.2 Future Improvements</h2>
<ul>
  <li><strong>2-bit DNA compression:</strong> Encoding <code>{{A,C,T,G}}</code> in 2 bits instead of 8-bit ASCII packs
    16 bases per <code>uint32_t</code>, cutting H2D and global memory bandwidth by <strong>4&times;</strong>.</li>
  <li><strong>Tiled / striped wavefront execution:</strong> Computing small tiles or vectors per thread (as in CUDASW++
    <span class="cite">[4]</span>) amortizes <code>__syncthreads()</code> overhead and mitigates corner underutilization.</li>
  <li><strong>CUDA streams for transfer overlap:</strong> Splitting multi-million-strand databases into chunks across
    multiple streams overlaps PCIe H2D copies with kernel execution using pinned host memory.</li>
  <li><strong>Two-stage traceback:</strong> Keeping GPU screening score-only and running full traceback (with affine gap
    penalties) only on the top-<em>k</em> candidate hits.</li>
</ul>

<!-- ==================== SECTION 9: CONCLUSION ==================== -->
<h1 class="sec" style="margin:7px 0 4px;">9. Conclusion</h1>
<p>
  This report presented the design, CUDA implementation, correctness verification, and live GPU benchmarking of the
  <strong>Smith-Waterman local DNA sequence alignment algorithm</strong> using a two-level parallel mapping: one thread
  block per database strand and intra-block threads collaborating along anti-diagonal wavefronts.
</p>
<p>
  By storing only three rolling anti-diagonal buffers and the cached query in shared memory, per-block storage dropped from
  <em>O</em>(<em>m</em>&middot;<em>n</em>) to <em>O</em>(<em>m</em>) (up to <strong>99.2% reduction</strong> at
  <code>256&times;512</code>). Executed directly on an <strong>NVIDIA GeForce RTX 3050 Laptop GPU</strong> (16 SMs,
  <code>sm_86</code>), the kernel achieved <strong>0 mismatches</strong> across 257 pairwise and 500 batch CPU checks,
  reached a peak throughput of <strong>50.14 GCUPS</strong> (45.55 GCUPS end-to-end), and scanned
  <strong>1,000,000 DNA strands</strong> (8.192 billion cell updates) in <strong>226.4 ms</strong>. Together with the
  standalone CUDA C++ source and live interactive examiner demo, this work demonstrates how matching algorithm structure
  to the GPU memory hierarchy delivers massive, verifiable acceleration for bioinformatics workloads.
</p>

<!-- ==================== SECTION 10: REFERENCES ==================== -->
<h1 class="sec" style="margin:7px 0 3px;">10. References</h1>
<ul style="list-style:none;margin:0;font-size:8.6pt;line-height:1.28;">
  <li style="padding-left:22px;text-indent:-22px;margin-bottom:2.5px;"><strong>[1]</strong> T. F. Smith and M. S. Waterman, &ldquo;Identification of Common Molecular Subsequences,&rdquo;
    <em>Journal of Molecular Biology</em>, vol. 147, no. 1, pp. 195&ndash;197, 1981.</li>
  <li style="padding-left:22px;text-indent:-22px;margin-bottom:2.5px;"><strong>[2]</strong> NVIDIA Corporation, <em>CUDA C++ Programming Guide</em> (Shared Memory, Synchronization, and
    Warp Execution Models), NVIDIA Developer Documentation.</li>
  <li style="padding-left:22px;text-indent:-22px;margin-bottom:2.5px;"><strong>[3]</strong> Y. Liu, D. L. Maskell, and B. Schmidt, &ldquo;CUDASW++: Optimizing Smith-Waterman Sequence
    Database Searches for CUDA-Enabled Graphics Processing Units,&rdquo; <em>BMC Research Notes</em>, vol. 2, no. 73, 2009.</li>
  <li style="padding-left:22px;text-indent:-22px;margin-bottom:2.5px;"><strong>[4]</strong> Y. Liu, A. Wirawan, and B. Schmidt, &ldquo;CUDASW++ 3.0: Accelerating Smith-Waterman Protein
    Database Search by Coupling CPU and GPU SIMD Instructions,&rdquo; <em>BMC Bioinformatics</em>, vol. 14, no. 117, 2013.</li>
  <li style="padding-left:22px;text-indent:-22px;margin-bottom:2.5px;"><strong>[5]</strong> J. Sanders and E. Kandrot, <em>CUDA by Example: An Introduction to General-Purpose GPU
    Programming</em>, Addison-Wesley, 2010.</li>
</ul>

</body>
</html>'''


def compile_pdf(html_path, pdf_path):
    chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    if not os.path.exists(chrome):
        chrome = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        f"file:///{html_path.replace(os.sep, '/')}",
    ]
    subprocess.run(cmd, check=True)


def main():
    html_path = os.path.join(BASE_DIR, "Smith_Waterman_CUDA_CCA1_Report.html")
    pdf_path = os.path.join(BASE_DIR, "Smith_Waterman_CUDA_CCA1_Report.pdf")

    # Shrink Figure 5 & 6 slightly so entire Section 7 fits cleanly!
    toc = ["4", "4", "5", "6", "8", "10", "12", "13", "13", "13"]
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(render_html(toc))

    compile_pdf(html_path, pdf_path)
    print(f"Generated: {pdf_path} ({os.path.getsize(pdf_path):,} bytes)")


if __name__ == "__main__":
    main()
