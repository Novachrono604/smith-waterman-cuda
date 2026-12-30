"""Smith-Waterman DNA Sequence Alignment: CPU Reference, Wavefront Verification & Benchmark."""

import random
import time

MATCH = 3
MISMATCH = -3
GAP = -2


def smith_waterman_cpu(query: str, target: str, match=MATCH, mismatch=MISMATCH, gap=GAP):
    """Standard row-by-row sequential Smith-Waterman with traceback."""
    m, n = len(query), len(target)
    H = [[0] * (n + 1) for _ in range(m + 1)]
    max_score = 0
    max_pos = (0, 0)

    for i in range(1, m + 1):
        qi = query[i - 1]
        for j in range(1, n + 1):
            sub = match if qi == target[j - 1] else mismatch
            diag = H[i - 1][j - 1] + sub
            up = H[i - 1][j] + gap
            left = H[i][j - 1] + gap
            val = max(0, diag, up, left)
            H[i][j] = val
            if val > max_score:
                max_score = val
                max_pos = (i, j)

    # Traceback
    aligned_q, aligned_t = [], []
    i, j = max_pos
    path = [(i, j)]
    while i > 0 and j > 0 and H[i][j] > 0:
        score = H[i][j]
        sub = match if query[i - 1] == target[j - 1] else mismatch
        if score == H[i - 1][j - 1] + sub:
            aligned_q.append(query[i - 1])
            aligned_t.append(target[j - 1])
            i -= 1
            j -= 1
        elif score == H[i - 1][j] + gap:
            aligned_q.append(query[i - 1])
            aligned_t.append("-")
            i -= 1
        else:
            aligned_q.append("-")
            aligned_t.append(target[j - 1])
            j -= 1
        path.append((i, j))

    path.reverse()
    return max_score, max_pos, H, "".join(reversed(aligned_q)), "".join(reversed(aligned_t)), path


def smith_waterman_wavefront_sim(query: str, target: str, match=MATCH, mismatch=MISMATCH, gap=GAP):
    """Simulates the CUDA anti-diagonal wavefront kernel using 3 rolling 1D buffers."""
    m, n = len(query), len(target)
    max_len = min(m, n) + 1
    # 3 rolling buffers indexed by anti-diagonal k = i + j
    prev2 = [0] * (m + 1)
    prev1 = [0] * (m + 1)
    curr = [0] * (m + 1)
    max_score = 0

    for k in range(2, m + n + 1):
        i_start = max(1, k - n)
        i_end = min(m, k - 1)
        # In CUDA, each i in [i_start, i_end] executes concurrently on a thread
        for i in range(i_start, i_end + 1):
            j = k - i
            sub = match if query[i - 1] == target[j - 1] else mismatch
            diag = prev2[i - 1] + sub      # (i-1, j-1) lies on anti-diagonal k-2
            up = prev1[i - 1] + gap        # (i-1, j)   lies on anti-diagonal k-1
            left = prev1[i] + gap          # (i, j-1)   lies on anti-diagonal k-1
            val = max(0, diag, up, left)
            curr[i] = val
            if val > max_score:
                max_score = val
        prev2, prev1, curr = prev1, curr, [0] * (m + 1)

    return max_score


def score_only_cpu(query: str, target: str, match=MATCH, mismatch=MISMATCH, gap=GAP):
    """Fast CPU score-only sequential loop (no traceback matrix retention)."""
    m, n = len(query), len(target)
    prev = [0] * (n + 1)
    curr = [0] * (n + 1)
    max_score = 0
    for i in range(1, m + 1):
        qi = query[i - 1]
        curr[0] = 0
        for j in range(1, n + 1):
            sub = match if qi == target[j - 1] else mismatch
            val = prev[j - 1] + sub
            up = prev[j] + gap
            left = curr[j - 1] + gap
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


def print_matrix(query: str, target: str, H):
    header = "      -  " + "  ".join(f"{c:>2}" for c in target)
    print(header)
    for idx, row in enumerate(H):
        label = "-" if idx == 0 else query[idx - 1]
        print(f"  {label:>2} " + "  ".join(f"{v:>2}" for v in row))


def main():
    # 1. Worked textbook example
    query = "GGTTGACTA"
    target = "TGTTACGG"
    score, pos, H, aq, at, path = smith_waterman_cpu(query, target)
    wf_score = smith_waterman_wavefront_sim(query, target)

    print("=== WORKED EXAMPLE ===")
    print(f"Query (m={len(query)}):  {query}")
    print(f"Target (n={len(target)}): {target}")
    print(f"Scoring: match=+{MATCH}, mismatch={MISMATCH}, gap={GAP}")
    print("\nDP Scoring Matrix H:")
    print_matrix(query, target, H)
    print(f"\nMax Score: {score} at cell (i={pos[0]}, j={pos[1]})")
    print(f"Wavefront Score: {wf_score} ({'MATCH' if score == wf_score else 'MISMATCH'})")
    print(f"Aligned Query:  {aq}")
    mid = "".join("|" if a == b else (" " if a == "-" or b == "-" else ".") for a, b in zip(aq, at))
    print(f"                {mid}")
    print(f"Aligned Target: {at}")
    print(f"Traceback Path: {path}")

    # 2. Correctness verification across random + edge cases
    rng = random.Random(42)
    bases = "ACGT"
    cases = [
        ("A", "A"),
        ("A", "C"),
        ("AAAA", "TTTT"),
        ("ACGTACGT", "ACGTACGT"),
        ("ACGT", "G"),
        ("G", "ACGT"),
        ("ACGTACGTACGT", "TGCATGCA"),
    ]
    for _ in range(250):
        m = rng.randint(1, 40)
        n = rng.randint(1, 60)
        q = "".join(rng.choices(bases, k=m))
        t = "".join(rng.choices(bases, k=n))
        cases.append((q, t))

    mismatches = 0
    for q, t in cases:
        s_ref = score_only_cpu(q, t)
        s_wf = smith_waterman_wavefront_sim(q, t)
        if s_ref != s_wf:
            mismatches += 1
            print(f"FAIL: q={q}, t={t}, ref={s_ref}, wf={s_wf}")

    print(f"\n=== CORRECTNESS VERIFICATION ===")
    print(f"Total test cases: {len(cases)} (7 edge cases + 250 random DNA pairs)")
    print(f"Wavefront vs Sequential mismatches: {mismatches}/{len(cases)}")

    # 3. Measured Python CPU baseline timing
    print("\n=== MEASURED PYTHON CPU BASELINE (Single-Core Sequential) ===")
    for m, n, db_size in [(64, 128, 250), (64, 128, 500), (64, 256, 500)]:
        q = "".join(rng.choices(bases, k=m))
        db = ["".join(rng.choices(bases, k=n)) for _ in range(db_size)]
        t0 = time.perf_counter()
        best = max(score_only_cpu(q, s) for s in db)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_cells = m * n * db_size
        mcups = (total_cells / (elapsed_ms / 1000.0)) / 1e6
        proj_1m_s = (elapsed_ms / 1000.0) * (1_000_000 / db_size)
        print(
            f"m={m}, n={n}, N={db_size}: time={elapsed_ms:.2f} ms | "
            f"cells={total_cells:,} | throughput={mcups:.2f} MCUPS | "
            f"best={best} | projected 1M strands={proj_1m_s:.1f} s"
        )


if __name__ == "__main__":
    main()

