# OEIS A380592 — Exact Computation through $n = 12$

High-performance exact computation and independent verification of [**OEIS A380592**](https://oeis.org/A380592), extending the sequence to $n = 11$ and $n = 12$ and independently confirming the previously claimed values for $n = 9$ and $n = 10$.

## Problem Statement

$a(n)$ is the number of ways a double round-robin soccer league with $n$ teams (each pair plays twice, home and away; $n(n-1)$ total matches; 3 points for a win, 1 for a draw, 0 for a loss) can end with **all $n$ teams tied on the exact same point total** $s$:

$$a(n) = \sum_{s = 2(n-1)}^{3(n-1)} [x_1^s \cdots x_n^s] \prod_{1 \le i < j \le n} (x_i^3 + x_i x_j + x_j^3)^2.$$

## Verified Exact Values ($n = 1 \dots 12$)

All runtimes measured on an AMD Ryzen 5 2600 (6 cores / 12 threads, 16 MB L3 cache) using OpenJDK 17.0.7 (`-Xmx512m`, peak working set $< 2\text{ MB}$).

| $n$ | $a(n)$ | Digits | Bits | Status | Solver Wall Time (12T) |
|---:|---|---:|---:|---|---:|
| 1 | `1` | 1 | 1 | OEIS exact | $<0.01\text{ s}$ |
| 2 | `3` | 1 | 2 | OEIS exact | $<0.01\text{ s}$ |
| 3 | `27` | 2 | 5 | OEIS exact | $<0.01\text{ s}$ |
| 4 | `1083` | 4 | 11 | OEIS exact | $0.02\text{ s}$ |
| 5 | `296081` | 6 | 19 | OEIS exact | $0.01\text{ s}$ |
| 6 | `696779523` | 9 | 30 | OEIS exact | $0.01\text{ s}$ |
| 7 | `16503494334993` | 14 | 44 | OEIS exact | $0.05\text{ s}$ |
| 8 | `3439079361325736243` | 19 | 62 | OEIS exact | $0.06\text{ s}$ |
| 9 | `6939097800033895442470737` | 25 | 83 | Confirmed (Polat 2026) | $0.47\text{ s}$ (4 primes) |
| 10 | `121040215950296718995771508111153` | 33 | 107 | Confirmed (Polat 2026) | $\sim 2.0\text{ s}$ (5 primes) |
| **11** | **`16892685077134956432626821285067206614729`** | **41** | **134** | **New term (verified)** | **$20.18\text{ s}$** (5 primes) |
| **12** | **`22118931088839191026886066750466929317175259380715`** | **50** | **164** | **New term (verified)** | **$276.65\text{ s}$** (6 primes) |

## Algorithm Summary

Full mathematical proofs and complexity analysis are in [`docs/design.md`](docs/design.md).

1. **Direct All-$s$ $(n-1)$-Variable Finite-Field DFT:** Setting $x_n = (x_1 \cdots x_{n-1})^{-1}$ on the $L$-th roots of unity $\omega \in \mathbb{F}_p^\times$ ($L \mid p - 1$) eliminates one full dimension and sums over all tied point totals $s$ simultaneously:
   $$S_L(n) \equiv \frac{1}{L^{n-1}} \sum_{\substack{(k_1,\dots,k_n) \in \mathbb{Z}_L^n \\ k_1 + \dots + k_n \equiv 0 \pmod L}} \prod_{1 \le i < j \le n} (\omega^{3 k_i} + \omega^{k_i + k_j} + \omega^{3 k_j})^2 \pmod p.$$
2. **Exact Aliasing Thresholds (Theorems 2 & 3):**
   - For all $L \ge 4n - 1$, $S_L(n) \equiv a(n) \pmod p$ with **zero aliasing**.
   - At $L = 4n - 2$, exactly $n$ aliasing tournaments occur (one team wins all $2(n-1)$ matches, all other matches are draws), giving $S_{4n-2}(n) \equiv a(n) + n \pmod p$ — used as a fast independent torus-order cross-check.
3. **Full $S_n$ Symmetry + Incremental $H$-Stack + Precomputed $T_3$ Table + Exact Pruning:**
   - Iterates over sorted multisets $0 \le k_0 \le \dots \le k_{n-1} < L$ with fused multinomial-product scalar `FW` ($n!$ speedup).
   - Recurses to depth $n - 3$, applying exact $O(1)$ sum-feasibility pruning at depth $n - 4$ (pruning $66.3\%$ of branches at $n=11$ and $69.3\%$ at $n=12$).
   - Evaluates the last 3 variables $(a, b, c)$ in branchless inner loops using a flattened 830 KB lookup table `T3[r2 * L + a][b]` (fitting inside L3 cache).
4. **Branchless Signed Montgomery Arithmetic + CRT:**
   - Uses JDK 17 `Math.multiplyHigh` (`imulq` intrinsic) for branchless, carry-free signed Montgomery multiplication (`Mod64`), achieving **1.93 Gops/s sustained** across 12 threads on Ryzen 5 2600.
   - Reconstructs exact values via CRT above the proven bound $a(n) \le 3^{n(n-1) - \lfloor n/2 \rfloor}$ (Theorem 4; and above the naive $3^{n(n-1)}$ bound for $n=10, 12$), plus **two extra verification primes** per $n$ (one at $L = 4n - 1$ and one at $L = 4n - 2$).

## Independent Verification Summary

Full audit details are in [`docs/verification_report.txt`](docs/verification_report.txt). Every term $a(9) \dots a(12)$ passed five independent checks:

1. **Exact Single-Round-Robin DP Squaring (`verify/ExactRefDP.java`):** Zero-DFT reference implementation verifying $a(1) \dots a(8)$ and per-$s$ counts $a_s(1) \dots a_s(8)$.
2. **Independent Python CRT & Checkpoint Audit (`verify/verify_checkpoints.py`):** Re-checks primality, $L \mid (p-1)$, primary CRT reconstruction, alternate-subset CRT reconstruction, and all extra verification primes across all 21 saved checkpoints in [`data/checkpoints/`](data/checkpoints/).
3. **Clean-Room Independent Verifier (`verify/IndependentVerifier.java`):** Separate codebase using 25-bit primes with IEEE-754 double Barrett reduction (no `Mod64` Montgomery code) on **different torus orders** $L = 4n - 2$ (subtracting $n$) and $L = 4n$ (zero-alias, unused by the solver) — exact match for every $n = 9, 10, 11, 12$.
4. **Exact Parity Invariant $a(n) \equiv b(n) \pmod 2$:** Independently computed exact single-round-robin equal-score counts $b(1) \dots b(12)$ ($b(9) = 831625425$, $b(10) = 1130198318353$, $b(11) = 3242514120174121$, $b(12) = 23045584620188220971$; all odd, matching $a(n) \bmod 2 = 1$).
5. **Multivariate Saddle-Point Asymptotic Curve (`verify/ref_and_clt.py`):** $a(n)/\text{saddle}(n)$ converges smoothly: $0.8914$ ($n=7$), $0.8221$ ($n=8$), $0.7971$ ($n=9$), $0.7901$ ($n=10$), $0.7876$ ($n=11$), $0.7872$ ($n=12$).

## Quick Start (Compile, Run, Verify)

**Requirements:** JDK 17+ (`javac`, `java`) and Python 3.10+ (standard library only).

### 1. Re-verify all 21 saved CRT checkpoints & invariants (Python, < 1 second)

```bash
python verify/audit_design.py
python verify/verify_checkpoints.py
```

### 2. Compile and run the main solver (Java 17+)

```bash
mkdir -p solver/bin
javac -d solver/bin solver/src/*.java

# Verify n=1..8 (exact OEIS match, fast57 vs gen62, L=4n-1 & L=4n-2)
java -cp solver/bin -Xmx512m A380592Solver --verify-small

# Reconstruct n=9..12 from saved checkpoints (or pass --force to recompute from scratch)
java -cp solver/bin -Xmx512m A380592Solver --solve 9
java -cp solver/bin -Xmx512m A380592Solver --solve 10
java -cp solver/bin -Xmx512m A380592Solver --solve 11
java -cp solver/bin -Xmx512m A380592Solver --solve 12

# Compute a single custom residue a(n) mod p at torus order L
java -cp solver/bin -Xmx512m A380592Solver --single 10 39 4611686018427386887 --p62
```

### 3. Compile and run the independent clean-room verifiers (Java 17+)

```bash
mkdir -p verify/bin
javac -d verify/bin verify/ExactRefDP.java verify/IndependentVerifier.java

# Exact zero-DFT DP check for n=1..8
java -cp verify/bin -Xmx1g ExactRefDP

# Clean-room 25-bit Barrett verifier self-test (b(1)..b(12) + a(2)..a(8))
java -cp verify/bin -Xmx512m IndependentVerifier selftest

# Clean-room check of a(11) at L=44 (unused by solver)
java -cp verify/bin -Xmx512m IndependentVerifier check 11 44 16892685077134956432626821285067206614729
```

## Repository Layout

```text
.
├── README.md
├── LICENSE
├── .gitignore
├── docs/
│   ├── design.md                  # Complete proofs (Theorems 1–4), complexity analysis, algorithm spec
│   ├── results.txt                # Exact values a(1)..a(12) and per-prime residues/timings
│   └── verification_report.txt    # Independent verification & audit report
├── solver/
│   └── src/
│       ├── A380592Solver.java     # Multi-threaded F_p DFT solver (fast57 & gen62 kernels, CRT, checkpoints)
│       ├── Mod64.java             # Branchless 62-bit signed Montgomery arithmetic (Math.multiplyHigh)
│       ├── Mod32.java             # 30-bit signed Montgomery arithmetic (benchmark comparison)
│       ├── Primes.java            # Deterministic 64-bit Miller-Rabin, smooth prime finder, primitive roots
│       ├── Crt.java               # Exact BigInteger CRT with extra verification-prime checking
│       ├── CombUtils.java         # Factorials, multinomials, prefix task decomposition
│       ├── Checkpoint.java        # Atomic per-(n, prime) checkpoint I/O
│       ├── KnownValues.java       # Known OEIS a(1)..a(8) & claimed a(9)..a(10) validation table
│       └── SelfTestBench.java     # Unit tests and 12-thread arithmetic micro-benchmarks
├── verify/
│   ├── IndependentVerifier.java   # Clean-room 25-bit double-Barrett verifier (L=4n-2, L=4n, single-RR b(n))
│   ├── ExactRefDP.java            # Zero-DFT single-round-robin DP squaring reference for n=1..8
│   ├── verify_checkpoints.py      # Independent Python CRT, checkpoint, parity, and saddle-point audit
│   ├── audit_design.py            # Independent prime & CRT upper-bound audit for docs/design.md
│   └── ref_and_clt.py             # Exact small-n reference & multivariate saddle-point asymptotics
├── proto/                         # Python algorithm exploration & prototype scripts
└── data/
    └── checkpoints/               # All 21 raw per-prime checkpoint files for n=9..12
```

## License

MIT — see [`LICENSE`](LICENSE).
