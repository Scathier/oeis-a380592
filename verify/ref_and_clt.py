"""
Independent reference checker and saddle-point / Local-CLT asymptotic estimator
for OEIS A380592:
  a(n) = sum_{s=2(n-1)}^{3(n-1)} [x_1^s ... x_n^s] prod_{1<=i<j<=n} (x_i^3 + x_i x_j + x_j^3)^2.

Method 1 (Independent exact small-n solver):
  Compute the single-round-robin polynomial G_n(x) = prod_{1<=i<j<=n} (x_i^3 + x_i x_j + x_j^3)
  storing only canonical (sorted) score tuples u = (u_1 <= ... <= u_n) with their coefficient c_n(u).
  Since G_n is symmetric under S_n, for any s:
    a_s(n) = [x_1^s ... x_n^s] G_n(x)^2
           = sum_{u in Z^n} c_n(u) c_n(s*1 - u)
           = sum_{sorted u} mult(u) * c_n(u) * c_n(sort(s*1 - u)),
  where mult(u) = n! / prod_k (m_k!).
  We also compute b(n) = sum_t c_n((t,...,t)) and verify the exact parity invariant
  a(n) == b(n) (mod 2) and a_s(n) == 0 (mod 2) for odd s.

Method 2 (Exact saddle-point + Local CLT approximation for n=1..12):
  Compute the exact 1D saddle point r(s) along the diagonal x_1=...=x_n=r and
  the exact Hessian of log G_n(x)^2 at x = r*1 to get an accurate asymptotic estimate
  of a_s(n) and a(n) for n=1..12, plus Edgeworth-corrected predictions.
"""

from collections import Counter, defaultdict
from itertools import combinations_with_replacement
from math import comb, exp, factorial, log, pi, sqrt
import time

KNOWN_OEIS = {
    1: 1,
    2: 3,
    3: 27,
    4: 1083,
    5: 296081,
    6: 696779523,
    7: 16503494334993,
    8: 3439079361325736243,
}

CLAIMED_METE = {
    9: 6939097800033895442470737,
    10: 121040215950296718995771508111153,
}


def tuple_mult(u: tuple[int, ...]) -> int:
    n = len(u)
    res = factorial(n)
    i = 0
    while i < n:
        j = i + 1
        while j < n and u[j] == u[i]:
            j += 1
        if j - i > 1:
            res //= factorial(j - i)
        i = j
    return res


def expand_one_team(dp_prev: dict[tuple[int, ...], int], k: int) -> dict[tuple[int, ...], int]:
    """
    Given canonical coefficients c_{k-1}(u) for k-1 teams, compute canonical
    coefficients c_k(v) for k teams by adding team k playing against teams 1..k-1.
    Uses multiset grouping over runs of equal scores in u to avoid redundant work!
    """
    # Precompute multinomial splits of a run of length m into (w, d, l):
    # w = team k loses to old team (+3 to old, +0 to new)
    # d = draw (+1 to old, +1 to new)
    # l = team k wins against old team (+0 to old, +3 to new)
    run_transitions = {}
    for m in range(1, k):
        trans = []
        for w in range(m + 1):
            for d in range(m - w + 1):
                l = m - w - d
                ways = factorial(m) // (factorial(w) * factorial(d) * factorial(l))
                # Delta applied to this run: w entries get +3, d entries get +1, l entries get +0
                # New team gets 3*l + d
                trans.append((w, d, l, ways, 3 * l + d))
        run_transitions[m] = trans

    dp_next: dict[tuple[int, ...], int] = defaultdict(int)

    for u, coeff in dp_prev.items():
        # Compress u into (val, count) runs
        runs = []
        i = 0
        m_tot = len(u)
        while i < m_tot:
            j = i + 1
            while j < m_tot and u[j] == u[i]:
                j += 1
            runs.append((u[i], j - i))
            i = j

        # Recursively combine transitions across runs
        # State: (new_team_score, accumulated_ways, list_of_scores)
        states = [(0, coeff, [])]
        for val, cnt in runs:
            new_states = []
            trans = run_transitions[cnt]
            for ns, ways_acc, scores in states:
                for w, d, l, ways, add_new in trans:
                    s2 = scores + [val] * l + [val + 1] * d + [val + 3] * w
                    new_states.append((ns + add_new, ways_acc * ways, s2))
            states = new_states

        for ns, ways_acc, scores in states:
            scores.append(ns)
            scores.sort()
            dp_next[tuple(scores)] += ways_acc

    return dp_next


def compute_exact_small_n(max_n: int = 7):
    print(f"=== Independent Exact Reference Solver (Single-Round-Robin DP Squaring) n=1..{max_n} ===")
    dp = {(0,): 1}
    results = {}

    for n in range(1, max_n + 1):
        t0 = time.perf_counter()
        if n > 1:
            dp = expand_one_team(dp, n)

        # dp[u] stores sum over all permutations of u of c_n(u) = mult(u) * c_n(u).
        # Verify exact divisibility and recover c_n(u) = dp[u] // mult(u).
        c_n = {}
        mults = {}
        for u, tot_u in dp.items():
            m = tuple_mult(u)
            assert tot_u % m == 0, f"Symmetry check failed for u={u}: {tot_u} not divisible by {m}"
            c_n[u] = tot_u // m
            mults[u] = m

        # Compute a_s(n) for s = 2(n-1)..3(n-1)
        a_by_s = {}
        for s in range(2 * (n - 1), 3 * (n - 1) + 1):
            total_s = 0
            for u, cu in c_n.items():
                # Complement sorted tuple: (s - u_{n-1}, ..., s - u_0)
                if u[-1] > s:
                    continue
                comp = tuple(s - x for x in reversed(u))
                c_comp = c_n.get(comp)
                if c_comp:
                    total_s += mults[u] * cu * c_comp
            a_by_s[s] = total_s

        a_n = sum(a_by_s.values())

        # Compute single-round-robin equal-score count b(n)
        b_n = 0
        for t in range(n - 1, (3 * (n - 1)) // 2 + 1):
            b_n += c_n.get((t,) * n, 0)

        dt = time.perf_counter() - t0
        oeis_ok = (a_n == KNOWN_OEIS[n])
        parity_ok = (a_n % 2 == b_n % 2)
        odd_s_even_ok = all(val % 2 == 0 for s, val in a_by_s.items() if s % 2 == 1)
        endpoint_lo_ok = (a_by_s[2 * (n - 1)] == 1)

        print(
            f"n={n}: states={len(dp):7d}  time={dt:6.3f}s  "
            f"a(n)={a_n}  OEIS_OK={oeis_ok}  b(n)={b_n}  "
            f"parity_OK={parity_ok}  odd_s_even={odd_s_even_ok}  a_min=1:{endpoint_lo_ok}"
        )
        print(f"      a_s(n): {a_by_s}")
        assert oeis_ok, f"Mismatch for n={n}: got {a_n}, expected {KNOWN_OEIS[n]}"
        assert parity_ok, f"Parity invariant failed for n={n}"
        assert odd_s_even_ok, f"Odd-s parity invariant failed for n={n}"
        assert endpoint_lo_ok, f"Endpoint a_{{2(n-1)}}(n) != 1 for n={n}"
        results[n] = (a_n, a_by_s, b_n)

    return results


def saddle_point_estimate(n: int) -> tuple[float, dict[int, float]]:
    """
    Exact multivariate saddle-point approximation for
      a_s(n) = [x_1^s ... x_n^s] prod_{1<=i<j<=n} (x_i^3 + x_i x_j + x_j^3)^2.

    At the symmetric saddle point x_1 = ... = x_n = r > 0:
      F(x) = sum_{i<j} 2 * log(x_i^3 + x_i x_j + x_j^3) - s * sum_i log(x_i).
    In log-coordinates u_i = log(x_i), letting r = e^u:
      f(r) = 2 * C(n,2) * log(2 r^3 + r^2) - n * s * log(r)
           = n(n-1) * log(2 r^3 + r^2) - n * s * log(r).
    Stationarity df/du = 0:
      r * f'(r) = n(n-1) * (6 r^3 + 2 r^2) / (2 r^3 + r^2) - n * s = 0
      => (n-1) * (6r + 2) / (2r + 1) = s
      => (6(n-1) - 2s) r = s - 2(n-1)
      => r = (s - 2(n-1)) / (2 * (3(n-1) - s))!

    What a gorgeous closed-form saddle point!
    Let p_win = 2r / (2r + 1) = (s - 2(n-1)) / (n-1), so p_draw = 1 / (2r + 1) = (3(n-1) - s) / (n-1).
    Notice under the tilted measure (each match has prob p_win/2 for (3,0), p_win/2 for (0,3),
    p_draw for (1,1)):
      Let q = p_win = 1 - p_draw.
      For one match (Z_i, Z_j):
        E[Z_i] = 3*(q/2) + 1*(1-q) = 1 + q/2 = s / (2(n-1))  (exact mean!)
        E[Z_i^2] = 9*(q/2) + 1*(1-q) = 1 + 7q/2
        Var(Z_i) = (1 + 7q/2) - (1 + q/2)^2 = 5q/2 - q^2/4
        E[Z_i Z_j] = 1 - q
        Cov(Z_i, Z_j) = (1 - q) - (1 + q/2)^2 = -2q - q^2/4
      Summing over 2(n-1) matches for Var(X_i) and 2 matches for Cov(X_i, X_j):
        H_ii = 2(n-1) * (5q/2 - q^2/4) = (n-1) * q * (5 - q/2)
        H_ij = 2 * (-2q - q^2/4) = -q * (4 + q/2)
      Eigenvalues of Hessian H (in u-coordinates):
        lam_1 = H_ii + (n-1)*H_ij = (n-1) * q * (1 - q)
        lam_perp = H_ii - H_ij = q * (5n - 1 - (n-2)*q/2)
      Check: Var(Z_i + Z_j) = q(1-q), total sum variance = n(n-1) q(1-q) = n * lam_1! Exact!
    """
    est_by_s = {}
    total = 0.0
    for s in range(2 * (n - 1), 3 * (n - 1) + 1):
        if s == 2 * (n - 1):
            est = 1.0
        elif s == 3 * (n - 1):
            # Exact saddle point for regular double tournaments [x_1^{n-1}...x_n^{n-1}] prod (x_i+x_j)^2:
            # r = 1, each factor is 2^2 = 4, total = 4^{C(n,2)} = 2^{n(n-1)}.
            # Here Z_i + Z_j = 2 is deterministic (rank n-1 hyperplane)!
            # Each match has (1,0) or (0,1) with prob 1/2: Var(Z_i) = 1/4, Cov(Z_i,Z_j) = -1/4.
            # For 2 matches per pair: H_ii = (n-1)/2, H_ij = -1/2 => lam_perp = n/2 (mult n-1), lam_1 = 0.
            # On the hyperplane sum x_i = n(n-1), lattice covolume is sqrt(n), so:
            # density = sqrt(n) / (2*pi)^{(n-1)/2} / (n/2)^{(n-1)/2} = sqrt(n) / (pi*n)^{(n-1)/2}.
            est = (2.0 ** (n * (n - 1))) * sqrt(n) / ((pi * n) ** ((n - 1) / 2.0))
        else:
            q = (s - 2 * (n - 1)) / float(n - 1)
            r = q / (2.0 * (1.0 - q))
            log_val = n * (n - 1) * log(2.0 * r**3 + r**2) - n * s * log(r)
            lam_1 = (n - 1) * q * (1.0 - q)
            lam_perp = q * (5.0 * n - 1.0 - 0.5 * (n - 2) * q)
            log_det = log(lam_1) + (n - 1) * log(lam_perp)
            log_est = log_val - 0.5 * n * log(2.0 * pi) - 0.5 * log_det
            est = exp(log_est)
        est_by_s[s] = est
        total += est
    return total, est_by_s


def local_clt_simple(n: int) -> float:
    """Naive Local CLT around mean mu = 8/3 (n-1) with discrete sum over s."""
    M = n * (n - 1)
    mu = 8.0 * (n - 1) / 3.0
    lam_1 = 2.0 * (n - 1) / 9.0
    lam_perp = (28.0 * n - 2.0) / 9.0
    log_pref = M * log(3.0) - 0.5 * n * log(2.0 * pi) - 0.5 * (log(lam_1) + (n - 1) * log(lam_perp))
    s_sum = 0.0
    for s in range(2 * (n - 1), 3 * (n - 1) + 1):
        s_sum += exp(-0.5 * n * (s - mu) ** 2 / lam_1)
    return exp(log_pref) * s_sum


def main():
    exact = compute_exact_small_n(max_n=7)
    print("\n=== Saddle-Point & Local-CLT Sanity Bounds (n=2..12) ===")
    print(f"{'n':>2} | {'Saddle est':>18} | {'Exact / Claimed':>34} | {'Ratio (ex/sad)':>14} | {'Simple CLT ratio':>16}")
    print("-" * 96)
    ratios = []
    for n in range(2, 13):
        sad, sad_by_s = saddle_point_estimate(n)
        clt = local_clt_simple(n)
        val = KNOWN_OEIS.get(n, CLAIMED_METE.get(n))
        if val is not None:
            r_sad = val / sad
            r_clt = val / clt
            tag = "OEIS" if n in KNOWN_OEIS else "Mete"
            print(f"{n:2d} | {sad:18.6e} | {val:34d} ({tag}) | {r_sad:14.8f} | {r_clt:16.8f}")
            if n >= 4:
                ratios.append((n, r_sad))
        else:
            print(f"{n:2d} | {sad:18.6e} | {'(to be computed)':>34}        | {'':>14} | {'':>16}")

    # Extrapolate ratio r(n) = 1 + c1/n + c2/n^2 using n=6,7,8 (exact OEIS)
    # Solve linear system for (c0, c1, c2) or (c1, c2) with c0=1:
    # Let's check both: 1 + c1/n + c2/n^2 fitted to n=7,8
    r7 = KNOWN_OEIS[7] / saddle_point_estimate(7)[0]
    r8 = KNOWN_OEIS[8] / saddle_point_estimate(8)[0]
    # (r - 1) * n = c1 + c2/n
    y7 = (r7 - 1.0) * 7
    y8 = (r8 - 1.0) * 8
    c2 = (y7 - y8) / (1.0 / 7 - 1.0 / 8)
    c1 = y8 - c2 / 8.0
    print(f"\nEdgeworth fit from n=7,8 (r(n) ~ 1 + c1/n + c2/n^2): c1={c1:.6f}, c2={c2:.6f}")
    for n in [6, 7, 8, 9, 10, 11, 12]:
        sad, _ = saddle_point_estimate(n)
        r_pred = 1.0 + c1 / n + c2 / (n * n)
        pred = sad * r_pred
        val = KNOWN_OEIS.get(n, CLAIMED_METE.get(n))
        if val is not None:
            rel_err = (val - pred) / pred
            print(f"  n={n:2d}: pred={pred:.8e}  actual={val:.8e}  rel_err={rel_err:+.6e}")
        else:
            lo = pred * 0.99
            hi = pred * 1.01
            print(f"  n={n:2d}: pred={pred:.8e}  (1% sanity band: [{lo:.6e}, {hi:.6e}])  bits~{log(pred, 2):.2f}")

    # Also print bit-length bounds 3^{n(n-1)} vs actual/predicted bit-lengths
    print("\n=== Bit-Length Bounds for CRT Planning ===")
    for n in [9, 10, 11, 12]:
        M = n * (n - 1)
        upper_bits = M * log(3, 2)
        sad, _ = saddle_point_estimate(n)
        r_pred = 1.0 + c1 / n + c2 / (n * n)
        pred = sad * r_pred
        pred_bits = log(pred, 2)
        print(f"  n={n:2d}: M={M:3d}  3^M bits={upper_bits:6.2f}  pred a(n) bits={pred_bits:6.2f}  pred digits={int(log(pred, 10))+1}")


if __name__ == "__main__":
    main()
