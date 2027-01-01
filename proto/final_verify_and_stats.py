import math
import time

KNOWN = {
    1: 1,
    2: 3,
    3: 27,
    4: 1083,
    5: 296081,
    6: 696779523,
    7: 16503494334993,
    8: 3439079361325736243,
    9: 6939097800033895442470737, # Mete's claim
    10: 121040215950296718995771508111153, # Mete's claim
}

def is_prime_mr(n):
    """Deterministic Miller-Rabin for 64-bit integers."""
    if n < 2: return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p: return True
        if n % p == 0: return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0: continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1: continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1: break
        else:
            return False
    return True

def find_62bit_primes(L, count, upper=(1 << 62) - 1):
    """Find largest 62-bit primes p <= upper with L | (p - 1)."""
    primes = []
    k = (upper - 1) // L
    while len(primes) < count:
        p = k * L + 1
        if is_prime_mr(p):
            primes.append(p)
        k -= 1
    return primes

def primitive_root_order_L(p, L):
    factors = []
    tmp = L
    d = 2
    while d * d <= tmp:
        if tmp % d == 0:
            factors.append(d)
            while tmp % d == 0:
                tmp //= d
        d += 1
    if tmp > 1:
        factors.append(tmp)
    exp = (p - 1) // L
    for g in range(2, 10000):
        w = pow(g, exp, p)
        if w == 1: continue
        if all(pow(w, L // q, p) != 1 for q in factors):
            return w
    raise ValueError

def compute_an_mod_p_T3_final(n, L, p):
    """
    Final optimized Direct All-s Symmetric DFT with:
    - H-stack maintained up to depth d = n - 3
    - Exact [x_lo, x_hi] pruning at depth d = n - 4
    - Precomputed T3[r2][a][b] with inv[2] baked in for b == c != a
    Returns S_L mod p (equals a(n) mod p if L >= 4n-1; equals (a(n) + n) mod p if L == 4n-2).
    """
    if n == 1:
        return 1 % p
    w = primitive_root_order_L(p, L)
    wp = [1] * L
    for i in range(1, L):
        wp[i] = (wp[i - 1] * w) % p

    table = [[0] * L for _ in range(L)]
    for i in range(L):
        w3i = wp[(3 * i) % L]
        for j in range(L):
            val = (w3i + wp[(i + j) % L] + wp[(3 * j) % L]) % p
            table[i][j] = (val * val) % p

    inv = [0] * (n + 1)
    for i in range(1, n + 1):
        inv[i] = pow(i, p - 2, p)
    inv2 = inv[2]
    fact_n = math.factorial(n) % p

    if n == 2:
        total = 0
        for k1 in range(L):
            k2 = (-k1) % L
            if k2 < k1: continue
            mult = 1 if k1 == k2 else 2
            total = (total + mult * table[k1][k2]) % p
        return (total * pow(L, p - 2, p)) % p

    if n == 3:
        total = 0
        for a in range(L):
            for b in range(a, L):
                c = (-a - b) % L
                if c < b: continue
                if a == b == c: mult = 1
                elif a == b or b == c: mult = 3
                else: mult = 6
                val = (table[a][b] * table[a][c] % p) * table[b][c] % p
                total = (total + mult * val) % p
        return (total * pow(pow(L, 2, p), p - 2, p)) % p

    # Precompute T3[r2][a][b] with inv2 baked in when b == c and b != a
    T3 = [[[0] * L for _ in range(L)] for _ in range(L)]
    for r2 in range(L):
        for a in range(L):
            ta = table[a]
            row = T3[r2][a]
            for b in range(L):
                c = (r2 - b) % L
                v = (ta[b] * ta[c] % p) * table[b][c] % p
                if b == c and b != a:
                    v = (v * inv2) % p
                row[b] = v

    H_stack = [[1] * L for _ in range(n - 2)]
    total = 0

    def dfs(depth, last_k, run_len, sum_k, F_cur, W_cur, x_lo=0, a_max=0):
        nonlocal total
        if depth == n - 3:
            H = H_stack[depth]
            r = (-sum_k) % L
            m = last_k
            for a in range(x_lo, a_max + 1):
                r2 = r - a
                if r2 < 0:
                    r2 += L
                # Check if any valid (b, c) with a <= b <= c < L exists
                c_eq = r2 - a
                if c_eq < 0:
                    c_eq += L
                has_eq = (c_eq >= a)
                hi1 = r2 // 2
                hasA = (a + 1 <= hi1)
                lo2 = (a + 1) if (a + 1) > (r2 + 1) else (r2 + 1)
                hi2 = (r2 + L) // 2
                hasB = (lo2 <= hi2)
                if not has_eq and not hasA and not hasB:
                    continue

                if a == m:
                    run_a = run_len + 1
                    W_a = (W_cur * inv[run_a]) % p
                else:
                    run_a = 1
                    W_a = W_cur
                F_a = (F_cur * H[a]) % p
                T_row = T3[r2][a]

                if has_eq:
                    if c_eq == a:
                        w_t = (W_a * inv[run_a + 1] % p) * inv[run_a + 2] % p
                    else:
                        w_t = (W_a * inv[run_a + 1]) % p
                    val = (H[a] * H[c_eq] % p) * T_row[a] % p
                    total = (total + (F_a * w_t % p) * val) % p

                acc = 0
                if hasA:
                    c = r2 - (a + 1)
                    for b in range(a + 1, hi1 + 1):
                        acc = (acc + (H[b] * H[c] % p) * T_row[b]) % p
                        c -= 1
                if hasB:
                    c = r2 + L - lo2
                    for b in range(lo2, hi2 + 1):
                        acc = (acc + (H[b] * H[c] % p) * T_row[b]) % p
                        c -= 1
                if acc:
                    total = (total + (F_a * W_a % p) * acc) % p
            return

        H_prev = H_stack[depth]
        H_next = H_stack[depth + 1]
        for k in range(last_k, L):
            new_sum = sum_k + k
            if new_sum >= L:
                new_sum -= L
            if depth == n - 4:
                r = (-new_sum) % L
                rem = (3 * k) % L
                diff = r - rem
                if diff < 0: diff += L
                s_min = 3 * k + diff
                if s_min > 3 * (L - 1):
                    continue
                rem_max = (3 * (L - 1)) % L
                d_max = rem_max - r
                if d_max < 0: d_max += L
                s_max = 3 * (L - 1) - d_max
                c_xlo = max(k, s_min - 2 * (L - 1))
                c_xhi = min(L - 1, s_max - 2 * k)
                c_amax = s_max // 3
            else:
                c_xlo = k
                c_xhi = L - 1
                c_amax = 0

            if depth == 0:
                new_run = 1
                new_W = fact_n
                new_F = 1
            else:
                if k == last_k:
                    new_run = run_len + 1
                    new_W = (W_cur * inv[new_run]) % p
                else:
                    new_run = 1
                    new_W = W_cur
                new_F = (F_cur * H_prev[k]) % p

            tk = table[k]
            for x in range(c_xlo, c_xhi + 1):
                H_next[x] = (H_prev[x] * tk[x]) % p

            dfs(depth + 1, k, new_run, new_sum, new_F, new_W, c_xlo, c_amax)

    dfs(0, 0, 0, 0, 1, fact_n)
    inv_Ln1 = pow(pow(L, n - 1, p), p - 2, p)
    return (total * inv_Ln1) % p

def analytic_stats(n, L):
    """Compute EXACT analytic op counts for T3 Direct DFT at (n, L) in O(n*L^2)."""
    # Count exact number of prefixes at each depth d ending at value k with sum mod L:
    # Actually at depth d = n - 3, number of prefixes ending at k is comb(k + d - 1, d - 1)
    # Wait: the distribution of sum mod L for fixed (d, k) is almost uniform,
    # let's compute the EXACT dp[d][k][sum_mod_L] in O(n * L^3) -> instant!
    # dp[k][s] = number of sorted tuples of length d ending at k with sum % L == s
    dp = [[0] * L for _ in range(L)]
    for k in range(L):
        dp[k][k % L] = 1
    
    h_muls_before = 0
    for d in range(1, n - 3):
        # At depth d-1 -> d, each prefix ending at k updates H_next[k..L-1] (length L - k)
        for k in range(L):
            cnt = sum(dp[k])
            h_muls_before += cnt * (L - k)
        # Transition to d + 1
        ndp = [[0] * L for _ in range(L)]
        # prefix sum over prev_k <= k
        for s in range(L):
            acc = 0
            for k in range(L):
                acc += dp[k][s]
                ndp[k][(s + k) % L] += acc
        dp = ndp
    
    # Now dp[k][s] is exact count of length-(n-3) prefixes ending at k with sum == s (mod L)
    # Wait: at depth n-4 -> n-3, we prune and update H_next[x_lo..x_hi]
    h_muls_last = 0
    kept_d3 = 0
    pruned_d3 = 0
    a_iters = 0
    inner_pts = 0
    eq_pts = 0
    for k in range(L):
        for s in range(L):
            cnt = dp[k][s]
            if cnt == 0: continue
            r = (-s) % L
            rem = (3 * k) % L
            diff = (r - rem) % L
            s_min = 3 * k + diff
            if s_min > 3 * (L - 1):
                pruned_d3 += cnt
                continue
            kept_d3 += cnt
            rem_max = (3 * (L - 1)) % L
            d_max = (rem_max - r) % L
            s_max = 3 * (L - 1) - d_max
            x_lo = max(k, s_min - 2 * (L - 1))
            x_hi = min(L - 1, s_max - 2 * k)
            h_muls_last += cnt * (x_hi - x_lo + 1)
            a_max = s_max // 3
            for a in range(x_lo, a_max + 1):
                r2 = (r - a) % L
                c_eq = (r2 - a) % L
                has_eq = (c_eq >= a)
                hi1 = r2 // 2
                nA = max(0, hi1 - a)
                lo2 = max(a + 1, r2 + 1)
                hi2 = (r2 + L) // 2
                nB = max(0, hi2 - lo2 + 1)
                if has_eq or nA > 0 or nB > 0:
                    a_iters += cnt
                    if has_eq: eq_pts += cnt
                    inner_pts += cnt * (nA + nB)
    tot_pts = inner_pts + eq_pts
    # Total Mod64 muls:
    # - h_muls_before + h_muls_last (each is 1 mul)
    # - prefix F_cur and W_cur updates: ~ 1.5 * kept_d3 + 1.5 * sum(prefixes<n-3)
    # - a_iters: F_a = F_cur * H[a] (1 mul), F_a * W_a (1 mul), total += (1 mul) -> ~3 * a_iters
    # - inner_pts: H[b]*H[c] (1 mul) + * T_row[b] (1 mul) -> 2 * inner_pts
    # - eq_pts: H[a]*H[c_eq] (1) + * T_row[a] (1) + w_t (1) + F_a*w_t (1) + *val (1) -> ~5 * eq_pts
    total_muls = (h_muls_before + h_muls_last) + 2 * kept_d3 + 3 * a_iters + 2 * inner_pts + 5 * eq_pts
    return {
        "tot_pts": tot_pts,
        "inner_pts": inner_pts,
        "eq_pts": eq_pts,
        "h_muls": h_muls_before + h_muls_last,
        "kept_d3": kept_d3,
        "pruned_d3": pruned_d3,
        "a_iters": a_iters,
        "total_muls": total_muls,
    }

print("=== 1. Verifying final T3 algorithm on n=2..8 (both L=4n-1 and L=4n-2) ===")
for n in range(2, 9):
    for delta, corr in [(0, 0), (-1, n)]:
        L = 4 * n - 1 + delta
        p = find_62bit_primes(L, 1)[0]
        t0 = time.time()
        res = (compute_an_mod_p_T3_final(n, L, p) - corr) % p
        dt = time.time() - t0
        exp = KNOWN[n] % p
        assert res == exp, f"FAIL n={n} L={L}: {res} != {exp}"
        if n >= 6:
            print(f"  n={n}, L={L} (corr=-{corr}): p={p}, MATCH=True, time={dt:.3f}s")
print("  ALL n=2..8 PASSED BOTH L=4n-1 AND L=4n-2!")

print("\n=== 2. Exact Analytic Op Counts & 62-bit Prime Sets for n=9, 10, 11, 12 ===")
for n in [9, 10, 11, 12]:
    ub = 3 ** (n * (n - 1) - n // 2)
    ub_bits = math.log2(ub)
    for delta, label in [(0, "L=4n-1 (zero-alias)"), (-1, "L=4n-2 (corr=-n)")]:
        L = 4 * n - 1 + delta
        st = analytic_stats(n, L)
        # How many 62-bit primes needed?
        primes = find_62bit_primes(L, 6)
        prod = 1
        needed = 0
        for pr in primes:
            prod *= pr
            needed += 1
            if prod > ub:
                break
        # Estimated time at solver's measured 3.85 Gops/s (Mod64) on 12 threads:
        sec_per_prime = st["total_muls"] / 3.85e9
        tot_sec = sec_per_prime * (needed + 1) # +1 extra verification prime
        print(f"\nn={n} [{label}, L={L}]: ub=3^{n*(n-1)-n//2} ({ub_bits:.2f} bits) -> {needed}+1 primes")
        print(f"  Valid n-tuples: {st['tot_pts']:>15,} (inner={st['inner_pts']/st['tot_pts']:.1%}, b==a={st['eq_pts']/st['tot_pts']:.1%})")
        print(f"  d3 pruned:      {st['pruned_d3']/(st['pruned_d3']+st['kept_d3']):.1%} ({st['kept_d3']:,} kept)")
        print(f"  H update muls:  {st['h_muls']:>15,} ({st['h_muls']/st['tot_pts']:.2f}/pt)")
        print(f"  a-loop iters:   {st['a_iters']:>15,} ({st['a_iters']/st['tot_pts']:.2f}/pt)")
        print(f"  Total Mod64 ops:{st['total_muls']:>15,} ({st['total_muls']/st['tot_pts']:.2f}/pt)")
        print(f"  Est @3.85Gops/s:{sec_per_prime:>7.2f}s/prime | {tot_sec:>7.1f}s total ({needed+1} primes)")
        print(f"  62-bit primes:  {primes[:needed+1]}")
