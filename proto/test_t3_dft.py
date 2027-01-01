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
    9: 6939097800033895442470737,
    10: 121040215950296718995771508111153,
}

def is_prime(n):
    if n < 2: return False
    if n % 2 == 0: return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0: return False
        d += 2
    return True

def find_primes_for_L(L, count, upper=440_000_000):
    primes = []
    k = (upper - 1) // L
    while len(primes) < count:
        p = k * L + 1
        if is_prime(p):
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
    for g in range(2, p):
        w = pow(g, exp, p)
        if w == 1: continue
        if all(pow(w, L // q, p) != 1 for q in factors):
            return w
    raise ValueError

def compute_an_mod_p_T3(n, L, p, count_ops=False):
    """
    Direct All-s Symmetric DFT using:
    - H-table maintained up to depth d = n - 3
    - Precomputed 3D table T3[r][a][b] = table[a][b]*table[a][c]*table[b][c] where c = (r - a - b) % L
    - Exact sum-feasibility pruning before H_{n-3} update!
    Requires n >= 4, L >= 4n - 1, L | (p - 1).
    """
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

    # Precompute T3[r][a][b] = table[a][b] * table[a][c] * table[b][c] mod p, c = (r - a - b) % L
    # Wait: even more compact! Notice table[a][b]*table[a][c]*table[b][c] ONLY depends on (a, b, r2)
    # where r2 = (b + c) % L = (r - a) % L!!
    # So T3[r2][a][b] = table[a][b] * table[a][(r2 - b) % L] * table[b][(r2 - b) % L] !
    T3 = [[[0] * L for _ in range(L)] for _ in range(L)]
    for r2 in range(L):
        for a in range(L):
            ta = table[a]
            row = T3[r2][a]
            for b in range(L):
                c = (r2 - b) % L
                row[b] = (ta[b] * ta[c] % p) * table[b][c] % p

    inv = [0] * (n + 1)
    for i in range(1, n + 1):
        inv[i] = pow(i, p - 2, p)
    fact_n = math.factorial(n) % p

    H_stack = [[1] * L for _ in range(n - 2)]
    total = 0
    stats = {"h_muls": 0, "a_iters": 0, "inner_pts": 0, "boundary_pts": 0, "pruned_d3": 0, "kept_d3": 0}

    def dfs(depth, last_k, run_len, sum_k, F_cur, W_cur):
        nonlocal total
        if depth == n - 3:
            # Remaining 3 variables: m <= a <= b <= c < L with a + b + c == r (mod L)
            H = H_stack[depth]
            r = (-sum_k) % L
            m = last_k
            # Iterate a from m to L - 1
            for a in range(m, L):
                r2 = r - a
                if r2 < 0:
                    r2 += L
                # Check if ANY pair (b, c) with a <= b <= c < L has b + c == r2 (mod L)
                # Possible sums b + c are r2 (if 2*a <= r2) or r2 + L (if 2*a <= r2 + L and r2 + 1 <= L - 1)
                # Wait: since r2 < L, b + c = r2 + L requires b <= L - 1 and c = r2 + L - b <= L - 1 => b >= r2 + 1.
                # And b <= c => 2*b <= r2 + L. And b >= a.
                # So Range B exists iff max(a, r2 + 1) <= (r2 + L) // 2 (which automatically has c < L since b >= r2+1).
                # Range A exists iff a <= r2 // 2 (automatically c = r2 - b <= r2 - a < L).
                hasA = (2 * a <= r2)
                loB = a if a > r2 else (r2 + 1)
                hiB = (r2 + L) // 2
                hasB = (loB <= hiB)
                if not hasA and not hasB:
                    continue
                if count_ops:
                    stats["a_iters"] += 1

                # Weight & F after fixing a:
                if a == m:
                    run_a = run_len + 1
                    W_a = (W_cur * inv[run_a]) % p
                else:
                    run_a = 1
                    W_a = W_cur
                F_a = (F_cur * H[a]) % p
                T_row = T3[r2][a]

                # Handle b == a separately (at most one valid c = (r2 - a) % L >= a)
                c_eq = (r2 - a) % L
                if c_eq >= a:
                    if c_eq == a:
                        w_t = (W_a * inv[run_a + 1] % p) * inv[run_a + 2] % p
                    else:
                        w_t = (W_a * inv[run_a + 1]) % p
                    val = (H[a] * H[c_eq] % p) * T_row[a] % p
                    total = (total + (F_a * w_t % p) * val) % p
                    if count_ops: stats["boundary_pts"] += 1

                # Inner loop for a < b < c < L (weight is identically W_a!)
                acc = 0
                if hasA:
                    hi1 = (r2 - 1) // 2
                    if a + 1 <= hi1:
                        c = r2 - (a + 1)
                        for b in range(a + 1, hi1 + 1):
                            acc = (acc + (H[b] * H[c] % p) * T_row[b]) % p
                            c -= 1
                            if count_ops: stats["inner_pts"] += 1
                    if r2 % 2 == 0:
                        beq = r2 // 2
                        if beq > a:
                            w_eq = (W_a * inv[2]) % p
                            val = (H[beq] * H[beq] % p) * T_row[beq] % p
                            total = (total + (F_a * w_eq % p) * val) % p
                            if count_ops: stats["boundary_pts"] += 1

                if hasB:
                    lo2 = (a + 1) if (a + 1) > (r2 + 1) else (r2 + 1)
                    hi2 = (r2 + L - 1) // 2
                    if lo2 <= hi2:
                        c = r2 + L - lo2
                        for b in range(lo2, hi2 + 1):
                            acc = (acc + (H[b] * H[c] % p) * T_row[b]) % p
                            c -= 1
                            if count_ops: stats["inner_pts"] += 1
                    if (r2 + L) % 2 == 0:
                        beq = (r2 + L) // 2
                        if beq > a and beq < L:
                            w_eq = (W_a * inv[2]) % p
                            val = (H[beq] * H[beq] % p) * T_row[beq] % p
                            total = (total + (F_a * w_eq % p) * val) % p
                            if count_ops: stats["boundary_pts"] += 1

                if acc:
                    total = (total + (F_a * W_a % p) * acc) % p
            return

        H_prev = H_stack[depth]
        H_next = H_stack[depth + 1]
        for k in range(last_k, L):
            new_sum = sum_k + k
            if new_sum >= L:
                new_sum -= L
            # Pruning at depth == n - 4 (just before building H_{n-3}):
            if depth == n - 4:
                r = (-new_sum) % L
                # Check if [3*k, 3*(L-1)] contains anything == r (mod L)
                rem = (3 * k) % L
                diff = r - rem
                if diff < 0: diff += L
                s_min = 3 * k + diff
                if s_min > 3 * (L - 1):
                    if count_ops: stats["pruned_d3"] += 1
                    continue
                if count_ops: stats["kept_d3"] += 1
                # Max x that can appear in any valid triple:
                # largest valid sum s_max <= 3*(L-1) with s_max == r (mod L)
                rem_max = (3 * (L - 1)) % L
                d_max = rem_max - r
                if d_max < 0: d_max += L
                s_max = 3 * (L - 1) - d_max
                x_hi = min(L - 1, s_max - 2 * k)
            else:
                x_hi = L - 1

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
            for x in range(k, x_hi + 1):
                H_next[x] = (H_prev[x] * tk[x]) % p
            if count_ops:
                stats["h_muls"] += (x_hi - k + 1)

            dfs(depth + 1, k, new_run, new_sum, new_F, new_W)

    dfs(0, 0, 0, 0, 1, fact_n)
    inv_Ln1 = pow(pow(L, n - 1, p), p - 2, p)
    return (total * inv_Ln1) % p, stats

print("=== Verifying T3 Direct DFT on n=4..8 ===")
for n in range(4, 9):
    L = 4 * n - 1
    p = find_primes_for_L(L, 1)[0]
    t0 = time.time()
    res, st = compute_an_mod_p_T3(n, L, p, count_ops=True)
    dt = time.time() - t0
    exp = KNOWN[n] % p
    tot_pts = st["inner_pts"] + st["boundary_pts"]
    print(f"n={n}, L={L}: MATCH={res==exp}, time={dt:.3f}s | pts={tot_pts:,}, h_muls={st['h_muls']:,} ({st['h_muls']/tot_pts:.2f}/pt), a_iters={st['a_iters']:,} ({st['a_iters']/tot_pts:.2f}/pt), inner={st['inner_pts']/tot_pts:.1%}, pruned_d3={st['pruned_d3']/(st['pruned_d3']+st['kept_d3']):.1%}")
    assert res == exp
