import math, time
from final_verify_and_stats import KNOWN, find_62bit_primes, primitive_root_order_L

def compute_an_mod_p_T3_fused(n, L, p):
    """Reference implementation of the exact fused-FW T3 Direct All-s DFT specified in design.md."""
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

    inv = [0] * (n + 2)
    for i in range(1, n + 2):
        inv[i] = pow(i, p - 2, p)
    inv2 = inv[2]
    invPair = [0] * (n + 1)
    for r in range(n):
        invPair[r] = (inv[r + 1] * inv[r + 2]) % p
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
                mult = 1 if (a == b == c) else (3 if (a == b or b == c) else 6)
                val = (table[a][b] * table[a][c] % p) * table[b][c] % p
                total = (total + mult * val) % p
        return (total * pow(pow(L, 2, p), p - 2, p)) % p

    # T3[r2][a][b] = table[a][b] * table[a][c] * table[b][c] * (inv2 if b == c != a else 1)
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

    def dfs(depth, last_k, run_len, sum_k, FW_cur, x_lo=0, a_max=0):
        nonlocal total
        if depth == n - 3:
            H = H_stack[depth]
            r = 0 if sum_k == 0 else (L - sum_k)
            m = last_k
            for a in range(x_lo, a_max + 1):
                r2 = r - a
                if r2 < 0:
                    r2 += L
                c_eq = r2 - a
                if c_eq < 0:
                    c_eq += L
                has_eq = (c_eq >= a)
                hi1 = r2 >> 1
                hasA = (a + 1 <= hi1)
                lo2 = (a + 1) if (a + 1) > (r2 + 1) else (r2 + 1)
                hi2 = (r2 + L) >> 1
                hasB = (lo2 <= hi2)
                if not (has_eq or hasA or hasB):
                    continue

                if a == m:
                    run_a = run_len + 1
                    FW_a = (FW_cur * H[a] % p) * inv[run_a] % p
                else:
                    run_a = 1
                    FW_a = (FW_cur * H[a]) % p
                T_row = T3[r2][a]
                acc = 0

                if has_eq:
                    inv_f = invPair[run_a] if c_eq == a else inv[run_a + 1]
                    term = (H[a] * H[c_eq] % p) * (T_row[a] * inv_f % p) % p
                    acc = term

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

                total = (total + FW_a * acc) % p
            return

        H_prev = H_stack[depth]
        H_next = H_stack[depth + 1]
        for k in range(last_k, L):
            new_sum = sum_k + k
            if new_sum >= L:
                new_sum -= L
            if depth == n - 4:
                r = 0 if new_sum == 0 else (L - new_sum)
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
                new_FW = fact_n
            else:
                if k == last_k:
                    new_run = run_len + 1
                    new_FW = (FW_cur * H_prev[k] % p) * inv[new_run] % p
                else:
                    new_run = 1
                    new_FW = (FW_cur * H_prev[k]) % p

            tk = table[k]
            for x in range(c_xlo, c_xhi + 1):
                H_next[x] = (H_prev[x] * tk[x]) % p

            dfs(depth + 1, k, new_run, new_sum, new_FW, c_xlo, c_amax)

    dfs(0, 0, 0, 0, fact_n)
    inv_Ln1 = pow(pow(L, n - 1, p), p - 2, p)
    return (total * inv_Ln1) % p

if __name__ == "__main__":
    print("Verifying fused-FW T3 prototype on n=1..8 (both L=4n-1 and L=4n-2):")
    for n in range(1, 9):
        if n == 1:
            assert compute_an_mod_p_T3_fused(1, 3, 7) == 1
            continue
        for delta, corr in [(0, 0), (-1, n)]:
            L = 4 * n - 1 + delta
            p = find_62bit_primes(L, 1)[0]
            t0 = time.time()
            res = (compute_an_mod_p_T3_fused(n, L, p) - corr) % p
            dt = time.time() - t0
            assert res == KNOWN[n] % p, f"Mismatch n={n}, L={L}"
            if n >= 6:
                print(f"  n={n}, L={L}: OK ({dt:.3f}s)")
    print("ALL n=1..8 PASSED!")
