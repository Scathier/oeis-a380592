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

def is_prime(n):
    if n < 2: return False
    if n % 2 == 0: return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0: return False
        d += 2
    return True

def find_primes_for_L(L, count, upper=440_000_000):
    """Find `count` primes p <= upper with L | (p - 1)."""
    primes = []
    # Start from largest multiple of L below upper
    k = (upper - 1) // L
    while len(primes) < count:
        p = k * L + 1
        if is_prime(p):
            primes.append(p)
        k -= 1
    return primes

def primitive_root_order_L(p, L):
    """Find an element w in F_p of exact multiplicative order L (where L | p-1)."""
    # Factor L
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
        if w == 1:
            continue
        ok = True
        for q in factors:
            if pow(w, L // q, p) == 1:
                ok = False
                break
        if ok:
            assert pow(w, L, p) == 1
            return w
    raise ValueError("No root found")

def compute_an_mod_p(n, L, p):
    """
    Exact computation of a(n) mod p using Direct All-s Symmetric DFT
    with H-table incremental optimization (requires L >= 4n - 1 and L | p-1).
    """
    if n == 1:
        return 1 % p
    w = primitive_root_order_L(p, L)
    # Precompute powers of w
    wp = [1] * L
    for i in range(1, L):
        wp[i] = (wp[i - 1] * w) % p
    
    # Precompute table[i][j] = (w^{3i} + w^{i+j} + w^{3j})^2 mod p
    table = [[0] * L for _ in range(L)]
    for i in range(L):
        w3i = wp[(3 * i) % L]
        for j in range(L):
            val = (w3i + wp[(i + j) % L] + wp[(3 * j) % L]) % p
            table[i][j] = (val * val) % p
            
    # Precompute T_sum[r][k1] = table[k1][(r - k1) % L]
    T_sum = [[0] * L for _ in range(L)]
    for r in range(L):
        for k1 in range(L):
            k2 = (r - k1) % L
            T_sum[r][k1] = table[k1][k2]

    # Precompute inverses of 1..n mod p
    inv = [0] * (n + 1)
    for i in range(1, n + 1):
        inv[i] = pow(i, p - 2, p)
    fact_n = math.factorial(n) % p

    if n == 2:
        # Just sum over 0 <= k1 <= k2 < L with k1+k2 == 0 mod L
        total = 0
        for k1 in range(L):
            k2 = (-k1) % L
            if k2 < k1:
                continue
            mult = 1 if k1 == k2 else 2
            total = (total + mult * table[k1][k2]) % p
        return (total * pow(L, p - 2, p)) % p

    # Recursive DFS over k_0 <= k_1 <= ... <= k_{n-3}, maintaining:
    # - F_cur: product of table[k_i][k_j] for 0 <= i < j < depth
    # - H_cur[x]: product of table[k_i][x] for 0 <= i < depth (only needed for x >= last_k)
    # - W_cur: n! / prod (mult!) mod p
    # - sum_k: (k_0 + ... + k_{depth-1}) % L
    # - last_k: k_{depth-1} (or 0 at depth 0)
    # - run_len: multiplicity of last_k in prefix (0 at depth 0)
    total = 0
    
    # Preallocate H stack
    H_stack = [[1] * L for _ in range(n - 1)]
    
    def dfs(depth, last_k, run_len, sum_k, F_cur, W_cur):
        nonlocal total
        if depth == n - 2:
            H = H_stack[depth]
            r = (-sum_k) % L
            Tr = T_sum[r]
            m = last_k
            
            # 1. Handle k1 == m (at most one valid pair: k2 = (r - m) % L >= m)
            k2 = (r - m) % L
            if k2 >= m:
                if k2 == m:
                    # weight = W_cur / ((run_len+1)*(run_len+2))
                    w_term = (W_cur * inv[run_len + 1] % p) * inv[run_len + 2] % p
                else:
                    w_term = (W_cur * inv[run_len + 1]) % p
                prod = (H[m] * H[k2] % p) * Tr[m] % p
                total = (total + (F_cur * w_term % p) * prod) % p
            
            # 2. Inner loop for m < k1 < k2 < L:
            # Range A: k1 + k2 = r (requires k1 >= m+1 and k1 < r - k1 => 2*k1 < r => k1 <= (r-1)//2)
            # Note: k2 = r - k1 < L automatically since r < L and k1 >= 1!
            acc = 0
            hi1 = (r - 1) // 2
            if m + 1 <= hi1:
                k2 = r - (m + 1)
                for k1 in range(m + 1, hi1 + 1):
                    acc = (acc + (H[k1] * H[k2] % p) * Tr[k1]) % p
                    k2 -= 1
            # Also check equal pair k1 == k2 > m with 2*k1 == r:
            if r % 2 == 0:
                keq = r // 2
                if keq > m:
                    w_eq = (W_cur * inv[2]) % p
                    prod = (H[keq] * H[keq] % p) * Tr[keq] % p
                    total = (total + (F_cur * w_eq % p) * prod) % p
            
            # Range B: k1 + k2 = r + L (requires k2 = r + L - k1 < L => k1 > r,
            #           and k1 >= m+1, and k1 < r + L - k1 => 2*k1 < r + L => k1 <= (r+L-1)//2)
            lo2 = max(m + 1, r + 1)
            hi2 = (r + L - 1) // 2
            if lo2 <= hi2:
                k2 = r + L - lo2
                for k1 in range(lo2, hi2 + 1):
                    acc = (acc + (H[k1] * H[k2] % p) * Tr[k1]) % p
                    k2 -= 1
            # Equal pair k1 == k2 > m with 2*k1 == r + L:
            if (r + L) % 2 == 0:
                keq = (r + L) // 2
                if keq > m and keq < L: # note keq > r automatically since r < L
                    w_eq = (W_cur * inv[2]) % p
                    prod = (H[keq] * H[keq] % p) * Tr[keq] % p
                    total = (total + (F_cur * w_eq % p) * prod) % p
            
            if acc:
                total = (total + (F_cur * W_cur % p) * acc) % p
            return

        H_prev = H_stack[depth]
        H_next = H_stack[depth + 1]
        for k in range(last_k, L):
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
            
            # Update H_next[x] = H_prev[x] * table[k][x] for x in k..L-1
            tk = table[k]
            for x in range(k, L):
                H_next[x] = (H_prev[x] * tk[x]) % p
            
            new_sum = sum_k + k
            if new_sum >= L:
                new_sum -= L
            dfs(depth + 1, k, new_run, new_sum, new_F, new_W)

    dfs(0, 0, 0, 0, 1, fact_n)
    inv_Ln1 = pow(pow(L, n - 1, p), p - 2, p)
    return (total * inv_Ln1) % p

def crt(remainders, moduli):
    M = 1
    for m in moduli:
        M *= m
    x = 0
    for r, m in zip(remainders, moduli):
        Mi = M // m
        inv_Mi = pow(Mi, -1, m)
        x = (x + r * Mi * inv_Mi) % M
    return x

print("=== Testing Direct All-s H-table DFT on n=2..7 (full CRT) ===")
for n in range(2, 8):
    L = 4 * n - 1
    # Rigorous upper bound: 3^{n*(n-1) - n//2}
    ub = 3 ** (n * (n - 1) - n // 2)
    # Find enough 29-bit primes
    primes = []
    prod = 1
    cand = find_primes_for_L(L, 10)
    for pr in cand:
        primes.append(pr)
        prod *= pr
        if prod > ub:
            break
    t0 = time.time()
    rems = [compute_an_mod_p(n, L, pr) for pr in primes]
    val = crt(rems, primes)
    dt = time.time() - t0
    ok = (val == KNOWN[n])
    print(f"n={n}: L={L}, primes={len(primes)}, val={val}, expected={KNOWN[n]}, MATCH={ok}, time={dt:.3f}s")
    assert ok

print("\n=== Testing aliasing threshold L = 4n-2 vs L = 4n-1 vs L = 4n for n=3,4,5 ===")
for n in [3, 4, 5]:
    for delta in [-2, -1, 0, 1]:
        L = 4 * n - 1 + delta
        p = find_primes_for_L(L, 1)[0]
        res = compute_an_mod_p(n, L, p)
        exp = KNOWN[n] % p
        diff = (res - exp) % p
        print(f"  n={n}, L={L} (4n-1{delta:+d}): res==exp? {res == exp}, diff mod p = {diff}")

print("\n=== Checking n=8 (1 prime) against OEIS a(8) ===")
n = 8
L = 4 * n - 1
p = find_primes_for_L(L, 1)[0]
t0 = time.time()
res = compute_an_mod_p(n, L, p)
dt = time.time() - t0
exp = KNOWN[8] % p
print(f"n=8, L={L}, p={p}: res={res}, expected={exp}, MATCH={res == exp}, time={dt:.3f}s")
assert res == exp
