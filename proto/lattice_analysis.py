import math

def min_L_cubic(n, b, s):
    """Exact minimum cubic L such that no nonzero c in Z^b with f_j = s + c_j*L is feasible."""
    # Check bounds for Case I, II, III:
    # Case I (p>=1, q>=1): need L <= s and L <= 6(n-1)-s -> max is s (since s <= 3(n-1))
    # Actually let's check tight bound for Case I:
    # For p>=1, q>=1:
    # avg(P) >= s+L, avg(P) <= 6n - 3p - 3  => L <= 6n - 3p - 3 - s
    # avg(N) <= s-L, avg(N) >= 2(q-1)      => L <= s - 2q + 2
    # Wait: p >= 1, q >= 1, p + q <= b
    max_L = 0
    for p in range(1, b + 1):
        for q in range(0, b - p + 1):
            # p positive, q negative
            if q == 0:
                # Case II: sum c_j >= p
                b1 = 6 * n - 3 * p - 3 - s
                b2 = (n * (3 * (n - 1) - s)) // p
                max_L = max(max_L, min(b1, b2))
            else:
                # Case I:
                b1 = 6 * n - 3 * p - 3 - s
                b2 = s - 2 * (q - 1)
                # Also if p > q, sum c_j >= p - q => (p-q)*L <= n*(3(n-1)-s)
                # If q > p, sum c_j <= p - q => (q-p)*L <= n*(s-2(n-1))
                # Actually c_j can be > 1, so sum c_j could be 0 if we pick larger c_j on smaller side!
                # Wait: if p=1, q=1, sum c_j can be 0.
                # For general p, q >= 1, the weakest bound on L is min(b1, b2).
                max_L = max(max_L, min(b1, b2))
    # Case III (p=0, q>=1):
    for q in range(1, b + 1):
        b1 = s - 2 * (q - 1)
        b2 = (n * (s - 2 * (n - 1))) // q
        max_L = max(max_L, min(b1, b2))
    return max_L + 1

def lattice_valid(n, b, s, L1, L2):
    """
    Check if lattice Lambda'(L1, L2) = { c*L1 : sum(c_j) = 0 mod L2 }
    has NO nonzero feasible vector c in Z^b for (n, b, s).
    Returns True if GUARANTEED valid (no aliasing possible).
    """
    # A nonzero c = (c_1, ..., c_b) with f_j = s + c_j*L1 in [0, 6(n-1)] must satisfy:
    # Let P = {c_j >= 1}, N = {c_j <= -1}, p=|P|, q=|N|, p+q <= b, p+q >= 1.
    # Let C_pos = sum_{P} c_j >= p, C_neg = sum_{N} (-c_j) >= q, C = C_pos - C_neg.
    # Conditions:
    # 1. C % L2 == 0
    # 2. For every subset S subset P of size k (1..p): sum_{S} (s + c_j*L1) <= k*(6n - 3k - 3)
    #    In particular for P itself: p*s + C_pos*L1 <= p*(6n - 3p - 3)
    #    And for max c_j: s + c_max*L1 <= 6(n-1)
    # 3. For N itself: q*s - C_neg*L1 >= 2*q*(q-1) => C_neg*L1 <= q*(s - 2q + 2)
    # 4. Global total points:
    #    2n(n-1) <= n*s + C*L1 <= 3n(n-1)
    #    => -n*(s - 2(n-1)) <= C*L1 <= n*(3(n-1) - s)
    # Check if ANY (p, q, C_pos, C_neg) satisfies these!
    for p in range(0, b + 1):
        for q in range(0, b - p + 1):
            if p == 0 and q == 0:
                continue
            max_Cpos = 0 if p == 0 else (p * (6 * n - 3 * p - 3 - s)) // L1
            max_Cneg = 0 if q == 0 else (q * (s - 2 * q + 2)) // L1
            if p > 0 and max_Cpos < p:
                continue
            if q > 0 and max_Cneg < q:
                continue
            for Cpos in (range(p, max_Cpos + 1) if p > 0 else [0]):
                for Cneg in (range(q, max_Cneg + 1) if q > 0 else [0]):
                    C = Cpos - Cneg
                    if C % L2 != 0:
                        continue
                    if C * L1 > n * (3 * (n - 1) - s):
                        continue
                    if C * L1 < -n * (s - 2 * (n - 1)):
                        continue
                    # Potentially feasible!
                    return False
    return True

def best_lattice(n, b, s):
    L_cub = min_L_cubic(n, b, s)
    best_pts = math.comb(L_cub + b - 1, b)
    best = (L_cub, 1, best_pts)
    for L1 in range(2, L_cub):
        for L2 in range(2, 100):
            pts = L2 * math.comb(L1 + b - 1, b)
            if pts >= best_pts:
                break
            if lattice_valid(n, b, s, L1, L2):
                best_pts = pts
                best = (L1, L2, pts)
                break
    return L_cub, best

for n in [10, 11, 12]:
    print(f"\n================ n = {n} ================")
    for b in [4, 5, 6, 7]:
        a = n - b
        if a < 2: continue
        tot_cub = 0
        tot_lat = 0
        details = []
        for s in range(2 * (n - 1) + 1, 3 * (n - 1) + 1):
            Lc, (L1, L2, pts) = best_lattice(n, b, s)
            tot_cub += math.comb(Lc + b - 1, b)
            tot_lat += pts
            details.append((s, Lc, L1, L2, pts))
        # Also shared L_max (for all s at once):
        L_shared = min_L_cubic(n, b, 2*(n-1)+1)
        pts_shared = math.comb(L_shared + b - 1, b)
        print(f"  split (a={a}, b={b}): per-s cubic={tot_cub:>12,}, per-s lattice={tot_lat:>12,}, shared(L={L_shared})={pts_shared:>12,}")
        if (n == 11 and b in [5, 6]) or (n == 12 and b in [5, 6]):
            for s, Lc, L1, L2, pts in details:
                print(f"      s={s}: L_cub={Lc} ({math.comb(Lc+b-1,b):,}) -> best=({L1},{L2}) ({pts:,})")
