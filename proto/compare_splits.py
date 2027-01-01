import math

# Exact trie sizes (number of mul-adds to evaluate Q_{A,s} for ONE s from P_0..P_{6b})
# From count_ga.py:
# a=0: 0
# a=1: 1 (just P_s)
# a=2: 4 partitions, trie_asc=8 (actually 4 partitions -> 4 mul-adds if we just do C[p0,p1]*P[s-p0]*P[s-p1], or 6 ops)
# a=3: 40 partitions, trie_asc=71
# a=4: 748 partitions, trie_asc=1042
# a=5: 13744 partitions, trie_asc=17176
# a=6: estimate ~250,000 partitions, trie ~310,000

trie_ops = {0: 0, 1: 1, 2: 6, 3: 71, 4: 1042, 5: 17176, 6: 310000, 7: 5500000}

def p_compute_ops(b, s_max):
    """Ops to compute G_B(y) and P_0(y)..P_{s_max}(y) for a given y = (y_1..y_b)."""
    # G_B: b*(b-1)//2 factors (y_i^3 + y_i*y_j + y_j^3), square at the end -> ~ b*(b-1) muls
    gb_ops = b * (b - 1)
    # R_1(x) = prod_{j=1}^b (x^3 + y_j*x + y_j^3): degree 3b.
    # Multiplying step j (deg 3(j-1) by trinomial x^3 + c1*x + c0): 2 muls per coeff = 6*(j-1) muls!
    # Total for R_1: sum_{j=1}^b 6*(j-1) = 3*b*(b-1) muls.
    r1_ops = 3 * b * (b - 1)
    # Squaring R_1(x) up to degree min(6b, s_max):
    # Each coeff u <= min(6b, s_max) needs ~ (min(u, 3b) - max(0, u-3b) + 1)//2 muls
    deg_lim = min(6 * b, s_max)
    sq_ops = 0
    for u in range(deg_lim + 1):
        lo = max(0, u - 3 * b)
        hi = min(u, 3 * b)
        sq_ops += (hi - lo + 2) // 2
    return gb_ops + r1_ops + sq_ops

def lattice_valid(n, b, s, L1, L2):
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
                    return False
    return True

def min_L_cubic(n, b, s):
    for L in range(2, 6 * n):
        if lattice_valid(n, b, s, L, 1):
            return L
    return 6 * n

def best_lattice_for_s_list(n, b, s_list):
    L_cub = max(min_L_cubic(n, b, s) for s in s_list)
    best_pts = math.comb(L_cub + b - 1, b)
    best = (L_cub, 1, best_pts)
    for L1 in range(2, L_cub):
        for L2 in range(2, 60):
            pts = L2 * math.comb(L1 + b - 1, b)
            if pts >= best_pts:
                break
            if all(lattice_valid(n, b, s, L1, L2) for s in s_list):
                best_pts = pts
                best = (L1, L2, pts)
                break
    return best

for n in [9, 10, 11, 12]:
    print(f"\n==================== n = {n} ====================")
    # Direct a=0 all-s-at-once:
    L_all = 4 * n - 1
    pts_direct = math.comb(L_all + n - 1, n) // L_all
    ops_direct = pts_direct * (n * (n - 1))
    print(f"  Direct (a=0, all-s, L={L_all}): {pts_direct:>15,} pts, ops={ops_direct:>16,}")
    
    s_all = list(range(2 * (n - 1) + 1, 3 * (n - 1) + 1)) # skip s=2(n-1) since a_{2(n-1)} = 1!
    for a in range(1, min(7, n - 2) + 1):
        b = n - a
        p_ops = p_compute_ops(b, 3 * (n - 1))
        q_ops = trie_ops[a]
        
        # Strategy 1: Per-s optimal lattice
        tot_pts_pers = 0
        for s in s_all:
            L1, L2, pts = best_lattice_for_s_list(n, b, [s])
            tot_pts_pers += pts
        ops_pers = tot_pts_pers * (p_ops + q_ops)
        
        # Strategy 2: All s shared on ONE lattice
        L1_sh, L2_sh, pts_sh = best_lattice_for_s_list(n, b, s_all)
        ops_sh = pts_sh * (p_ops + len(s_all) * q_ops)
        
        # Strategy 3: Optimal 2-group partition of s_all (split into low s and high s)
        best_2g_ops = ops_sh
        best_2g_info = ""
        for split_idx in range(1, len(s_all)):
            g1 = s_all[:split_idx]
            g2 = s_all[split_idx:]
            l1a, l2a, pts1 = best_lattice_for_s_list(n, b, g1)
            l1b, l2b, pts2 = best_lattice_for_s_list(n, b, g2)
            ops2 = pts1 * (p_ops + len(g1) * q_ops) + pts2 * (p_ops + len(g2) * q_ops)
            if ops2 < best_2g_ops:
                best_2g_ops = ops2
                best_2g_info = f"[{g1[0]}..{g1[-1]}:({l1a},{l2a})={pts1:,}] + [{g2[0]}..{g2[-1]}:({l1b},{l2b})={pts2:,}]"
        
        print(f"  split (a={a}, b={b}): p_ops={p_ops:3d}, q_ops={q_ops:>7,}")
        print(f"      per-s lattice:  pts={tot_pts_pers:>13,}, ops={ops_pers:>16,}")
        print(f"      1-grp shared:   ({L1_sh},{L2_sh}) pts={pts_sh:>10,}, ops={ops_sh:>16,}")
        if best_2g_info:
            print(f"      2-grp shared:   ops={best_2g_ops:>16,}  {best_2g_info}")
