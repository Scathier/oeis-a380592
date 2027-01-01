import math
from collections import defaultdict
import time

def compute_GA_single(a):
    """Compute sorted score partitions for single round-robin on a teams."""
    # Start with 1 team: score (0,) -> 1
    # Actually better: add edges one by one on ordered tuples, canonicalizing?
    # No, for a <= 6, edges = a*(a-1)//2 <= 15. Let's do team-by-team DP with sorted states!
    # Adding team k (0-indexed, plays k matches against teams 0..k-1):
    # Actually easier: start with state = (0,)*a and add edge (i,j) for 0<=i<j<a?
    # No, team-by-team keeps states sorted!
    states = {(): 1}
    for k in range(a):
        # Team k plays against each of the k existing teams (0..k-1)
        # Expand one opponent at a time: current state is (tuple of already-played-against-k, tuple of not-yet, score_of_k)
        # Wait: even simpler, for each existing state s (length k), we can convolve over the k opponents:
        # Since order of opponents in s doesn't matter for the final sorted tuple, we can group equal scores in s!
        next_states = defaultdict(int)
        for st, cnt in states.items():
            # DP over opponents 0..k-1: map (new_scores_list, sk) -> ways
            # Actually for k <= 5, 3^5 = 243 is tiny, wait: for k=5, 3^5=243 per state.
            # Grouping equal values in st is much faster!
            # Let's just do simple DP over distinct values (val, mult) in st.
            groups = []
            for v in st:
                if groups and groups[-1][0] == v:
                    groups[-1][1] += 1
                else:
                    groups.append([v, 1])
            # For a group of m teams with score v, choosing (w_opp, d, w_k) with w_opp+d+w_k = m:
            # multinomial(m; w_opp, d, w_k) ways
            # Opp gets w_opp of v+3, d of v+1, w_k of v; team k gets 3*w_k + d.
            partials = { ((), 0): cnt }
            for v, m in groups:
                new_partials = defaultdict(int)
                # Precompute transitions for this group
                trans = []
                for w_opp in range(m + 1):
                    for d in range(m - w_opp + 1):
                        w_k = m - w_opp - d
                        ways = math.factorial(m) // (math.factorial(w_opp) * math.factorial(d) * math.factorial(w_k))
                        added = (v + 3,) * w_opp + (v + 1,) * d + (v,) * w_k
                        trans.append((added, 3 * w_k + d, ways))
                for (cur_t, sk), c in partials.items():
                    for added, dsk, ways in trans:
                        new_partials[(cur_t + added, sk + dsk)] += c * ways
                partials = new_partials
            for (cur_t, sk), c in partials.items():
                key = tuple(sorted(cur_t + (sk,)))
                next_states[key] += c
        states = next_states
    return states

def compute_GA_double(a):
    """Compute sorted score partitions for DOUBLE round-robin on a teams."""
    # Each pair plays TWICE: polynomial is (x^3 + xy + y^3)^2 = x^6 + 2 x^4 y + 2 x^3 y^3 + x^2 y^2 + 2 x y^4 + y^6
    # Wait: 6 outcomes with weights:
    # (6,0):1, (4,1):2, (3,3):2, (2,2):1, (1,4):2, (0,6):1
    outcomes = [(6,0,1), (4,1,2), (3,3,2), (2,2,1), (1,4,2), (0,6,1)]
    states = {(): 1}
    for k in range(a):
        next_states = defaultdict(int)
        for st, cnt in states.items():
            # Process opponents one by one? For k <= 5, let's group identical scores or do sequential DP
            # Wait: sequential over k opponents keeping sorted? No, process distinct groups.
            # Actually for each opponent, there are 6 outcomes.
            # Let's do sequential over opponents, sorting the processed prefix!
            # Wait: if we have state (v_0, ..., v_{k-1}), processing them in order and sorting the processed part
            # keeps intermediates small!
            partials = {((), 0): cnt}
            for v in st:
                new_partials = defaultdict(int)
                for (cur_t, sk), c in partials.items():
                    for dv, dsk, w in outcomes:
                        nt = tuple(sorted(cur_t + (v + dv,)))
                        new_partials[(nt, sk + dsk)] += c * w
                partials = new_partials
            for (cur_t, sk), c in partials.items():
                key = tuple(sorted(cur_t + (sk,)))
                next_states[key] += c
        states = next_states
    return states

print("=== Single round-robin sorted score partitions ===")
for a in range(1, 8):
    t0 = time.time()
    st = compute_GA_single(a)
    dt = time.time() - t0
    tot = sum(st.values())
    assert tot == 3**(a*(a-1)//2)
    print(f"a={a}: {len(st):,} sorted partitions, time={dt:.3f}s")

print("\n=== Double round-robin sorted score partitions ===")
for a in range(1, 7):
    t0 = time.time()
    st = compute_GA_double(a)
    dt = time.time() - t0
    tot = sum(st.values())
    assert tot == 3**(a*(a-1))
    # Also compute trie size (number of distinct prefixes of length 1..a)
    # Wait: reversing tuple (highest to lowest or lowest to highest)
    prefixes = set()
    for p in st:
        for l in range(1, a + 1):
            prefixes.add(p[:l])
    print(f"a={a}: {len(st):,} sorted partitions, trie_nodes={len(prefixes):,}, time={dt:.3f}s")
