import math, time
from collections import defaultdict

def compute_GA_double(a):
    outcomes = [(6,0,1), (4,1,2), (3,3,2), (2,2,1), (1,4,2), (0,6,1)]
    states = {(): 1}
    for k in range(a):
        t0 = time.time()
        next_states = defaultdict(int)
        for st, cnt in states.items():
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
        print(f"    k={k+1}: {len(states):,} sorted states ({time.time()-t0:.2f}s)", flush=True)
    return states

for a in range(2, 6):
    t0 = time.time()
    print(f"a={a}:", flush=True)
    st = compute_GA_double(a)
    tot = sum(st.values())
    assert tot == 3**(a*(a-1))
    # Count trie nodes (both ascending and descending order)
    pref_asc = set()
    pref_desc = set()
    for p in st:
        for l in range(1, a + 1):
            pref_asc.add(p[:l])
            pref_desc.add(p[::-1][:l])
    # Also count non-leaf trie nodes (each leaf is 1 mul-add into parent!)
    # Actually in a trie of depth a:
    # Leaf level (depth a): len(st) mul-adds -> produces values for depth a-1 nodes!
    # Wait: if we compute bottom-up:
    # At depth a-1, each node sums C(p) * P[s - p[-1]] over its children p[-1] -> len(st) mul-adds!
    # At depth a-2, each node sums child_val * P[s - p[-2]] -> #(depth a-1 nodes) mul-adds!
    # ...
    # Total mul-adds = sum_{d=1}^{a} #(depth d nodes) = len(pref)!
    print(f"  => a={a}: {len(st):,} sorted partitions, trie_asc={len(pref_asc):,}, trie_desc={len(pref_desc):,}, total_time={time.time()-t0:.2f}s", flush=True)
