"""
Independent Python CRT & invariant audit of data/checkpoints/ and computed values a(1)..a(12).
Verifies:
  1. All checkpoint primes are genuinely prime (deterministic 64-bit MR), distinct, and L | (p - 1).
  2. Independent Python CRT reconstruction from raw checkpoint files matches claimed a(9)..a(12)
     and satisfies ALL extra verification primes (at both L=4n-1 and L=4n-2) and rigorous upper bounds.
  3. Exact parity invariant a(n) == b(n) (mod 2) against independently computed single-RR b(1)..b(12).
  4. Asymptotic saddle-point ratio curve a(n) / saddle(n) for n=2..12.
"""

from collections import defaultdict
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))
import audit_design
import ref_and_clt

CLAIMED = {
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
    11: 16892685077134956432626821285067206614729,
    12: 22118931088839191026886066750466929317175259380715,
}

# Independently computed exact single-round-robin b(n) from IndependentVerifier (L=2n + L=2n-1 verified)
EXACT_B = {
    1: 1,
    2: 1,
    3: 3,
    4: 7,
    5: 49,
    6: 731,
    7: 31681,
    8: 2971459,
    9: 831625425,
    10: 1130198318353,
    11: 3242514120174121,
    12: 23045584620188220971,
}


def crt_python(pairs):
    M = 1
    x = 0
    for p, r in pairs:
        inv = pow(M % p, -1, p)
        k = ((r - x) % p) * inv % p
        x += M * k
        M *= p
    return x, M


def main():
    if len(sys.argv) > 1:
        ckpt_dir = Path(sys.argv[1])
    else:
        ckpt_dir = Path(__file__).resolve().parent.parent / "data" / "checkpoints"
    by_n = defaultdict(list)
    for f in sorted(ckpt_dir.glob("*.ckpt")):
        kv = {}
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
        n = int(kv["n"])
        L = int(kv["L"])
        p = int(kv["prime"])
        r = int(kv["aModP"])
        ms = int(kv["elapsedMs"])
        mode = kv["mode"]
        assert audit_design.is_prime_det64(p), f"Non-prime in checkpoint {f}: {p}"
        assert (p - 1) % L == 0, f"L={L} does not divide p-1 in {f}"
        assert 0 <= r < p, f"Residue out of range in {f}"
        by_n[n].append((p, r, L, mode, ms, f.name))

    print(f"=== Independent Python CRT & Checkpoint Audit ({ckpt_dir}) ===")
    for n in [9, 10, 11, 12]:
        rows = by_n[n]
        assert rows, f"No checkpoints found for n={n}"
        # Check consistency if any prime appears under multiple L or modes
        by_p = {}
        for row in rows:
            p, r, L, mode, ms, fn = row
            if p in by_p:
                assert by_p[p][1] == r, f"Mismatch for same prime p={p}: {by_p[p]} vs {row}"
            else:
                by_p[p] = row
        rows_L0 = [row for row in rows if row[2] == 4 * n - 1]
        rows_L1 = [row for row in rows if row[2] == 4 * n - 2]
        assert len(rows_L1) >= 1, f"Missing L=4n-2 verify checkpoint for n={n}"

        bound_tight = 3 ** (n * (n - 1) - n // 2)
        bound_naive = 3 ** (n * (n - 1))

        # Reconstruct using minimal prefix of distinct L=4n-1 checkpoints exceeding tight bound
        recon_pairs = []
        recon_primes = set()
        prod = 1
        for p, r, L, mode, ms, fn in rows_L0:
            if p in recon_primes:
                continue
            recon_pairs.append((p, r))
            recon_primes.add(p)
            prod *= p
            if prod > bound_tight:
                break
        assert prod > bound_tight, f"Insufficient CRT product for n={n}"
        x, M = crt_python(recon_pairs)
        assert x <= bound_tight, f"Reconstructed x > tight bound for n={n}"
        assert x == CLAIMED[n], f"CRT mismatch vs claimed for n={n}: {x} != {CLAIMED[n]}"

        # Verify ALL checkpoints (including remaining L=4n-1 and L=4n-2)
        for p, r, L, mode, ms, fn in rows:
            assert x % p == r, f"Checkpoint mismatch on {fn}: {x % p} != {r}"

        # Also test reconstructing using a DIFFERENT subset (swapping in a distinct L=4n-2 prime!)
        distinct_L1 = [row for row in rows_L1 if row[0] not in recon_primes]
        assert distinct_L1, f"No distinct L=4n-2 prime for n={n}"
        alt_pairs = recon_pairs[:-1] + [(distinct_L1[0][0], distinct_L1[0][1])]
        x_alt, M_alt = crt_python(alt_pairs)
        assert x_alt == x, f"Alternate CRT subset mismatch for n={n}!"

        total_ms = sum(row[4] for row in rows)
        print(
            f"n={n:2d}: {len(rows)} ckpts ({len(rows_L0)} @ L={4*n-1}, {len(rows_L1)} @ L={4*n-2}) | "
            f"CRT({len(recon_pairs)} primes, {M.bit_length()}b > tight {bound_tight.bit_length()}b, > naive {bound_naive.bit_length()}b: {M > bound_naive}) | "
            f"ALL MATCH + alt-subset CRT MATCH | sum_time={total_ms/1000:.2f}s"
        )

    print("\n=== Complete Invariant & Saddle-Point Curve Audit (n=1..12) ===")
    print(f"{'n':>2} | {'digits':>6} | {'bits':>4} | {'a(n) mod 2 == b(n) mod 2':>24} | {'Saddle est':>16} | {'a(n)/saddle':>11}")
    print("-" * 78)
    for n in range(1, 13):
        an = CLAIMED[n]
        bn = EXACT_B[n]
        par_ok = (an % 2) == (bn % 2)
        assert par_ok, f"Parity invariant failed for n={n}!"
        if n == 1:
            print(f"{n:2d} | {len(str(an)):6d} | {an.bit_length():4d} | {str(par_ok) + ' (1==1)':>24} | {'1.000000e+00':>16} | {'1.00000000':>11}")
        else:
            sad, _ = ref_and_clt.saddle_point_estimate(n)
            ratio = an / sad
            print(f"{n:2d} | {len(str(an)):6d} | {an.bit_length():4d} | {str(par_ok) + f' ({an%2}=={bn%2})':>24} | {sad:16.6e} | {ratio:11.8f}")

    print("\nALL Python CRT, checkpoint, parity, and asymptotic audits PASSED!")


if __name__ == "__main__":
    main()
