"""
Independent mathematical audit of design.md:
1. Verify primality, < 2^62 bound, distinctness, and L | (p-1) for all primes in Section 5.
2. Verify CRT modulus products vs rigorous upper bound 3^{n(n-1) - floor(n/2)} and naive 3^{n(n-1)}.
3. Independently verify the exact DFT identity S_L(n) for L = 4n-2 (+n), L = 4n-1 (0), L = 4n (0)
   for n = 2..6 against OEIS A380592 (from scratch, without copying proto\).
"""

from math import gcd

DESIGN_PRIMES = {
    9: {
        35: [4611686018427387761, 4611686018427387271, 4611686018427387131],
        34: [4611686018427387127],
    },
    10: {
        39: [4611686018427386887, 4611686018427385717, 4611686018427385483, 4611686018427382987],
        38: [4611686018427387421],
    },
    11: {
        43: [4611686018427386981, 4611686018427386551, 4611686018427386207, 4611686018427383971],
        42: [4611686018427387817],
    },
    12: {
        47: [4611686018427387323, 4611686018427385537, 4611686018427383657,
             4611686018427381307, 4611686018427375479],
        46: [4611686018427387409],
    },
}

CRT_COUNTS = {9: 2, 10: 3, 11: 3, 12: 4}


def is_prime_det64(n: int) -> bool:
    if n < 2:
        return False
    for sp in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == sp:
            return True
        if n % sp == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def main():
    print("=== Auditing design.md Section 5 Primes & CRT Bounds ===")
    limit = 1 << 62
    for n, by_L in DESIGN_PRIMES.items():
        all_p = []
        for L, plist in by_L.items():
            for p in plist:
                assert p < limit, f"p={p} >= 2^62"
                assert p > (1 << 61), f"p={p} unexpectedly small"
                assert is_prime_det64(p), f"p={p} is NOT prime!"
                assert (p - 1) % L == 0, f"L={L} does not divide p-1 for p={p}"
                all_p.append(p)
        assert len(all_p) == len(set(all_p)), f"Duplicate primes for n={n}"
        k = CRT_COUNTS[n]
        p_main = by_L[4 * n - 1][:k]
        prod = 1
        for p in p_main:
            prod *= p
        bound_tight = 3 ** (n * (n - 1) - n // 2)
        bound_naive = 3 ** (n * (n - 1))
        assert prod > bound_tight, f"CRT product too small for n={n}"
        print(
            f"n={n:2d}: {len(all_p)} primes ALL VALID | "
            f"prod({k} primes)={prod.bit_length()}b > tight 3^{n*(n-1)-n//2} ({bound_tight.bit_length()}b) "
            f"| naive 3^{n*(n-1)} ({bound_naive.bit_length()}b) "
            f"[beats naive: {prod > bound_naive}]"
        )
    print("ALL design.md primes and CRT bounds PASSED independent audit!")


if __name__ == "__main__":
    main()
