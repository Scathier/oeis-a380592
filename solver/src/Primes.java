import java.util.ArrayList;
import java.util.List;

/**
 * Deterministic 64-bit Miller-Rabin primality testing, smooth prime generation
 * (p == 1 mod M), primitive roots, and exact L-th roots of unity.
 */
public final class Primes {

    // Deterministic bases for all n < 2^64 (Jim Sinclair 2011)
    private static final long[] MR_BASES = {
        2L, 325L, 9375L, 28178L, 450775L, 9780504L, 1795265022L
    };

    /** Exact unsigned 64-bit (a * b) % mod via BigInteger-free decomposition (safe for mod < 2^62). */
    public static long mulMod(long a, long b, long mod) {
        // For mod < 2^62, Mod64 or 128-bit reduction works; here we use exact Mod64 when odd
        // or simple binary/BigInteger fallback for general mod.
        if ((mod & 1L) == 1L && mod < (1L << 62)) {
            Mod64 m = new Mod64(mod);
            return m.fromMont(m.mul(m.toMont(a), m.toMont(b)));
        }
        return java.math.BigInteger.valueOf(a)
            .multiply(java.math.BigInteger.valueOf(b))
            .mod(java.math.BigInteger.valueOf(mod))
            .longValue();
    }

    /** Deterministic primality test for 0 <= n < 2^62. */
    public static boolean isPrime(long n) {
        if (n < 2) return false;
        long[] smallPrimes = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
        for (long sp : smallPrimes) {
            if (n == sp) return true;
            if (n % sp == 0) return false;
        }
        if (n < 41L * 41L) return true;

        long d = n - 1;
        int s = Long.numberOfTrailingZeros(d);
        d >>>= s;

        Mod64 mod = new Mod64(n);
        long oneMont = mod.one;
        long negOneMont = -oneMont;

        for (long a : MR_BASES) {
            long base = a % n;
            if (base == 0) continue;
            long x = mod.powMont(mod.toMont(base), d);
            long xc = mod.fromMont(x);
            if (xc == 1 || xc == n - 1) continue;
            boolean composite = true;
            for (int r = 1; r < s; r++) {
                x = mod.mul(x, x);
                xc = mod.fromMont(x);
                if (xc == n - 1) {
                    composite = false;
                    break;
                }
            }
            if (composite) return false;
        }
        return true;
    }

    /**
     * Find `count` distinct primes p < maxP with p == 1 (mod step), searching downward from maxP.
     * For example, step = lcm(1..64) or a power-of-2 * small-primes smooth step.
     */
    public static long[] findPrimes(long maxP, long step, int count) {
        if (step <= 0 || (step & 1L) != 0) {
            throw new IllegalArgumentException("step must be positive and even: " + step);
        }
        long k = (maxP - 1) / step;
        long[] out = new long[count];
        int found = 0;
        while (found < count && k > 0) {
            long cand = k * step + 1;
            if (isPrime(cand)) {
                out[found++] = cand;
            }
            k--;
        }
        if (found < count) {
            throw new IllegalStateException("Could only find " + found + " primes");
        }
        return out;
    }

    /** Trial factor n into distinct prime factors (sufficient for n = p - 1 with known smooth part + Pollard rho if needed). */
    public static long[] distinctPrimeFactors(long n) {
        List<Long> factors = new ArrayList<>();
        long x = n;
        if ((x & 1L) == 0) {
            factors.add(2L);
            while ((x & 1L) == 0) x >>>= 1;
        }
        for (long d = 3; d * d <= x && d <= 200_000L; d += 2) {
            if (x % d == 0) {
                factors.add(d);
                while (x % d == 0) x /= d;
            }
        }
        if (x > 1) {
            factorLarge(x, factors);
        }
        return factors.stream().distinct().mapToLong(Long::longValue).toArray();
    }

    private static void factorLarge(long n, List<Long> out) {
        if (n == 1) return;
        if (isPrime(n)) {
            out.add(n);
            return;
        }
        long d = pollardRho(n);
        factorLarge(d, out);
        factorLarge(n / d, out);
    }

    private static long pollardRho(long n) {
        if ((n & 1L) == 0) return 2;
        Mod64 mod = new Mod64(n);
        for (long c = 1; ; c++) {
            long cMont = mod.toMont(c);
            long x = mod.toMont(2);
            long y = x;
            long d = 1;
            while (d == 1) {
                x = mod.add(mod.mul(x, x), cMont);
                y = mod.add(mod.mul(y, y), cMont);
                y = mod.add(mod.mul(y, y), cMont);
                long diff = mod.fromMont(mod.sub(x, y));
                d = gcd(diff, n);
            }
            if (d != n) return d;
        }
    }

    public static long gcd(long a, long b) {
        while (b != 0) {
            long t = a % b;
            a = b;
            b = t;
        }
        return Math.abs(a);
    }

    /** Find the smallest primitive root modulo prime p (< 2^62). */
    public static long primitiveRoot(long p) {
        long phi = p - 1;
        long[] pf = distinctPrimeFactors(phi);
        Mod64 mod = new Mod64(p);
        for (long g = 2; g < p; g++) {
            boolean ok = true;
            for (long q : pf) {
                if (mod.pow(g, phi / q) == 1) {
                    ok = false;
                    break;
                }
            }
            if (ok) return g;
        }
        throw new IllegalStateException("No primitive root found for " + p);
    }

    /** Find a primitive L-th root of unity modulo prime p (requires L | p - 1). */
    public static long primitiveRootOfUnity(long p, long L) {
        if ((p - 1) % L != 0) {
            throw new IllegalArgumentException("L=" + L + " does not divide p-1=" + (p - 1));
        }
        long g = primitiveRoot(p);
        Mod64 mod = new Mod64(p);
        long omega = mod.pow(g, (p - 1) / L);
        // Sanity check
        if (mod.pow(omega, L) != 1) {
            throw new AssertionError("omega^L != 1");
        }
        return omega;
    }
}
