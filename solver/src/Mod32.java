/**
 * Fast 30-bit/31-bit modular arithmetic (primes p < 2^31) for benchmarking
 * against 62-bit Montgomery and for optional smaller-memory NTT/DFT paths.
 */
public final class Mod32 {
    public final int p;
    public final long pLong;
    public final int pInv;   // p * pInv == 1 (mod 2^32)
    public final int one;    // 2^32 mod p
    public final int r2;     // 2^64 mod p

    public Mod32(int p) {
        if (p <= 2 || (p & 1) == 0 || p >= (1 << 30)) {
            throw new IllegalArgumentException("Prime p must be odd and < 2^30 for signed 32-bit Mont: " + p);
        }
        this.p = p;
        this.pLong = p;
        this.pInv = invMod2Pow32(p);
        this.one = (int) ((1L << 32) % p);
        this.r2 = (int) (((1L << 32) % p) * ((1L << 32) % p) % p);
    }

    private static int invMod2Pow32(int a) {
        int x = a;
        x *= 2 - a * x;
        x *= 2 - a * x;
        x *= 2 - a * x;
        x *= 2 - a * x;
        x *= 2 - a * x;
        return x;
    }

    /** Signed 32-bit Montgomery multiply for p < 2^30: returns a*b*2^{-32} mod p in (-p, p). */
    public int mul(int a, int b) {
        long ab = (long) a * (long) b;
        int m = (int) ab * pInv;
        return (int) ((ab - (long) m * pLong) >> 32);
    }

    public static int mul(int a, int b, long pLong, int pInv) {
        long ab = (long) a * (long) b;
        int m = (int) ab * pInv;
        return (int) ((ab - (long) m * pLong) >> 32);
    }

    public int toMont(int x) {
        int y = x % p;
        if (y < 0) y += p;
        return mul(y, r2);
    }

    public int fromMont(int x) {
        int m = x * pInv;
        int r = (int) (((long) x - (long) m * pLong) >> 32);
        if (r < 0) r += p;
        if (r >= p) r -= p;
        return r;
    }

    public int pow(int base, long exp) {
        long res = 1;
        long b = ((base % p) + p) % p;
        long e = exp;
        while (e > 0) {
            if ((e & 1L) != 0) res = (res * b) % pLong;
            b = (b * b) % pLong;
            e >>>= 1;
        }
        return (int) res;
    }

    public int inv(int a) {
        return pow(a, pLong - 2);
    }
}
