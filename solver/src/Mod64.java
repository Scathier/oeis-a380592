/**
 * Ultra-fast 62-bit signed Montgomery modular arithmetic for JDK 17+.
 *
 * Uses Math.multiplyHigh (x86-64 imulq intrinsic) for branchless, carry-free
 * signed Montgomery REDC:
 *   For odd prime p < 2^62 and a, b in (-p, p):
 *     lo = a * b
 *     hi = Math.multiplyHigh(a, b)
 *     m  = lo * pInv    (where p * pInv == 1 mod 2^64)
 *     r  = hi - Math.multiplyHigh(m, p)
 *   Guarantees r == a * b * 2^{-64} (mod p) and r in (-3p/4, 3p/4) subset (-p, p).
 *   Even for a in (-2p, 2p) and b in (-p, p), |r| < p holds without any branch!
 */
public final class Mod64 {
    public final long p;
    public final long pInv;    // p * pInv == 1 (mod 2^64)
    public final long r2;      // 2^128 mod p (for converting into Montgomery form)
    public final long one;     // 2^64 mod p (Montgomery representation of 1)

    public Mod64(long p) {
        if (p <= 2 || (p & 1L) == 0 || p >= (1L << 62)) {
            throw new IllegalArgumentException("Prime p must be odd and < 2^62: " + p);
        }
        this.p = p;
        this.pInv = invMod2Pow64(p);
        this.one = computeRModP(p);
        this.r2 = computeR2ModP(p, this.one);
    }

    private static long invMod2Pow64(long a) {
        // Newton's method: 6 iterations suffice for 64 bits
        long x = a;
        x *= 2L - a * x;
        x *= 2L - a * x;
        x *= 2L - a * x;
        x *= 2L - a * x;
        x *= 2L - a * x;
        x *= 2L - a * x;
        return x;
    }

    private static long computeRModP(long p) {
        // 2^64 mod p = (2^64 - p) mod p = (-p) unsigned % p
        return Long.remainderUnsigned(-p, p);
    }

    private static long computeR2ModP(long p, long rModP) {
        // Repeated doubling of rModP 64 times mod p
        long x = rModP;
        for (int i = 0; i < 64; i++) {
            x += x;
            if (x >= p) x -= p;
        }
        return x;
    }

    /** Branchless signed Montgomery multiply: returns a*b*R^{-1} mod p in (-p, p). */
    public long mul(long a, long b) {
        long lo = a * b;
        long hi = Math.multiplyHigh(a, b);
        long m = lo * pInv;
        return hi - Math.multiplyHigh(m, p);
    }

    /** Static version for hot loops where p and pInv are held in local registers. */
    public static long mul(long a, long b, long p, long pInv) {
        long lo = a * b;
        long hi = Math.multiplyHigh(a, b);
        long m = lo * pInv;
        return hi - Math.multiplyHigh(m, p);
    }

    /** Convert standard value x (any signed long, or in [0, p)) to Montgomery form in (-p, p). */
    public long toMont(long x) {
        long y = x % p;
        if (y < 0) y += p;
        return mul(y, r2);
    }

    /** Convert Montgomery form x in (-p, p) back to canonical [0, p). */
    public long fromMont(long x) {
        long m = x * pInv;
        long r = -Math.multiplyHigh(m, p);
        // Since x = 0*2^64 + u(x) for x >= 0, or (-1)*2^64 + u(x) for x < 0:
        // Correct sign extension of x as 128-bit integer is hi = (x >> 63):
        r += (x >> 63);
        if (r < 0) r += p;
        if (r >= p) r -= p;
        return r;
    }

    /** Normalize signed representative in (-2p, 2p) to (-p, p). */
    public long normSigned(long x) {
        if (x >= p) return x - p;
        if (x <= -p) return x + p;
        return x;
    }

    /** Normalize signed representative in (-2p, 2p) to [0, p). */
    public long normPos(long x) {
        if (x >= p) x -= p;
        if (x < 0) x += p;
        if (x < 0) x += p;
        return x;
    }

    /** Add two signed representatives in (-p, p) -> (-p, p). */
    public long add(long a, long b) {
        long s = a + b;
        if (s >= p) s -= p;
        else if (s <= -p) s += p;
        return s;
    }

    /** Subtract two signed representatives in (-p, p) -> (-p, p). */
    public long sub(long a, long b) {
        long s = a - b;
        if (s >= p) s -= p;
        else if (s <= -p) s += p;
        return s;
    }

    /** Montgomery modular exponentiation: baseMont^exp (in Montgomery form). */
    public long powMont(long baseMont, long exp) {
        long res = one;
        long b = baseMont;
        long e = exp;
        while (e > 0) {
            if ((e & 1L) != 0) res = mul(res, b);
            b = mul(b, b);
            e >>>= 1;
        }
        return res;
    }

    /** Standard modular exponentiation: returns base^exp mod p in [0, p). */
    public long pow(long base, long exp) {
        return fromMont(powMont(toMont(base), exp));
    }

    /** Standard modular inverse for prime p: returns a^{-1} mod p in [0, p). */
    public long inv(long a) {
        long x = a % p;
        if (x < 0) x += p;
        if (x == 0) throw new ArithmeticException("Inverse of 0 mod " + p);
        return pow(x, p - 2);
    }

    /** Montgomery modular inverse: takes Montgomery form, returns Montgomery form. */
    public long invMont(long aMont) {
        return powMont(aMont, p - 2);
    }
}
