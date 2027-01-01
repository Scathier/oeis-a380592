import java.math.BigInteger;

/**
 * Exact Chinese Remainder Theorem (CRT) reconstruction with mandatory
 * verification-prime checking and upper-bound validation.
 */
public final class Crt {

    /**
     * Reconstruct exact non-negative x in [0, prod(primes) - 1] such that
     * x == residues[i] (mod primes[i]) for i = 0 .. count - 1.
     */
    public static BigInteger reconstruct(long[] primes, long[] residues, int count) {
        BigInteger M = BigInteger.ONE;
        BigInteger x = BigInteger.ZERO;
        for (int i = 0; i < count; i++) {
            BigInteger pi = BigInteger.valueOf(primes[i]);
            long ri = ((residues[i] % primes[i]) + primes[i]) % primes[i];
            BigInteger r = BigInteger.valueOf(ri);
            BigInteger xModP = x.mod(pi);
            BigInteger diff = r.subtract(xModP).mod(pi);
            BigInteger inv = M.mod(pi).modInverse(pi);
            BigInteger k = diff.multiply(inv).mod(pi);
            x = x.add(M.multiply(k));
            M = M.multiply(pi);
        }
        return x;
    }

    /**
     * Reconstruct using the first `reconCount` primes, then verify:
     *   1. x <= upperBound (so no wrap-around modulo prod(reconPrimes))
     *   2. For every extra prime i >= reconCount: x mod primes[i] == residues[i]
     * Throws IllegalStateException if any verification check fails!
     */
    public static BigInteger reconstructAndVerify(
            long[] primes,
            long[] residues,
            int reconCount,
            BigInteger upperBound) {
        if (primes.length != residues.length || reconCount <= 0 || reconCount > primes.length) {
            throw new IllegalArgumentException("Invalid prime/residue counts");
        }
        BigInteger prod = BigInteger.ONE;
        for (int i = 0; i < reconCount; i++) {
            prod = prod.multiply(BigInteger.valueOf(primes[i]));
        }
        if (prod.compareTo(upperBound) <= 0) {
            throw new IllegalStateException(
                "Reconstruction modulus product (" + prod.bitLength() + " bits) <= upperBound ("
                + upperBound.bitLength() + " bits)");
        }
        BigInteger x = reconstruct(primes, residues, reconCount);
        if (x.compareTo(upperBound) > 0) {
            throw new IllegalStateException(
                "Reconstructed value exceeds upper bound! x=" + x + ", bound=" + upperBound);
        }
        for (int i = reconCount; i < primes.length; i++) {
            long expected = ((residues[i] % primes[i]) + primes[i]) % primes[i];
            long actual = x.mod(BigInteger.valueOf(primes[i])).longValue();
            if (actual != expected) {
                throw new IllegalStateException(
                    "CRT VERIFICATION FAILED on extra prime p[" + i + "]=" + primes[i]
                    + ": reconstructed mod p = " + actual + " != computed residue " + expected);
            }
        }
        return x;
    }
}
