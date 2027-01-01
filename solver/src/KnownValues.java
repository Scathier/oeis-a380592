import java.math.BigInteger;
import java.util.HashMap;
import java.util.Map;

/**
 * Known OEIS A380592 values (n=1..8 verified OEIS, n=9..10 Mete Ozgur Polat Dec 2026)
 * and exact trivial upper bounds 3^{n(n-1)}.
 */
public final class KnownValues {
    public static final Map<Integer, BigInteger> OEIS = new HashMap<>();
    public static final Map<Integer, BigInteger> CLAIMED = new HashMap<>();

    static {
        OEIS.put(1, new BigInteger("1"));
        OEIS.put(2, new BigInteger("3"));
        OEIS.put(3, new BigInteger("27"));
        OEIS.put(4, new BigInteger("1083"));
        OEIS.put(5, new BigInteger("296081"));
        OEIS.put(6, new BigInteger("696779523"));
        OEIS.put(7, new BigInteger("16503494334993"));
        OEIS.put(8, new BigInteger("3439079361325736243"));

        CLAIMED.put(9, new BigInteger("6939097800033895442470737"));
        CLAIMED.put(10, new BigInteger("121040215950296718995771508111153"));
    }

    /** Trivial exact upper bound on a(n): 3^{n(n-1)} (all match outcomes). */
    public static BigInteger upperBound(int n) {
        return BigInteger.valueOf(3).pow(n * (n - 1));
    }

    /** Check computed a(n) against known OEIS or claimed values. */
    public static String check(int n, BigInteger value) {
        if (OEIS.containsKey(n)) {
            BigInteger exp = OEIS.get(n);
            if (!exp.equals(value)) {
                throw new AssertionError("OEIS MISMATCH at n=" + n + ": got " + value + ", expected " + exp);
            }
            return "EXACT OEIS MATCH";
        }
        if (CLAIMED.containsKey(n)) {
            BigInteger exp = CLAIMED.get(n);
            if (exp.equals(value)) {
                return "MATCHES METE CLAIM";
            } else {
                return "DIFFERS FROM METE CLAIM (claimed=" + exp + ")";
            }
        }
        return "NEW TERM";
    }
}
