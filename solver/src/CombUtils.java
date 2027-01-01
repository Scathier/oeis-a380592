import java.util.Arrays;

/**
 * Reusable combinatorial & multiset-orbit utilities for symmetric multivariate DFTs
 * and partition/composition enumeration.
 */
public final class CombUtils {

    /** Precomputed factorials and inverse factorials modulo p (standard [0, p) and Montgomery). */
    public static final class FactTable {
        public final Mod64 mod;
        public final long[] fact;
        public final long[] invFact;
        public final long[] factMont;
        public final long[] invFactMont;

        public FactTable(Mod64 mod, int maxN) {
            this.mod = mod;
            this.fact = new long[maxN + 1];
            this.invFact = new long[maxN + 1];
            this.factMont = new long[maxN + 1];
            this.invFactMont = new long[maxN + 1];

            fact[0] = 1;
            factMont[0] = mod.one;
            for (int i = 1; i <= maxN; i++) {
                factMont[i] = mod.mul(factMont[i - 1], mod.toMont(i));
                fact[i] = mod.fromMont(factMont[i]);
            }
            invFact[maxN] = mod.inv(fact[maxN]);
            invFactMont[maxN] = mod.toMont(invFact[maxN]);
            for (int i = maxN; i >= 1; i--) {
                invFactMont[i - 1] = mod.mul(invFactMont[i], mod.toMont(i));
                invFact[i - 1] = mod.fromMont(invFactMont[i - 1]);
            }
        }

        /** Compute multinomial weight b! / prod(mult_k!) in Montgomery form from sorted tuple of length b. */
        public long multinomialWeightMont(int[] sortedTuple, int b) {
            long w = factMont[b];
            int i = 0;
            while (i < b) {
                int j = i + 1;
                while (j < b && sortedTuple[j] == sortedTuple[i]) j++;
                int mult = j - i;
                if (mult > 1) {
                    w = mod.mul(w, invFactMont[mult]);
                }
                i = j;
            }
            return w;
        }
    }

    /** Exact binomial coefficient C(n, k) as long (safe for small n, k). */
    public static long binom(int n, int k) {
        if (k < 0 || k > n) return 0;
        if (k > n - k) k = n - k;
        long res = 1;
        for (int i = 1; i <= k; i++) {
            res = res * (n - k + i) / i;
        }
        return res;
    }

    /**
     * Advance a non-decreasing tuple `t[0..b-1]` in [minVal, maxVal] lexicographically.
     * Returns true if advanced, false if finished. Zero allocations.
     */
    public static boolean nextNonDecreasing(int[] t, int b, int maxVal) {
        for (int i = b - 1; i >= 0; i--) {
            if (t[i] < maxVal) {
                int v = t[i] + 1;
                for (int j = i; j < b; j++) {
                    t[j] = v;
                }
                return true;
            }
        }
        return false;
    }

    /**
     * Count total non-decreasing tuples of length b with values in [0, L-1]: C(L + b - 1, b).
     */
    public static long countMultisets(int L, int b) {
        return binom(L + b - 1, b);
    }

    /**
     * Build a list of prefix tasks (first `prefixLen` fixed values of a non-decreasing tuple)
     * for balanced multi-threaded work distribution across 12 threads.
     */
    public static int[][] buildPrefixTasks(int L, int prefixLen, int startMin) {
        if (prefixLen == 0) return new int[][]{new int[0]};
        int range = L - startMin;
        int count = (int) binom(range + prefixLen - 1, prefixLen);
        int[][] tasks = new int[count][prefixLen];
        int[] cur = new int[prefixLen];
        Arrays.fill(cur, startMin);
        int idx = 0;
        do {
            System.arraycopy(cur, 0, tasks[idx++], 0, prefixLen);
        } while (nextNonDecreasing(cur, prefixLen, L - 1));
        return tasks;
    }
}
