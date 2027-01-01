import java.math.BigInteger;
import java.util.Arrays;

/**
 * Independent exact verifier for OEIS A380592 for n=1..8 using canonical
 * single-round-robin DP squaring (completely independent of DFT / meet-in-the-middle).
 *
 * Stores G_k(x) = prod_{1<=i<j<=k} (x_i^3 + x_i x_j + x_j^3) grouped by sorted
 * score tuple u = (u_0 <= ... <= u_{k-1}), packed 5 bits per entry into a single long.
 * Since sum of all coefficients in G_8 is 3^28 ~ 2.29e13 < 2^45, all DP sums fit in signed long.
 */
public final class ExactRefDP {

    private static final long[] KNOWN_OEIS = {
        0L,
        1L,
        3L,
        27L,
        1083L,
        296081L,
        696779523L,
        16503494334993L,
        3439079361325736243L
    };

    private static final long[] FACT = new long[13];
    static {
        FACT[0] = 1;
        for (int i = 1; i < FACT.length; i++) FACT[i] = FACT[i - 1] * i;
    }

    /** Compact open-addressed long -> long map (0 key is unused sentinel; we store key + 1). */
    private static final class LongLongMap {
        long[] keys;
        long[] vals;
        int mask;
        int size;
        int threshold;

        LongLongMap(int initialPow2) {
            int cap = 1 << initialPow2;
            keys = new long[cap];
            vals = new long[cap];
            mask = cap - 1;
            threshold = (int) (cap * 0.65);
        }

        private static int mix(long k) {
            k ^= (k >>> 33);
            k *= 0xff51afd7ed558ccdL;
            k ^= (k >>> 33);
            k *= 0xc4ceb9fe1a85ec53L;
            k ^= (k >>> 33);
            return (int) k;
        }

        void add(long rawKey, long delta) {
            long k = rawKey + 1L;
            if (size >= threshold) rehash();
            int idx = mix(k) & mask;
            while (true) {
                long cur = keys[idx];
                if (cur == 0L) {
                    keys[idx] = k;
                    vals[idx] = delta;
                    size++;
                    return;
                }
                if (cur == k) {
                    vals[idx] += delta;
                    return;
                }
                idx = (idx + 1) & mask;
            }
        }

        long get(long rawKey) {
            long k = rawKey + 1L;
            int idx = mix(k) & mask;
            while (true) {
                long cur = keys[idx];
                if (cur == 0L) return 0L;
                if (cur == k) return vals[idx];
                idx = (idx + 1) & mask;
            }
        }

        private void rehash() {
            int newCap = keys.length << 1;
            long[] nk = new long[newCap];
            long[] nv = new long[newCap];
            int nm = newCap - 1;
            for (int i = 0; i < keys.length; i++) {
                long k = keys[i];
                if (k != 0L) {
                    int idx = mix(k) & nm;
                    while (nk[idx] != 0L) idx = (idx + 1) & nm;
                    nk[idx] = k;
                    nv[idx] = vals[i];
                }
            }
            keys = nk;
            vals = nv;
            mask = nm;
            threshold = (int) (newCap * 0.65);
        }
    }

    private static long packSorted(int[] a, int len) {
        // Insertion sort small array a[0..len-1]
        for (int i = 1; i < len; i++) {
            int v = a[i];
            int j = i - 1;
            while (j >= 0 && a[j] > v) {
                a[j + 1] = a[j];
                j--;
            }
            a[j + 1] = v;
        }
        long key = 0L;
        for (int i = 0; i < len; i++) {
            key |= ((long) a[i]) << (5 * i);
        }
        return key;
    }

    private static void unpack(long key, int[] out, int len) {
        for (int i = 0; i < len; i++) {
            out[i] = (int) ((key >>> (5 * i)) & 31L);
        }
    }

    private static long multFromSorted(int[] a, int len) {
        long res = FACT[len];
        int i = 0;
        while (i < len) {
            int j = i + 1;
            while (j < len && a[j] == a[i]) j++;
            res /= FACT[j - i];
            i = j;
        }
        return res;
    }

    private static final class RunTrans {
        final int w, d, l;
        final long ways;
        final int addNew;
        RunTrans(int w, int d, int l, long ways, int addNew) {
            this.w = w; this.d = d; this.l = l; this.ways = ways; this.addNew = addNew;
        }
    }

    private static RunTrans[][] buildRunTransitions(int maxM) {
        RunTrans[][] table = new RunTrans[maxM + 1][];
        for (int m = 1; m <= maxM; m++) {
            int count = (m + 1) * (m + 2) / 2;
            RunTrans[] arr = new RunTrans[count];
            int idx = 0;
            for (int w = 0; w <= m; w++) {
                for (int d = 0; d <= m - w; d++) {
                    int l = m - w - d;
                    long ways = FACT[m] / (FACT[w] * FACT[d] * FACT[l]);
                    arr[idx++] = new RunTrans(w, d, l, ways, 3 * l + d);
                }
            }
            table[m] = arr;
        }
        return table;
    }

    private static void dfsRuns(
            int runIdx, int numRuns, int[] runVal, int[] runCnt,
            RunTrans[][] runTrans,
            int pos, int[] buf, int[] tmp, int newTeamScore, long waysAcc,
            int k, LongLongMap nextMap) {
        if (runIdx == numRuns) {
            System.arraycopy(buf, 0, tmp, 0, k - 1);
            tmp[k - 1] = newTeamScore;
            long packed = packSorted(tmp, k);
            nextMap.add(packed, waysAcc);
            return;
        }
        int val = runVal[runIdx];
        int cnt = runCnt[runIdx];
        RunTrans[] trans = runTrans[cnt];
        for (RunTrans t : trans) {
            int p = pos;
            for (int i = 0; i < t.l; i++) buf[p++] = val;
            for (int i = 0; i < t.d; i++) buf[p++] = val + 1;
            for (int i = 0; i < t.w; i++) buf[p++] = val + 3;
            dfsRuns(runIdx + 1, numRuns, runVal, runCnt, runTrans,
                    p, buf, tmp, newTeamScore + t.addNew, waysAcc * t.ways, k, nextMap);
        }
    }

    public static void main(String[] args) {
        int maxN = args.length > 0 ? Integer.parseInt(args[0]) : 8;
        RunTrans[][] runTrans = buildRunTransitions(maxN);

        LongLongMap dp = new LongLongMap(4);
        dp.add(0L, 1L);

        int[] u = new int[maxN];
        int[] comp = new int[maxN];
        int[] runVal = new int[maxN];
        int[] runCnt = new int[maxN];
        int[] buf = new int[maxN];
        int[] tmp = new int[maxN];

        System.out.println("=== Independent Java Single-Round-Robin DP Squaring Verifier (n=1.." + maxN + ") ===");
        for (int n = 1; n <= maxN; n++) {
            long t0 = System.nanoTime();
            if (n > 1) {
                int initPow = Math.max(6, 32 - Integer.numberOfLeadingZeros(dp.size * 12));
                LongLongMap next = new LongLongMap(initPow);
                for (int idx = 0; idx < dp.keys.length; idx++) {
                    long kk = dp.keys[idx];
                    if (kk == 0L) continue;
                    long rawKey = kk - 1L;
                    long coeff = dp.vals[idx];
                    unpack(rawKey, u, n - 1);
                    int numRuns = 0;
                    int i = 0;
                    while (i < n - 1) {
                        int j = i + 1;
                        while (j < n - 1 && u[j] == u[i]) j++;
                        runVal[numRuns] = u[i];
                        runCnt[numRuns] = j - i;
                        numRuns++;
                        i = j;
                    }
                    dfsRuns(0, numRuns, runVal, runCnt, runTrans, 0, buf, tmp, 0, coeff, n, next);
                }
                dp = next;
            }

            // Verify symmetry divisibility and compute a_s(n) for s = 2(n-1)..3(n-1)
            BigInteger totalA = BigInteger.ZERO;
            StringBuilder sb = new StringBuilder();
            BigInteger bN = BigInteger.ZERO;
            for (int t = n - 1; t <= (3 * (n - 1)) / 2; t++) {
                Arrays.fill(tmp, 0, n, t);
                long kConst = packSorted(tmp, n);
                long v = dp.get(kConst);
                // mult((t,...,t)) == 1
                bN = bN.add(BigInteger.valueOf(v));
            }

            for (int s = 2 * (n - 1); s <= 3 * (n - 1); s++) {
                BigInteger sumS = BigInteger.ZERO;
                for (int idx = 0; idx < dp.keys.length; idx++) {
                    long kk = dp.keys[idx];
                    if (kk == 0L) continue;
                    long rawKey = kk - 1L;
                    long totU = dp.vals[idx];
                    unpack(rawKey, u, n);
                    if (u[n - 1] > s) continue;
                    // Complement is already sorted: (s - u[n-1], ..., s - u[0])
                    long compKey = 0L;
                    for (int j = 0; j < n; j++) {
                        comp[j] = s - u[n - 1 - j];
                        compKey |= ((long) comp[j]) << (5 * j);
                    }
                    long totComp = dp.get(compKey);
                    if (totComp == 0L) continue;
                    long m = multFromSorted(u, n);
                    if (totU % m != 0L || totComp % m != 0L) {
                        throw new AssertionError("Symmetry divisibility failed!");
                    }
                    long cu = totU / m;
                    long cc = totComp / m;
                    sumS = sumS.add(BigInteger.valueOf(m).multiply(BigInteger.valueOf(cu)).multiply(BigInteger.valueOf(cc)));
                }
                if (s == 2 * (n - 1) && !sumS.equals(BigInteger.ONE)) {
                    throw new AssertionError("a_{2(n-1)}(n) != 1");
                }
                if ((s & 1) == 1) {
                    int pow2 = (n + 1) / 2;
                    BigInteger modPow2 = BigInteger.ONE.shiftLeft(pow2);
                    if (!sumS.mod(modPow2).equals(BigInteger.ZERO)) {
                        throw new AssertionError("Odd-s 2^ceil(n/2) divisibility failed for n=" + n + " s=" + s);
                    }
                }
                totalA = totalA.add(sumS);
                if (sb.length() > 0) sb.append(", ");
                sb.append(s).append(":").append(sumS);
            }

            double sec = (System.nanoTime() - t0) / 1e9;
            boolean oeisOk = (n < KNOWN_OEIS.length) && totalA.equals(BigInteger.valueOf(KNOWN_OEIS[n]));
            boolean parityOk = totalA.and(BigInteger.ONE).equals(bN.and(BigInteger.ONE));
            System.out.printf("n=%d: states=%7d  time=%6.3fs  a(n)=%s  OEIS_OK=%b  b(n)=%s  parity_OK=%b%n",
                    n, dp.size, sec, totalA, oeisOk, bN, parityOk);
            System.out.println("     a_s(n): {" + sb + "}");
            if (n < KNOWN_OEIS.length && !oeisOk) {
                throw new AssertionError("OEIS mismatch for n=" + n);
            }
            if (!parityOk) {
                throw new AssertionError("Parity mismatch for n=" + n);
            }
        }
    }
}
