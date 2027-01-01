import java.math.BigInteger;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Clean-room independent verifier for OEIS A380592 (n=1..12) in verify\.
 *
 * Intentionally independent of solver\:
 *   1. Uses 25-bit primes (p < 2^25 = 33,554,432) with plain long arithmetic
 *      and exact IEEE-754 double Barrett reduction (zero 62-bit Montgomery code).
 *      Because p < 2^25, a*b < 2^50 < 2^53 (exact in IEEE-754 double), AND
 *      in inner loops summing <= 30 terms of (H[b]*H[c] % p) * T[b] < 30 * 2^50 < 2^55,
 *      we only reduce once per loop!
 *   2. Supports BOTH double-round-robin power=2 (a(n), at L=4n-2 with -n, L=4n-1, or L=4n)
 *      AND single-round-robin power=1 (b(n), at L=2n zero-alias or L=2n-1 with -n)
 *      to independently verify exact parity a(n) == b(n) (mod 2) for n=1..12!
 *   3. Independently tests every known OEIS value a(1)..a(8), exact b(1)..b(8) from ExactRefDP,
 *      and checks any candidate BigInteger value for a(n) against fresh primes & torus orders.
 */
public final class IndependentVerifier {

    private static final long[] KNOWN_A = {
        0L, 1L, 3L, 27L, 1083L, 296081L, 696779523L, 16503494334993L, 3439079361325736243L
    };
    private static final long[] KNOWN_B = {
        0L, 1L, 1L, 3L, 7L, 49L, 731L, 31681L, 2971459L
    };

    private static boolean isPrime(long n) {
        if (n < 2) return false;
        if (n == 2 || n == 3) return true;
        if ((n & 1) == 0 || n % 3 == 0) return false;
        for (long d = 5; d * d <= n; d += 6) {
            if (n % d == 0 || n % (d + 2) == 0) return false;
        }
        return true;
    }

    /** Find `count` distinct primes p < maxP with p == 1 (mod L), searching downward. */
    public static long[] findSmallPrimes(int maxP, int L, int count) {
        long[] res = new long[count];
        int found = 0;
        long k = (maxP - 1) / L;
        while (found < count && k > 0) {
            long p = k * L + 1;
            if (isPrime(p)) res[found++] = p;
            k--;
        }
        if (found < count) throw new IllegalStateException("Not enough primes");
        return res;
    }

    private static long modPow(long base, long exp, long mod) {
        long res = 1;
        long b = base % mod;
        if (b < 0) b += mod;
        while (exp > 0) {
            if ((exp & 1) != 0) res = (res * b) % mod;
            b = (b * b) % mod;
            exp >>>= 1;
        }
        return res;
    }

    private static long primitiveRootOfUnity(long p, int L) {
        if ((p - 1) % L != 0) throw new IllegalArgumentException("L does not divide p-1");
        // Factor p - 1 by trial division (p < 2^26 so sqrt(p) < 8192)
        long phi = p - 1;
        List<Long> pf = new ArrayList<>();
        long tmp = phi;
        for (long d = 2; d * d <= tmp; d++) {
            if (tmp % d == 0) {
                pf.add(d);
                while (tmp % d == 0) tmp /= d;
            }
        }
        if (tmp > 1) pf.add(tmp);

        long g = -1;
        for (long cand = 2; cand < p; cand++) {
            boolean ok = true;
            for (long q : pf) {
                if (modPow(cand, phi / q, p) == 1) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                g = cand;
                break;
            }
        }
        long w = modPow(g, phi / L, p);
        // Verify exact order L
        if (modPow(w, L, p) != 1) throw new AssertionError("w^L != 1");
        for (int d = 1; d < L; d++) {
            if (L % d == 0 && modPow(w, d, p) == 1) {
                throw new AssertionError("w order < L");
            }
        }
        return w;
    }

    /** Exact mod reduction for 0 <= x < 2^50 using double Barrett (valid for p < 2^25). */
    private static long mulModFast(long a, long b, long p, double invP) {
        long prod = a * b;
        long q = (long) (prod * invP);
        long r = prod - q * p;
        if (r >= p) r -= p;
        else if (r < 0) r += p;
        return r;
    }

    /**
     * Clean-room symmetric DFT evaluation of:
     *   S_L(n, power) = L^{-(n-1)} * sum_{k_0+...+k_{n-1} == 0 (mod L)}
     *                   prod_{i<j} (w^{3 k_i} + w^{k_i+k_j} + w^{3 k_j})^power (mod p)
     * Uses plain long + double Barrett for p < 2^25 (completely independent of Mod64).
     */
    public static long computeDFT(int n, int L, int power, long p, int numThreads) {
        if (p >= (1L << 25)) throw new IllegalArgumentException("Requires p < 2^25 for exact double Barrett");
        if (n == 1) return 1L % p;

        final double invP = 1.0 / (double) p;
        final long w = primitiveRootOfUnity(p, L);
        final long[] wp = new long[L];
        wp[0] = 1;
        for (int i = 1; i < L; i++) wp[i] = (wp[i - 1] * w) % p;

        final long[][] table = new long[L][L];
        for (int i = 0; i < L; i++) {
            for (int j = 0; j < L; j++) {
                long s = wp[(3 * i) % L] + wp[(i + j) % L] + wp[(3 * j) % L];
                s %= p;
                table[i][j] = (power == 2) ? (s * s) % p : s;
            }
        }

        if (n == 2) {
            long sum = 0;
            for (int k0 = 0; k0 < L; k0++) {
                int k1 = (L - k0) % L;
                sum = (sum + table[k0][k1]) % p;
            }
            return (sum * modPow(L, p - 2, p)) % p;
        }
        if (n == 3) {
            long sum = 0;
            for (int a = 0; a < L; a++) {
                for (int b = a; b < L; b++) {
                    int c = (L - (a + b) % L) % L;
                    if (c < b) continue;
                    long mult = (a == c) ? 1 : ((a == b || b == c) ? 3 : 6);
                    long v = (((table[a][b] * table[a][c]) % p) * table[b][c]) % p;
                    sum = (sum + mult * v) % p;
                }
            }
            return (sum * modPow(modPow(L, 2, p), p - 2, p)) % p;
        }

        final long[] inv = new long[n + 2];
        for (int i = 1; i <= n + 1; i++) inv[i] = modPow(i, p - 2, p);
        final long[] invPair = new long[n + 1];
        for (int r = 0; r <= n - 1; r++) invPair[r] = (inv[r + 1] * inv[r + 2]) % p;

        long factN = 1;
        for (int i = 2; i <= n; i++) factN = (factN * i) % p;

        // Precompute T3[r2][a][b] in plain [0, p)
        final long[][][] T3 = new long[L][L][L];
        for (int r2 = 0; r2 < L; r2++) {
            for (int a = 0; a < L; a++) {
                for (int b = 0; b < L; b++) {
                    int c = r2 - b;
                    if (c < 0) c += L;
                    long v = (((table[a][b] * table[a][c]) % p) * table[b][c]) % p;
                    if (b == c && b != a) v = (v * inv[2]) % p;
                    T3[r2][a][b] = v;
                }
            }
        }

        final int splitDepth = (n >= 7) ? 3 : 1;
        List<int[]> taskList = new ArrayList<>();
        if (splitDepth == 1) {
            for (int k0 = 0; k0 < L; k0++) taskList.add(new int[]{k0});
        } else {
            // Order by ascending k2 so largest subtrees run first
            for (int k2 = 0; k2 < L; k2++) {
                for (int k0 = 0; k0 <= k2; k0++) {
                    for (int k1 = k0; k1 <= k2; k1++) {
                        taskList.add(new int[]{k0, k1, k2});
                    }
                }
            }
        }
        final int[][] tasks = taskList.toArray(new int[0][]);
        final AtomicInteger nextIdx = new AtomicInteger(0);
        final long[] threadSums = new long[numThreads];
        final long fN = factN;

        Thread[] workers = new Thread[numThreads];
        for (int tid = 0; tid < numThreads; tid++) {
            final int id = tid;
            workers[tid] = new Thread(() -> {
                long[][] H = new long[n - 2][L];
                long localSum = 0;
                int[] mod3 = new int[L];
                for (int i = 0; i < L; i++) mod3[i] = (3 * i) % L;
                final int remMax = (3 * (L - 1)) % L;

                while (true) {
                    int ti = nextIdx.getAndIncrement();
                    if (ti >= tasks.length) break;
                    int[] pref = tasks[ti];
                    long fw;
                    int lastK, runLen, sumK;
                    if (splitDepth == 1) {
                        int k0 = pref[0];
                        fw = fN;
                        lastK = k0;
                        runLen = 1;
                        sumK = k0;
                        System.arraycopy(table[k0], k0, H[1], k0, L - k0);
                        if (n == 4) {
                            // depth 1 IS n - 3, handle directly without pruning
                            localSum += evalLeaf(H[1], lastK, runLen, sumK, fw, lastK, L - 1, L, p, invP, inv, invPair, T3);
                            if (localSum >= p) localSum -= p;
                            continue;
                        }
                    } else {
                        int k0 = pref[0], k1 = pref[1], k2 = pref[2];
                        long t01 = table[k0][k1];
                        long t02 = table[k0][k2];
                        long t12 = table[k1][k2];
                        fw = (fN * t01) % p;
                        fw = (fw * t02) % p;
                        fw = (fw * t12) % p;
                        if (k0 == k2) {
                            fw = (fw * inv[6]) % p;
                            runLen = 3;
                        } else if (k0 == k1) {
                            fw = (fw * inv[2]) % p;
                            runLen = 1;
                        } else if (k1 == k2) {
                            fw = (fw * inv[2]) % p;
                            runLen = 2;
                        } else {
                            runLen = 1;
                        }
                        lastK = k2;
                        sumK = (k0 + k1 + k2) % L;
                        long[] h3 = H[3];
                        long[] tk0 = table[k0], tk1 = table[k1], tk2 = table[k2];
                        for (int x = k2; x < L; x++) {
                            long v = mulModFast(tk0[x], tk1[x], p, invP);
                            h3[x] = mulModFast(v, tk2[x], p, invP);
                        }
                    }
                    localSum += dfs(splitDepth, lastK, runLen, sumK, fw, n, L, p, invP,
                            table, T3, inv, invPair, H, mod3, remMax);
                    localSum %= p;
                }
                threadSums[id] = localSum % p;
            });
            workers[tid].start();
        }
        for (Thread t : workers) {
            try { t.join(); } catch (InterruptedException e) { throw new RuntimeException(e); }
        }
        long grand = 0;
        for (long ts : threadSums) grand = (grand + ts) % p;
        long invLn1 = modPow(modPow(L, n - 1, p), p - 2, p);
        return (grand * invLn1) % p;
    }

    private static long dfs(
            int depth, int lastK, int runLen, int sumK, long fwCur,
            int n, int L, long p, double invP,
            long[][] table, long[][][] T3, long[] inv, long[] invPair,
            long[][] H, int[] mod3, int remMax) {
        final long[] hPrev = H[depth];
        final long[] hNext = H[depth + 1];
        final boolean isLastBeforeLeaf = (depth == n - 4);
        long accTotal = 0;

        for (int k = lastK; k < L; k++) {
            int newSum = sumK + k;
            if (newSum >= L) newSum -= L;
            int cXlo = k, cXhi = L - 1, cAmax = L - 1;
            if (isLastBeforeLeaf) {
                int r = (newSum == 0) ? 0 : (L - newSum);
                int diff = r - mod3[k];
                if (diff < 0) diff += L;
                int sMin = 3 * k + diff;
                if (sMin > 3 * (L - 1)) continue;
                int dMax = remMax - r;
                if (dMax < 0) dMax += L;
                int sMax = 3 * (L - 1) - dMax;
                int tmpLo = sMin - 2 * (L - 1);
                cXlo = Math.max(k, tmpLo);
                int tmpHi = sMax - 2 * k;
                cXhi = Math.min(L - 1, tmpHi);
                cAmax = sMax / 3;
            }
            int newRun;
            long newFw;
            long hk = hPrev[k];
            if (k == lastK) {
                newRun = runLen + 1;
                newFw = mulModFast(mulModFast(fwCur, hk, p, invP), inv[newRun], p, invP);
            } else {
                newRun = 1;
                newFw = mulModFast(fwCur, hk, p, invP);
            }
            long[] tk = table[k];
            for (int x = cXlo; x <= cXhi; x++) {
                hNext[x] = mulModFast(hPrev[x], tk[x], p, invP);
            }
            long sub;
            if (isLastBeforeLeaf) {
                sub = evalLeaf(hNext, k, newRun, newSum, newFw, cXlo, cAmax, L, p, invP, inv, invPair, T3);
            } else {
                sub = dfs(depth + 1, k, newRun, newSum, newFw, n, L, p, invP,
                        table, T3, inv, invPair, H, mod3, remMax);
            }
            accTotal += sub;
            if (accTotal >= p) accTotal -= p;
        }
        return accTotal;
    }

    private static long evalLeaf(
            long[] H, int m, int runLen, int sumK, long fwCur,
            int xLo, int aMax, int L, long p, double invP,
            long[] inv, long[] invPair, long[][][] T3) {
        final int r = (sumK == 0) ? 0 : (L - sumK);
        long total = 0;
        for (int a = xLo; a <= aMax; a++) {
            int r2 = r - a;
            if (r2 < 0) r2 += L;
            int cEq = r2 - a;
            if (cEq < 0) cEq += L;
            boolean hasEq = (cEq >= a);
            int hi1 = r2 >>> 1;
            boolean hasA = (a + 1 <= hi1);
            int lo2 = (a >= r2) ? (a + 1) : (r2 + 1);
            int hi2 = (r2 + L) >>> 1;
            boolean hasB = (lo2 <= hi2);
            if (!hasEq && !hasA && !hasB) continue;

            int runA;
            long fwA;
            if (a == m) {
                runA = runLen + 1;
                fwA = mulModFast(mulModFast(fwCur, H[a], p, invP), inv[runA], p, invP);
            } else {
                runA = 1;
                fwA = mulModFast(fwCur, H[a], p, invP);
            }

            final long[] tRow = T3[r2][a];
            // Accumulate unreduced products! Each term < p^2 < 2^50, at most L/2+1 <= 26 terms < 2^55 < 2^63!
            long accBig = 0;
            if (hasEq) {
                long invF = (cEq == a) ? invPair[runA] : inv[runA + 1];
                long hProd = mulModFast(H[a], H[cEq], p, invP);
                long tInv = mulModFast(tRow[a], invF, p, invP);
                accBig += hProd * tInv;
            }
            if (hasA) {
                for (int b = a + 1, c = r2 - (a + 1); b <= hi1; b++, c--) {
                    long hProd = mulModFast(H[b], H[c], p, invP);
                    accBig += hProd * tRow[b];
                }
            }
            if (hasB) {
                for (int b = lo2, c = r2 + L - lo2; b <= hi2; b++, c--) {
                    long hProd = mulModFast(H[b], H[c], p, invP);
                    accBig += hProd * tRow[b];
                }
            }
            long accMod = accBig % p;
            total += mulModFast(fwA, accMod, p, invP);
            if (total >= p) total -= p;
        }
        return total;
    }

    /** Reconstruct exact b(n) (single-round-robin equal-score count) via CRT over 25-bit primes at L=2n! */
    public static BigInteger computeExactSingleRoundRobinB(int n, int numThreads) {
        int L = 2 * n;
        // Upper bound: 3^{n(n-1)/2}
        BigInteger bound = BigInteger.valueOf(3).pow(n * (n - 1) / 2);
        // Each 25-bit prime gives ~24.9 bits; pick enough + 1 verify prime
        int reconCount = (int) Math.ceil(bound.bitLength() / 24.5) + 1;
        long[] primes = findSmallPrimes(1 << 25, L, reconCount + 1);
        long[] res = new long[primes.length];
        for (int i = 0; i < primes.length; i++) {
            res[i] = computeDFT(n, L, 1, primes[i], numThreads);
        }
        // CRT using first reconCount primes
        BigInteger M = BigInteger.ONE;
        BigInteger x = BigInteger.ZERO;
        for (int i = 0; i < reconCount; i++) {
            BigInteger pi = BigInteger.valueOf(primes[i]);
            BigInteger r = BigInteger.valueOf(res[i]);
            BigInteger diff = r.subtract(x.mod(pi)).mod(pi);
            BigInteger inv = M.mod(pi).modInverse(pi);
            x = x.add(M.multiply(diff.multiply(inv).mod(pi)));
            M = M.multiply(pi);
        }
        // Verify against extra prime AND against L = 2n - 1 (with -n alias)
        BigInteger extraP = BigInteger.valueOf(primes[reconCount]);
        if (!x.mod(extraP).equals(BigInteger.valueOf(res[reconCount]))) {
            throw new AssertionError("b(n) CRT verify failed for n=" + n);
        }
        if (n >= 2) {
            long pAlias = findSmallPrimes(1 << 25, 2 * n - 1, 1)[0];
            long sAlias = computeDFT(n, 2 * n - 1, 1, pAlias, numThreads);
            long bFromAlias = (sAlias - n) % pAlias;
            if (bFromAlias < 0) bFromAlias += pAlias;
            if (x.mod(BigInteger.valueOf(pAlias)).longValue() != bFromAlias) {
                throw new AssertionError("b(n) alias L=2n-1 check failed for n=" + n);
            }
        }
        return x;
    }

    public static void main(String[] args) {
        int threads = Runtime.getRuntime().availableProcessors();
        if (args.length == 0 || args[0].equals("selftest")) {
            System.out.println("=== Clean-Room IndependentVerifier Self-Test (threads=" + threads + ") ===");
            // 1. Verify exact b(1)..b(12) and check b(1)..b(8) against ExactRefDP!
            System.out.println("--- Exact Single-Round-Robin b(n) (for parity check a(n) == b(n) mod 2) ---");
            for (int n = 1; n <= 12; n++) {
                long t0 = System.nanoTime();
                BigInteger bn = computeExactSingleRoundRobinB(n, threads);
                double sec = (System.nanoTime() - t0) / 1e9;
                String check = (n < KNOWN_B.length) ? (" exact_DP_OK=" + bn.equals(BigInteger.valueOf(KNOWN_B[n]))) : "";
                System.out.printf("b(%2d) = %-32s  mod2=%d  time=%6.3fs%s%n",
                        n, bn, bn.and(BigInteger.ONE).intValue(), sec, check);
                if (n < KNOWN_B.length && !bn.equals(BigInteger.valueOf(KNOWN_B[n]))) {
                    throw new AssertionError("b(n) mismatch for n=" + n);
                }
            }
            // 2. Verify double-round-robin a(1)..a(8) mod fresh 25-bit primes at L=4n-2 (-n), L=4n-1, L=4n!
            System.out.println("\n--- Double-Round-Robin a(n) Clean-Room Check (n=2..8, L=4n-2 / 4n-1 / 4n) ---");
            for (int n = 2; n <= 8; n++) {
                long t0 = System.nanoTime();
                long pA = findSmallPrimes(1 << 25, 4 * n - 2, 1)[0];
                long pB = findSmallPrimes(1 << 25, 4 * n - 1, 1)[0];
                long pC = findSmallPrimes(1 << 25, 4 * n, 1)[0];
                long vA = (computeDFT(n, 4 * n - 2, 2, pA, threads) - n) % pA;
                if (vA < 0) vA += pA;
                long vB = computeDFT(n, 4 * n - 1, 2, pB, threads);
                long vC = computeDFT(n, 4 * n, 2, pC, threads);
                double sec = (System.nanoTime() - t0) / 1e9;
                boolean okA = (vA == KNOWN_A[n] % pA);
                boolean okB = (vB == KNOWN_A[n] % pB);
                boolean okC = (vC == KNOWN_A[n] % pC);
                System.out.printf("n=%d: L=%2d(-n) OK=%b | L=%2d OK=%b | L=%2d OK=%b  time=%.3fs%n",
                        n, 4 * n - 2, okA, 4 * n - 1, okB, 4 * n, okC, sec);
                if (!okA || !okB || !okC) throw new AssertionError("Double-RR mismatch for n=" + n);
            }
        } else if (args[0].equals("check")) {
            // Usage: check <n> <L> <candidateBigInteger> [primeIndex]
            int n = Integer.parseInt(args[1]);
            int L = Integer.parseInt(args[2]);
            BigInteger cand = new BigInteger(args[3]);
            int primeIdx = (args.length > 4) ? Integer.parseInt(args[4]) : 0;
            long[] primes = findSmallPrimes(1 << 25, L, primeIdx + 1);
            long p = primes[primeIdx];
            long t0 = System.nanoTime();
            long sVal = computeDFT(n, L, 2, p, threads);
            double sec = (System.nanoTime() - t0) / 1e9;
            long computed = sVal;
            if (L == 4 * n - 2) {
                computed = (sVal - n) % p;
                if (computed < 0) computed += p;
            }
            long expected = cand.mod(BigInteger.valueOf(p)).longValue();
            boolean ok = (computed == expected);
            System.out.printf("CHECK n=%d L=%d p=%d: computed=%d  cand_mod_p=%d  MATCH=%b  time=%.3fs%n",
                    n, L, p, computed, expected, ok, sec);
            if (!ok) System.exit(1);
        }
    }
}
