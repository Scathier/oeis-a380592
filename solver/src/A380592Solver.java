import java.math.BigInteger;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * High-performance multi-threaded exact solver for OEIS A380592 (n = 1..12).
 *
 * Implements the Direct All-s (n-1)-Variable Symmetric F_p DFT algorithm
 * specified in design.md:
 *   - Torus order L = 4n - 1 (zero aliasing: S_L(n) == a(n) mod p)
 *     or L = 4n - 2 (exact aliasing: S_{4n-2}(n) == a(n) + n mod p)
 *   - Full S_n symmetry via sorted multisets with fused scalar FW
 *   - Incremental H-stack to depth n - 3
 *   - Flattened 2D table T3[r2 * L + a][b] with:
 *       * inv[2] baked in for b == c != a (used by hasA/hasB)
 *       * inv[6] (cEq==a) or inv[2] (cEq>a) baked into T3[r2*L+a][a] for a > m
 *       * separate T3EqRaw[r2 * L + a] for the boundary case a == m
 *   - Precomputed O(1) exact depth-(n-4) sum-feasibility pruning table
 *   - Two Montgomery kernels:
 *       * fast57 (p < 2^57): zero-branch inner b-loop, zero-idiv leaf reduction via Mod64.mul(leafSum, one)
 *       * gen62  (p < 2^62): general 62-bit signed Montgomery
 *   - Atomic per-prime disk checkpointing + exact CRT with 2 extra verification primes (L=4n-1 and L=4n-2)
 */
public final class A380592Solver {

    private static final Path DEFAULT_CKPT_DIR = Paths.get("data", "checkpoints");

    /** Immutable per-(n, L, p) precomputed context shared read-only across all worker threads. */
    public static final class PrimeContext {
        public final int n;
        public final int L;
        public final Mod64 mod;
        public final long p;
        public final long pInv;
        public final long oneMont;
        public final long omega;
        public final long[][] table;    // [L][L] in Montgomery form
        public final long[][] T3;       // [L * L][L] flattened: T3[r2 * L + a][b]
        public final long[] T3EqRaw;    // [L * L] raw T3[r2][a][a] without inv[2]/inv[6], for a == m
        public final long[] inv;        // [n + 2] in Montgomery form
        public final long[] invPair;    // [n + 1] in Montgomery form
        public final long factNMont;    // n! in Montgomery form
        public final long invLPowMont;  // L^{-(n-1)} mod p in Montgomery form
        public final int[][] prune;     // [L][L] -> -1 if pruned, else (aMax << 16) | (xHi << 8) | xLo
        public final boolean useFast57;

        public PrimeContext(int n, int L, long p, boolean forceGen62) {
            this.n = n;
            this.L = L;
            this.mod = new Mod64(p);
            this.p = p;
            this.pInv = mod.pInv;
            this.oneMont = mod.one;
            this.useFast57 = !forceGen62 && (p < (1L << 57)) && (L <= 60);
            this.omega = Primes.primitiveRootOfUnity(p, L);

            long[] wp = new long[L];
            long wMont = mod.toMont(omega);
            long cur = mod.one;
            for (int i = 0; i < L; i++) {
                wp[i] = mod.fromMont(cur);
                cur = mod.mul(cur, wMont);
            }

            this.table = new long[L][L];
            for (int i = 0; i < L; i++) {
                long w3i = wp[(3 * i) % L];
                for (int j = 0; j < L; j++) {
                    long s = w3i + wp[(i + j) % L];
                    if (s >= p) s -= p;
                    s += wp[(3 * j) % L];
                    if (s >= p) s -= p;
                    long sm = mod.toMont(s);
                    table[i][j] = mod.mul(sm, sm);
                }
            }

            this.inv = new long[n + 2];
            for (int i = 1; i <= n + 1; i++) {
                inv[i] = mod.toMont(mod.inv(i));
            }
            this.invPair = new long[n + 1];
            for (int r = 0; r <= n; r++) {
                if (r + 2 <= n + 1) {
                    invPair[r] = mod.mul(inv[r + 1], inv[r + 2]);
                }
            }

            long fn = mod.one;
            for (int i = 2; i <= n; i++) {
                fn = mod.mul(fn, mod.toMont(i));
            }
            this.factNMont = fn;

            long lPow = mod.pow(L, n - 1);
            this.invLPowMont = mod.toMont(mod.inv(lPow));

            // Flattened T3[r2 * L + a][b] and T3EqRaw[r2 * L + a]
            this.T3 = new long[L * L][L];
            this.T3EqRaw = new long[L * L];
            long inv2 = inv[2];
            long inv6 = invPair[1]; // 1 / (2 * 3) = 1 / 6
            for (int r2 = 0; r2 < L; r2++) {
                int r2Off = r2 * L;
                for (int a = 0; a < L; a++) {
                    long[] ta = table[a];
                    long[] row = T3[r2Off + a];
                    for (int b = 0; b < L; b++) {
                        int c = r2 - b;
                        if (c < 0) c += L;
                        long v = mod.mul(mod.mul(ta[b], ta[c]), table[b][c]);
                        if (b == a) {
                            T3EqRaw[r2Off + a] = v;
                            // For a > m (where runA == 1): c==a -> inv[6], c>a -> inv[2]
                            row[b] = mod.mul(v, (c == a) ? inv6 : inv2);
                        } else if (b == c) {
                            row[b] = mod.mul(v, inv2);
                        } else {
                            row[b] = v;
                        }
                    }
                }
            }

            // Exact depth-(n-4) pruning table indexed by [k][newSum]
            this.prune = new int[L][L];
            int maxSum3 = 3 * (L - 1);
            int remMax = maxSum3 % L;
            int twoLm1 = 2 * (L - 1);
            for (int k = 0; k < L; k++) {
                int rem3k = (3 * k) % L;
                for (int newSum = 0; newSum < L; newSum++) {
                    int r = (newSum == 0) ? 0 : (L - newSum);
                    int diff = r - rem3k;
                    if (diff < 0) diff += L;
                    int sMin = 3 * k + diff;
                    if (sMin > maxSum3) {
                        prune[k][newSum] = -1;
                    } else {
                        int dMax = remMax - r;
                        if (dMax < 0) dMax += L;
                        int sMax = maxSum3 - dMax;
                        int xLo = sMin - twoLm1;
                        if (xLo < k) xLo = k;
                        int xHi = sMax - 2 * k;
                        if (xHi > L - 1) xHi = L - 1;
                        int aMax = sMax / 3;
                        if (xLo > aMax || xLo > xHi) {
                            prune[k][newSum] = -1;
                        } else {
                            prune[k][newSum] = (aMax << 16) | (xHi << 8) | xLo;
                        }
                    }
                }
            }
        }
    }

    /** Per-thread mutable DFS workspace (zero heap allocations during search). */
    private static final class WorkerState {
        final PrimeContext ctx;
        final int n;
        final int L;
        final long p;
        final long pInv;
        final long oneMont;
        final long[][] table;
        final long[][] T3;
        final long[] T3EqRaw;
        final long[] inv;
        final long[] invPair;
        final int[][] prune;
        final long[][] H; // [n - 2][L]
        long localTotal;  // kept in (-p, p) in Montgomery form

        WorkerState(PrimeContext ctx) {
            this.ctx = ctx;
            this.n = ctx.n;
            this.L = ctx.L;
            this.p = ctx.p;
            this.pInv = ctx.pInv;
            this.oneMont = ctx.oneMont;
            this.table = ctx.table;
            this.T3 = ctx.T3;
            this.T3EqRaw = ctx.T3EqRaw;
            this.inv = ctx.inv;
            this.invPair = ctx.invPair;
            this.prune = ctx.prune;
            this.H = new long[Math.max(1, n - 2)][L];
            this.localTotal = 0L;
        }

        void runPrefix(int[] prefix) {
            int d = prefix.length;
            long[] Hd = H[d];
            long fw = ctx.factNMont;
            int sumK = 0;
            int runLen = 1;
            int lastK = prefix[d - 1];

            if (d == 1) {
                int k0 = prefix[0];
                sumK = k0;
                runLen = 1;
                long[] t0 = table[k0];
                if (n == 4) {
                    int packed = prune[k0][sumK];
                    if (packed < 0) return;
                    int xLo = packed & 0xFF;
                    int xHi = (packed >>> 8) & 0xFF;
                    int aMax = packed >>> 16;
                    System.arraycopy(t0, xLo, Hd, xLo, xHi - xLo + 1);
                    if (ctx.useFast57) {
                        evalLeafFast57(Hd, k0, 1, sumK, fw, xLo, aMax);
                    } else {
                        evalLeafGen62(Hd, k0, 1, sumK, fw, xLo, aMax);
                    }
                    return;
                }
                System.arraycopy(t0, k0, Hd, k0, L - k0);
            } else if (d == 2) {
                int k0 = prefix[0], k1 = prefix[1];
                sumK = (k0 + k1) % L;
                fw = Mod64.mul(fw, table[k0][k1], p, pInv);
                if (k0 == k1) {
                    fw = Mod64.mul(fw, inv[2], p, pInv);
                    runLen = 2;
                } else {
                    runLen = 1;
                }
                long[] t0 = table[k0], t1 = table[k1];
                for (int x = k1; x < L; x++) {
                    Hd[x] = Mod64.mul(t0[x], t1[x], p, pInv);
                }
            } else if (d == 3) {
                int k0 = prefix[0], k1 = prefix[1], k2 = prefix[2];
                sumK = (k0 + k1 + k2) % L;
                long pairProd = Mod64.mul(
                    Mod64.mul(table[k0][k1], table[k0][k2], p, pInv),
                    table[k1][k2], p, pInv);
                fw = Mod64.mul(fw, pairProd, p, pInv);
                if (k0 == k2) {
                    fw = Mod64.mul(fw, inv[6], p, pInv);
                    runLen = 3;
                } else if (k0 == k1) {
                    fw = Mod64.mul(fw, inv[2], p, pInv);
                    runLen = 1;
                } else if (k1 == k2) {
                    fw = Mod64.mul(fw, inv[2], p, pInv);
                    runLen = 2;
                } else {
                    runLen = 1;
                }
                long[] t0 = table[k0], t1 = table[k1], t2 = table[k2];
                for (int x = k2; x < L; x++) {
                    Hd[x] = Mod64.mul(Mod64.mul(t0[x], t1[x], p, pInv), t2[x], p, pInv);
                }
            } else {
                throw new IllegalArgumentException("Unsupported split depth: " + d);
            }

            if (d == n - 4) {
                dfsBeforeLeaf(d, lastK, runLen, sumK, fw);
            } else {
                dfsInternal(d, lastK, runLen, sumK, fw);
            }
        }

        private void dfsInternal(int depth, int lastK, int runLen, int sumK, long fwCur) {
            final long[] Hprev = H[depth];
            final long[] Hnext = H[depth + 1];
            final int nextDepth = depth + 1;
            final boolean nextIsBeforeLeaf = (nextDepth == n - 4);
            final int L = this.L;
            final long p = this.p;
            final long pInv = this.pInv;
            final long[][] table = this.table;

            for (int k = lastK; k < L; k++) {
                int newSum = sumK + k;
                if (newSum >= L) newSum -= L;

                int newRun;
                long newFW;
                if (k == lastK) {
                    newRun = runLen + 1;
                    newFW = Mod64.mul(Mod64.mul(fwCur, Hprev[k], p, pInv), inv[newRun], p, pInv);
                } else {
                    newRun = 1;
                    newFW = Mod64.mul(fwCur, Hprev[k], p, pInv);
                }

                final long[] tk = table[k];
                int x = k;
                for (; x + 3 < L; x += 4) {
                    Hnext[x]     = Mod64.mul(Hprev[x],     tk[x],     p, pInv);
                    Hnext[x + 1] = Mod64.mul(Hprev[x + 1], tk[x + 1], p, pInv);
                    Hnext[x + 2] = Mod64.mul(Hprev[x + 2], tk[x + 2], p, pInv);
                    Hnext[x + 3] = Mod64.mul(Hprev[x + 3], tk[x + 3], p, pInv);
                }
                for (; x < L; x++) {
                    Hnext[x] = Mod64.mul(Hprev[x], tk[x], p, pInv);
                }

                if (nextIsBeforeLeaf) {
                    dfsBeforeLeaf(nextDepth, k, newRun, newSum, newFW);
                } else {
                    dfsInternal(nextDepth, k, newRun, newSum, newFW);
                }
            }
        }

        private void dfsBeforeLeaf(int depth, int lastK, int runLen, int sumK, long fwCur) {
            final long[] Hprev = H[depth];
            final long[] Hleaf = H[depth + 1];
            final int L = this.L;
            final long p = this.p;
            final long pInv = this.pInv;
            final long[][] table = this.table;
            final int[][] prune = this.prune;
            final boolean fast57 = ctx.useFast57;

            for (int k = lastK; k < L; k++) {
                int newSum = sumK + k;
                if (newSum >= L) newSum -= L;

                int packed = prune[k][newSum];
                if (packed < 0) continue;

                int xLo = packed & 0xFF;
                int xHi = (packed >>> 8) & 0xFF;
                int aMax = packed >>> 16;

                int newRun;
                long newFW;
                if (k == lastK) {
                    newRun = runLen + 1;
                    newFW = Mod64.mul(Mod64.mul(fwCur, Hprev[k], p, pInv), inv[newRun], p, pInv);
                } else {
                    newRun = 1;
                    newFW = Mod64.mul(fwCur, Hprev[k], p, pInv);
                }

                final long[] tk = table[k];
                int x = xLo;
                for (; x + 3 <= xHi; x += 4) {
                    Hleaf[x]     = Mod64.mul(Hprev[x],     tk[x],     p, pInv);
                    Hleaf[x + 1] = Mod64.mul(Hprev[x + 1], tk[x + 1], p, pInv);
                    Hleaf[x + 2] = Mod64.mul(Hprev[x + 2], tk[x + 2], p, pInv);
                    Hleaf[x + 3] = Mod64.mul(Hprev[x + 3], tk[x + 3], p, pInv);
                }
                for (; x <= xHi; x++) {
                    Hleaf[x] = Mod64.mul(Hprev[x], tk[x], p, pInv);
                }

                if (fast57) {
                    evalLeafFast57(Hleaf, k, newRun, newSum, newFW, xLo, aMax);
                } else {
                    evalLeafGen62(Hleaf, k, newRun, newSum, newFW, xLo, aMax);
                }
            }
        }

        /**
         * Ultra-fast zero-branch, zero-idiv leaf evaluator for 57-bit primes (p < 2^57, L <= 60).
         * - Boundary case a == m peeled out of loop.
         * - For all a > m: T3[r2*L + a][a] already has inv[6]/inv[2] baked in!
         * - Leaf reduction via Mod64.mul(leafSum, oneMont, p, pInv): 4 cycles, zero idiv!
         */
        private void evalLeafFast57(
                long[] H, int m, int runLen, int sumK, long fwCur, int xLo, int aMax) {
            final int L = this.L;
            final long p = this.p;
            final long pInv = this.pInv;
            final long[][] T3 = this.T3;
            final int r = (sumK == 0) ? 0 : (L - sumK);

            long leafSum = 0L;
            int a = xLo;
            int r2 = r - a;
            if (r2 < 0) r2 += L;

            // Peel boundary iteration a == m (if present)
            if (a == m) {
                int cEq = r2 - a;
                if (cEq < 0) cEq += L;
                boolean hasEq = (cEq >= a);
                int hi1 = r2 >>> 1;
                int lo2 = (a >= r2) ? (a + 1) : (r2 + 1);
                int hi2 = (r2 + L) >>> 1;
                if (hasEq || (a + 1 <= hi1) || (lo2 <= hi2)) {
                    int runA = runLen + 1;
                    long fwA = Mod64.mul(Mod64.mul(fwCur, H[a], p, pInv), inv[runA], p, pInv);
                    int idx = r2 * L + a;
                    long[] Trow = T3[idx];
                    long acc = 0L;
                    if (hasEq) {
                        long invF = (cEq == a) ? invPair[runA] : inv[runA + 1];
                        long haHc = Mod64.mul(H[a], H[cEq], p, pInv);
                        long tInv = Mod64.mul(T3EqRaw[idx], invF, p, pInv);
                        acc = Mod64.mul(haHc, tInv, p, pInv);
                    }
                    for (int b = a + 1, c = r2 - (a + 1); b <= hi1; b++, c--) {
                        acc += Mod64.mul(Mod64.mul(H[b], H[c], p, pInv), Trow[b], p, pInv);
                    }
                    for (int b = lo2, c = r2 + L - lo2; b <= hi2; b++, c--) {
                        acc += Mod64.mul(Mod64.mul(H[b], H[c], p, pInv), Trow[b], p, pInv);
                    }
                    leafSum += Mod64.mul(fwA, acc, p, pInv);
                }
                a++;
                if (--r2 < 0) r2 = L - 1;
            }

            // Main loop for all a > m (runA == 1 always, T3[idx][a] has inv[6]/inv[2] pre-baked!)
            for (; a <= aMax; a++) {
                int cEq = r2 - a;
                if (cEq < 0) cEq += L;
                boolean hasEq = (cEq >= a);
                int hi1 = r2 >>> 1;
                int lo2 = (a >= r2) ? (a + 1) : (r2 + 1);
                int hi2 = (r2 + L) >>> 1;
                if (hasEq || (a + 1 <= hi1) || (lo2 <= hi2)) {
                    long fwA = Mod64.mul(fwCur, H[a], p, pInv);
                    long[] Trow = T3[r2 * L + a];
                    long acc = 0L;
                    if (hasEq) {
                        acc = Mod64.mul(Mod64.mul(H[a], H[cEq], p, pInv), Trow[a], p, pInv);
                    }
                    for (int b = a + 1, c = r2 - (a + 1); b <= hi1; b++, c--) {
                        acc += Mod64.mul(Mod64.mul(H[b], H[c], p, pInv), Trow[b], p, pInv);
                    }
                    for (int b = lo2, c = r2 + L - lo2; b <= hi2; b++, c--) {
                        acc += Mod64.mul(Mod64.mul(H[b], H[c], p, pInv), Trow[b], p, pInv);
                    }
                    leafSum += Mod64.mul(fwA, acc, p, pInv);
                }
                if (--r2 < 0) r2 = L - 1;
            }

            // Exact Montgomery-preserving reduction: leafSum * R * R^{-1} == leafSum (mod p) in (-0.8p, 0.8p)!
            long tot = localTotal + Mod64.mul(leafSum, oneMont, p, pInv);
            if (tot >= p) tot -= p;
            else if (tot <= -p) tot += p;
            localTotal = tot;
        }

        /** General 62-bit leaf evaluator (valid for ANY odd prime p < 2^62). */
        private void evalLeafGen62(
                long[] H, int m, int runLen, int sumK, long fwCur, int xLo, int aMax) {
            final int L = this.L;
            final long p = this.p;
            final long pInv = this.pInv;
            final long[][] T3 = this.T3;
            final int r = (sumK == 0) ? 0 : (L - sumK);

            long tot = localTotal;
            int a = xLo;
            int r2 = r - a;
            if (r2 < 0) r2 += L;

            if (a == m) {
                int cEq = r2 - a;
                if (cEq < 0) cEq += L;
                boolean hasEq = (cEq >= a);
                int hi1 = r2 >>> 1;
                int lo2 = (a >= r2) ? (a + 1) : (r2 + 1);
                int hi2 = (r2 + L) >>> 1;
                if (hasEq || (a + 1 <= hi1) || (lo2 <= hi2)) {
                    int runA = runLen + 1;
                    long fwA = Mod64.mul(Mod64.mul(fwCur, H[a], p, pInv), inv[runA], p, pInv);
                    int idx = r2 * L + a;
                    long[] Trow = T3[idx];
                    long acc = 0L;
                    if (hasEq) {
                        long invF = (cEq == a) ? invPair[runA] : inv[runA + 1];
                        long haHc = Mod64.mul(H[a], H[cEq], p, pInv);
                        long tInv = Mod64.mul(T3EqRaw[idx], invF, p, pInv);
                        acc = Mod64.mul(haHc, tInv, p, pInv);
                    }
                    for (int b = a + 1, c = r2 - (a + 1); b <= hi1; b++, c--) {
                        acc += Mod64.mul(Mod64.mul(H[b], H[c], p, pInv), Trow[b], p, pInv);
                        if (acc >= p) acc -= p;
                        else if (acc <= -p) acc += p;
                    }
                    for (int b = lo2, c = r2 + L - lo2; b <= hi2; b++, c--) {
                        acc += Mod64.mul(Mod64.mul(H[b], H[c], p, pInv), Trow[b], p, pInv);
                        if (acc >= p) acc -= p;
                        else if (acc <= -p) acc += p;
                    }
                    tot += Mod64.mul(fwA, acc, p, pInv);
                    if (tot >= p) tot -= p;
                    else if (tot <= -p) tot += p;
                }
                a++;
                if (--r2 < 0) r2 = L - 1;
            }

            for (; a <= aMax; a++) {
                int cEq = r2 - a;
                if (cEq < 0) cEq += L;
                boolean hasEq = (cEq >= a);
                int hi1 = r2 >>> 1;
                int lo2 = (a >= r2) ? (a + 1) : (r2 + 1);
                int hi2 = (r2 + L) >>> 1;
                if (hasEq || (a + 1 <= hi1) || (lo2 <= hi2)) {
                    long fwA = Mod64.mul(fwCur, H[a], p, pInv);
                    long[] Trow = T3[r2 * L + a];
                    long acc = 0L;
                    if (hasEq) {
                        acc = Mod64.mul(Mod64.mul(H[a], H[cEq], p, pInv), Trow[a], p, pInv);
                    }
                    for (int b = a + 1, c = r2 - (a + 1); b <= hi1; b++, c--) {
                        acc += Mod64.mul(Mod64.mul(H[b], H[c], p, pInv), Trow[b], p, pInv);
                        if (acc >= p) acc -= p;
                        else if (acc <= -p) acc += p;
                    }
                    for (int b = lo2, c = r2 + L - lo2; b <= hi2; b++, c--) {
                        acc += Mod64.mul(Mod64.mul(H[b], H[c], p, pInv), Trow[b], p, pInv);
                        if (acc >= p) acc -= p;
                        else if (acc <= -p) acc += p;
                    }
                    tot += Mod64.mul(fwA, acc, p, pInv);
                    if (tot >= p) tot -= p;
                    else if (tot <= -p) tot += p;
                }
                if (--r2 < 0) r2 = L - 1;
            }

            localTotal = tot;
        }
    }

    /** Compute a(n) mod p using torus order L (must satisfy L >= 4n - 2 and L | p - 1). */
    public static long computeModPrime(int n, int L, long p, int threads, boolean forceGen62) throws Exception {
        if (n < 1) throw new IllegalArgumentException("n must be >= 1");
        if (n == 1) return 1L % p;
        if (L < 4 * n - 2) {
            throw new IllegalArgumentException("L=" + L + " < 4n-2=" + (4 * n - 2) + " causes uncorrected aliasing!");
        }
        if ((p - 1) % L != 0) {
            throw new IllegalArgumentException("L=" + L + " does not divide p-1");
        }

        PrimeContext ctx = new PrimeContext(n, L, p, forceGen62);
        Mod64 mod = ctx.mod;
        long totalMont = 0L;

        if (n == 2) {
            for (int k0 = 0; k0 < L; k0++) {
                int k1 = (k0 == 0) ? 0 : (L - k0);
                if (k1 < k0) continue;
                long term = ctx.table[k0][k1];
                if (k0 != k1) term = mod.add(term, term);
                totalMont = mod.add(totalMont, term);
            }
        } else if (n == 3) {
            for (int a = 0; a < L; a++) {
                for (int b = a; b < L; b++) {
                    int c = (L - ((a + b) % L)) % L;
                    if (c < b) continue;
                    long term = mod.mul(mod.mul(ctx.table[a][b], ctx.table[a][c]), ctx.table[b][c]);
                    long mult;
                    if (a == c) mult = mod.one;
                    else if (a == b || b == c) mult = mod.toMont(3);
                    else mult = mod.toMont(6);
                    totalMont = mod.add(totalMont, mod.mul(term, mult));
                }
            }
        } else {
            int splitDepth;
            if (n <= 5) splitDepth = 1;
            else if (n == 6) splitDepth = 2;
            else splitDepth = 3;

            int[][] tasks = CombUtils.buildPrefixTasks(L, splitDepth, 0);
            Arrays.sort(tasks, (a, b) -> {
                for (int i = splitDepth - 1; i >= 0; i--) {
                    if (a[i] != b[i]) return Integer.compare(a[i], b[i]);
                }
                return 0;
            });

            int numThreads = Math.min(threads, tasks.length);
            if (numThreads <= 1) {
                WorkerState ws = new WorkerState(ctx);
                for (int[] task : tasks) {
                    ws.runPrefix(task);
                }
                totalMont = ws.localTotal;
            } else {
                ExecutorService pool = Executors.newFixedThreadPool(numThreads);
                AtomicInteger nextIdx = new AtomicInteger(0);
                List<Future<Long>> futures = new ArrayList<>(numThreads);
                for (int t = 0; t < numThreads; t++) {
                    futures.add(pool.submit(() -> {
                        WorkerState ws = new WorkerState(ctx);
                        while (true) {
                            int idx = nextIdx.getAndIncrement();
                            if (idx >= tasks.length) break;
                            ws.runPrefix(tasks[idx]);
                        }
                        return ws.localTotal;
                    }));
                }
                for (Future<Long> f : futures) {
                    totalMont = mod.add(totalMont, f.get());
                }
                pool.shutdown();
            }
        }

        long rawS = mod.fromMont(mod.mul(totalMont, ctx.invLPowMont));
        if (L == 4 * n - 2) {
            long aModP = rawS - (n % p);
            if (aModP < 0) aModP += p;
            return aModP;
        }
        return rawS;
    }

    /** Rigorous upper bound from Theorem 4: 3^{n(n-1) - floor(n/2)}. */
    public static BigInteger tightUpperBound(int n) {
        if (n <= 1) return BigInteger.ONE;
        return BigInteger.valueOf(3).pow(n * (n - 1) - (n / 2));
    }

    /** Compute or load from checkpoint a(n) mod p. */
    public static long computeWithCheckpoint(
            int n, int L, long p, int threads, boolean forceGen62, boolean forceRecompute, Path ckptDir)
            throws Exception {
        String tag = "L" + L + (forceGen62 ? "_g62" : (p < (1L << 57) ? "_f57" : "_g62"));
        Path ckptFile = Checkpoint.pathFor(ckptDir, n, p, tag);
        if (!forceRecompute && Checkpoint.exists(ckptFile)) {
            Map<String, String> m = Checkpoint.load(ckptFile);
            long cached = Long.parseLong(m.get("aModP"));
            System.out.printf("  [CKPT] n=%d L=%d p=%d -> aModP=%d (loaded from %s)%n",
                n, L, p, cached, ckptFile.getFileName());
            return cached;
        }

        long t0 = System.nanoTime();
        long aModP = computeModPrime(n, L, p, threads, forceGen62);
        long elapsedMs = (System.nanoTime() - t0) / 1_000_000L;

        Map<String, String> entries = new LinkedHashMap<>();
        entries.put("n", Integer.toString(n));
        entries.put("L", Integer.toString(L));
        entries.put("prime", Long.toString(p));
        entries.put("mode", (!forceGen62 && p < (1L << 57)) ? "fast57" : "gen62");
        entries.put("threads", Integer.toString(threads));
        entries.put("aModP", Long.toString(aModP));
        entries.put("elapsedMs", Long.toString(elapsedMs));
        Checkpoint.save(ckptFile, entries);

        System.out.printf("  [DONE] n=%d L=%d p=%d (%s) -> aModP=%d in %.3f s%n",
            n, L, p, entries.get("mode"), aModP, elapsedMs / 1000.0);
        return aModP;
    }

    /** Full CRT + 2 extra verification primes (L=4n-1 and distinct prime at L=4n-2) for given n. */
    public static BigInteger solveExact(
            int n, int threads, boolean useFast57Primes, boolean forceRecompute, Path ckptDir)
            throws Exception {
        if (n == 1) return BigInteger.ONE;
        BigInteger bound = tightUpperBound(n);
        int L0 = 4 * n - 1;
        int L1 = 4 * n - 2;

        long maxPrime = useFast57Primes ? ((1L << 57) - 1) : ((1L << 62) - 1);
        int reconCount = 0;
        long[] primaryAll = Primes.findPrimes(maxPrime, 2L * L0, 8);
        BigInteger prod = BigInteger.ONE;
        Set<Long> used = new HashSet<>();
        for (int i = 0; i < primaryAll.length; i++) {
            prod = prod.multiply(BigInteger.valueOf(primaryAll[i]));
            reconCount = i + 1;
            if (prod.compareTo(bound) > 0) break;
        }
        for (int i = 0; i < reconCount + 1; i++) used.add(primaryAll[i]);

        // Pick a DISTINCT verification prime for L1 = 4n - 2
        long[] candL1 = Primes.findPrimes(maxPrime, 2L * L1, 6);
        long pVerifyL1 = -1;
        for (long c : candL1) {
            if (!used.contains(c)) {
                pVerifyL1 = c;
                break;
            }
        }
        if (pVerifyL1 < 0) throw new IllegalStateException("No distinct L1 verify prime found");

        int totalPrimes = reconCount + 2;
        long[] primes = new long[totalPrimes];
        int[] orders = new int[totalPrimes];
        for (int i = 0; i < reconCount + 1; i++) {
            primes[i] = primaryAll[i];
            orders[i] = L0;
        }
        primes[reconCount + 1] = pVerifyL1;
        orders[reconCount + 1] = L1;

        System.out.printf("=== Solving OEIS A380592 for n=%d (threads=%d, %s) ===%n",
            n, threads, useFast57Primes ? "fast57 (<2^57)" : "gen62 (<2^62)");
        System.out.printf("  Rigorous upper bound: 3^%d (%d bits) | CRT primes: %d (%d bits) + 2 distinct verify primes (L=%d and L=%d)%n",
            n * (n - 1) - (n / 2), bound.bitLength(), reconCount, prod.bitLength(), L0, L1);

        long tStart = System.nanoTime();
        long[] residues = new long[totalPrimes];
        for (int i = 0; i < totalPrimes; i++) {
            residues[i] = computeWithCheckpoint(
                n, orders[i], primes[i], threads, !useFast57Primes, forceRecompute, ckptDir);
        }

        BigInteger answer = Crt.reconstructAndVerify(primes, residues, reconCount, bound);
        double totalSec = (System.nanoTime() - tStart) / 1e9;
        String status = KnownValues.check(n, answer);
        System.out.printf(">>> a(%d) = %s%n", n, answer.toString());
        System.out.printf("    Status: %s | Digits: %d | Bits: %d | Total wall: %.3f s | 2 extra verify primes PASSED (L=%d, L=%d)%n",
            status, answer.toString().length(), answer.bitLength(), totalSec, L0, L1);
        return answer;
    }

    private static void verifySmall(int threads) throws Exception {
        System.out.println("=== Verifying n=1..8 (both L=4n-1 and L=4n-2, fast57 vs gen62) ===");
        for (int n = 1; n <= 8; n++) {
            if (n == 1) {
                KnownValues.check(1, BigInteger.ONE);
                System.out.println("  n=1: a(1) = 1 [EXACT OEIS MATCH]");
                continue;
            }
            int L0 = 4 * n - 1;
            int L1 = 4 * n - 2;
            long[] pL0 = Primes.findPrimes((1L << 57) - 1, 2L * L0, 2);
            long[] pL1 = Primes.findPrimes((1L << 57) - 1, 2L * L1, 1);

            long t0 = System.nanoTime();
            long r0Fast = computeModPrime(n, L0, pL0[0], threads, false);
            long r0Gen  = computeModPrime(n, L0, pL0[0], threads, true);
            if (r0Fast != r0Gen) {
                throw new AssertionError("fast57 vs gen62 mismatch at n=" + n + ": " + r0Fast + " vs " + r0Gen);
            }
            long r1 = computeModPrime(n, L0, pL0[1], threads, false);
            long rv = computeModPrime(n, L1, pL1[0], threads, false);
            long[] ps = {pL0[0], pL0[1], pL1[0]};
            long[] rs = {r0Fast, r1, rv};
            int recon = (n <= 6) ? 1 : 2;
            BigInteger val = Crt.reconstructAndVerify(ps, rs, recon, tightUpperBound(n));
            String st = KnownValues.check(n, val);
            double ms = (System.nanoTime() - t0) / 1e6;
            System.out.printf("  n=%d: a(%d) = %s [%s] (fast57==gen62, L=%d & L=%d OK, %.1f ms)%n",
                n, n, val, st, L0, L1, ms);
        }
    }

    private static void benchmarkKernels(int n, int threads) throws Exception {
        int L = 4 * n - 1;
        long p57 = Primes.findPrimes((1L << 57) - 1, 2L * L, 1)[0];
        long p62 = Primes.findPrimes((1L << 62) - 1, 2L * L, 1)[0];
        System.out.printf("=== Warmed-up Kernel Benchmark on n=%d, L=%d, threads=%d ===%n", n, L, threads);

        // Proper warmup of BOTH kernels on n=9
        long p9 = Primes.findPrimes((1L << 57) - 1, 70L, 1)[0];
        for (int w = 0; w < 3; w++) {
            computeModPrime(9, 35, p9, threads, false);
            computeModPrime(9, 35, p9, threads, true);
        }

        long t0 = System.nanoTime();
        long rFast = computeModPrime(n, L, p57, threads, false);
        long t1 = System.nanoTime();
        long rFast2 = computeModPrime(n, L, p57, threads, false);
        long t2 = System.nanoTime();
        long rGenOn57 = computeModPrime(n, L, p57, threads, true);
        long t3 = System.nanoTime();
        long rGenOn62 = computeModPrime(n, L, p62, threads, true);
        long t4 = System.nanoTime();

        if (rFast != rFast2 || rFast != rGenOn57) {
            throw new AssertionError("MISMATCH fast57 vs gen62! " + rFast + " vs " + rGenOn57);
        }
        System.out.printf("  fast57 run1 (p57=%d): %.3f s (res=%d)%n", p57, (t1 - t0) / 1e9, rFast);
        System.out.printf("  fast57 run2 (p57=%d): %.3f s (res=%d)%n", p57, (t2 - t1) / 1e9, rFast2);
        System.out.printf("  gen62       (p57=%d): %.3f s (res=%d, EXACT MATCH)%n", p57, (t3 - t2) / 1e9, rGenOn57);
        System.out.printf("  gen62       (p62=%d): %.3f s (res=%d)%n", p62, (t4 - t3) / 1e9, rGenOn62);
        System.out.printf("  Speedup fast57 vs gen62: %.2fx%n", (t3 - t2) / (double) (t2 - t1));
    }

    public static void main(String[] args) throws Exception {
        int threads = Runtime.getRuntime().availableProcessors();
        boolean useFast57 = true;
        boolean forceRecompute = false;
        Path ckptDir = DEFAULT_CKPT_DIR;

        for (int i = 0; i < args.length; i++) {
            if (args[i].equals("--threads") && i + 1 < args.length) {
                threads = Integer.parseInt(args[++i]);
            } else if (args[i].equals("--p62")) {
                useFast57 = false;
            } else if (args[i].equals("--fast57")) {
                useFast57 = true;
            } else if (args[i].equals("--force")) {
                forceRecompute = true;
            } else if (args[i].equals("--ckpt-dir") && i + 1 < args.length) {
                ckptDir = Paths.get(args[++i]);
            }
        }

        if (args.length == 0 || args[0].equals("--verify-small")) {
            verifySmall(threads);
            return;
        }
        if (args[0].equals("--bench") && args.length >= 2) {
            int n = Integer.parseInt(args[1]);
            benchmarkKernels(n, threads);
            return;
        }
        if (args[0].equals("--solve") && args.length >= 2) {
            int n = Integer.parseInt(args[1]);
            solveExact(n, threads, useFast57, forceRecompute, ckptDir);
            return;
        }
        if (args[0].equals("--single") && args.length >= 4) {
            int n = Integer.parseInt(args[1]);
            int L = Integer.parseInt(args[2]);
            long p = Long.parseLong(args[3]);
            long t0 = System.nanoTime();
            long res = computeModPrime(n, L, p, threads, !useFast57);
            double sec = (System.nanoTime() - t0) / 1e9;
            System.out.printf("n=%d L=%d p=%d mode=%s -> a(n) mod p = %d (%.3f s)%n",
                n, L, p, (useFast57 && p < (1L << 57)) ? "fast57" : "gen62", res, sec);
            return;
        }

        System.err.println("Usage:");
        System.err.println("  --verify-small");
        System.err.println("  --bench <n> [--threads T]");
        System.err.println("  --solve <n> [--fast57 | --p62] [--threads T] [--force]");
        System.err.println("  --single <n> <L> <prime> [--fast57 | --p62] [--threads T]");
        System.exit(1);
    }
}
