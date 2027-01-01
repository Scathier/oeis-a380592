import java.math.BigInteger;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.ArrayList;
import java.util.List;

/**
 * Self-test & micro-benchmark for Mod64, Mod32, Primes, Crt, and 12-thread scaling.
 */
public final class SelfTestBench {

    public static void main(String[] args) throws Exception {
        System.out.println("=== A380592 Solver Primitives Self-Test & Benchmark ===");
        System.out.println("Java: " + System.getProperty("java.version")
            + " | Cores: " + Runtime.getRuntime().availableProcessors()
            + " | MaxHeapMB: " + (Runtime.getRuntime().maxMemory() / (1024 * 1024)));

        testPrimesAndRoots();
        testMod64Correctness();
        testMod32Correctness();
        testCrtCorrectness();
        benchArithAndThreads();
        System.out.println("ALL SELF-TESTS PASSED.");
    }

    private static void testPrimesAndRoots() {
        // Step = 2^12 * 3^3 * 5^2 * 7 * 11 * 13 = 2,767,564,800 (divisible by tons of DFT orders)
        long step = 4096L * 27L * 25L * 7L * 11L * 13L;
        long[] ps = Primes.findPrimes((1L << 61) - 1, step, 5);
        System.out.println("Found 5 smooth 61-bit primes (p == 1 mod " + step + "):");
        for (long p : ps) {
            if (!BigInteger.valueOf(p).isProbablePrime(40)) {
                throw new AssertionError("Composite reported as prime: " + p);
            }
            long w = Primes.primitiveRootOfUnity(p, 60);
            Mod64 m = new Mod64(p);
            if (m.pow(w, 60) != 1 || m.pow(w, 30) == 1 || m.pow(w, 20) == 1 || m.pow(w, 12) == 1) {
                throw new AssertionError("Invalid primitive 60th root of unity mod " + p);
            }
            System.out.println("  p = " + p + " (" + Long.toBinaryString(p).length() + " bits), omega_60 = " + w);
        }
    }

    private static void testMod64Correctness() {
        long[] primes = {
            (1L << 61) - 1, // Mersenne prime 2^61-1
            Primes.findPrimes((1L << 62) - 1, 2L * 3 * 5 * 7 * 11 * 13, 1)[0],
            1_000_000_007L
        };
        Random rng = new Random(42);
        for (long p : primes) {
            Mod64 m = new Mod64(p);
            BigInteger bp = BigInteger.valueOf(p);
            for (int i = 0; i < 10_000; i++) {
                long a = Math.floorMod(rng.nextLong(), p);
                long b = Math.floorMod(rng.nextLong(), p);
                long am = m.toMont(a);
                long bm = m.toMont(b);
                long cm = m.mul(am, bm);
                if (cm <= -p || cm >= p) {
                    throw new AssertionError("Mont product out of (-p, p): " + cm);
                }
                long c = m.fromMont(cm);
                long exp = BigInteger.valueOf(a).multiply(BigInteger.valueOf(b)).mod(bp).longValue();
                if (c != exp) {
                    throw new AssertionError("Mod64 mul mismatch: a=" + a + " b=" + b + " got=" + c + " exp=" + exp);
                }
                if (a != 0) {
                    long inv = m.inv(a);
                    long chk = m.fromMont(m.mul(am, m.toMont(inv)));
                    if (chk != 1) throw new AssertionError("Mod64 inv failed");
                }
            }
        }
        System.out.println("Mod64 correctness: OK (30,000 random checks + boundary primes)");
    }

    private static void testMod32Correctness() {
        int p = 998_244_353;
        Mod32 m = new Mod32(p);
        Random rng = new Random(123);
        for (int i = 0; i < 10_000; i++) {
            int a = Math.floorMod(rng.nextInt(), p);
            int b = Math.floorMod(rng.nextInt(), p);
            int cm = m.mul(m.toMont(a), m.toMont(b));
            if (cm <= -p || cm >= p) throw new AssertionError("Mod32 out of range");
            int c = m.fromMont(cm);
            int exp = (int) (((long) a * b) % p);
            if (c != exp) throw new AssertionError("Mod32 mismatch");
        }
        System.out.println("Mod32 correctness: OK (10,000 random checks)");
    }

    private static void testCrtCorrectness() {
        long step = 4096L * 27L * 25L * 7L;
        long[] ps = Primes.findPrimes((1L << 61) - 1, step, 5);
        BigInteger target = KnownValues.upperBound(12).subtract(BigInteger.valueOf(123456789L));
        long[] res = new long[5];
        for (int i = 0; i < 5; i++) {
            res[i] = target.mod(BigInteger.valueOf(ps[i])).longValue();
        }
        BigInteger rec = Crt.reconstructAndVerify(ps, res, 4, KnownValues.upperBound(12));
        if (!rec.equals(target)) throw new AssertionError("CRT mismatch");
        // Test negative case (corrupted verification residue must throw)
        res[4] = (res[4] + 1) % ps[4];
        boolean threw = false;
        try {
            Crt.reconstructAndVerify(ps, res, 4, KnownValues.upperBound(12));
        } catch (IllegalStateException ok) {
            threw = true;
        }
        if (!threw) throw new AssertionError("CRT verification failed to catch bad extra prime");
        System.out.println("CRT reconstruction & verification: OK (210-bit 4+1 prime test)");
    }

    private static void benchArithAndThreads() throws Exception {
        long p64 = Primes.findPrimes((1L << 61) - 1, 4096L * 27L * 25L * 7L, 1)[0];
        Mod64 m64 = new Mod64(p64);
        int p32 = 998_244_353;
        Mod32 m32 = new Mod32(p32);

        final int N = 100_000_000;
        // Warmup
        long sink = bench64Loop(m64, 10_000_000);
        sink += bench32Loop(m32, 10_000_000);
        sink += bench64IndepLoop(m64, 10_000_000);

        long t0 = System.nanoTime();
        sink += bench64Loop(m64, N);
        long t1 = System.nanoTime();
        sink += bench64IndepLoop(m64, N);
        long t2 = System.nanoTime();
        sink += bench32Loop(m32, N);
        long t3 = System.nanoTime();

        System.out.printf("1-thread Mod64 dependent mul:   %.2f ns/op (%.1f Mops/s)%n",
            (t1 - t0) / (double) N, N * 1e3 / (t1 - t0));
        System.out.printf("1-thread Mod64 4-way indep mul: %.2f ns/op (%.1f Mops/s)%n",
            (t2 - t1) / (double) N, N * 1e3 / (t2 - t1));
        System.out.printf("1-thread Mod32 dependent mul:   %.2f ns/op (%.1f Mops/s)%n",
            (t3 - t2) / (double) N, N * 1e3 / (t3 - t2));

        // 12-thread throughput test
        int threads = Runtime.getRuntime().availableProcessors();
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        long t4 = System.nanoTime();
        List<Future<Long>> futs = new ArrayList<>();
        for (int t = 0; t < threads; t++) {
            futs.add(pool.submit(() -> bench64IndepLoop(m64, N)));
        }
        for (Future<Long> f : futs) sink += f.get();
        long t5 = System.nanoTime();
        pool.shutdown();

        double totalOps = (double) threads * N;
        System.out.printf("%d-thread Mod64 4-way indep mul: %.2f Gops/s (total %.1f ms for %.0fM ops, sink=%d)%n",
            threads, totalOps / (t5 - t4), (t5 - t4) / 1e6, totalOps / 1e6, sink & 1);
    }

    private static long bench64Loop(Mod64 m, int n) {
        long p = m.p, pInv = m.pInv;
        long x = m.toMont(1234567L);
        long a = m.toMont(7654321L);
        for (int i = 0; i < n; i++) {
            x = Mod64.mul(x, a, p, pInv);
        }
        return x;
    }

    private static long bench64IndepLoop(Mod64 m, int n) {
        long p = m.p, pInv = m.pInv;
        long x0 = m.toMont(1234567L), x1 = m.toMont(2234567L);
        long x2 = m.toMont(3234567L), x3 = m.toMont(4234567L);
        long a = m.toMont(7654321L);
        int iters = n / 4;
        for (int i = 0; i < iters; i++) {
            x0 = Mod64.mul(x0, a, p, pInv);
            x1 = Mod64.mul(x1, a, p, pInv);
            x2 = Mod64.mul(x2, a, p, pInv);
            x3 = Mod64.mul(x3, a, p, pInv);
        }
        return x0 ^ x1 ^ x2 ^ x3;
    }

    private static int bench32Loop(Mod32 m, int n) {
        long pLong = m.pLong;
        int pInv = m.pInv;
        int x = m.toMont(1234567);
        int a = m.toMont(7654321);
        for (int i = 0; i < n; i++) {
            x = Mod32.mul(x, a, pLong, pInv);
        }
        return x;
    }
}
