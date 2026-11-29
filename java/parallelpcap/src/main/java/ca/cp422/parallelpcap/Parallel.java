package ca.cp422.parallelpcap;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Global thread count and a parallel-for helper (replaces globalNumThreads / getBeginIndex / getEndIndex in Util.hpp).
 *
 * <p>Work is split into one contiguous index range per thread, as in the C++.
 */
public final class Parallel {
    /** Body of a parallel loop over {@code [begin, end)}; {@code worker} is in {@code [0, threads)}. */
    @FunctionalInterface
    public interface RangeBody {
        void run(int begin, int end, int worker) throws Exception;
    }

    private static int threads = 1;
    private static ExecutorService pool;

    private Parallel() {
    }

    /** Port of setParallelPcapThreads. */
    public static synchronized void setThreads(int n) {
        if (n < 1) {
            throw new IllegalArgumentException("thread count must be >= 1");
        }
        if (n != threads && pool != null) {
            pool.shutdown();
            pool = null;
        }
        threads = n;
    }

    public static synchronized int getThreads() {
        return threads;
    }

    private static synchronized ExecutorService pool() {
        if (pool == null) {
            AtomicInteger id = new AtomicInteger();
            pool = Executors.newFixedThreadPool(threads, r -> {
                Thread t = new Thread(r, "parallelpcap-" + id.incrementAndGet());
                t.setDaemon(true);
                return t;
            });
        }
        return pool;
    }

    /** Number of ranges {@link #forRange} will use for {@code n} items. */
    public static int ranges(int n) {
        return Math.max(1, Math.min(getThreads(), n));
    }

    public static void forRange(int n, RangeBody body) {
        int t = ranges(n);
        if (t == 1) {
            try {
                body.run(0, n, 0);
            } catch (RuntimeException e) {
                throw e;
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
            return;
        }
        ExecutorService ex = pool();
        List<Future<?>> futures = new ArrayList<>(t);
        for (int w = 0; w < t; w++) {
            final int worker = w;
            final int begin = (int) ((long) n * w / t);
            final int end = (int) ((long) n * (w + 1) / t);
            futures.add(ex.submit(() -> {
                body.run(begin, end, worker);
                return null;
            }));
        }
        for (Future<?> f : futures) {
            try {
                f.get();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException(e);
            } catch (ExecutionException e) {
                Throwable c = e.getCause();
                if (c instanceof RuntimeException re) {
                    throw re;
                }
                throw new RuntimeException(c);
            }
        }
    }
}
