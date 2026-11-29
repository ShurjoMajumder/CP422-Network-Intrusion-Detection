package ca.cp422.parallelpcap;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Comparator;

/**
 * Counts n-grams and maps the most frequent ones to integer ids (port of CountDictionary.hpp).
 *
 * <p>Ids: the {@code vocabSize - 1} most frequent n-grams get ids {@code 1..vocabSize-1}; everything else maps to
 * {@code 0} (UNK). The embedding table therefore has exactly {@code vocabSize} rows, as in the original. Ties in
 * frequency are broken by n-gram value so the result is deterministic.
 */
public final class CountDictionary {
    public static final int UNK = 0;
    private static final String MAGIC = "P2VD";
    private static final int VERSION = 1;

    private final int[] ngrams;
    private final int vocabSize;
    private final LongCounter counts = new LongCounter(1 << 16);
    private LongCounter ids;
    private long[] idToKey;

    public CountDictionary(int[] ngrams, int vocabSize) {
        NgramOperator.validate(ngrams);
        if (vocabSize < 2) {
            throw new IllegalArgumentException("vocab_size must be at least 2");
        }
        this.ngrams = ngrams.clone();
        this.vocabSize = vocabSize;
    }

    public int[] getNgrams() {
        return ngrams.clone();
    }

    public int getVocabSize() {
        return vocabSize;
    }

    public boolean isFinalized() {
        return ids != null;
    }

    public int numKeys() {
        return counts.size();
    }

    /** Adds the n-grams of a batch of packets (parallel, one local table per thread). */
    public void processTokens(long[][] perPacket) {
        if (isFinalized()) {
            throw new IllegalStateException("dictionary is already finalized");
        }
        Parallel.forRange(perPacket.length, (b, e, w) -> {
            LongCounter local = new LongCounter(1 << 14);
            for (int i = b; i < e; i++) {
                local.addAll(perPacket[i]);
            }
            synchronized (counts) {
                counts.merge(local);
            }
        });
    }

    /** Assigns ids to the most frequent n-grams (port of finalize()). */
    public void finalizeVocab() {
        long[][] kv = counts.entries();
        Integer[] order = new Integer[kv[0].length];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        long[] k = kv[0];
        long[] v = kv[1];
        Arrays.sort(order, Comparator.<Integer>comparingLong(i -> -v[i]).thenComparingLong(i -> k[i]));
        int real = Math.min(vocabSize - 1, order.length);
        ids = new LongCounter(real * 2);
        idToKey = new long[real + 1];
        for (int r = 0; r < real; r++) {
            long key = k[order[r]];
            ids.add(key, r + 1);
            idToKey[r + 1] = key;
        }
    }

    public int word2Int(long key) {
        requireFinal();
        return (int) ids.get(key);
    }

    public int[] translate(long[] keys) {
        requireFinal();
        int[] out = new int[keys.length];
        for (int i = 0; i < keys.length; i++) {
            out[i] = (int) ids.get(keys[i]);
        }
        return out;
    }

    /** Parallel translation of a batch of packets. */
    public int[][] translateAll(long[][] perPacket) {
        requireFinal();
        int[][] out = new int[perPacket.length][];
        Parallel.forRange(perPacket.length, (b, e, w) -> {
            for (int i = b; i < e; i++) {
                out[i] = translate(perPacket[i]);
            }
        });
        return out;
    }

    /** Number of ids actually used, including UNK (at most vocabSize). */
    public int numIds() {
        requireFinal();
        return idToKey.length;
    }

    /** Hex form of the n-gram with this id ({@code "<UNK>"} for 0). */
    public String keyString(int id) {
        requireFinal();
        return id <= 0 || id >= idToKey.length ? "<UNK>" : NgramOperator.toHex(idToKey[id]);
    }

    public long count(long key) {
        return counts.get(key);
    }

    private void requireFinal() {
        if (ids == null) {
            throw new IllegalStateException("dictionary has not been finalized");
        }
    }

    /**
     * File layout (little-endian): "P2VD", int version, int numNgramSizes, int[] sizes, int vocabSize,
     * int numEntries, then numEntries x (long key, long count, int id).
     */
    public void save(Path path) throws IOException {
        requireFinal();
        long[][] kv = counts.entries();
        try (BinWriter w = new BinWriter(path)) {
            w.putBytes(MAGIC.getBytes(StandardCharsets.US_ASCII));
            w.putInt(VERSION);
            w.putInt(ngrams.length);
            for (int n : ngrams) {
                w.putInt(n);
            }
            w.putInt(vocabSize);
            w.putInt(kv[0].length);
            for (int i = 0; i < kv[0].length; i++) {
                w.putLong(kv[0][i]);
                w.putLong(kv[1][i]);
                w.putInt((int) ids.get(kv[0][i]));
            }
        }
    }

    public static CountDictionary load(Path path) throws IOException {
        try (BinReader r = new BinReader(path)) {
            r.expectMagic(MAGIC);
            int version = r.getInt();
            if (version != VERSION) {
                throw new IOException(path + ": unsupported dictionary version " + version);
            }
            int[] ns = new int[r.getInt()];
            for (int i = 0; i < ns.length; i++) {
                ns[i] = r.getInt();
            }
            CountDictionary d = new CountDictionary(ns, r.getInt());
            int n = r.getInt();
            int maxId = 0;
            long[] keys = new long[n];
            int[] idOf = new int[n];
            for (int i = 0; i < n; i++) {
                keys[i] = r.getLong();
                d.counts.add(keys[i], r.getLong());
                idOf[i] = r.getInt();
                maxId = Math.max(maxId, idOf[i]);
            }
            d.ids = new LongCounter(maxId * 2 + 16);
            d.idToKey = new long[maxId + 1];
            for (int i = 0; i < n; i++) {
                if (idOf[i] > 0) {
                    d.ids.add(keys[i], idOf[i]);
                    d.idToKey[idOf[i]] = keys[i];
                }
            }
            return d;
        }
    }
}
