package ca.cp422.parallelpcap;

import java.io.IOException;
import java.nio.file.Paths;
import java.util.List;

/**
 * Test phase: features and labels for one raw pcap at a time (port of TestPcap.hpp).
 *
 * <p>{@link #featureVector} returns flat float32 {@code [N, dim]} features; {@link #labelVector} returns the labels
 * computed during the last call.
 */
public final class TestPcap {
    private final Featurizer featurizer;
    private final Labeler labeler;
    private final boolean debug;
    private int[] labels = new int[0];
    private String[] categories = new String[0];

    public TestPcap(String dictPath, float[] embeddings, int rows, int dim, int[] ngrams, String labelsPath,
                    String labelerKind, boolean debug) throws IOException {
        this.featurizer = new Featurizer(CountDictionary.load(Paths.get(dictPath)),
                new Embeddings(embeddings, rows, dim), ngrams);
        this.labeler = Labelers.create(labelerKind, labelsPath);
        this.debug = debug;
    }

    public int dim() {
        return featurizer.dim();
    }

    public float[] featureVector(String pcapPath) throws IOException {
        int dim = featurizer.dim();
        FloatList x = new FloatList();
        IntList y = new IntList();
        java.util.ArrayList<String> cats = new java.util.ArrayList<>();
        try (PcapReader r = PcapReader.open(Paths.get(pcapPath))) {
            List<Packet> chunk;
            while (!(chunk = r.nextChunk(ReadPcap.CHUNK)).isEmpty()) {
                x.addAll(featurizer.featurize(chunk));
                for (Packet p : chunk) {
                    PacketInfo info = PacketInfo.of(p);
                    int label = labeler.label(info);
                    y.add(label);
                    cats.add(label == 1 ? labeler.category(info) : "Normal");
                }
            }
        }
        labels = y.toArray();
        categories = cats.toArray(new String[0]);
        if (debug) {
            System.err.println("[parallelpcap] featureVector " + pcapPath + ": " + labels.length + " packets, dim "
                    + dim);
        }
        return x.toArray();
    }

    public int[] labelVector() {
        return labels.clone();
    }

    public String[] categoryVector() {
        return categories.clone();
    }

    /** Growable float array. */
    static final class FloatList {
        private float[] a = new float[1 << 16];
        private int n;

        void addAll(float[] v) {
            if (n + v.length > a.length) {
                long cap = Math.max((long) a.length * 2, (long) n + v.length);
                if (cap > Integer.MAX_VALUE - 8) {
                    throw new IllegalStateException("feature array too large; split the pcap");
                }
                a = java.util.Arrays.copyOf(a, (int) cap);
            }
            System.arraycopy(v, 0, a, n, v.length);
            n += v.length;
        }

        float[] toArray() {
            return java.util.Arrays.copyOf(a, n);
        }
    }

    /** Growable int array. */
    static final class IntList {
        private int[] a = new int[1 << 12];
        private int n;

        void add(int v) {
            if (n == a.length) {
                a = java.util.Arrays.copyOf(a, a.length * 2);
            }
            a[n++] = v;
        }

        int[] toArray() {
            return java.util.Arrays.copyOf(a, n);
        }
    }
}
