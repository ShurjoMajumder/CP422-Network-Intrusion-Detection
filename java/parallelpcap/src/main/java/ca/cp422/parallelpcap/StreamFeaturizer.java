package ca.cp422.parallelpcap;

import java.io.FileInputStream;
import java.io.FileDescriptor;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.TimeUnit;

/**
 * Streaming featurizer: reads a pcap stream on a background thread and hands out micro-batches of features.
 *
 * <p>Typical use from Python: {@code open*()} once, then call {@link #nextBatch} in a loop until
 * {@link StreamBatch#isEof()}. {@code open*()} may be called again to switch to another source.
 */
public final class StreamFeaturizer implements AutoCloseable {
    private static final Packet EOF = new Packet(new PacketHeader(0, 0, 0, 0), new byte[0]);

    private final Featurizer featurizer;
    private BlockingQueue<Packet> queue;
    private Thread readerThread;
    private volatile Throwable readerError;
    private volatile PcapReader reader;
    private boolean eof = true;
    private Labeler labeler;

    public StreamFeaturizer(String dictPath, float[] embeddings, int rows, int dim, int[] ngrams) throws IOException {
        this.featurizer = new Featurizer(CountDictionary.load(Paths.get(dictPath)),
                new Embeddings(embeddings, rows, dim), ngrams);
    }

    public int dim() {
        return featurizer.dim();
    }

    /** Optional ground truth: batches then carry a 0/1 label per packet (for --evaluate). */
    public void setLabeler(String kind, String path) throws IOException {
        labeler = Labelers.create(kind, path);
    }

    public void openStdin() {
        start(new FileInputStream(FileDescriptor.in), "<stdin>");
    }

    public void openFile(String path) throws IOException {
        start(Files.newInputStream(Paths.get(path)), path);
    }

    public void openStream(InputStream in, String name) {
        start(in, name);
    }

    private synchronized void start(InputStream in, String name) {
        close();
        queue = new ArrayBlockingQueue<>(1 << 16);
        readerError = null;
        eof = false;
        final BlockingQueue<Packet> q = queue;
        readerThread = new Thread(() -> {
            try (PcapReader r = new PcapReader(in, name)) {
                reader = r;
                Packet p;
                while ((p = r.next()) != null) {
                    q.put(p);
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            } catch (Throwable t) {
                readerError = t;
            } finally {
                try {
                    q.put(EOF);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }
        }, "parallelpcap-stream-reader");
        readerThread.setDaemon(true);
        readerThread.start();
    }

    /**
     * Waits until {@code maxPackets} packets are available, {@code maxMillis} have passed (with at least one packet),
     * or the stream ends. Returns an empty, non-EOF batch if nothing arrived within {@code maxMillis}.
     */
    public StreamBatch nextBatch(int maxPackets, long maxMillis) throws IOException, InterruptedException {
        if (eof) {
            rethrow();
            return StreamBatch.of(List.of(), new float[0], true, labeler);
        }
        List<Packet> batch = new ArrayList<>(Math.min(maxPackets, 1 << 14));
        long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(maxMillis);
        while (batch.size() < maxPackets) {
            long wait = deadline - System.nanoTime();
            Packet p = wait > 0 ? queue.poll(wait, TimeUnit.NANOSECONDS) : queue.poll();
            if (p == null) {
                break;
            }
            if (p == EOF) {
                eof = true;
                break;
            }
            batch.add(p);
        }
        if (eof) {
            rethrow();
        }
        return StreamBatch.of(batch, featurizer.featurize(batch), eof, labeler);
    }

    private void rethrow() throws IOException {
        Throwable t = readerError;
        if (t != null) {
            readerError = null;
            if (t instanceof IOException io) {
                throw io;
            }
            throw new IOException(t);
        }
    }

    public long packetsRead() {
        PcapReader r = reader;
        return r == null ? 0 : r.getPacketsRead();
    }

    @Override
    public synchronized void close() {
        if (readerThread != null) {
            readerThread.interrupt();
            PcapReader r = reader;
            if (r != null) {
                try {
                    r.close();
                } catch (IOException ignored) {
                    // closing on shutdown
                }
            }
            readerThread = null;
            reader = null;
        }
        eof = true;
    }

    /** One micro-batch: features plus per-packet header fields, as primitive arrays for cheap transfer to Python. */
    public static final class StreamBatch {
        private final int size;
        private final float[] features;
        private final long[] tsSec;
        private final int[] tsUsec;
        private final int[] srcIp;
        private final int[] dstIp;
        private final int[] srcPort;
        private final int[] dstPort;
        private final int[] proto;
        private final int[] frameLen;
        private final int[] labels;
        private final boolean eof;

        private StreamBatch(int n, float[] features, boolean eof, boolean labelled) {
            this.size = n;
            this.features = features;
            this.eof = eof;
            tsSec = new long[n];
            tsUsec = new int[n];
            srcIp = new int[n];
            dstIp = new int[n];
            srcPort = new int[n];
            dstPort = new int[n];
            proto = new int[n];
            frameLen = new int[n];
            labels = labelled ? new int[n] : null;
        }

        static StreamBatch of(List<Packet> packets, float[] features, boolean eof, Labeler labeler) {
            StreamBatch b = new StreamBatch(packets.size(), features, eof, labeler != null);
            for (int i = 0; i < packets.size(); i++) {
                PacketInfo p = PacketInfo.of(packets.get(i));
                b.tsSec[i] = p.tsSec;
                b.tsUsec[i] = p.tsUsec;
                b.srcIp[i] = p.srcIp;
                b.dstIp[i] = p.dstIp;
                b.srcPort[i] = p.srcPort;
                b.dstPort[i] = p.dstPort;
                b.proto[i] = p.proto;
                b.frameLen[i] = p.frameLen;
                if (labeler != null) {
                    b.labels[i] = labeler.label(p);
                }
            }
            return b;
        }

        public int getSize() {
            return size;
        }

        public float[] getFeatures() {
            return features;
        }

        public long[] getTsSec() {
            return tsSec;
        }

        public int[] getTsUsec() {
            return tsUsec;
        }

        public int[] getSrcIp() {
            return srcIp;
        }

        public int[] getDstIp() {
            return dstIp;
        }

        public int[] getSrcPort() {
            return srcPort;
        }

        public int[] getDstPort() {
            return dstPort;
        }

        public int[] getProto() {
            return proto;
        }

        public int[] getFrameLen() {
            return frameLen;
        }

        /** 0/1 labels, or {@code null} when no labeler is set. */
        public int[] getLabels() {
            return labels;
        }

        public boolean isEof() {
            return eof;
        }
    }
}
