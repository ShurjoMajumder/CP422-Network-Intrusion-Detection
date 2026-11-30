package ca.cp422.parallelpcap;

import java.io.IOException;
import java.nio.file.Paths;
import java.util.List;

/**
 * Features phase: paper Algorithm 4 plus labels (port of Packet2Vec.hpp).
 *
 * <p>{@link #generateX} averages the embeddings of each packet's token ids; {@link #generateY} labels each packet
 * from its header info using the configured {@link Labeler}.
 */
public final class Packet2Vec {
    private final Embeddings embeddings;
    private final Labeler labeler;
    private final boolean debug;

    public Packet2Vec(float[] embeddings, int rows, int dim, String labelsPath, String labelerKind, boolean debug)
            throws IOException {
        this.embeddings = new Embeddings(embeddings, rows, dim);
        this.labeler = Labelers.create(labelerKind, labelsPath);
        this.debug = debug;
    }

    /** Labels only (no embeddings), like the two-argument C++ constructor. */
    public Packet2Vec(String labelsPath, String labelerKind, boolean debug) throws IOException {
        this.embeddings = null;
        this.labeler = Labelers.create(labelerKind, labelsPath);
        this.debug = debug;
    }

    public int dim() {
        return embeddings == null ? 0 : embeddings.dim();
    }

    /** Flat float32 {@code [numPackets, dim]} features for an intVectorVector file. */
    public float[] generateX(String tokenPath) throws IOException {
        if (embeddings == null) {
            throw new IllegalStateException("Packet2Vec was created without embeddings");
        }
        int dim = embeddings.dim();
        try (TokenFiles.TokenReader r = new TokenFiles.TokenReader(Paths.get(tokenPath))) {
            long size = (long) r.getNumPackets() * dim;
            if (size > Integer.MAX_VALUE - 8) {
                throw new IOException(tokenPath + ": too many packets for one feature array");
            }
            float[] out = new float[(int) size];
            int done = 0;
            int[][] chunk;
            while ((chunk = r.nextChunk(ReadPcap.CHUNK)).length > 0) {
                float[] part = embeddings.meanAll(chunk);
                System.arraycopy(part, 0, out, done * dim, part.length);
                done += chunk.length;
            }
            if (debug) {
                System.err.println("[parallelpcap] generateX " + tokenPath + ": " + done + " packets");
            }
            return out;
        }
    }

    /** 0/1 label per packet for a pcap-info file ({@code pcaps/<stem>.bin}). */
    public int[] generateY(String infoPath) throws IOException {
        List<PacketInfo> info = TokenFiles.readInfo(Paths.get(infoPath));
        int[] y = new int[info.size()];
        Parallel.forRange(y.length, (b, e, w) -> {
            for (int i = b; i < e; i++) {
                y[i] = labeler.label(info.get(i));
            }
        });
        return y;
    }

    /**
     * Attack category per packet as an index into {@code names}, which this call extends; index 0 is always "Normal".
     * Cheaper to hand to Python than one string per packet.
     */
    public int[] attackCodes(String infoPath, java.util.List<String> names) throws IOException {
        if (names.isEmpty()) {
            names.add("Normal");
        }
        List<PacketInfo> info = TokenFiles.readInfo(Paths.get(infoPath));
        java.util.Map<String, Integer> index = new java.util.HashMap<>();
        for (int i = 0; i < names.size(); i++) {
            index.put(names.get(i), i);
        }
        int[] out = new int[info.size()];
        for (int i = 0; i < out.length; i++) {
            PacketInfo p = info.get(i);
            if (labeler.label(p) == 1) {
                String c = labeler.category(p);
                Integer code = index.get(c);
                if (code == null) {
                    code = names.size();
                    names.add(c);
                    index.put(c, code);
                }
                out[i] = code;
            }
        }
        return out;
    }

    /** Attack category per packet ("Normal" when benign). */
    public String[] attacks(String infoPath) throws IOException {
        List<PacketInfo> info = TokenFiles.readInfo(Paths.get(infoPath));
        String[] out = new String[info.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = labeler.category(info.get(i));
        }
        return out;
    }
}
