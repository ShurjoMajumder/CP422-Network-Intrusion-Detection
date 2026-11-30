package ca.cp422.parallelpcap;

import java.io.IOException;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Tokenizes pcaps with an existing dictionary and hands the results out in chunks, in memory, without intermediate
 * files. Each {@link TokenChunk} has, for up to {@code maxPackets} packets: the token-id lists (flat ids + per-packet
 * lengths), the header fields, and the 0/1 label and attack-category code from the ground truth.
 *
 * <p>The original wrote every pcap's tokens to disk twice (8-byte and 4-byte ids), roughly 12x the pcap's size,
 * which fills small local disks. Python writes these chunks straight to Parquet instead.
 *
 * <p>Use: create once (loads the dictionary and the labeler), then for each pcap {@link #open} and call
 * {@link #nextChunk} until it returns an empty chunk.
 */
public final class PacketTokenizer implements AutoCloseable {
    private final CountDictionary dictionary;
    private final int[] ngrams;
    private final Labeler labeler;
    private final List<String> categories = new ArrayList<>(List.of("Normal"));
    private final Map<String, Integer> categoryIndex = new HashMap<>(Map.of("Normal", 0));
    private PcapReader reader;
    private long packetIndex;

    public PacketTokenizer(String dictPath, String labelerKind, String labelsPath) throws IOException {
        this.dictionary = CountDictionary.load(Paths.get(dictPath));
        this.ngrams = dictionary.getNgrams();
        this.labeler = Labelers.create(labelerKind, labelsPath);
    }

    public void open(String pcapPath) throws IOException {
        close();
        reader = PcapReader.open(Paths.get(pcapPath));
        packetIndex = 0;
    }

    /** Attack-category names; a chunk's category codes index into this list (0 = "Normal"). */
    public String[] categoryNames() {
        synchronized (categories) {
            return categories.toArray(new String[0]);
        }
    }

    private int categoryCode(String name) {
        synchronized (categories) {
            Integer c = categoryIndex.get(name);
            if (c == null) {
                c = categories.size();
                categories.add(name);
                categoryIndex.put(name, c);
            }
            return c;
        }
    }

    /** The next chunk of up to {@code maxPackets} packets; an empty chunk at the end of the pcap. */
    public TokenChunk nextChunk(int maxPackets) throws IOException {
        if (reader == null) {
            throw new IllegalStateException("call open(pcapPath) first");
        }
        List<Packet> packets = reader.nextChunk(maxPackets);
        int n = packets.size();
        int[][] ids = dictionary.translateAll(ReadPcap.ngramAll(packets, ngrams));
        TokenChunk c = new TokenChunk(n, packetIndex);
        long total = 0;
        for (int[] p : ids) {
            total += p.length;
        }
        if (total > Integer.MAX_VALUE - 8) {
            throw new IOException("chunk too large; use fewer packets per chunk");
        }
        c.ids = new int[(int) total];
        int[] labels = c.labels;
        int[] codes = c.attackCodes;
        Parallel.forRange(n, (b, e, w) -> {
            for (int i = b; i < e; i++) {
                PacketInfo p = PacketInfo.of(packets.get(i));
                c.tsSec[i] = p.tsSec;
                c.tsUsec[i] = p.tsUsec;
                c.srcIp[i] = p.srcIp;
                c.dstIp[i] = p.dstIp;
                c.srcPort[i] = p.srcPort;
                c.dstPort[i] = p.dstPort;
                c.proto[i] = p.proto;
                c.frameLen[i] = p.frameLen;
                labels[i] = labeler.label(p);
                codes[i] = labels[i] == 1 ? categoryCode(labeler.category(p)) : 0;
            }
        });
        int off = 0;
        for (int i = 0; i < n; i++) {
            c.lengths[i] = ids[i].length;
            System.arraycopy(ids[i], 0, c.ids, off, ids[i].length);
            off += ids[i].length;
        }
        packetIndex += n;
        return c;
    }

    public long packetsRead() {
        return packetIndex;
    }

    @Override
    public void close() throws IOException {
        if (reader != null) {
            reader.close();
            reader = null;
        }
    }

    /** One chunk of tokenized packets, as primitive arrays for cheap transfer to Python. */
    public static final class TokenChunk {
        private final int size;
        private final long firstIndex;
        final int[] lengths;
        int[] ids;
        final long[] tsSec;
        final int[] tsUsec;
        final int[] srcIp;
        final int[] dstIp;
        final int[] srcPort;
        final int[] dstPort;
        final int[] proto;
        final int[] frameLen;
        final int[] labels;
        final int[] attackCodes;

        TokenChunk(int n, long firstIndex) {
            this.size = n;
            this.firstIndex = firstIndex;
            lengths = new int[n];
            tsSec = new long[n];
            tsUsec = new int[n];
            srcIp = new int[n];
            dstIp = new int[n];
            srcPort = new int[n];
            dstPort = new int[n];
            proto = new int[n];
            frameLen = new int[n];
            labels = new int[n];
            attackCodes = new int[n];
        }

        public int getSize() {
            return size;
        }

        /** Index of this chunk's first packet within its pcap. */
        public long getFirstIndex() {
            return firstIndex;
        }

        public int[] getLengths() {
            return lengths;
        }

        /** All packets' token ids, concatenated; split them with {@link #getLengths}. */
        public int[] getIds() {
            return ids;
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

        public int[] getLabels() {
            return labels;
        }

        public int[] getAttackCodes() {
            return attackCodes;
        }
    }
}
