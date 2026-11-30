package ca.cp422.parallelpcap;

import java.io.Closeable;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Readers and writers for the per-pcap intermediate files written by {@link ReadPcap}.
 *
 * <ul>
 *   <li>{@code intVector_<stem>.bin}: flat little-endian int64 token ids, all packets concatenated (same layout the
 *       original wrote with size_t, so the embeddings code reads it unchanged).</li>
 *   <li>{@code intVectorVector_<stem>.bin}: "P2VV", int version, int numPackets, then per packet int len + len ints.</li>
 *   <li>{@code lengths_<stem>.bin} under {@code lengths/}: one little-endian int32 per packet, its number of tokens,
 *       with no header. Together with intVector this gives every packet's tokens without parsing intVectorVector.</li>
 *   <li>{@code <stem>.bin} under {@code pcaps/}: "P2VI", int version, int numPackets, then per packet
 *       long tsSec, int tsUsec, int srcIp, int dstIp, int srcPort, int dstPort, int proto (32 bytes). Replaces the
 *       original's archive of the whole pcap; it holds only what labelling needs.</li>
 * </ul>
 */
public final class TokenFiles {
    private static final String VV_MAGIC = "P2VV";
    private static final String INFO_MAGIC = "P2VI";
    private static final int VERSION = 1;

    private TokenFiles() {
    }

    /** Writes one pcap's tokens to both the flat and per-packet files. */
    public static final class TokenWriter implements Closeable {
        private final BinWriter flat;
        private final BinWriter perPacket;
        private final BinWriter lengths;
        private int packets;

        public TokenWriter(Path flatPath, Path perPacketPath) throws IOException {
            this(flatPath, perPacketPath, null);
        }

        public TokenWriter(Path flatPath, Path perPacketPath, Path lengthsPath) throws IOException {
            lengths = lengthsPath == null ? null : new BinWriter(lengthsPath);
            flat = new BinWriter(flatPath);
            perPacket = new BinWriter(perPacketPath);
            perPacket.putBytes(VV_MAGIC.getBytes(StandardCharsets.US_ASCII));
            perPacket.putInt(VERSION);
            perPacket.putInt(0);
        }

        public void write(int[] ids) throws IOException {
            perPacket.putInt(ids.length);
            if (lengths != null) {
                lengths.putInt(ids.length);
            }
            for (int id : ids) {
                flat.putLong(id);
                perPacket.putInt(id);
            }
            packets++;
        }

        @Override
        public void close() throws IOException {
            perPacket.patchInt(8, packets);
            perPacket.close();
            flat.close();
            if (lengths != null) {
                lengths.close();
            }
        }
    }

    /** Streams packets of an intVectorVector file in chunks. */
    public static final class TokenReader implements Closeable {
        private final BinReader r;
        private final int numPackets;
        private int read;

        public TokenReader(Path path) throws IOException {
            r = new BinReader(path);
            r.expectMagic(VV_MAGIC);
            int v = r.getInt();
            if (v != VERSION) {
                throw new IOException(path + ": unsupported version " + v);
            }
            numPackets = r.getInt();
        }

        public int getNumPackets() {
            return numPackets;
        }

        public int[][] nextChunk(int max) throws IOException {
            int n = Math.min(max, numPackets - read);
            int[][] out = new int[n][];
            for (int i = 0; i < n; i++) {
                int[] ids = new int[r.getInt()];
                for (int j = 0; j < ids.length; j++) {
                    ids[j] = r.getInt();
                }
                out[i] = ids;
            }
            read += n;
            return out;
        }

        @Override
        public void close() throws IOException {
            r.close();
        }
    }

    public static final class InfoWriter implements Closeable {
        private final BinWriter w;
        private int packets;

        public InfoWriter(Path path) throws IOException {
            w = new BinWriter(path);
            w.putBytes(INFO_MAGIC.getBytes(StandardCharsets.US_ASCII));
            w.putInt(VERSION);
            w.putInt(0);
        }

        public void write(PacketInfo p) throws IOException {
            w.putLong(p.tsSec);
            w.putInt(p.tsUsec);
            w.putInt(p.srcIp);
            w.putInt(p.dstIp);
            w.putInt(p.srcPort);
            w.putInt(p.dstPort);
            w.putInt(p.proto | (Math.min(p.frameLen, 0xFFFFFF) << 8));
            packets++;
        }

        @Override
        public void close() throws IOException {
            w.patchInt(8, packets);
            w.close();
        }
    }

    public static List<PacketInfo> readInfo(Path path) throws IOException {
        try (BinReader r = new BinReader(path)) {
            r.expectMagic(INFO_MAGIC);
            int v = r.getInt();
            if (v != VERSION) {
                throw new IOException(path + ": unsupported version " + v);
            }
            int n = r.getInt();
            List<PacketInfo> out = new ArrayList<>(n);
            for (int i = 0; i < n; i++) {
                long ts = r.getLong();
                int us = r.getInt();
                int src = r.getInt();
                int dst = r.getInt();
                int sp = r.getInt();
                int dp = r.getInt();
                int pl = r.getInt();
                out.add(new PacketInfo(ts, us, src, dst, sp, dp, pl & 0xFF, pl >>> 8));
            }
            return out;
        }
    }
}
