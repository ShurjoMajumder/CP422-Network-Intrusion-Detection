package ca.cp422.parallelpcap;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;

/** Builds Ethernet/IPv4 frames and pcap files in memory for tests. */
final class Fixtures {
    private Fixtures() {
    }

    record Frame(long tsSec, int tsUsec, byte[] data) {
    }

    static int ip(String s) {
        return Bytes.parseIpv4(s);
    }

    /** Ethernet + IPv4 (optionally with {@code ipOptions} extra bytes) + TCP (20 bytes) or UDP (8 bytes) + payload. */
    static byte[] frame(int proto, String src, int sport, String dst, int dport, byte[] payload, int ipOptions) {
        int ihl = 20 + ipOptions;
        int l4 = proto == PacketInfo.PROTO_TCP ? 20 : 8;
        ByteBuffer b = ByteBuffer.allocate(14 + ihl + l4 + payload.length).order(ByteOrder.BIG_ENDIAN);
        b.put(new byte[] {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
        b.putShort((short) 0x0800);
        b.put((byte) (0x40 | (ihl / 4)));
        b.put((byte) 0);
        b.putShort((short) (ihl + l4 + payload.length));
        b.putInt(0);
        b.put((byte) 64);
        b.put((byte) proto);
        b.putShort((short) 0);
        b.putInt(ip(src));
        b.putInt(ip(dst));
        b.put(new byte[ipOptions]);
        b.putShort((short) sport);
        b.putShort((short) dport);
        if (proto == PacketInfo.PROTO_TCP) {
            b.putInt(1000);
            b.putInt(2000);
            b.putShort((short) 0x5018);
            b.putShort((short) 512);
            b.putInt(0);
        } else {
            b.putShort((short) (8 + payload.length));
            b.putShort((short) 0);
        }
        b.put(payload);
        return b.array();
    }

    static byte[] arp() {
        byte[] f = new byte[42];
        f[12] = 0x08;
        f[13] = 0x06;
        for (int i = 14; i < 42; i++) {
            f[i] = (byte) i;
        }
        return f;
    }

    /** Re-wraps an Ethernet frame's IP packet in a 16-byte Linux cooked (SLL) header. */
    static byte[] sll(byte[] ethernet) {
        ByteBuffer b = ByteBuffer.allocate(16 + ethernet.length - 14).order(ByteOrder.BIG_ENDIAN);
        b.putShort((short) 0).putShort((short) 1).putShort((short) 6);
        b.put(new byte[] {0, 1, 2, 3, 4, 5, 0, 0});
        b.putShort((short) 0x0800);
        b.put(ethernet, 14, ethernet.length - 14);
        return b.array();
    }

    /** The IP packet of an Ethernet frame (for raw-IP captures). */
    static byte[] rawIp(byte[] ethernet) {
        return java.util.Arrays.copyOfRange(ethernet, 14, ethernet.length);
    }

    static byte[] pcap(List<Frame> frames, boolean littleEndian, boolean nanos) {
        return pcap(frames, littleEndian, nanos, 1);
    }

    static byte[] pcap(List<Frame> frames, boolean littleEndian, boolean nanos, int linkType) {
        ByteOrder order = littleEndian ? ByteOrder.LITTLE_ENDIAN : ByteOrder.BIG_ENDIAN;
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        ByteBuffer gh = ByteBuffer.allocate(24).order(order);
        gh.putInt(nanos ? 0xa1b23c4d : 0xa1b2c3d4);
        gh.putShort((short) 2).putShort((short) 4).putInt(0).putInt(0).putInt(65535).putInt(linkType);
        out.writeBytes(gh.array());
        for (Frame f : frames) {
            ByteBuffer rh = ByteBuffer.allocate(16).order(order);
            rh.putInt((int) f.tsSec()).putInt(nanos ? f.tsUsec() * 1000 : f.tsUsec());
            rh.putInt(f.data().length).putInt(f.data().length);
            out.writeBytes(rh.array());
            out.writeBytes(f.data());
        }
        return out.toByteArray();
    }

    static byte[] pcap(List<Frame> frames) {
        return pcap(frames, true, false);
    }
}
