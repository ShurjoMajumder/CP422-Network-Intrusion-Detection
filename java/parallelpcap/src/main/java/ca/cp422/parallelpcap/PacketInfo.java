package ca.cp422.parallelpcap;

/**
 * Header fields needed for labelling (port of PacketInfo.hpp).
 *
 * <p>Ethernet, then IPv4 at offset 14, then TCP/UDP ports. Unlike the C++, the IPv4 header length (IHL) is honoured
 * when locating the ports. Non-IPv4 frames get {@code proto = 0}, IPs 0, and ports 0.
 */
public final class PacketInfo {
    public static final int ETHERTYPE_IPV4 = 0x0800;
    public static final int PROTO_ICMP = 1;
    public static final int PROTO_TCP = 6;
    public static final int PROTO_UDP = 17;

    /** Bytes per record in a packet-info file. */
    public static final int RECORD_BYTES = 32;

    public final long tsSec;
    public final int tsUsec;
    public final int srcIp;
    public final int dstIp;
    public final int srcPort;
    public final int dstPort;
    public final int proto;
    public final int frameLen;

    public PacketInfo(long tsSec, int tsUsec, int srcIp, int dstIp, int srcPort, int dstPort, int proto, int frameLen) {
        this.tsSec = tsSec;
        this.tsUsec = tsUsec;
        this.srcIp = srcIp;
        this.dstIp = dstIp;
        this.srcPort = srcPort;
        this.dstPort = dstPort;
        this.proto = proto;
        this.frameLen = frameLen;
    }

    public static PacketInfo of(Packet p) {
        byte[] d = p.getData();
        PacketHeader h = p.getHeader();
        int src = 0;
        int dst = 0;
        int sport = 0;
        int dport = 0;
        int proto = 0;
        if (d.length >= 34 && Bytes.u16BE(d, 12) == ETHERTYPE_IPV4 && (d[14] & 0xF0) == 0x40) {
            proto = d[23] & 0xFF;
            src = Bytes.intBE(d, 26);
            dst = Bytes.intBE(d, 30);
            int ihl = (d[14] & 0x0F) * 4;
            int l4 = 14 + Math.max(ihl, 20);
            if ((proto == PROTO_TCP || proto == PROTO_UDP) && d.length >= l4 + 4) {
                sport = Bytes.u16BE(d, l4);
                dport = Bytes.u16BE(d, l4 + 2);
            }
        }
        return new PacketInfo(h.tsSec(), h.tsUsec(), src, dst, sport, dport, proto, h.originalLength());
    }

    public String srcIpString() {
        return srcIp == 0 && proto == 0 ? "" : Bytes.ipToString(srcIp);
    }

    public String dstIpString() {
        return dstIp == 0 && proto == 0 ? "" : Bytes.ipToString(dstIp);
    }

    @Override
    public String toString() {
        return tsSec + "." + String.format("%06d", tsUsec) + " " + srcIpString() + ":" + srcPort + " -> "
                + dstIpString() + ":" + dstPort + " proto=" + proto + " len=" + frameLen;
    }
}
