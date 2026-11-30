package ca.cp422.parallelpcap;

/**
 * Supported pcap link-layer types (the original ParallelPcap assumed Ethernet).
 *
 * <p>Each type knows the length of its link-layer header and where to find the network protocol (EtherType). The
 * UNSW-NB15 pcaps, for example, are Linux "cooked" captures (link type 113, 16-byte header), not Ethernet.
 */
public enum LinkType {
    /** DLT_EN10MB: 14-byte Ethernet header, EtherType at byte 12. */
    ETHERNET(1, 14),
    /** DLT_LINUX_SLL ({@code tcpdump -i any}): 16-byte header, protocol at byte 14. */
    LINUX_SLL(113, 16),
    /** DLT_LINUX_SLL2: 20-byte header, protocol at byte 0. */
    LINUX_SLL2(276, 20),
    /** DLT_RAW: the packet starts with the IP header. */
    RAW(101, 0),
    /** DLT_IPV4: the packet starts with an IPv4 header. */
    IPV4(228, 0);

    public static final int ETHERTYPE_IPV4 = 0x0800;
    public static final int ETHERTYPE_IPV6 = 0x86DD;

    private final int code;
    private final int headerLength;

    LinkType(int code, int headerLength) {
        this.code = code;
        this.headerLength = headerLength;
    }

    public int code() {
        return code;
    }

    /** Bytes before the network-layer (IP) header. */
    public int headerLength() {
        return headerLength;
    }

    /** EtherType of the network-layer payload, or -1 if the frame is too short to tell. */
    public int etherType(byte[] d) {
        switch (this) {
            case ETHERNET:
                return d.length >= 14 ? Bytes.u16BE(d, 12) : -1;
            case LINUX_SLL:
                return d.length >= 16 ? Bytes.u16BE(d, 14) : -1;
            case LINUX_SLL2:
                return d.length >= 20 ? Bytes.u16BE(d, 0) : -1;
            default:
                if (d.length < 1) {
                    return -1;
                }
                int version = (d[0] & 0xF0) >>> 4;
                return version == 4 ? ETHERTYPE_IPV4 : version == 6 ? ETHERTYPE_IPV6 : -1;
        }
    }

    /** The link type for a pcap header's link-type field, or {@code null} if unsupported. */
    public static LinkType fromCode(int code) {
        for (LinkType t : values()) {
            if (t.code == code) {
                return t;
            }
        }
        return null;
    }
}
