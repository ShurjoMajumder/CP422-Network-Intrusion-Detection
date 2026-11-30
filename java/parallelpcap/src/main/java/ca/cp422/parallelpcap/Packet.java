package ca.cp422.parallelpcap;

/** One captured frame: its record header, link type and captured bytes (port of Packet in Packet.hpp). */
public final class Packet {
    private final PacketHeader header;
    private final byte[] data;
    private final LinkType linkType;

    public Packet(PacketHeader header, byte[] data, LinkType linkType) {
        this.header = header;
        this.data = data;
        this.linkType = linkType;
    }

    /** An Ethernet frame. */
    public Packet(PacketHeader header, byte[] data) {
        this(header, data, LinkType.ETHERNET);
    }

    public PacketHeader getHeader() {
        return header;
    }

    public byte[] getData() {
        return data;
    }

    public LinkType getLinkType() {
        return linkType;
    }

    public int getIncludedLength() {
        return data.length;
    }

    /** Unsigned byte at position {@code i}. */
    public int getElement(int i) {
        return data[i] & 0xFF;
    }
}
