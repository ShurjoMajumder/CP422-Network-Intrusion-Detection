package ca.cp422.parallelpcap;

/**
 * Per-record pcap header (port of PacketHeader in Packet.hpp).
 *
 * @param tsSec timestamp, seconds since the epoch
 * @param tsUsec sub-second part, always in microseconds (nanosecond captures are converted)
 * @param includedLength bytes captured
 * @param originalLength bytes on the wire
 */
public record PacketHeader(long tsSec, int tsUsec, int includedLength, int originalLength) {

    public long getTimestampSeconds() {
        return tsSec;
    }

    public int getTimestampUseconds() {
        return tsUsec;
    }

    public int getIncludedLength() {
        return includedLength;
    }

    public int getOriginalLength() {
        return originalLength;
    }
}
