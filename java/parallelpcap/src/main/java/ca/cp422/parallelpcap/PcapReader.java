package ca.cp422.parallelpcap;

import java.io.BufferedInputStream;
import java.io.Closeable;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Sequential reader for classic libpcap files or streams (replaces the record-guessing reader in Pcap.hpp).
 *
 * <p>Supports both byte orders and both microsecond and nanosecond magic numbers. pcapng is rejected
 * with a clear message. Works on any {@link InputStream}, so the same code reads files, stdin, and pipes.
 */
public final class PcapReader implements Closeable {
    public static final int GLOBAL_HEADER_LEN = 24;
    public static final int RECORD_HEADER_LEN = 16;
    /** Upper bound on a sane record length; anything larger means the file is corrupt. */
    private static final int MAX_RECORD_LEN = 1 << 20;

    private final InputStream in;
    private final String source;
    private final boolean littleEndian;
    private final boolean nanos;
    private final int versionMajor;
    private final int versionMinor;
    private final int snaplen;
    private final LinkType linkType;
    private final byte[] recHeader = new byte[RECORD_HEADER_LEN];
    private long packetsRead;
    private boolean truncated;

    public PcapReader(InputStream in, String source) throws IOException {
        this.in = in instanceof BufferedInputStream ? in : new BufferedInputStream(in, 1 << 20);
        this.source = source;
        byte[] gh = new byte[GLOBAL_HEADER_LEN];
        int n = readFully(gh);
        if (n < GLOBAL_HEADER_LEN) {
            throw new IOException(source + ": too short to be a pcap file (" + n + " bytes)");
        }
        int magicBe = Bytes.intBE(gh, 0);
        switch (magicBe) {
            case 0xa1b2c3d4 -> { littleEndian = false; nanos = false; }
            case 0xd4c3b2a1 -> { littleEndian = true; nanos = false; }
            case 0xa1b23c4d -> { littleEndian = false; nanos = true; }
            case 0x4d3cb2a1 -> { littleEndian = true; nanos = true; }
            case 0x0a0d0d0a -> throw new IOException(source
                    + ": pcapng is not supported; convert with `editcap -F pcap in.pcapng out.pcap`");
            default -> throw new IOException(source + String.format(": not a pcap file (magic 0x%08x)", magicBe));
        }
        versionMajor = u16(gh, 4);
        versionMinor = u16(gh, 6);
        snaplen = i32(gh, 16);
        int code = i32(gh, 20) & 0xFFFF;  // upper bits can carry FCS flags
        linkType = LinkType.fromCode(code);
        if (linkType == null) {
            throw new IOException(source + ": unsupported link type " + code + " (supported: Ethernet 1, "
                    + "Linux cooked SLL 113, SLL2 276, raw IP 101, IPv4 228)");
        }
    }

    public static PcapReader open(Path path) throws IOException {
        return new PcapReader(Files.newInputStream(path), path.toString());
    }

    /** True if the file starts with a classic pcap magic number (used to pick input files). */
    public static boolean looksLikePcap(Path path) {
        try (InputStream s = Files.newInputStream(path)) {
            byte[] b = s.readNBytes(4);
            if (b.length < 4) {
                return false;
            }
            int m = Bytes.intBE(b, 0);
            return m == 0xa1b2c3d4 || m == 0xd4c3b2a1 || m == 0xa1b23c4d || m == 0x4d3cb2a1;
        } catch (IOException e) {
            return false;
        }
    }

    /** Next packet, or {@code null} at end of input. A truncated final record ends the stream with a warning. */
    public Packet next() throws IOException {
        int n = readFully(recHeader);
        if (n == 0) {
            return null;
        }
        if (n < RECORD_HEADER_LEN) {
            markTruncated("record header");
            return null;
        }
        long tsSec = i32(recHeader, 0) & 0xFFFFFFFFL;
        long frac = i32(recHeader, 4) & 0xFFFFFFFFL;
        int incl = i32(recHeader, 8);
        int orig = i32(recHeader, 12);
        if (incl < 0 || incl > MAX_RECORD_LEN) {
            throw new IOException(source + ": corrupt record " + packetsRead + " (included length " + incl + ")");
        }
        byte[] data = new byte[incl];
        if (readFully(data) < incl) {
            markTruncated("record body");
            return null;
        }
        int usec = (int) (nanos ? frac / 1000 : frac);
        packetsRead++;
        return new Packet(new PacketHeader(tsSec, usec, incl, orig), data, linkType);
    }

    /** Reads up to {@code max} packets; an empty list means end of input. */
    public List<Packet> nextChunk(int max) throws IOException {
        List<Packet> out = new ArrayList<>(Math.min(max, 1 << 16));
        Packet p;
        while (out.size() < max && (p = next()) != null) {
            out.add(p);
        }
        return out;
    }

    private void markTruncated(String what) {
        truncated = true;
        System.err.println("[parallelpcap] warning: " + source + " ends inside a " + what
                + " after " + packetsRead + " packets; ignoring the partial record");
    }

    private int readFully(byte[] buf) throws IOException {
        int off = 0;
        while (off < buf.length) {
            int r;
            try {
                r = in.read(buf, off, buf.length - off);
            } catch (EOFException e) {
                r = -1;
            }
            if (r < 0) {
                break;
            }
            off += r;
        }
        return off;
    }

    private int i32(byte[] b, int off) {
        return littleEndian ? Bytes.intLE(b, off) : Bytes.intBE(b, off);
    }

    private int u16(byte[] b, int off) {
        return littleEndian ? (b[off] & 0xFF) | (b[off + 1] & 0xFF) << 8 : (b[off] & 0xFF) << 8 | (b[off + 1] & 0xFF);
    }

    public long getPacketsRead() {
        return packetsRead;
    }

    public boolean isTruncated() {
        return truncated;
    }

    public int getSnaplen() {
        return snaplen;
    }

    public LinkType getLinkType() {
        return linkType;
    }

    public int getVersionMajor() {
        return versionMajor;
    }

    public int getVersionMinor() {
        return versionMinor;
    }

    public boolean isNanosecond() {
        return nanos;
    }

    @Override
    public void close() throws IOException {
        in.close();
    }
}
