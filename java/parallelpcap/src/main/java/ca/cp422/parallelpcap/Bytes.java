package ca.cp422.parallelpcap;

/** Byte-order helpers (replaces ByteManipulations.hpp). */
final class Bytes {
    private Bytes() {
    }

    static int intBE(byte[] b, int off) {
        return (b[off] & 0xFF) << 24 | (b[off + 1] & 0xFF) << 16 | (b[off + 2] & 0xFF) << 8 | (b[off + 3] & 0xFF);
    }

    static int intLE(byte[] b, int off) {
        return (b[off] & 0xFF) | (b[off + 1] & 0xFF) << 8 | (b[off + 2] & 0xFF) << 16 | (b[off + 3] & 0xFF) << 24;
    }

    static int u16BE(byte[] b, int off) {
        return (b[off] & 0xFF) << 8 | (b[off + 1] & 0xFF);
    }

    static String ipToString(int ip) {
        return ((ip >>> 24) & 0xFF) + "." + ((ip >>> 16) & 0xFF) + "." + ((ip >>> 8) & 0xFF) + "." + (ip & 0xFF);
    }

    /** Parses dotted IPv4; returns 0 for anything else (IPv6, blanks). */
    static int parseIpv4(String s) {
        s = s.trim();
        int ip = 0;
        int part = 0;
        int dots = 0;
        int digits = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '.') {
                if (digits == 0 || part > 255) {
                    return 0;
                }
                ip = ip << 8 | part;
                part = 0;
                digits = 0;
                dots++;
            } else if (c >= '0' && c <= '9') {
                part = part * 10 + (c - '0');
                digits++;
                if (digits > 3) {
                    return 0;
                }
            } else {
                return 0;
            }
        }
        if (dots != 3 || digits == 0 || part > 255) {
            return 0;
        }
        return ip << 8 | part;
    }
}
