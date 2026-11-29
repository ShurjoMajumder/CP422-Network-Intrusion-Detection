package ca.cp422.parallelpcap;

/**
 * Byte n-grams of a packet (port of NgramOperator in Pcap.hpp).
 *
 * <p>As in the original, n-grams start at byte {@value #OFFSET} of the Ethernet frame, which skips the Ethernet
 * header, a 20-byte IPv4 header and the two ports, and slide one byte at a time to the end of the captured data.
 * When several sizes are requested, the n-grams of each size are concatenated in order.
 *
 * <p>Each n-gram is encoded as a {@code long}: {@code (n << 32) | bytes}, big-endian. Unlike the C++ (which built a
 * C string and so cut n-grams at the first {@code 0x00}), zero bytes are kept.
 */
public final class NgramOperator {
    public static final int OFFSET = 38;
    public static final int MAX_N = 4;

    private NgramOperator() {
    }

    public static void validate(int[] ns) {
        if (ns == null || ns.length == 0) {
            throw new IllegalArgumentException("at least one n-gram size is required");
        }
        for (int n : ns) {
            if (n < 1 || n > MAX_N) {
                throw new IllegalArgumentException("n-gram size must be between 1 and " + MAX_N + ", got " + n);
            }
        }
    }

    public static int count(int len, int[] ns) {
        int total = 0;
        for (int n : ns) {
            total += Math.max(0, len - OFFSET - n + 1);
        }
        return total;
    }

    public static long[] apply(Packet p, int[] ns) {
        byte[] d = p.getData();
        long[] out = new long[count(d.length, ns)];
        int k = 0;
        for (int n : ns) {
            long tag = (long) n << 32;
            for (int i = OFFSET; i + n <= d.length; i++) {
                long v = 0;
                for (int j = 0; j < n; j++) {
                    v = v << 8 | (d[i + j] & 0xFF);
                }
                out[k++] = tag | v;
            }
        }
        return out;
    }

    /** Human-readable form of an encoded n-gram, e.g. {@code "4745"} for "GE". */
    public static String toHex(long key) {
        int n = (int) (key >>> 32);
        long v = key & 0xFFFFFFFFL;
        return String.format("%0" + (2 * n) + "x", v);
    }
}
