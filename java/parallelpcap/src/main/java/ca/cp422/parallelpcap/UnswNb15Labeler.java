package ca.cp422.parallelpcap;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Labels packets from the UNSW-NB15 ground truth.
 *
 * <p>Accepts a comma-separated list of files or directories. Two formats are read:
 * <ul>
 *   <li>the raw flow records {@code UNSW-NB15_1.csv .. _4.csv} (49 columns, no header): only rows with
 *       {@code label = 1} are kept;</li>
 *   <li>{@code UNSW-NB15_GT.csv} (header starting with "Start time"): every row is an attack.</li>
 * </ul>
 * In a directory, only files named like those are read.
 *
 * <p>A packet is an attack when its protocol, both endpoints (IP and port, in either direction) match a ground-truth
 * row and its timestamp lies in {@code [start - slack, stop + slack]}. Ports are ignored for protocols other than TCP
 * and UDP. UNSW times are epoch seconds, so no time-zone shift is applied (unlike the DARPA labeler).
 */
public final class UnswNb15Labeler implements Labeler {
    private static final Pattern FILE_NAME = Pattern.compile("(?i)UNSW-NB15_(\\d+|GT)\\.csv");
    private static final Map<String, Integer> PROTO_NUM = Map.ofEntries(
            Map.entry("icmp", 1), Map.entry("igmp", 2), Map.entry("tcp", 6), Map.entry("udp", 17),
            Map.entry("gre", 47), Map.entry("esp", 50), Map.entry("ah", 51), Map.entry("ospf", 89),
            Map.entry("sctp", 132));

    private record FlowKey(int proto, long lo, long hi) {
    }

    private record Interval(long start, long stop, String category) {
    }

    private final Map<FlowKey, List<Interval>> index = new HashMap<>();
    private final long slack;
    private int rows;

    public UnswNb15Labeler(String paths) throws IOException {
        this(paths, 1);
    }

    public UnswNb15Labeler(String paths, long slackSeconds) throws IOException {
        this.slack = slackSeconds;
        for (String p : paths.split(",")) {
            if (p.isBlank()) {
                continue;
            }
            Path path = Paths.get(p.trim());
            if (Files.isDirectory(path)) {
                try (Stream<Path> s = Files.list(path)) {
                    for (Path f : s.filter(f -> FILE_NAME.matcher(f.getFileName().toString()).matches())
                            .sorted().toList()) {
                        load(f);
                    }
                }
            } else {
                load(path);
            }
        }
        if (rows == 0) {
            System.err.println("[parallelpcap] warning: no attack rows loaded from " + paths);
        }
    }

    public int attackRows() {
        return rows;
    }

    private void load(Path f) throws IOException {
        try (BufferedReader r = Files.newBufferedReader(f, StandardCharsets.ISO_8859_1)) {
            String line = r.readLine();
            if (line == null) {
                return;
            }
            boolean gt = line.startsWith("Start time") || line.startsWith("\"Start time");
            if (gt) {
                line = r.readLine();
            }
            for (; line != null; line = r.readLine()) {
                if (line.isBlank()) {
                    continue;
                }
                List<String> c = Labelers.splitCsv(line);
                try {
                    if (gt) {
                        // Start time, Last time, Attack category, Attack subcategory, Protocol,
                        // Source IP, Source Port, Destination IP, Destination Port, ...
                        if (c.size() < 9) {
                            continue;
                        }
                        add(c.get(4), c.get(5), c.get(6), c.get(7), c.get(8), c.get(0), c.get(1), c.get(2));
                    } else {
                        // srcip(0) sport(1) dstip(2) dsport(3) proto(4) ... stime(28) ltime(29) attack_cat(47) label(48)
                        if (c.size() < 49 || !c.get(48).trim().equals("1")) {
                            continue;
                        }
                        add(c.get(4), c.get(0), c.get(1), c.get(2), c.get(3), c.get(28), c.get(29), c.get(47));
                    }
                } catch (NumberFormatException e) {
                    // dirty row; skip it, as ingest.py does
                }
            }
        }
    }

    private void add(String proto, String src, String sport, String dst, String dport, String start, String stop,
                     String category) {
        int pn = protoNumber(proto);
        int s = Bytes.parseIpv4(src);
        int d = Bytes.parseIpv4(dst);
        if (pn < 0 || s == 0 || d == 0) {
            return;
        }
        boolean ports = pn == PacketInfo.PROTO_TCP || pn == PacketInfo.PROTO_UDP;
        int sp = ports ? parsePort(sport) : 0;
        int dp = ports ? parsePort(dport) : 0;
        String cat = category.trim();
        if (cat.isEmpty()) {
            cat = "Attack";
        } else if (cat.equals("Backdoor")) {
            cat = "Backdoors";
        }
        Interval iv = new Interval(Long.parseLong(start.trim()), Long.parseLong(stop.trim()), cat.intern());
        index.computeIfAbsent(key(pn, s, sp, d, dp), k -> new ArrayList<>(1)).add(iv);
        rows++;
    }

    private static FlowKey key(int proto, int ipA, int portA, int ipB, int portB) {
        long a = (ipA & 0xFFFFFFFFL) << 16 | portA;
        long b = (ipB & 0xFFFFFFFFL) << 16 | portB;
        return a <= b ? new FlowKey(proto, a, b) : new FlowKey(proto, b, a);
    }

    static int protoNumber(String s) {
        String t = s.trim().toLowerCase();
        Integer n = PROTO_NUM.get(t);
        if (n != null) {
            return n;
        }
        try {
            return Integer.parseInt(t);
        } catch (NumberFormatException e) {
            return -1;
        }
    }

    /** Decimal, hex ({@code 0x...}) or '-' (= 0), as in the raw UNSW files. */
    static int parsePort(String s) {
        String t = s.trim();
        if (t.isEmpty() || t.equals("-")) {
            return 0;
        }
        if (t.startsWith("0x") || t.startsWith("0X")) {
            return Integer.parseInt(t.substring(2), 16) & 0xFFFF;
        }
        return Integer.parseInt(t) & 0xFFFF;
    }

    private Interval match(PacketInfo p) {
        if (p.proto == 0) {
            return null;
        }
        boolean ports = p.proto == PacketInfo.PROTO_TCP || p.proto == PacketInfo.PROTO_UDP;
        List<Interval> ivs = index.get(key(p.proto, p.srcIp, ports ? p.srcPort : 0, p.dstIp, ports ? p.dstPort : 0));
        if (ivs == null) {
            return null;
        }
        for (Interval iv : ivs) {
            if (p.tsSec >= iv.start - slack && p.tsSec <= iv.stop + slack) {
                return iv;
            }
        }
        return null;
    }

    @Override
    public int label(PacketInfo p) {
        return match(p) == null ? 0 : 1;
    }

    @Override
    public String category(PacketInfo p) {
        Interval iv = match(p);
        return iv == null ? "Normal" : iv.category;
    }
}
