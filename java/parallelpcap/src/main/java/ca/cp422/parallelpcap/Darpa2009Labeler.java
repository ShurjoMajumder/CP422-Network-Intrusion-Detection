package ca.cp422.parallelpcap;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.time.LocalDateTime;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Direct port of DARPA2009.hpp, kept for completeness.
 *
 * <p>CSV columns: Event Type, C2S ID, Source IP, Source Port(s), Destination IP, Destination Port(s), Start Time,
 * Stop Time (M/D/YYYY H:MM, EST). As in the C++, times are shifted +5 h to UTC, rows are indexed by source IP, and a
 * packet matches when source IP, destination IP and {@code start <= ts <= stop} agree; ports are not checked.
 */
public final class Darpa2009Labeler implements Labeler {
    private static final DateTimeFormatter FMT = DateTimeFormatter.ofPattern("M/d/yyyy H:mm");

    private record Row(int dst, long start, long stop, String event) {
    }

    private final Map<Integer, List<Row>> bySource = new HashMap<>();

    public Darpa2009Labeler(String path) throws IOException {
        try (BufferedReader r = Files.newBufferedReader(Paths.get(path), StandardCharsets.ISO_8859_1)) {
            for (String line = r.readLine(); line != null; line = r.readLine()) {
                List<String> c = Labelers.splitCsv(line);
                if (c.size() < 8) {
                    continue;
                }
                try {
                    long start = toUtc(c.get(6));
                    long stop = toUtc(c.get(7));
                    int src = Bytes.parseIpv4(c.get(2));
                    int dst = Bytes.parseIpv4(c.get(4));
                    if (src != 0) {
                        bySource.computeIfAbsent(src, k -> new ArrayList<>()).add(
                                new Row(dst, start, stop, c.get(0).trim()));
                    }
                } catch (DateTimeParseException e) {
                    // header row
                }
            }
        }
    }

    private static long toUtc(String s) {
        return LocalDateTime.parse(s.trim(), FMT).toEpochSecond(ZoneOffset.UTC) + 5 * 3600;
    }

    private Row match(PacketInfo p) {
        List<Row> rows = bySource.get(p.srcIp);
        if (rows == null || p.proto == 0) {
            return null;
        }
        for (Row row : rows) {
            if (row.dst == p.dstIp && p.tsSec >= row.start && p.tsSec <= row.stop) {
                return row;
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
        Row r = match(p);
        return r == null ? "Normal" : r.event;
    }
}
