package ca.cp422.parallelpcap;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

/** Factory for {@link Labeler}s, plus small CSV helpers shared by the implementations. */
public final class Labelers {
    private Labelers() {
    }

    /** {@code kind} is "unsw", "darpa", or "none" (every packet benign; for unlabelled data). */
    public static Labeler create(String kind, String path) throws IOException {
        String k = kind == null ? "none" : kind.trim().toLowerCase();
        switch (k) {
            case "unsw", "unsw-nb15", "unsw_nb15":
                return new UnswNb15Labeler(require(path, k));
            case "darpa", "darpa2009":
                return new Darpa2009Labeler(require(path, k));
            case "none", "":
                return NONE;
            default:
                throw new IllegalArgumentException("unknown labeler '" + kind + "' (use unsw, darpa or none)");
        }
    }

    private static String require(String path, String kind) {
        if (path == null || path.isBlank()) {
            throw new IllegalArgumentException("labeler '" + kind + "' needs a ground-truth path");
        }
        return path;
    }

    public static final Labeler NONE = new Labeler() {
        @Override
        public int label(PacketInfo p) {
            return 0;
        }

        @Override
        public String category(PacketInfo p) {
            return "Normal";
        }
    };

    /** Splits one CSV line, honouring double quotes. */
    static List<String> splitCsv(String line) {
        List<String> out = new ArrayList<>();
        StringBuilder cur = new StringBuilder();
        boolean quoted = false;
        for (int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if (quoted) {
                if (c == '"') {
                    if (i + 1 < line.length() && line.charAt(i + 1) == '"') {
                        cur.append('"');
                        i++;
                    } else {
                        quoted = false;
                    }
                } else {
                    cur.append(c);
                }
            } else if (c == '"') {
                quoted = true;
            } else if (c == ',') {
                out.add(cur.toString());
                cur.setLength(0);
            } else {
                cur.append(c);
            }
        }
        out.add(cur.toString());
        return out;
    }
}
