package ca.cp422.parallelpcap;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

/**
 * Tokens phase: paper Algorithms 1 and 2 (port of ReadPcap.hpp).
 *
 * <p>Pass 1 reads every pcap in {@code inputDir}, n-grams every packet, counts the n-grams, and writes per-packet
 * header info ({@code pcaps/<stem>.bin}). The dictionary is then finalized and saved ({@code dict/dictionary.bin}).
 * Pass 2 re-reads each pcap and writes its packets as token ids ({@code intVector/} and {@code intVectorVector/}).
 *
 * <p>Pcaps are streamed in chunks of {@link #CHUNK} packets, so memory use does not grow with file size.
 */
public final class ReadPcap {
    public static final int CHUNK = 1 << 16;

    private final Path inputDir;
    private final int[] ngrams;
    private final int vocabSize;
    private final Path outputDir;
    private final boolean debug;
    private final String intVectorPrefix;
    private final String intVectorVectorPrefix;
    private CountDictionary dictionary;

    public ReadPcap(String inputDir, int[] ngrams, int vocabSize, String outputDir, boolean debug) {
        this(inputDir, ngrams, vocabSize, outputDir, "intVector_", "intVectorVector_", debug);
    }

    public ReadPcap(String inputDir, int[] ngrams, int vocabSize, String outputDir, String intVectorPrefix,
                    String intVectorVectorPrefix, boolean debug) {
        NgramOperator.validate(ngrams);
        this.inputDir = Paths.get(inputDir);
        this.ngrams = ngrams.clone();
        this.vocabSize = vocabSize;
        this.outputDir = Paths.get(outputDir);
        this.intVectorPrefix = intVectorPrefix;
        this.intVectorVectorPrefix = intVectorVectorPrefix;
        this.debug = debug;
    }

    /** Runs both passes. The C++ did this in its constructor; here it is explicit. */
    public void run() throws IOException {
        List<Path> files = listPcaps(inputDir);
        if (files.isEmpty()) {
            throw new IOException("no pcap files found in " + inputDir);
        }
        dictionary = new CountDictionary(ngrams, vocabSize);
        long t0 = System.nanoTime();
        for (Path f : files) {
            countFile(f);
        }
        dictionary.finalizeVocab();
        dictionary.save(outputDir.resolve("dict").resolve("dictionary.bin"));
        log("pass 1: %d files, %d distinct n-grams, %d ids, %.1fs", files.size(), dictionary.numKeys(),
                dictionary.numIds(), (System.nanoTime() - t0) / 1e9);
        long t1 = System.nanoTime();
        for (Path f : files) {
            translateFile(f);
        }
        log("pass 2: %.1fs", (System.nanoTime() - t1) / 1e9);
    }

    public CountDictionary getDictionary() {
        return dictionary;
    }

    private void countFile(Path f) throws IOException {
        countFile(f, true);
    }

    private void countFile(Path f, boolean withInfo) throws IOException {
        long t = System.nanoTime();
        long packets = 0;
        try (PcapReader r = PcapReader.open(f);
             TokenFiles.InfoWriter info = withInfo
                     ? new TokenFiles.InfoWriter(outputDir.resolve("pcaps").resolve(stem(f) + ".bin")) : null) {
            List<Packet> chunk;
            while (!(chunk = r.nextChunk(CHUNK)).isEmpty()) {
                long[][] grams = ngramAll(chunk, ngrams);
                dictionary.processTokens(grams);
                if (info != null) {
                    for (Packet p : chunk) {
                        info.write(PacketInfo.of(p));
                    }
                }
                packets += chunk.size();
            }
        }
        log("counted %s: %d packets, %.1fs", f.getFileName(), packets, (System.nanoTime() - t) / 1e9);
    }

    /**
     * Pass 1 only (Algorithm 1): counts the n-grams of every pcap in {@code inputDir}, keeps the top
     * {@code vocabSize}, and saves the dictionary to {@code dictPath}. Writes no other files; use
     * {@link PacketTokenizer} to tokenize pcaps with the result.
     */
    public static CountDictionary buildDictionary(String inputDir, int[] ngrams, int vocabSize, String dictPath,
                                                  boolean debug) throws IOException {
        Path dict = Paths.get(dictPath);
        Path parent = dict.toAbsolutePath().getParent();
        ReadPcap rp = new ReadPcap(inputDir, ngrams, vocabSize, parent.toString(), debug);
        List<Path> files = listPcaps(rp.inputDir);
        if (files.isEmpty()) {
            throw new IOException("no pcap files found in " + inputDir);
        }
        rp.dictionary = new CountDictionary(ngrams, vocabSize);
        long t0 = System.nanoTime();
        for (Path f : files) {
            rp.countFile(f, false);
        }
        rp.dictionary.finalizeVocab();
        rp.dictionary.save(dict);
        rp.log("dictionary: %d files, %d distinct n-grams, %d ids, %.1fs", files.size(), rp.dictionary.numKeys(),
                rp.dictionary.numIds(), (System.nanoTime() - t0) / 1e9);
        return rp.dictionary;
    }

    private void translateFile(Path f) throws IOException {
        translateFile(f, false);
    }

    /** Writes the token files (and, with {@code withInfo}, the packet-info file) for one pcap. */
    private void translateFile(Path f, boolean withInfo) throws IOException {
        String s = stem(f);
        try (PcapReader r = PcapReader.open(f);
             TokenFiles.TokenWriter w = new TokenFiles.TokenWriter(
                     outputDir.resolve("intVector").resolve(intVectorPrefix + s + ".bin"),
                     outputDir.resolve("intVectorVector").resolve(intVectorVectorPrefix + s + ".bin"),
                     outputDir.resolve("lengths").resolve("lengths_" + s + ".bin"));
             TokenFiles.InfoWriter info = withInfo
                     ? new TokenFiles.InfoWriter(outputDir.resolve("pcaps").resolve(s + ".bin")) : null) {
            List<Packet> chunk;
            while (!(chunk = r.nextChunk(CHUNK)).isEmpty()) {
                int[][] ids = dictionary.translateAll(ngramAll(chunk, ngrams));
                for (int[] p : ids) {
                    w.write(p);
                }
                if (info != null) {
                    for (Packet p : chunk) {
                        info.write(PacketInfo.of(p));
                    }
                }
            }
        }
        log("translated %s", f.getFileName());
    }

    /**
     * Translates every pcap in {@code inputDir} with an existing dictionary (for the test set): writes pcaps/,
     * intVector/, intVectorVector/ and lengths/ under {@code outputDir}, with the dictionary's n-gram sizes.
     */
    public static void translateDirectory(String dictPath, String inputDir, String outputDir, boolean debug)
            throws IOException {
        CountDictionary dict = CountDictionary.load(Paths.get(dictPath));
        ReadPcap rp = new ReadPcap(inputDir, dict.getNgrams(), dict.getVocabSize(), outputDir, debug);
        rp.dictionary = dict;
        List<Path> files = listPcaps(rp.inputDir);
        if (files.isEmpty()) {
            throw new IOException("no pcap files found in " + inputDir);
        }
        for (Path f : files) {
            rp.translateFile(f, true);
        }
    }

    /** Parallel n-gramming of a chunk of packets (port of applyNgramOperator). */
    public static long[][] ngramAll(List<Packet> packets, int[] ngrams) {
        long[][] out = new long[packets.size()][];
        Parallel.forRange(packets.size(), (b, e, w) -> {
            for (int i = b; i < e; i++) {
                out[i] = NgramOperator.apply(packets.get(i), ngrams);
            }
        });
        return out;
    }

    /** Pcap files in a directory, in natural order (1.pcap, 2.pcap, ..., 10.pcap). Non-pcap files are skipped. */
    public static List<Path> listPcaps(Path dir) throws IOException {
        if (Files.isRegularFile(dir)) {
            return List.of(dir);
        }
        List<Path> out = new ArrayList<>();
        try (Stream<Path> s = Files.list(dir)) {
            s.filter(Files::isRegularFile).sorted((a, b) -> naturalCompare(a.getFileName().toString(),
                    b.getFileName().toString())).forEach(p -> {
                        if (PcapReader.looksLikePcap(p)) {
                            out.add(p);
                        } else {
                            System.err.println("[parallelpcap] skipping non-pcap file " + p);
                        }
                    });
        }
        return out;
    }

    /** File name without its last extension. */
    public static String stem(Path p) {
        String n = p.getFileName().toString();
        int dot = n.lastIndexOf('.');
        return dot > 0 ? n.substring(0, dot) : n;
    }

    static int naturalCompare(String a, String b) {
        int i = 0;
        int j = 0;
        while (i < a.length() && j < b.length()) {
            char ca = a.charAt(i);
            char cb = b.charAt(j);
            if (Character.isDigit(ca) && Character.isDigit(cb)) {
                int si = i;
                int sj = j;
                while (i < a.length() && Character.isDigit(a.charAt(i))) {
                    i++;
                }
                while (j < b.length() && Character.isDigit(b.charAt(j))) {
                    j++;
                }
                String na = a.substring(si, i).replaceFirst("^0+(?=.)", "");
                String nb = b.substring(sj, j).replaceFirst("^0+(?=.)", "");
                int c = na.length() != nb.length() ? Integer.compare(na.length(), nb.length()) : na.compareTo(nb);
                if (c != 0) {
                    return c;
                }
            } else {
                if (ca != cb) {
                    return Character.compare(ca, cb);
                }
                i++;
                j++;
            }
        }
        return Integer.compare(a.length() - i, b.length() - j);
    }

    private void log(String fmt, Object... args) {
        if (debug) {
            System.err.println("[parallelpcap] " + String.format(fmt, args));
        }
    }
}
