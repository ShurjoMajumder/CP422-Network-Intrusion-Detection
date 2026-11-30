package ca.cp422.parallelpcap;

import java.nio.file.Paths;
import java.util.Arrays;

/**
 * Small command-line entry point for checking pcaps without Python.
 *
 * <pre>
 *   java -jar parallelpcap.jar info  &lt;pcap&gt; [packets=10]
 *   java -jar parallelpcap.jar tokens &lt;inputDir&gt; &lt;outputDir&gt; &lt;vocabSize&gt; &lt;ngram[,ngram...]&gt; [threads=1]
 * </pre>
 */
public final class Main {
    private Main() {
    }

    public static void main(String[] args) throws Exception {
        if (args.length >= 2 && args[0].equals("info")) {
            int show = args.length > 2 ? Integer.parseInt(args[2]) : 10;
            try (PcapReader r = PcapReader.open(Paths.get(args[1]))) {
                System.out.printf("version %d.%d, snaplen %d, link type %s, %s timestamps%n", r.getVersionMajor(),
                        r.getVersionMinor(), r.getSnaplen(), r.getLinkType() + " (" + r.getLinkType().code() + ")", r.isNanosecond() ? "ns" : "us");
                Packet p;
                long n = 0;
                long bytes = 0;
                while ((p = r.next()) != null) {
                    if (n < show) {
                        long[] g = NgramOperator.apply(p, new int[] {2});
                        String[] hex = Arrays.stream(g).limit(8).mapToObj(NgramOperator::toHex).toArray(String[]::new);
                        System.out.println(PacketInfo.of(p) + "  ngrams=" + g.length + " " + String.join(" ", hex));
                    }
                    n++;
                    bytes += p.getIncludedLength();
                }
                System.out.printf("%d packets, %d captured bytes%s%n", n, bytes, r.isTruncated() ? " (truncated)" : "");
            }
        } else if (args.length >= 5 && args[0].equals("tokens")) {
            int[] ns = Arrays.stream(args[4].split(",")).mapToInt(Integer::parseInt).toArray();
            Parallel.setThreads(args.length > 5 ? Integer.parseInt(args[5]) : 1);
            new ReadPcap(args[1], ns, Integer.parseInt(args[3]), args[2], true).run();
        } else {
            System.err.println("usage: info <pcap> [packets] | tokens <inputDir> <outputDir> <vocabSize> <ngrams> [threads]");
            System.exit(2);
        }
    }
}
