package ca.cp422.parallelpcap;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;

class ParserTest {
    private static final byte[] HELLO = "GET / HTTP/1.1".getBytes(StandardCharsets.US_ASCII);

    private static PcapReader reader(byte[] bytes) throws IOException {
        return new PcapReader(new ByteArrayInputStream(bytes), "test");
    }

    @Test
    void readsBothByteOrdersAndNanoseconds() throws IOException {
        byte[] f = Fixtures.frame(6, "10.0.0.1", 1234, "10.0.0.2", 80, HELLO, 0);
        List<Fixtures.Frame> frames = List.of(new Fixtures.Frame(1421927414, 123456, f));
        for (boolean le : new boolean[] {true, false}) {
            for (boolean ns : new boolean[] {true, false}) {
                try (PcapReader r = reader(Fixtures.pcap(frames, le, ns))) {
                    Packet p = r.next();
                    assertEquals(1421927414L, p.getHeader().tsSec());
                    assertEquals(123456, p.getHeader().tsUsec());
                    assertArrayEquals(f, p.getData());
                    assertNull(r.next());
                    assertEquals(ns, r.isNanosecond());
                }
            }
        }
    }

    @Test
    void truncatedLastRecordIsDropped() throws IOException {
        byte[] f = Fixtures.frame(17, "10.0.0.1", 53, "10.0.0.2", 5353, HELLO, 0);
        byte[] full = Fixtures.pcap(List.of(new Fixtures.Frame(1, 0, f), new Fixtures.Frame(2, 0, f)));
        try (PcapReader r = reader(Arrays.copyOf(full, full.length - 5))) {
            assertTrue(r.next() != null);
            assertNull(r.next());
            assertTrue(r.isTruncated());
            assertEquals(1, r.getPacketsRead());
        }
    }

    @Test
    void rejectsPcapngAndGarbage() {
        byte[] ng = {0x0a, 0x0d, 0x0d, 0x0a, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        IOException e = assertThrows(IOException.class, () -> reader(ng));
        assertTrue(e.getMessage().contains("pcapng"));
        assertThrows(IOException.class, () -> reader(new byte[24]));
        assertThrows(IOException.class, () -> reader(new byte[3]));
    }

    @Test
    void linuxCookedAndRawIpMatchEthernet() throws IOException {
        byte[] eth = Fixtures.frame(6, "175.45.176.1", 5555, "149.171.126.2", 445, HELLO, 0);
        Packet e = new Packet(new PacketHeader(7, 0, 0, eth.length), eth);
        PacketInfo ei = PacketInfo.of(e);
        long[] eg = NgramOperator.apply(e, new int[] {2, 3});
        Object[][] cases = {{113, Fixtures.sll(eth), 40}, {101, Fixtures.rawIp(eth), 24}, {228, Fixtures.rawIp(eth), 24}};
        for (Object[] c : cases) {
            int code = (int) c[0];
            byte[] frame = (byte[]) c[1];
            try (PcapReader r = reader(Fixtures.pcap(List.of(new Fixtures.Frame(7, 0, frame)), true, false, code))) {
                assertEquals(code, r.getLinkType().code());
                Packet p = r.next();
                assertEquals(c[2], NgramOperator.start(p.getLinkType()));
                PacketInfo pi = PacketInfo.of(p);
                assertEquals(ei.srcIp, pi.srcIp, "link type " + code);
                assertEquals(ei.dstIp, pi.dstIp);
                assertEquals(5555, pi.srcPort);
                assertEquals(445, pi.dstPort);
                assertEquals(6, pi.proto);
                // same bytes after the ports -> same n-grams, whatever the link layer
                assertArrayEquals(eg, NgramOperator.apply(p, new int[] {2, 3}), "link type " + code);
            }
        }
        assertEquals(38, NgramOperator.start(LinkType.ETHERNET));
    }

    @Test
    void unsupportedLinkTypeIsRejected() {
        byte[] eth = Fixtures.frame(6, "1.2.3.4", 1, "5.6.7.8", 2, HELLO, 0);
        IOException e = assertThrows(IOException.class,
                () -> reader(Fixtures.pcap(List.of(new Fixtures.Frame(1, 0, eth)), true, false, 105)));
        assertTrue(e.getMessage().contains("unsupported link type 105"), e.getMessage());
    }

    @Test
    void emptyCaptureHasNoPackets() throws IOException {
        try (PcapReader r = reader(Fixtures.pcap(List.of()))) {
            assertNull(r.next());
        }
    }

    @Test
    void packetInfoTcpUdpOptionsAndArp() {
        PacketInfo tcp = PacketInfo.of(new Packet(new PacketHeader(5, 6, 0, 99),
                Fixtures.frame(6, "1.2.3.4", 1111, "5.6.7.8", 80, HELLO, 0)));
        assertEquals("1.2.3.4", tcp.srcIpString());
        assertEquals("5.6.7.8", tcp.dstIpString());
        assertEquals(1111, tcp.srcPort);
        assertEquals(80, tcp.dstPort);
        assertEquals(6, tcp.proto);
        assertEquals(99, tcp.frameLen);

        PacketInfo opt = PacketInfo.of(new Packet(new PacketHeader(0, 0, 0, 0),
                Fixtures.frame(17, "1.2.3.4", 4444, "5.6.7.8", 53, HELLO, 8)));
        assertEquals(4444, opt.srcPort);
        assertEquals(53, opt.dstPort);

        PacketInfo arp = PacketInfo.of(new Packet(new PacketHeader(0, 0, 0, 0), Fixtures.arp()));
        assertEquals(0, arp.proto);
        assertEquals("", arp.srcIpString());
    }

    @Test
    void ngramsStartAtByte38AndKeepZeroBytes() {
        byte[] payload = {0x41, 0x00, 0x42};
        byte[] f = Fixtures.frame(17, "1.2.3.4", 1, "5.6.7.8", 2, payload, 0);
        Packet p = new Packet(new PacketHeader(0, 0, 0, 0), f);
        long[] g = NgramOperator.apply(p, new int[] {2});
        // frame = 14 + 20 + 8 + 3 = 45 bytes; n-grams from 38 to 43 -> 6
        assertEquals(45 - 38 - 2 + 1, g.length);
        assertEquals("4100", NgramOperator.toHex(g[g.length - 2]));
        assertEquals("0042", NgramOperator.toHex(g[g.length - 1]));
        assertTrue(g[g.length - 2] != g[g.length - 1]);

        long[] both = NgramOperator.apply(p, new int[] {1, 2});
        assertEquals((45 - 38) + (45 - 38 - 1), both.length);
        // 1-gram "41" and 2-gram "0041" must not collide
        assertTrue(both[4] != (2L << 32 | 0x41));
    }

    @Test
    void shortPacketsHaveNoNgrams() {
        Packet tiny = new Packet(new PacketHeader(0, 0, 0, 0), new byte[20]);
        assertEquals(0, NgramOperator.apply(tiny, new int[] {2}).length);
        Packet empty = new Packet(new PacketHeader(0, 0, 0, 0), new byte[0]);
        assertEquals(0, NgramOperator.apply(empty, new int[] {2, 3}).length);
    }

    @Test
    void ipParsing() {
        assertEquals(0x01020304, Bytes.parseIpv4("1.2.3.4"));
        assertEquals("255.0.10.1", Bytes.ipToString(Bytes.parseIpv4("255.0.10.1")));
        assertEquals(0, Bytes.parseIpv4("::1"));
        assertEquals(0, Bytes.parseIpv4("1.2.3"));
        assertEquals(0, Bytes.parseIpv4("1.2.3.400"));
    }

    @Test
    void naturalOrder() {
        List<String> names = Arrays.asList("10.pcap", "2.pcap", "1.pcap", "a.pcap");
        names.sort(ReadPcap::naturalCompare);
        assertEquals(List.of("1.pcap", "2.pcap", "10.pcap", "a.pcap"), names);
    }
}
