package ca.cp422.parallelpcap;

import java.io.Closeable;
import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/** Buffered little-endian binary reader, the counterpart of {@link BinWriter}. */
final class BinReader implements Closeable {
    private final FileChannel ch;
    private final String source;
    private final ByteBuffer buf = ByteBuffer.allocateDirect(1 << 20).order(ByteOrder.LITTLE_ENDIAN);

    BinReader(Path path) throws IOException {
        ch = FileChannel.open(path, StandardOpenOption.READ);
        source = path.toString();
        buf.limit(0);
    }

    private void need(int n) throws IOException {
        if (buf.remaining() >= n) {
            return;
        }
        buf.compact();
        while (buf.position() < n) {
            if (ch.read(buf) < 0) {
                throw new EOFException(source + ": unexpected end of file");
            }
        }
        buf.flip();
    }

    int getInt() throws IOException {
        need(4);
        return buf.getInt();
    }

    long getLong() throws IOException {
        need(8);
        return buf.getLong();
    }

    float getFloat() throws IOException {
        need(4);
        return buf.getFloat();
    }

    void expectMagic(String magic) throws IOException {
        byte[] want = magic.getBytes(java.nio.charset.StandardCharsets.US_ASCII);
        need(want.length);
        for (byte w : want) {
            if (buf.get() != w) {
                throw new IOException(source + ": not a " + magic + " file");
            }
        }
    }

    @Override
    public void close() throws IOException {
        ch.close();
    }
}
