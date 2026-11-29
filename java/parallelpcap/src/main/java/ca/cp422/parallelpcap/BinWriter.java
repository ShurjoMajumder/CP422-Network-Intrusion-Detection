package ca.cp422.parallelpcap;

import java.io.Closeable;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/** Buffered little-endian binary writer (replaces the Boost archives / writeBinary in Util.hpp). */
final class BinWriter implements Closeable {
    private final FileChannel ch;
    private final ByteBuffer buf = ByteBuffer.allocateDirect(1 << 20).order(ByteOrder.LITTLE_ENDIAN);

    BinWriter(Path path) throws IOException {
        Path parent = path.toAbsolutePath().getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        ch = FileChannel.open(path, StandardOpenOption.CREATE, StandardOpenOption.WRITE,
                StandardOpenOption.TRUNCATE_EXISTING);
    }

    private void ensure(int n) throws IOException {
        if (buf.remaining() < n) {
            flush();
        }
    }

    void putInt(int v) throws IOException {
        ensure(4);
        buf.putInt(v);
    }

    void putLong(long v) throws IOException {
        ensure(8);
        buf.putLong(v);
    }

    void putFloat(float v) throws IOException {
        ensure(4);
        buf.putFloat(v);
    }

    void putBytes(byte[] b) throws IOException {
        ensure(b.length);
        buf.put(b);
    }

    void flush() throws IOException {
        buf.flip();
        while (buf.hasRemaining()) {
            ch.write(buf);
        }
        buf.clear();
    }

    /** Overwrites an int at an absolute file position (used for counts written in the header). */
    void patchInt(long position, int v) throws IOException {
        flush();
        ByteBuffer b = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v);
        b.flip();
        ch.write(b, position);
    }

    @Override
    public void close() throws IOException {
        flush();
        ch.close();
    }
}
