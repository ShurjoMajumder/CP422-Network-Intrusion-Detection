package ca.cp422.parallelpcap;

/** Row-major embedding matrix {@code [rows, dim]} and the packet-averaging step (paper Eq. 1). */
public final class Embeddings {
    private final float[] data;
    private final int rows;
    private final int dim;

    public Embeddings(float[] data, int rows, int dim) {
        if (rows <= 0 || dim <= 0 || (long) rows * dim != data.length) {
            throw new IllegalArgumentException("embedding data has " + data.length + " values, expected "
                    + rows + " x " + dim);
        }
        this.data = data;
        this.rows = rows;
        this.dim = dim;
    }

    public int rows() {
        return rows;
    }

    public int dim() {
        return dim;
    }

    /**
     * Writes the mean of the rows for {@code ids} into {@code out[off .. off+dim)}. A packet with no n-grams gets a
     * zero vector (the original divided by zero and produced NaN). As in the original, UNK (id 0) rows are included.
     */
    public void mean(int[] ids, float[] out, int off) {
        if (ids.length == 0) {
            return;
        }
        double[] acc = new double[dim];
        for (int id : ids) {
            if (id < 0 || id >= rows) {
                throw new IllegalArgumentException("token id " + id + " is outside the embedding table ("
                        + rows + " rows); the dictionary and embeddings do not match");
            }
            int base = id * dim;
            for (int j = 0; j < dim; j++) {
                acc[j] += data[base + j];
            }
        }
        for (int j = 0; j < dim; j++) {
            out[off + j] = (float) (acc[j] / ids.length);
        }
    }

    /** Means for a batch of packets, in parallel; returns a flat {@code [n, dim]} array. */
    public float[] meanAll(int[][] perPacket) {
        long size = (long) perPacket.length * dim;
        if (size > Integer.MAX_VALUE - 8) {
            throw new IllegalArgumentException("too many packets for one feature array: " + perPacket.length);
        }
        float[] out = new float[(int) size];
        Parallel.forRange(perPacket.length, (b, e, w) -> {
            for (int i = b; i < e; i++) {
                mean(perPacket[i], out, i * dim);
            }
        });
        return out;
    }
}
