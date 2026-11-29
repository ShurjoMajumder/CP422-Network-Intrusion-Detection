package ca.cp422.parallelpcap;

import java.util.List;

/** Raw packets to feature vectors: n-gram, translate with the dictionary, average embeddings. */
public final class Featurizer {
    private final CountDictionary dictionary;
    private final Embeddings embeddings;
    private final int[] ngrams;

    public Featurizer(CountDictionary dictionary, Embeddings embeddings, int[] ngrams) {
        NgramOperator.validate(ngrams);
        if (!java.util.Arrays.equals(dictionary.getNgrams(), ngrams)) {
            throw new IllegalArgumentException("n-gram sizes " + java.util.Arrays.toString(ngrams)
                    + " do not match the dictionary's " + java.util.Arrays.toString(dictionary.getNgrams()));
        }
        if (embeddings.rows() < dictionary.numIds()) {
            throw new IllegalArgumentException("embedding table has " + embeddings.rows()
                    + " rows but the dictionary uses " + dictionary.numIds() + " ids");
        }
        this.dictionary = dictionary;
        this.embeddings = embeddings;
        this.ngrams = ngrams.clone();
    }

    public int dim() {
        return embeddings.dim();
    }

    public float[] featurize(List<Packet> packets) {
        return embeddings.meanAll(dictionary.translateAll(ReadPcap.ngramAll(packets, ngrams)));
    }
}
