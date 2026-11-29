package ca.cp422.parallelpcap;

/** Ground-truth labelling of packets (generalises DARPA2009.hpp). Implementations must be thread-safe for reads. */
public interface Labeler {
    /** 1 if the packet belongs to an attack, else 0. */
    int label(PacketInfo p);

    /** Attack category for the packet, or "Normal". */
    String category(PacketInfo p);
}
