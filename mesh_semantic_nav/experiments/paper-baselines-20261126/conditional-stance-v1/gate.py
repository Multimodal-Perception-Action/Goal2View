"""A stopping pose is sensitive if at least half of its eight map probes fail."""
TOTAL_PROBES = 8
MIN_FAILED_TO_RERANK = 4


def should_rerank(support):
    if support is None:
        return False
    if not 0 <= support <= TOTAL_PROBES:
        raise ValueError("invalid eight-probe support count")
    return TOTAL_PROBES - support >= MIN_FAILED_TO_RERANK

