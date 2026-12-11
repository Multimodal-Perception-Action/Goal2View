import numpy as np
import pytest

from mesh_semantic_nav.compression import decode, encode
from mesh_semantic_nav.grid_codec import decode_full_grid, encode_full_grid


@pytest.mark.parametrize('shape', [(1, 1), (3, 11), (32, 16)])
def test_full_grid_roundtrip_matches_legacy(shape):
    free = np.random.default_rng(1117).uniform(size=shape) > .6
    tiles = {(r//4, c//4) for r in range(0, shape[0], 4) for c in range(0, shape[1], 4)}
    assert np.array_equal(decode(encode({}, free, tiles))[1], free)
    assert np.array_equal(decode(encode_full_grid(free))[1], free)


def test_full_grid_rejects_truncation_and_trailing_bytes():
    data = encode_full_grid(np.ones((9, 9), dtype=bool))
    for bad in (data[:-1], data + b'\x00'):
        with pytest.raises(ValueError):
            decode_full_grid(bad)
