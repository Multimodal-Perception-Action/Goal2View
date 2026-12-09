"""Lossless binary storage for a full two-dimensional boolean grid."""

import struct
import zlib

import numpy as np


GRID_MAGIC = b'MGB1'
HEADER = struct.Struct('<4sII')


def encode_full_grid(free):
    array = np.asarray(free)
    if array.ndim != 2 or array.dtype != np.bool_ or not array.size:
        raise ValueError('Expected a nonempty two-dimensional boolean grid')
    bits = np.packbits(array.ravel(), bitorder='little')
    return HEADER.pack(GRID_MAGIC, *array.shape) + zlib.compress(bits.tobytes(), 9)


def decode_full_grid(data):
    if len(data) <= HEADER.size:
        raise ValueError('Truncated full-grid block')
    magic, rows, cols = HEADER.unpack_from(data)
    if magic != GRID_MAGIC or not rows or not cols:
        raise ValueError('Invalid full-grid header')
    pixels = rows * cols
    size = (pixels + 7) // 8
    stream = zlib.decompressobj()
    try:
        raw = stream.decompress(data[HEADER.size:], size + 1)
    except zlib.error as error:
        raise ValueError('Corrupt full-grid block') from error
    if len(raw) != size or not stream.eof or stream.unused_data:
        raise ValueError('Invalid full-grid payload length')
    if pixels % 8 and raw[-1] >> (pixels % 8):
        raise ValueError('Nonzero full-grid padding')
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), count=pixels, bitorder='little')
    return bits.reshape(rows, cols).astype(bool)
