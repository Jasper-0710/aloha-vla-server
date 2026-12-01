"""Compatibility with the ALOHA ACT client's exact, lossless prepared frames."""

from dataclasses import asdict
import hashlib
import math
import zlib

import numpy as np

from .contracts import CAMERAS, IMAGE_SHAPE, ProtocolError

SHAPE = (240, 320, 3)
BUNDLE_BYTES = len(CAMERAS) * math.prod(SHAPE)


def transport_contract(images, spec, processor_digest):
    if spec != images.ImageSpec(width=320, height=240, color='RGB'):
        return None
    # Match the installed ACT client probe, including OpenCV resize rounding.
    height, width, channels = IMAGE_SHAPE
    y, x, c = np.ogrid[:height, :width, :channels]
    mixed = (x * 73856093) ^ (y * 19349663) ^ (c * 83492791)
    probe = ((mixed ^ (mixed >> 13)) & 255).astype(np.uint8)
    pixels = images.prepare_image(probe, spec, source_color='RGB')
    return dict(profile='pillow_act_rgb_u8_240x320.v1', source_shape=list(IMAGE_SHAPE),
                wire_shape=list(SHAPE), dtype='uint8', color='RGB', layout='HWC',
                resize_owner='client', spec=asdict(spec), shared_images_sha256=processor_digest,
                pixel_fingerprint_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                codecs=['raw', 'zlib'])


def decode_frames(payload, codec):
    if codec == 'zlib':
        decoder = zlib.decompressobj()
        try:
            raw = decoder.decompress(payload, BUNDLE_BYTES + 1)
        except zlib.error as exc:
            raise ProtocolError('Corrupt prepared image payload') from exc
        if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ProtocolError('Incomplete or oversized prepared image payload')
    elif codec == 'raw':
        raw = payload
    else:
        raise ProtocolError('Unsupported prepared image codec')
    if len(raw) != BUNDLE_BYTES:
        raise ProtocolError('Wrong prepared image bundle size')
    return np.frombuffer(raw, np.uint8).reshape(len(CAMERAS), *SHAPE)
