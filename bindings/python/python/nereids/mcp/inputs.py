import numpy as np


def declared_mask(sample, beam, inline):
    masks = [sample.dead_pixels, beam.dead_pixels, inline]
    masks = [np.asarray(m, dtype=bool) for m in masks if m is not None]
    if any(m.shape != sample.counts.shape[1:] for m in masks):
        raise ValueError("Pixel masks must match the detector dimensions.")
    return np.logical_or.reduce(masks) if masks else None
