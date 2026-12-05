"""Pooling of a region's counts with numpy: the reference of the pooling parity case."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

import nereids
from nereids.thermometry import Pooled

# Most mean arrivals per pixel per trigger in one bin that pooled counts take; there a pixel records 0.975
# of its arrivals, and pooling gives every pixel the region's mean fraction.
MAX_ARRIVALS_PER_TRIGGER = 0.05


@dataclass(frozen=True)
class _Pair:
    """A raw sample and open-beam pair as loaded."""

    sample_counts: NDArray[np.float64]
    open_counts: NDArray[np.float64]
    time_edges_us: NDArray[np.float64]
    sample_shutters: Any
    open_shutters: Any
    charge_ratio: float
    bad: NDArray[np.bool_]
    chunks: tuple[str, str]


def _bin_triggers(edges: list[float], shutters: Any) -> NDArray[np.float64]:
    """Each bin's triggers: those of the last shutter opening by the bin's left edge, as the live fractions assign them."""
    left = np.asarray(edges[:-1], dtype=float)
    slack = 1e-6 * float(np.min(np.diff(edges)))
    triggers = np.zeros_like(left)
    for start, end, count in shutters:
        # Later shutters overwrite earlier ones, so each bin keeps the last that opened by its left edge.
        triggers[(left >= start - slack) & (left < end)] = float(count)
    return triggers


def _first_hit_live(
    counts: NDArray[np.float64], live: NDArray[np.float64], triggers: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Each pixel's live fraction times the share q/λ of its arrivals that it records.

    A live pixel records a bin with chance q = 1 − e^(−λ) for λ mean arrivals per trigger.
    `counts` and `live` are in (bin, pixel). Raises ValueError when a pixel's λ in a bin exceeds
    MAX_ARRIVALS_PER_TRIGGER.
    """
    exposed = triggers[:, None] * live
    q = np.minimum(np.divide(counts, exposed, out=np.zeros_like(counts), where=exposed > 0), 1.0)
    with np.errstate(divide="ignore"):
        arrivals = -np.log1p(-q)
    if np.any(arrivals > MAX_ARRIVALS_PER_TRIGGER):
        bin_index, pixel = np.unravel_index(int(np.argmax(arrivals)), arrivals.shape)
        raise ValueError(
            f"pixel {pixel} of the region holds {float(arrivals[bin_index, pixel]):.3g} mean arrivals per trigger in "
            f"bin {bin_index}, above the {MAX_ARRIVALS_PER_TRIGGER} that pooled first-hit counts represent; fit its pixels singly"
        )
    return live * np.divide(q, arrivals, out=np.ones_like(q), where=arrivals > 0)


def _pooled(pair: _Pair, mask: NDArray[np.bool_]) -> Pooled:
    """The counts and live fractions of the masked pixels, bad pixels left out."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != pair.sample_counts.shape[1:]:
        raise ValueError(f"region is {mask.shape} and the detector {pair.sample_counts.shape[1:]}")
    mask = mask & ~pair.bad
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        raise ValueError("no pixel is left in the region")
    box = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    inside = mask[box]
    cells = [(int(r), int(c)) for r, c in zip(*np.nonzero(inside))]
    edges = [float(v) for v in pair.time_edges_us]

    def pooled(counts: NDArray[np.float64], shutters: Any) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        cut = counts[(slice(None),) + box].copy()
        # A pixel outside the region gets no counts, so it cannot fail the live fractions.
        cut[:, ~inside] = 0.0
        live = np.array(nereids.live_fractions(cut, edges, shutters), dtype=float)
        live[:, inside] = _first_hit_live(cut[:, inside], live[:, inside], _bin_triggers(edges, shutters))
        # Σ C / Σ (C / (L q/λ)) is the region's counts over its arrivals.
        return cut[:, inside].sum(axis=1), np.asarray(nereids.region_live(cut, live, cells), dtype=float)

    sample_sum, sample_live = pooled(pair.sample_counts, pair.sample_shutters)
    open_sum, open_live = pooled(pair.open_counts, pair.open_shutters)
    return Pooled(
        time_edges_us=pair.time_edges_us,
        open_counts=open_sum,
        sample_counts=sample_sum,
        charge_ratio=pair.charge_ratio,
        pixels=float(len(cells)),
        open_live=open_live,
        sample_live=sample_live,
        chunks=pair.chunks,
    )
