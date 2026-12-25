"""Read detector TIFF arrays and their acquisition provenance."""

from pathlib import Path
from warnings import warn

from .nereids import _read_tiff


def _warnings(info):
    if info["chunks_summed"]:
        ids = ", ".join(map(str, info["chunk_ids"]))
        warn(f"summed {info['n_chunks']} DAQ chunks ({ids}) element-wise into one stack", stacklevel=3)
    if info["n_unrecognized_files"]:
        examples = ", ".join(info["unrecognized_examples"])
        warn(f"{info['n_unrecognized_files']} file(s) did not match the chunk naming pattern ({examples}); "
             "frames loaded in numeric acquisition order", stacklevel=3)
    if info["chunk_inconsistent"]:
        warn("DAQ chunks are internally inconsistent; loaded in numeric acquisition order", stacklevel=3)
    if info["n_clipped_pixels"]:
        warn(f"{info['n_clipped_pixels']} negative pixel(s) clipped to 0.0", stacklevel=3)


def load_tiff_stack(path, pixel_policy="reject"):
    """Load a multi-frame TIFF file in (frame, row, column) order.

    Each frame becomes a float64 slice. A warning reports the number of clipped pixels.

    Parameters
    ----------
    path : str
        TIFF file.
    pixel_policy : str
        "reject" disallows negative and nonfinite values. "clip" clamps negatives and rejects NaN. "allow" preserves input values.

    Returns
    -------
    numpy.ndarray
        A float64 cube.

    Raises
    ------
    FileNotFoundError
        The file does not exist.

    ValueError
        The policy or pixel values are invalid.

    OSError
        Opening or decoding the file failed.
    """
    if Path(path).is_dir():
        raise IsADirectoryError(path)
    cube, info = _read_tiff(path, None, True, pixel_policy)
    _warnings(info)
    return cube


def load_tiff_folder(folder, pattern=None, sum_chunks=True, pixel_policy="reject", *, return_info=False):
    """Load single-frame TIFFs in detector frame order.

    Multiple files need a common prefix and numeric frame indices. Chunk and frame indices sort numerically. Warnings report summed chunks, inconsistent chunk contents and clipped pixels.

    Parameters
    ----------
    folder : str
        Directory of TIFF files.
    pattern : str, optional
        Case-insensitive filename glob supporting * and ?.
    sum_chunks : bool
        Sum corresponding frames across chunks. False retains individual frames, including inconsistent chunk layouts.
    pixel_policy : str
        "reject" disallows negative and nonfinite values. "clip" clamps negatives and rejects NaN. "allow" preserves input values.
    return_info : bool
        Include frame ordering, chunk completeness and clipped-pixel counts.

    Returns
    -------
    numpy.ndarray or tuple
        Float64 (frame, row, column) cube, paired with a provenance dictionary when requested.

    Raises
    ------
    FileNotFoundError
        The folder does not exist or no TIFF files match.

    NotADirectoryError
        The path exists and is a file.

    ValueError
        Filenames are ambiguous, frame dimensions, pixel policy or values are invalid, or the requested chunk sum has inconsistent frames.

    OSError
        Reading or decoding a frame failed.
    """
    path = Path(folder)
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(folder)
    cube, info = _read_tiff(folder, pattern, sum_chunks, pixel_policy)
    _warnings(info)
    return (cube, info) if return_info else cube
