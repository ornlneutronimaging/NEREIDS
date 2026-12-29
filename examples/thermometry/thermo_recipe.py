"""Read a tantalum heating series from paired count images, reference first."""
import csv
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import nereids as nr
import numpy as np
from nereids import analysis
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.optimize import brentq, newton

# Endo et al., Nucl. Sci. Eng. 198 (2024) 786, Table V. E (eV), J, Γγ and gΓn (meV).
WIDTHS = [
    (-44, 4, 55, 171), (-11.7, 3, 55, 5.22), (4.2769, 4, 49.1, 2.075),
    (10.329, 3, 51.7, 2.202), (13.832, 4, 51.6, .533), (20.293, 3, 55.5, .456),
    (22.717, 3, 59.6, .0933), (23.934, 4, 54.3, 3.21), (30.026, 3, 61.7, .152),
    (34.196, 4, 60., .087), (35.135, 3, 53.4, 7.27), (35.905, 4, 54.8, 8.89),
    (39.117, 4, 47., 27.3), (49.113, 3, 46.7, .531), (63.094, 4, 50., 2.90),
]


@contextmanager
def file_errors(path, advice=""):
    """Identify the input file and include any advice for correcting it."""
    try:
        yield
    except Exception as exc:
        raise ValueError(f"{path}: {exc}{advice}") from None


def tantalum(path):
    """Replace only the width fields in a temporary copy of JENDL-5 Ta-181."""

    def number(field):
        return float(re.sub(r"(?<=\d)([+-])", r"e\1", field))

    def field(value):
        mantissa, exponent = f"{value: .6e}".split("e")
        return f"{mantissa}{int(exponent):+d}"

    rows = Path(path).read_text().splitlines(keepends=True)
    if not any("JENDL-5" in row and "7328" in row for row in rows[:20]):
        raise ValueError("Supply the JENDL-5 Ta-181 neutron evaluation.")
    # The resolved s-wave list follows five MF 2, MT 151 headers in this evaluation.
    levels = [i for i, row in enumerate(rows) if row[66:75] == "7328 2151"][5:505]
    for energy, spin, capture, weighted in WIDTHS:
        i, = [i for i in levels if abs(number(rows[i][:11]) - energy) < .05]
        row = rows[i]
        if number(row[11:22]) != spin or number(row[55:66]) != 0:
            raise ValueError(f"Unexpected resonance at {energy} eV.")
        neutron, gamma = .001 * weighted * 16 / (2 * spin + 1), .001 * capture
        rows[i] = row[:22] + field(neutron + gamma) + field(neutron) + field(gamma) + row[55:]
    with TemporaryDirectory() as folder:
        copy = Path(folder) / "Ta.endf"
        copy.write_text("".join(rows))
        return nr.load_endf_file(str(copy))


def blocks(image):
    return image.reshape(*image.shape[:-2], 64, 8, 64, 8).sum((-3, -1))


def backgrounds(paths):
    """Estimate one uniform component, then omit eight spatial and eight time blocks in turn."""
    y, x = np.indices((64, 64))
    side = np.select([8*y+4 < 20, 8*y+4 > 488, 8*x+4 > 488], [0, 1, 2], 3)
    order = sum((((x >> i) & 1) + 2*((y >> i) & 1))*4**i for i in range(6))
    groups, spectra, total = [], [], np.zeros_like(x)
    delays = np.arange(7) * .2
    for path in paths:
        with file_errors(path), np.load(path) as data:
            edges, c = data["edges_us"], float(data["exposure_ratio"])
            foil, empty = data["foil"], data["empty"]
            if foil.shape != (512, 512) or empty.shape != foil.shape or foil.dtype != bool or empty.dtype != bool:
                raise ValueError("Supply two 512 by 512 boolean masks.")
            if (foil & empty).any() or not foil.any():
                raise ValueError("The foil mask must contain pixels and exclude the empty area.")
            sample, beam = data["sample"], data["open"]
            if sample.shape != beam.shape or sample.shape != (len(edges)-1, 512, 512):
                raise ValueError("Expected time-first 512 by 512 count images and one more edge than bins.")
            s, o = (a[:, foil].sum(1, dtype=float) for a in (sample, beam))
            empty = blocks(empty) == 64
            t = (edges[1:] + edges[:-1]) / 2
            energy = (nr.energy_to_tof(1., 24.95) / (t - 1.01))**2
            if energy.max() < 50 or energy.min() > 10 or c <= 0 or not np.all(np.diff(edges) > 0):
                raise ValueError("Supply increasing edges with bin centres covering 9.6–51 eV and a positive exposure ratio.")
            k = (energy > 9.6) & (energy < 51)
            S, O = blocks(sample[k]).astype(float), blocks(beam[k])*c
            del sample, beam
            dist = 8 * distance_transform_edt(empty)
            usable = (dist >= 9) & (dist < 90)
            if usable.sum() < 8:
                raise ValueError("Too little empty area away from the metal.")
            total += usable
            w = O.sum(0) / O.sum(0).mean()
            ratio = gaussian_filter1d(S, 1, axis=0) / np.maximum(1, gaussian_filter1d(O, 1, axis=0))
            u, v = S[:, empty].sum(1), O[:, empty].sum(1)
            valid = (u > 0) & (v > 0)
            if not valid.any():
                raise ValueError("No paired counts in the empty area.")
            ratio[:, empty] = np.mean(u[valid] / v[valid])
            source = (ratio*w).mean((1, 2))
            direct = (ratio[:, ~empty] @ w[~empty] + w[empty].sum()) / w.size
            for _ in range(3):
                source = direct - .1*source*(~empty).mean()
            shapes = np.stack([np.interp(t[k] - d*np.sqrt(20/energy[k]), t[k], source) for d in delays], 1)
            i, j = np.flatnonzero((t >= nr.energy_to_tof(50., 25.)) & (t <= nr.energy_to_tof(10., 25.)))[[0, -1]]
            if s[i:j+1].sum() > c * o[i:j+1].sum():
                raise ValueError("sample and open may be swapped, or the exposure ratio inverted")
            foil_blocks = blocks(foil) >= 58
            if not foil_blocks.any():
                raise ValueError("Cover at least 58 pixels of one 8 by 8 block with the foil mask.")
            window = (t[k] >= t[i]) & (t[k] <= t[j])
            spectra.append((s[i:j+1], o[i:j+1], edges[i:j+2], c, shapes[window], w[foil_blocks].mean()))
            for zone in range(4):
                for lo, hi in [(9, 17), (17, 25), (25, 90)]:
                    mask = (side == zone) & (dist >= lo) & (dist < hi)
                    if mask.sum() >= 3:
                        groups.append((S[:, mask], O[:, mask], order[mask], w[mask], shapes-1))
    if not groups or np.unique(np.concatenate([group[2] for group in groups])).size < 8:
        raise ValueError(f"{paths}: Too little empty area for eight spatial blocks.")
    hist = np.bincount(order.ravel(), weights=total.ravel())
    area = ((hist.cumsum() - hist/2)*8/hist.sum()).astype(int)
    for j in range(17):
        h, g = np.zeros((2, len(delays)))
        for S, O, ids, weight, signal in groups:
            keep = area[ids] != j-1 if 1 <= j <= 8 else np.ones(len(ids), bool)
            u, v = S[:, keep].sum(1), O[:, keep].sum(1)
            valid = (u > 0) & (v > 0) & (np.arange(len(u))*8//len(u) != j-9)
            if keep.sum() < 3 or valid.sum() < 3:
                continue
            u, v = np.where(valid, (u, v), 1.)
            ratio = u/v
            weights = valid / (ratio**2 * (1/u + 1/v))
            # Remove each group's level and slope from data and templates so local trends cannot mimic the return.
            basis = np.c_[np.ones(len(u)), np.linspace(-1, 1, len(u))]
            project = np.linalg.solve((basis.T*weights) @ basis, basis.T*weights)
            trend = project @ ratio
            X = (signal - basis @ (project @ signal))*trend[0]/weight[keep].mean()
            h += weights @ (X*X)
            g += (weights*(ratio - basis @ trend)) @ X
        if not np.all(h > 0):
            raise ValueError(f"{paths}: Too little empty area to estimate the detector background.")
        i = np.argmax(np.maximum(g, 0)**2/h)
        b = max(g[i], 0)/h[i]
        yield [(s, o, e, c, o*b/w, c*o*.985*b*shape[:, i]/w) for s, o, e, c, shape, w in spectra]


def read(ta, reference, pairs, paths=None):
    """Calibrate at known sample temperature and hold the instrument for each reading."""
    theta = np.sqrt(5*2.24e-4/3) / 8.617333262e-5
    lines = [(e, .001*(gg + 16*gn/(2*j+1)), ta.awr) for e, j, gg, gn in WIDTHS if 10 < e < 50]

    def sample(effective):
        return analysis.sample_temperature(effective, theta, lines).sample_k

    free, fixed, pixel = analysis.Param.free, analysis.Param.fixed, analysis.Selection.pixel(0, 0)

    def fit(pair, density, cal=None, reading=False):
        s, o, edges, c, bo, bs = pair
        ds = analysis.Dataset.counts(s, o, edges, exposure_ratio=c, t0_us=cal.t0_us if cal else 1.01,
                                     flight_path_m=cal.flight_path_m if cal else 25.)
        items = [(ta, density)]
        cfg = (analysis.defaults.fit if cal else analysis.defaults.calibration)(ds, items)
        cfg.spectrum.groups[0].density = free(density)
        cfg.spectrum.normalization = [free(.96 if cal else 1., .01, 2.), fixed(0.), fixed(0.)]
        cfg.background_shapes, cfg.background_scales = [bo, bs], [fixed(1.)]*2
        cfg.background = [free(.04, 0., 1.), free(0.)] + [fixed(0.)]*3
        if cal is None:
            cfg.reference.temperature_k = known
            cfg.time_zero_us, cfg.flight_path_m = free(1.01, -5., 5.), free(25., 24., 26.)
            # Match the variance of a triangular proton pulse with 0.35 µs FWHM.
            pulse = [free(.55, .01, 3.), fixed(0.), free(.28, 1e-8, None), free(.15, 0., 1.),
                     fixed(.35/np.sqrt(6)), fixed(0.)]
            cfg.instrument = {"Moderator": dict(energy_bounds=[5., 300.], grid_shape=[32, 129], shape=pulse)}
            return analysis.calibrate(ds, pixel, items, cfg).calibration
        cfg.spectrum.temperature = free(500., 1., 2500.) if reading else fixed(known)
        result = analysis.fit(ds, pixel, items, cfg, calibration=cal)
        estimates = {x.name: x for x in result.estimates}
        if not reading:
            return estimates["density of Ta-181"].value
        temp = estimates["temperature"]
        error = temp.standard_error * np.sqrt(max(1., result.statistic/result.degrees_of_freedom))
        return sample(temp.value), (sample(temp.value + error) - sample(temp.value - error))/2

    def gap(d):
        # Calibration takes a reference density. Require the known-temperature fit to return it.
        return fit(pairs[0], d, fit(pairs[0], d)) - d

    paths = paths if paths is not None else range(len(pairs))
    advice = "\nCheck that the first file is the reference, its temperature is in kelvin and the exposure ratio is sample over open."
    with file_errors(paths[0], advice):
        known = brentq(lambda t: sample(t) - reference, reference, reference + theta)
        density = newton(gap, .000704, x1=.000704*1.002, tol=1e-9, maxiter=15)
        instrument = fit(pairs[0], density)
    rows = np.empty((len(pairs), 2))
    for i, pair in enumerate(pairs):
        with file_errors(paths[i]):
            rows[i] = fit(pair, .000704, instrument, True)
    return rows


def correct(reference, results, paths=None):
    """Subtract the reference offset and combine count and background errors."""
    readings, errors = results[0].T
    offset = readings[0] - reference
    print(f"The uncorrected reference reading minus its known temperature is {offset:+.2f} K.", file=sys.stderr)
    if abs(offset) > 15:
        print("Warning: reference discrepancy exceeds 15 K. Check the reference temperature and foil mask.", file=sys.stderr)
    differences = results[1:, :, 0] - results[1:, :1, 0]
    spread = np.sqrt(7 * np.var(differences.reshape(2, 8, -1), axis=1).sum(0))
    if not np.all(spread <= 5):
        raise ValueError(f"{paths[np.argmax(spread)] if paths else 'Series'}: Background uncertainty exceeds 5 K. Supply more empty area.")
    uncertainty = np.sqrt(errors**2 + errors[0]**2 + spread**2)
    uncertainty[0] = 0.  # The reference reading cancels itself exactly.
    return readings - offset, uncertainty


def temperatures(ta, reference, paths):
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda pairs: read(ta, reference, pairs, paths), backgrounds(paths)))
    return zip(paths, *correct(reference, np.array(results), paths))


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit("Usage: thermo_recipe.py Ta-181.endf reference_K reference.npz [sample.npz ...]")
    endf, temperature, *runs = sys.argv[1:]
    with file_errors(endf):
        ta = tantalum(endf)
    table = temperatures(ta, float(temperature), runs)
    writer = csv.writer(sys.stdout)
    writer.writerow(["run", "sample_K", "fit_error_K"])
    writer.writerows(table)
