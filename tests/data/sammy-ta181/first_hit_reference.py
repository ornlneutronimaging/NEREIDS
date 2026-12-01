"""Frozen multinomial counts for a first-hit thermometry regression.

Reproduces condition 7, trial 0 of the independent 32-trial bias confirmation.
Uses the independent lattice count fixture, not the production forward model.
Run with NumPy 2.5.5. Outputs integer counts and their acquisition metadata.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
source = HERE / 'lattice_chain_reference.json'
fixture = json.loads(source.read_text())
seed = [20261217, 7, 0]
rng = np.random.default_rng(np.random.SeedSequence(seed))
density = fixture['density_per_barn']
measured = float(rng.normal(density, 0.001*density))
arrivals = [10*np.array(fixture['open']),
            10*np.array(fixture['runs'][1]['levels'][1]['sample'])]
triggers = 5_000_000_000
shutter_bins = 20
raw = []
for means in arrivals:
    counts = []
    for lo in range(0, len(means), shutter_bins):
        rates = means[lo:lo+shutter_bins]/triggers
        survival = np.exp(-np.r_[0.0, np.cumsum(rates[:-1])])
        probabilities = np.r_[survival*(-np.expm1(-rates)), np.exp(-rates.sum())]
        assert abs(probabilities.sum()-1) < 1e-14
        counts.extend(rng.multinomial(triggers, probabilities)[:-1].tolist())
    raw.append(counts)
result = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              numpy_version=np.__version__, seed=seed, triggers=triggers,
              shutter_bins=shutter_bins, density_measurement=measured,
              open=raw[0], sample=raw[1])
(HERE/'first_hit_reference.json').write_text(json.dumps(result, indent=2)+'\n')
