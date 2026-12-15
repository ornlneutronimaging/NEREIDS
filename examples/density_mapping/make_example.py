"""Write two synthetic iron measurements and an open beam in NeXus histogram layout."""

from pathlib import Path

import numpy as np


def iron_transmission(densities):
    edges = np.linspace(98., 106., 33)
    nodes, weights = np.polynomial.legendre.leggauss(32)
    width = np.diff(edges)
    time = (edges[1:, None] + edges[:-1, None] + width[:, None] * nodes) / 2
    beta = 1e7 / 299_792_458 / time
    energy = 939565420.5203887 * np.expm1(-.5 * np.log1p(-beta**2))
    k2 = 2 * 939565420.52 * (55 / 56)**2 * energy / 197326980.4**2
    neutron = .15 * np.sqrt(energy / 50.)
    total = neutron + .8
    xs = np.pi / (100 * k2) * neutron * total / ((energy - 50.)**2 + (total / 2)**2)
    return edges, np.column_stack([np.exp(-density * xs) @ weights / 2 for density in densities])


def write_acquisitions(folder):
    import h5py

    for name, densities in [("beam", [0., 0.]), ("reference", [.00015, .00015]),
                            ("sample", [.00010, .00020])]:
        edges, transmission = iron_transmission(densities)
        columns = np.rint(1e6 * np.diff(edges) * transmission.T)
        with h5py.File(Path(folder) / f"{name}.h5", "w") as file:
            group = file.create_group("entry/histogram")
            group.attrs["flight_path_m"] = 10.
            group["counts"] = np.array(columns, dtype=np.uint32)[None, None, :, :]
            group["time_of_flight"] = edges
            group["time_of_flight"].attrs["units"] = "us"


if __name__ == "__main__":
    write_acquisitions(Path.cwd())
