import numpy as np
import pytest

import nereids as nr


def check_transmission_restart(edges, sample, beam, isotopes):
    y = sample / beam
    data = None, y, np.sqrt(y * (1 + y) / beam), isotopes
    fixed = dict(bin_edges_us=edges, temperature_k=0., family="gaussian", normalization=[1., 0., 0.])
    cal, stats = nr.calibrate_transmission(*data, **fixed, t0_us=(0., -4., 4.), flight_path_m=(16., 15., 17.),
                                           shape=[(.7, 0., 4.), 0., (1.8, 0., 10.)])
    t0, path, width, decay = cal.as_dict()["values"]
    with pytest.raises(nr.TransmissionDidNotConverge) as replay:
        nr.calibrate_transmission(*data, **fixed, t0_us=(t0, -4., 4.), flight_path_m=(path, 15., 17.),
                                  shape=[width, 0., decay], progress=lambda *_: True)
    assert stats["max_pre_origin_fraction"] == 0. and replay.value.statistic == stats["chi_square"]
