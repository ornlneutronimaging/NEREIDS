import copy
import operator
import pickle

import numpy as np
import pytest


def check_writes(xs):
    record = xs.provenance
    assert record is not None and xs.shape == (3,)
    raw = np.asarray(xs)
    for compare in (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge):
        np.testing.assert_array_equal(compare(xs.flat, raw[0]), compare(raw.flat, raw[0]))
    for read in (np.allclose, np.dot):
        with pytest.raises(ValueError):
            read(np.zeros(2), xs)
        assert xs.provenance == record
    for selected in (xs[:2], xs[[2, 2, 2]], xs.take([2, 2, 2]), xs.flat[[2, 2, 2]],
                     xs.reshape(1, 3), xs.view(np.int64), xs.astype(int), xs.repeat(2)):
        assert getattr(selected, "provenance", None) is None
    for write in (lambda x: x.__iadd__(1), lambda x: x.fill(0), lambda x: x.sort(),
                  lambda x: x.partition(1), lambda x: x.put(0, 0), lambda x: x.setfield(0, x.dtype),
                  lambda x: x.byteswap(inplace=True), lambda x: setattr(x, "real", 0),
                  lambda x: x.flat.__setitem__(0, 0), lambda x: np.asarray(x).fill(0),
                  lambda x: np.put_along_axis(x, np.array([0]), 0, axis=0),
                  lambda x: np.subtract(raw, raw, out=x), lambda x: np.cumsum(raw, out=x),
                  lambda x: np.concatenate((raw[:1], raw[:1], raw[:1]), 0, x),
                  lambda x: np.nan_to_num(x, copy=False)):
        data = xs.copy()
        view = data[:]
        write(view)
        intact = data.tobytes() == raw.tobytes()
        assert data.provenance == view.provenance == (record if intact else None)
        data[:] = raw
        assert data.provenance == record
    for write in (lambda x: x.put([0, 9], 0), lambda x: x.flat.__setitem__([0, 9], 0),
                  lambda x: x.__setitem__(slice(None), [0, "bad", 1])):
        data = xs.copy()
        with pytest.raises((IndexError, ValueError)):
            write(data)
        assert data[0] == 0 and data.provenance is None
    check_copies(xs)


def check_copies(xs):
    original = xs.provenance
    data = xs.copy()
    data.resize((1, 3), refcheck=False)
    assert data.provenance is None
    data.resize((3,), refcheck=False)
    assert data.provenance == original
    data[0] = 0
    for saved in (data.copy(), copy.copy(data), copy.deepcopy(data), pickle.loads(pickle.dumps(data))):
        assert saved.provenance is None
        saved[:] = xs
        assert saved.provenance == original
    assert xs.provenance == original
