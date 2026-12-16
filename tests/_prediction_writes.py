import numpy as np


def check_writes(xs):
    fresh = xs.copy()
    assert fresh.provenance is not None
    for write in (lambda x: x.fill(0), lambda x: x.sort(), lambda x: x.partition(1),
                  lambda x: x.put(0, 0), lambda x: x.setfield(0, x.dtype),
                  lambda x: x.byteswap(inplace=True),
                  lambda x: np.put_along_axis(x, np.array([0]), 0, axis=0)):
        data = xs.copy()
        view = data[:]
        write(view)
        assert view.provenance is data.provenance is None
    fresh[1:].flat[0] = 0
    assert fresh.provenance is None
    for derived in (xs.argsort(), xs.argpartition(1), xs.argmax(keepdims=True),
                    xs.argmin(keepdims=True), xs.byteswap(), xs.view(np.int64)):
        assert type(derived) is np.ndarray
    assert xs.provenance is not None
