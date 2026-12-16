import operator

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
    n = len(xs)
    plain = np.asarray(xs)
    for write in (lambda x: np.clip(x, 1, 2, x), lambda x: np.cumsum(plain, 0, None, x),
                  lambda x: np.around(plain, 0, x), lambda x: np.take(plain, np.arange(n)[::-1], None, x),
                  lambda x: np.mean(np.ones((2, n)), 0, None, x),
                  lambda x: np.nan_to_num(x, copy=False), lambda x: np.nan_to_num(x, False)):
        data = xs.copy()
        write(data[:])
        assert data.provenance is None
    for compare in (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge):
        np.testing.assert_array_equal(compare(xs.flat, plain[0]), compare(plain.flat, plain[0]))
    gather = [2] * n
    for selected in (xs[gather], xs.flat[gather], xs.take(gather), xs[np.ones(n, bool)],
                     xs.compress(np.ones(n, bool)), np.take(xs, gather)):
        assert type(selected) is np.ndarray
    for write in (lambda out: xs.take(gather, None, out), lambda out: xs.take(gather, out=out)):
        destination = xs.copy()
        write(destination)
        assert destination.provenance is None
        np.testing.assert_array_equal(destination, np.full(n, xs[2]))
    assert xs[::-1].provenance == xs.provenance
    for read in (np.nan_to_num, np.cumsum, lambda x: np.clip(x, 1, 2)):
        read(xs)
        assert xs.provenance is not None
    fresh[1:].flat[0] = 0
    assert fresh.provenance is None
    for derived in (xs.argsort(), xs.argpartition(1), xs.argmax(keepdims=True),
                    xs.argmin(keepdims=True), xs.byteswap(), xs.view(np.int64),
                    xs.astype(int), xs.imag, xs.getfield(np.int32), xs.repeat(1), xs.repeat(2)):
        assert type(derived) is np.ndarray
    assert xs.provenance is not None
