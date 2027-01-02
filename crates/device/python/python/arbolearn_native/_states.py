"""Freeze a state layout once and pass exact bytes through the Rust search."""


def _check(array, cache):
    import numpy as np

    if array.dtype.kind not in "biuf":
        raise TypeError("expected a Boolean or real numeric state")
    if not array.ndim or not array.size:
        raise ValueError("expected a nonempty state with a batch dimension")
    # An 80-bit float can retain unspecified padding even after a copy.
    if (
        cache
        and array.dtype.kind == "f"
        and array.itemsize > 10
        and np.finfo(array.dtype).nmant == 63
    ):
        raise TypeError("use cache=False for padded extended-precision states")


def _leaf(data, dtype, shape):
    import numpy as np

    a = np.asarray(data)
    if a.dtype != dtype:
        raise TypeError("state dtype changed during the search")
    if a.shape != shape:
        raise ValueError(f"expected state shape {shape}")
    return a


def _states(sample, cache, structured):
    import numpy as np

    if not isinstance(structured, bool):
        raise TypeError("expected a boolean structured flag")
    if structured:
        return _records(sample, cache)
    state = np.asarray(sample)
    _check(state, cache)
    n, *tail = state.shape
    dtype = state.dtype

    def pack(data, count):
        return _leaf(data, dtype, (count, *tail)).tobytes()

    def unpack(raw, count):
        return np.frombuffer(raw, dtype=dtype).reshape(count, *tail)

    return n, state.nbytes // n, pack, unpack


def _records(sample, cache):
    import numpy as np

    fields = []
    n = None

    def layout(node):
        nonlocal n
        kind = type(node)
        named = isinstance(node, tuple) and hasattr(kind, "_fields")
        if kind in (dict, list, tuple) or named:
            keys = tuple(node) if kind is dict else range(len(node))
            children = [layout(node[k]) for k in keys]

            def write(dst, data):
                if type(data) is not kind or len(data) != len(keys):
                    raise TypeError("state structure changed during the search")
                for key, (put, _) in zip(keys, children, strict=True):
                    if kind is dict and key not in data:
                        raise TypeError("state keys changed during the search")
                    put(dst, data[key])

            def read(src):
                values = [get(src) for _, get in children]
                if kind is dict:
                    return dict(zip(keys, values, strict=True))
                return kind(*values) if named else kind(values)

            return write, read

        if node is None:

            def absent(_, value):
                if value is not None:
                    raise TypeError("state structure changed during the search")

            return absent, lambda _: None

        a = np.asarray(node)
        _check(a, cache)
        if n is None:
            n = len(a)
        if len(a) != n:
            raise ValueError("state arrays must share their batch dimension")
        name = str(len(fields))
        fields.append((name, a.dtype, a.shape[1:]))

        def write(dst, data):
            if isinstance(data, (dict, list, tuple)):
                raise TypeError("state structure changed during the search")
            view = dst[name]
            view[...] = _leaf(data, view.dtype, view.shape)

        return write, lambda src: src[name]

    write, read = layout(sample)
    if n is None:
        raise ValueError("expected at least one array in the state")
    # Each state key contains every leaf in initial key order. No alignment gaps, scalar conversion, or stride bytes participate in caching.
    record = np.dtype(fields, align=False)

    def pack(data, count):
        dst = np.empty(count, dtype=record)
        write(dst, data)
        return dst.tobytes()

    def unpack(raw, count):
        return read(np.frombuffer(raw, dtype=record, count=count))

    return n, record.itemsize, pack, unpack
