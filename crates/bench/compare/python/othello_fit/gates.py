"""Untimed next-batch probes on two recorded student trajectories."""

from . import objective, student


def prepare(path):
    import jax
    from training_record import load

    if jax.devices()[0].platform != "gpu":
        raise ValueError("student gate audit requires a GPU")
    import othello_net

    data = load(path)
    prepared, _, _ = student.prepare(othello_net, data)
    return probe(prepared, data)


def probe(prepared, data):
    """Use t completed updates as the zero-based index of the next examples."""
    import burn_net
    import jax
    from audits.activation import build

    source = data["source"]
    steps = student._check_batches(prepared, source)

    def loss(params, examples, relu):
        return objective(params, None, examples, source, combine=True, activation=relu)

    assess = build(loss)
    layout = {key: data[key] for key in ("width", "blocks")}

    def check(work, step, left, right):
        if (
            any(work[k] != v for k, v in layout.items())
            or work["steps"] != steps
            or work["batch"] != prepared[0].shape[1]
            or work["augmentation"] != data.get("augmentation")
            or work["separate_values"] != (source != "roots")
            or not 0 < step < steps
        ):
            raise ValueError("inconsistent student audit inputs")
        a = burn_net.host_parameters(dict(layout, weights=left))
        b = burn_net.host_parameters(dict(layout, weights=right))
        batch = jax.tree.map(lambda x: x[step], prepared)
        return {"update": step + 1, **assess(a, b, batch)}

    return check
