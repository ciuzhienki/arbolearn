"""Host result contracts for isolated Rust and optional JAX comparisons."""

from typing import NamedTuple

from _regression.native import active_package


class Tree(NamedTuple):
    rule: str
    features: int
    actions: int
    candidates: int = 16
    reference: str = "indexed"


class Case(NamedTuple):
    operation: str
    rows: int
    width: int  # slots, lanes or search visits per root
    ready: bool = False
    scan_order: str | None = None
    workers: int = 1
    tree: Tree | None = None

    def metadata(self):
        # Keep archived workload identities stable for existing cases.
        fields = self._asdict()
        if self.tree is None:
            del fields["tree"]
        else:
            fields["tree"] = self.tree._asdict()
        return fields

    @property
    def is_affine(self):
        return self.operation in {
            "affine",
            "affine-ordered",
            "affine-shuffled",
            "affine-random",
        }

    @property
    def units(self):
        if self.is_affine:
            return "visits", self.rows * self.width
        if self.operation in {"gae", "vtrace", "tree-backup", "retrace"}:
            return "steps", self.rows * self.width
        return "roots", self.rows

    def build(self, engine, cuda, seed, *, metadata=None):
        if self.is_affine:
            return affine_call(self, engine, cuda, seed, metadata=metadata)
        if self.operation in {"gae", "vtrace"}:
            return trace_call(self, engine, cuda, seed)
        if self.operation in {"tree-backup", "retrace"}:
            return action_call(self, engine, cuda, seed)
        return root_call(self, engine, cuda, seed)


# Cross distinct regimes without choosing an implementation by the shape.
CASES = {
    "one": Case("dqn", 1, 3),
    "double": Case("double", 19, 7),
    "double-batch": Case("double", 4096, 64),
    "masked": Case("policy", 311, 37),
    "batch": Case("policy", 4096, 64),
    "resident": Case("policy", 4096, 64, True),
    "tree-backup": Case("tree-backup", 129, 1),
    "retrace": Case("retrace", 91, 11),
    "actions": Case("retrace", 256, 256, True),
    "trajectory": Case("gae", 127, 1),
    "segments": Case("vtrace", 57, 13),
    "rollouts": Case("vtrace", 256, 256),
    "scan": Case("vtrace", 256, 256, True),
    "single-tree": Case("affine", 1, 16, True),
    "forest": Case("affine", 65, 32, True),
    "parallel": Case("affine", 1024, 32, True),
}


# Opt in to paired row orders without changing the default gate or its
# correction for multiple comparisons. Both orders use identical roots.
PANEL_CASES = {
    f"{order}-{rows}": Case(f"affine-{order}", rows, visits, True)
    for rows, visits in ((65, 17), (257, 31), (1023, 45))
    for order in ("ordered", "shuffled")
}
# Cross the same model, roots and budget with every interior decision rule.
# Include irregular state and action widths and a long search on a small head.
TREE_CASES = {
    f"{rule}-{name}": Case(
        operation, rows, visits, True, tree=Tree(rule, features, actions)
    )
    for rule in ("tracking", "uct", "puct")
    for name, operation, rows, visits, features, actions in (
        ("binary", "affine-shuffled", 65, 32, 2, 2),
        ("multi", "affine-random", 255, 64, 5, 5),
        ("wide", "affine-random", 131, 32, 11, 17),
    )
}
# Without halving the same rule also controls the root. Compare each
# reference separately so a faster variant cannot hide a parity failure.
ROOT_CASES = {
    f"root-{name}": case._replace(tree=case.tree._replace(candidates=0))
    for name, case in TREE_CASES.items()
}
ALTERNATIVE_CASES = {
    f"{name}-{reference}": case._replace(tree=case.tree._replace(reference=reference))
    for name, case in (TREE_CASES | ROOT_CASES).items()
    for reference in ["packed" if case.operation == "affine-random" else "formula"]
}
ALL_CASES = CASES | PANEL_CASES | TREE_CASES | ROOT_CASES | ALTERNATIVE_CASES


def workloads(names, *, native_only, scan_order, workers=1):
    """Run both JAX orders independently, with the same Rust contract each time."""
    orders = ("serial", "parallel") if scan_order == "both" else (scan_order,)
    for name in names:
        case = ALL_CASES[name]._replace(workers=workers)
        if native_only or case.units[0] != "steps":
            yield name, case
        else:
            for order in orders:
                yield f"{name}-{order}", case._replace(scan_order=order)


def root_call(case, engine, cuda, seed):
    from _targets.oracle import root_inputs, target

    values = case.operation != "policy"
    host = root_inputs(case.rows, case.width, case.operation != "dqn", seed=seed)
    q, mask, _, critic = host
    # The visit column is not part of either input contract for these rules.
    columns = (q, mask, None, critic)
    if engine == "rust":
        native = active_package()
        options = {"argmax": True} if values else {"temperature": 0.25}
        options["workers"] = case.workers
        if case.ready:
            batch = native.RootBatch(q, critic=critic, eligible=mask, cuda=cuda)
            method = batch.values if values else batch.targets
            return lambda: method(arrays=True, **options)
        method = native.root_values if values else native.root_targets
        return lambda: method(
            q, eligible=mask, critic=critic, cuda=cuda, arrays=True, **options
        )
    rule = "argmax" if values else "boltzmann"
    compute = target(rule, values_only=values, native_only=engine == "numpy")
    if engine == "numpy":
        return lambda: compute(*columns)
    return jax_call(compute, columns, case.ready)


def jax_call(compute, columns, ready):
    import jax

    if ready:
        columns = jax.block_until_ready(jax.device_put(columns))
    return lambda: jax.device_get(compute(*columns))


def trace_call(case, engine, cuda, seed):
    from _traces.oracle import DECAY, GAMMA, state_inputs, state_returns

    on_policy = case.operation == "gae"
    data = state_inputs(case.rows, case.width, continuous=False, seed=seed)
    *base, target, behavior, cuts = data
    if engine == "numpy":
        policy = behavior if on_policy else target
        return lambda: state_returns(*base, policy, behavior, cuts, centered=on_policy)
    weights = {} if on_policy else {"target": target, "behavior": behavior}
    if engine == "rust":
        native = active_package()
        if not case.ready:
            vtrace = native.vtrace
            return lambda: vtrace(
                *base,
                **weights,
                cuts=cuts,
                cuda=cuda,
                advantages=on_policy,
                workers=case.workers,
                gamma=GAMMA,
                trace_decay=DECAY,
                arrays=True,
            )
        if on_policy:
            batch = native.AdvantageBatch(*base, gamma=GAMMA, cuts=cuts, cuda=cuda)
            return lambda: batch.run(trace_decay=DECAY, arrays=True)
        batch = native.TraceBatch.vtrace(*base, cuts=cuts, cuda=cuda, **weights)
        return lambda: batch.run(gamma=GAMMA, trace_decay=DECAY, arrays=True)
    from _traces.jax_reference import state_plan, state_scan

    columns = (*base, weights.get("target"), weights.get("behavior"), cuts)
    options = {
        "on_policy": on_policy,
        "advantages": on_policy,
        "parallel": case.scan_order == "parallel",
    }
    if case.ready:
        return state_plan(columns, **options)
    return jax_call(state_scan(**options), columns, False)


def action_call(case, engine, cuda, seed):
    import numpy as np
    from _traces.oracle import DECAY, GAMMA, action_returns, state_inputs

    r, d, _, v, target, behavior, cuts = state_inputs(
        case.rows, case.width, False, seed=seed
    )
    target[cuts] = 0
    q = np.random.default_rng(seed + 1).normal(size=target[:-1].shape)
    data = (r, d, v, q, target[:-1])
    retrace = case.operation == "retrace"
    mu = behavior[:-1] if retrace else None
    if engine == "numpy":
        return lambda: action_returns(*data, mu)
    if engine == "rust":
        native = active_package()
        if case.ready:
            batch = native.TraceBatch(*data, behavior=mu, cuda=cuda)
            return lambda: batch.run(gamma=GAMMA, trace_decay=DECAY, arrays=True)
        off_policy_returns = native.off_policy_returns
        return lambda: off_policy_returns(
            *data, behavior=mu, cuda=cuda, gamma=GAMMA, trace_decay=DECAY, arrays=True
        )
    from _traces.jax_reference import action_call as jax_action

    return jax_action(
        (*data, mu), retrace, ready=case.ready, parallel=case.scan_order == "parallel"
    )


def affine_call(case, engine, cuda, seed, *, metadata=None):
    import affine
    from _timing import rust_call

    tree = case.tree or Tree("tracking", 2, 2)
    # Spell out shared defaults. An archived pair must retain the same
    # allocation contract even if an engine later revises its defaults.
    options = {
        "budget": case.width,
        "rule": tree.rule,
        "candidates": tree.candidates,
        "reconsider": False,
        "c": 2.0 if tree.rule == "uct" else 1.25,
        "fpu": 0.2,
        "transform": "standardized",
        "gumbel_scale": 0.0,
        "max_depth": 24,
    }
    if case.operation == "affine-random":
        import affine_wide

        initial, params = affine_wide.problem(
            case.rows, tree.features, tree.actions, seed=seed
        )
    else:
        if case.operation == "affine":
            initial = affine.inputs(case.rows)
        else:
            initial = affine.panel(
                case.rows, seed, shuffled=case.operation == "affine-shuffled"
            )
        params = affine.coefficients()
    if metadata is not None:
        from _regression.identity import affine_digest

        # Compare the mathematical model before backend-specific packing.
        metadata["workload_sha256"] = affine_digest(initial, params, options)
    if engine == "jax":
        if tree.reference == "packed":
            return affine.jax_call(
                initial,
                affine_wide.packed_params(params),
                options,
                step=affine_wide.packed,
            )
        if tree.reference == "formula":
            return affine.jax_call(initial, params, options, step=affine.formula)
        return affine.jax_call(initial, params, options)
    if engine == "numpy":
        # Independent dynamics with the Rust search driver, for native smoke tests.
        model = (
            affine.numpy_model(initial, *params)
            if case.operation == "affine-random"
            else affine.formula_model(initial, params[-1])
        )
    else:
        model = active_package().Affine(
            initial, *params, cuda=cuda, workers=case.workers
        )
    return rust_call(model, list(range(case.rows)), options)
