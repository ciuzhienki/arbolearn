"""Compare Rust root targets to JAX on identical masks, counts, ties, and values.

Use --native-only to check every native path against NumPy without loading JAX.
"""

import argparse
import importlib
import math
from contextlib import nullcontext

import numpy as np
from _targets.critics import critic_calls, native_calls
from _targets.oracle import check_reference, root_inputs, target
from _targets.timing import expected_pairs, time_calls
from _timing import Comparisons, milliseconds
from arbolearn_native import RootBatch, root_targets, root_values


def compare(
    batch,
    width,
    repetitions,
    cuda,
    rules,
    native_only=False,
    double=False,
    prepare_only=False,
    *,
    summary=None,
    previous=None,
    gpu_only=False,
    values_only=False,
    spread=False,
    order_seed=20261222,
    temperature=0.25,
    zero_critic=0.0,
):
    host = root_inputs(batch, width, double, zero_critic)
    q, mask, counts, critic = host
    if native_only:
        jax = ready = None
    else:
        import jax

        ready = jax.block_until_ready(jax.device_put(host))
    batch_copy = (
        None if gpu_only else RootBatch(q, critic=critic, eligible=mask, counts=counts)
    )
    device = (
        RootBatch(q, critic=critic, eligible=mask, counts=counts, cuda=cuda)
        if cuda is not None
        else None
    )
    previous_batch = (
        previous.RootBatch(q, critic=critic, eligible=mask, counts=counts, cuda=cuda)
        if previous is not None
        else None
    )
    evaluators = []
    if double and not values_only:
        old = "previous_cpu" if cuda is None else "previous_cuda"
        for label, index, pair in (
            ("cpu", None, batch_copy),
            ("cuda", cuda, device),
            (old, cuda, previous_batch),
        ):
            if pair is not None and hasattr(pair, "prepare"):
                selector = type(pair)(q, eligible=mask, counts=counts, cuda=index)
                frozen = type(pair)(critic, eligible=mask, cuda=index)
                evaluators.append((label, selector, frozen, pair))

    # Reuse scratch space so checks between timed calls need no new matrix.
    scratch = np.empty_like(q)
    for rule, options in [
        ("visits", {"visits": counts}),
        ("greedy", {}),
        ("argmax", {"argmax": True}),
        ("epsilon", {"epsilon": 0.1}),
        ("boltzmann", {"temperature": temperature}),
        ("elite", {"elite": 4}),
    ]:
        if rules and rule not in rules:
            continue
        fun = target(
            rule,
            values_only=values_only,
            native_only=native_only,
            temperature=temperature,
        )
        config = options if rule != "visits" else {"use_visits": True}
        if native_only:
            reference = fun(*host)
            just_v = None
            prefix = ""
        else:
            startup, reference = milliseconds(
                lambda fun=fun: jax.device_get(fun(*host))
            )
            just_v = (
                fun
                if values_only
                else target(rule, values_only=True, temperature=temperature)
            )
            output = "values" if values_only else "full"
            prefix = f" jax_first_{output}={startup:.3f}"
        check_reference(rule, host, reference, temperature)
        if double and not values_only:
            fixed_policy_calls = []
            for label, selector, frozen, pair in evaluators:
                fixed_policy_calls.extend(
                    native_calls(label, selector, frozen, pair, config)
                )
            if not native_only:
                fixed_policy_calls.append(
                    (
                        "jax_select_evaluate",
                        lambda fun=fun: jax.block_until_ready(fun(*ready)),
                    )
                )
                fixed_policy_calls.extend(critic_calls(reference[0], critic, mask))
            result = time_calls(
                fixed_policy_calls,
                reference,
                scratch,
                repetitions,
                summary,
                spread,
                order_seed,
            )
            print(
                f"batch={batch} width={width} double=True rule={rule} mode=prepare {result}",
                flush=True,
            )
            if prepare_only:
                continue
        for values in (True,) if values_only else (False, True):
            method = "values" if values else "targets"

            def prepared(b, workers=1, method=method, config=config, values=values):
                result = getattr(b, method)(arrays=True, workers=workers, **config)
                return (result,) if values else result

            calls = (
                []
                if gpu_only
                else [
                    ("rust_ready", lambda prepared=prepared: prepared(batch_copy)),
                    ("rust_ready_4", lambda prepared=prepared: prepared(batch_copy, 4)),
                ]
            )
            if not native_only:
                run_jax = just_v if values else fun
                calls.extend(
                    [
                        (
                            "jax_host",
                            lambda run_jax=run_jax: jax.device_get(run_jax(*host)),
                        ),
                        (
                            "jax_ready_host",
                            lambda run_jax=run_jax: jax.device_get(run_jax(*ready)),
                        ),
                        (
                            "jax_ready",
                            lambda run_jax=run_jax: jax.block_until_ready(
                                run_jax(*ready)
                            ),
                        ),
                    ]
                )
            if device is not None:
                calls.append(
                    ("cuda_ready_host", lambda prepared=prepared: prepared(device))
                )
            if previous is not None:

                def previous_call(
                    workers=1,
                    prepared=prepared,
                    use_counts=rule == "visits",
                    options=options,
                    values=values,
                ):
                    if hasattr(previous, "root_values"):
                        run = previous.root_values if values else previous.root_targets
                        out = run(
                            q,
                            critic=critic,
                            eligible=mask,
                            arrays=True,
                            cuda=cuda,
                            workers=workers,
                            **options,
                        )
                        return (out,) if values else out
                    batch = previous.RootBatch(
                        q,
                        critic=critic,
                        eligible=mask,
                        counts=counts if use_counts else None,
                        cuda=cuda,
                    )
                    return prepared(batch, workers)

                calls.extend(
                    [
                        ("previous", previous_call),
                        (
                            "previous_ready",
                            lambda prepared=prepared: prepared(previous_batch),
                        ),
                    ]
                )

                if cuda is None:
                    calls.extend(
                        [
                            ("previous_4", lambda old=previous_call: old(4)),
                            (
                                "previous_ready_4",
                                lambda prepared=prepared: prepared(previous_batch, 4),
                            ),
                        ]
                    )

            def fresh(workers=1, device_index=None, options=options, values=values):
                run = root_values if values else root_targets
                out = run(
                    q,
                    critic=critic,
                    eligible=mask,
                    arrays=True,
                    cuda=device_index,
                    workers=workers,
                    **options,
                )
                return (out,) if values else out

            if not gpu_only:
                calls.extend(
                    [("rust", fresh), ("rust_4", lambda fresh=fresh: fresh(4))]
                )
            if device is not None:
                calls.append(("cuda", lambda fresh=fresh: fresh(device_index=cuda)))
            result = time_calls(
                calls,
                reference[-1:] if values else reference,
                scratch,
                repetitions,
                summary,
                spread,
                order_seed,
            )
            print(
                f"batch={batch} width={width} double={double} rule={rule} mode={method}{prefix} {result}",
                flush=True,
            )


RULES = ("visits", "greedy", "argmax", "epsilon", "boltzmann", "elite")
SHAPES = [(32, 8), (512, 24), (4096, 64), (1024, 512), (4096, 256)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", default=11, type=int)
    parser.add_argument(
        "--order-seed",
        type=int,
        default=20261222,
        help="shuffle method order without changing inputs",
    )
    parser.add_argument(
        "--cuda", type=int, help="also run the CUDA-enabled Rust wheel on this device"
    )
    parser.add_argument(
        "--shape",
        nargs=2,
        type=int,
        metavar=("BATCH", "WIDTH"),
        action="append",
        help="measure only these dimensions, repeatable",
    )
    parser.add_argument(
        "--rule",
        action="append",
        choices=RULES,
        help="measure just this rule, repeatable",
    )
    parser.add_argument(
        "--native-only",
        action="store_true",
        help="check Rust targets against NumPy without loading JAX",
    )
    parser.add_argument(
        "--double", action="store_true", help="evaluate on a separate random critic"
    )
    parser.add_argument(
        "--spread", action="store_true", help="also report nearest-rank warm p95"
    )
    parser.add_argument(
        "--require-no-slower",
        choices=("cpu", "cpu_4", "cuda"),
        help="require median and p95 at most JAX for every selected comparison",
    )
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument(
        "--values-only", action="store_true", help="time only the value output"
    )
    subset.add_argument(
        "--prepare-only",
        action="store_true",
        help="limit --double to fixed-policy evaluations and their selection control",
    )
    parser.add_argument(
        "--previous-module",
        help="also measure an earlier release installed under a different import name",
    )
    parser.add_argument(
        "--gpu-only",
        action="store_true",
        help="skip the CPU baselines (requires --cuda)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.25,
        help="temperature for the Boltzmann rule",
    )
    parser.add_argument(
        "--zero-critic",
        type=float,
        default=0.0,
        help="fraction of critic rows set to zero in --double",
    )
    args = parser.parse_args()
    if args.shape and any(batch < 1 or width < 4 for batch, width in args.shape):
        parser.error("need a positive batch and at least four slots")
    if args.cuda is not None and args.cuda < 0:
        parser.error("need a nonnegative CUDA index")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("need a finite positive temperature")
    if not 0 <= args.zero_critic <= 1 or (args.zero_critic and not args.double):
        parser.error("--zero-critic needs --double and a fraction from zero to one")
    if args.require_no_slower:
        if args.native_only:
            parser.error("--require-no-slower needs a JAX reference")
        if (args.cuda is not None) != (args.require_no_slower == "cuda"):
            parser.error("use --cuda exactly when requiring the CUDA comparison")
        args.spread = True
    if args.gpu_only and args.cuda is None:
        parser.error("--gpu-only requires --cuda")
    previous = (
        importlib.import_module(args.previous_module) if args.previous_module else None
    )
    summary = Comparisons()
    if args.prepare_only and not args.double:
        parser.error("--prepare-only requires --double")
    if args.order_seed < 0:
        parser.error("--order-seed must be nonnegative")
    if args.repeat < 1:
        parser.error("need a positive repetition count")
    context = nullcontext()
    if args.native_only:
        print(
            f"Rust only, NumPy {np.__version__} reference, milliseconds, {args.repeat} repeats",
            flush=True,
        )
    else:
        import jax

        jax.config.update("jax_enable_x64", True)
        platform = "cpu" if args.cuda is None else "gpu"
        index = args.cuda or 0
        devices = jax.devices(platform)
        if index >= len(devices):
            parser.error(f"no JAX {platform} at index {index}")
        device = devices[index]
        context = jax.default_device(device)
        print(
            f"JAX {jax.__version__} on {device}, milliseconds, {args.repeat} repeats",
            flush=True,
        )
    print(
        f"order_seed={args.order_seed} temperature={args.temperature} zero_critic={args.zero_critic}",
        flush=True,
    )
    with context:
        measure(args, summary, previous)
    summary.report()
    if args.require_no_slower:
        expected = expected_pairs(
            args.require_no_slower,
            len(args.shape or SHAPES) * len(set(args.rule or RULES)),
            double=args.double,
            prepare_only=args.prepare_only,
            values_only=args.values_only,
        )
        if failures := summary.regressions(expected):
            parser.error("\n".join(failures))


def measure(args, summary, previous):
    for batch, width in args.shape or SHAPES:
        compare(
            batch,
            width,
            args.repeat,
            args.cuda,
            args.rule,
            args.native_only,
            args.double,
            args.prepare_only,
            summary=summary,
            previous=previous,
            gpu_only=args.gpu_only,
            values_only=args.values_only,
            spread=args.spread,
            order_seed=args.order_seed,
            temperature=args.temperature,
            zero_critic=args.zero_critic,
        )


if __name__ == "__main__":
    main()
