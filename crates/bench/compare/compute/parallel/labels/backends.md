# Check the Guarded Teacher

The [timed comparison](README.md) predates the noise guard. The following two checks are separate from the `compute-labels` timing archive.

## Shipping Example

A CPU release build with the same libraries reproduced A's standard output in the [three modes](protocol.md#checks). The SHA-256 was `8e7c6de9479d6468b9757d9df0abdf68c9e70feef19296be1d7234060a3a4be7` for local and eight-worker runs. The audit produced `8c0e353a8f48fa66164ba173436b51e61398a1e685c70efacc4c2f0716986f19`. A copy with a noise scale of 0.5 returned an error before the label search. These hashes identify one build. Use the same CPU backend and compiler for numerical comparisons.

```sh
cargo run --locked --offline --release --manifest-path crates/burn/Cargo.toml --example distill -- --local
cargo run --locked --offline --release --manifest-path crates/burn/Cargo.toml --example distill
cargo run --locked --offline --release --manifest-path crates/burn/Cargo.toml --example distill -- --audit
```

## Independent Teacher Probe

One probe compared A, B, and the guarded C on the CPU and on [HW4](../../../../measurements/hardware.md). It recorded a complete wave at a time, preserving all eight runners across calls. It ended before training. Each backend reproduced its own answers exactly. C also rejected a noise scale of one.

Across backends all 1,024 actions, transitions, visit counts, scores, values, and 12,288 words of random state agreed. At state 13, visited 69 times, the reported improved policy differed by 8, 7, 0, and 5 units in the last place. One of 11 distinct targets differed before conversion to `f32` and none after conversion. The maximum absolute difference was `1.214306433183765e-17`. This probe establishes no GPU training result or timing advantage.

The separate local supplement `fixed-teacher.tar.gz` has SHA-256 `c5e0a038da430de89cf9dcf1a630c3a9e957638d67309335e9b5c690ab9b15ec`. In its extracted `fixed-teacher` directory run the following checks without a GPU.

```sh
sha256sum --strict --quiet -c checksums.sha256
python3 -BS audit.py --both | diff -u diff.out -
```

The supplement contains the generated probe, the variants, compiler metadata, and the two traces. Rebuild paths for the original linked libraries are machine specific. Its archive and trace files stay outside Git.
