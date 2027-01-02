# Wide CPU Derivative Replay

After reviewing the [CPU panel](../README.md), replay all twelve wide inputs on the CPU plan with step completion. Include the seven inputs that passed. A pilot on joint seed 1743102 checked that the existing observers work. Count that input once.

Compare native JAX Adam powers with the existing f32 integer power schedule. For each setting verify the original predictions and loss summaries, audit the JAX observer against all 129 optimizer states, and record the actual Rust and JAX backward masks. Flip only the first differing JAX derivative when one exists. Separately replay the full Rust mask sequence with a JAX self replay as the control. Preserve failures and require these interventions to leave earlier states and the forward loss at the first change intact.

Report the original, single flip, and full replay checks at update 129. Also check the short prefix separately. The intervention uses the paired Rust trajectory. It cannot qualify a case for timing or replace the original verdict. Use no timings.
