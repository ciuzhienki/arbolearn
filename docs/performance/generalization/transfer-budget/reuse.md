# Reusing observed first steps

In the [initial comparison](protocol.md), the one-step veto on the shortened search caused no seed losses in the mean return over 37 starts. Paying for the probes sometimes reduced the number of complete simulations and changed the deployed command. Test a different implementation on new seeds.

Keep both menus and caps. Use 128 seeds starting at 2477001 and another 128 at 2587001. During the ordinary full search, record only the first primitive outcome of each **completed** simulation, indexed by its root command. Keep the original vote when it is safe. Otherwise choose the highest-ranked visited command with a safe recorded first step. Reject missing evidence for a voting command, inconsistent outcomes or an empty safe set. Make no new model calls. This rule assumes deterministic transitions and a fixed skill library. A safe initial transition is insufficient to certify a longer option.

For each menu and cap compare reuse with full search and the separately probed guard. The primary outcome is the mean undiscounted return over all starts on each seed. Count strict losses as well as wins. Report reset outcomes, goals and falls separately. Verify that the original two panels reproduce byte for byte after adding observation. This experiment leaves training and the general search defaults unchanged.
