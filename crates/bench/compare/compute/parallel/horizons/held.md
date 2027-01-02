# Held-Out Family 2

A mobile workshop serves one of two sites before an overnight crossing. State s is the site served today. By default the workshop boards the scheduled ferry. Action one pays an immediate fee to request an overnight berth at the current site. Acceptance is uncertain. It raises the chance of staying at either site. An exogenous order book usually alternates between the two sites. At a change of shift a busy day repeats at the same location. The price and the remaining forecast determine the value of breaking the usual cycle.

Use the [same integer word function](task.md) and the blind labels only. Read route class j, phase f, and initial mass numerator from word 8 at block zero. Use bits 0 to 1 for j, 2 to 5 for f, and 16 plus bits 6 to 10 for the numerator over 64. At step t set k = floor((t + f)/16). Extract three consecutive pairs of low bits from word 10 at k as z, room, and queue. The daily tariff u is nibble t mod 16 of word 9 at block floor(t/16), low nibble first.

```text
busy      = (t + k) mod 2
income    = 24 + 8s + (64 + 16z) × indicator(s = busy)
fee       = 16 + 16(j + queue) + 8s + u
stay      = 8 + 2j + queue + 3s
permit    = stay + 80 + 32 room + 16s
```

Rewards are (income, income − fee) divided by 128. Staying probabilities are (stay, permit) divided by 1,024. Complement these for the probability of state one when starting from site zero. Both priors are uniform. The initial mass is for state one. The terminal payoff is (1/4, 0) for proximity to the depot. For each seed, the 16 low nibbles of the first site's reward differences in integer units recover the entire permuted tariff word.

For all action pairs, the probability of reaching state one from state one minus that probability from state zero is at most −619/1,024. In both development families it is positive. The effect of the intervention on the next state also reverses sign across the two sites. A plausible test is whether a method selected on positive dependence still handles an alternating difference across time. A failure could also reflect the different reward structure or priors. This is an artificial stress case with a complete public forecast at solve time. It does not predict actual ferry service.
