# Small Unordered Reference

Each of K lists stops on a ticket of probability s. The label of every ticket is drawn independently from p. Let S be the union of purchased labels. For any nonempty subset T of S, put

```text
B = Σ_(i in T) p_i                  G = 1−(1−s) B
D_f = 1−B + Σ_(i in T) p_i f_i.
```

The event that a whole list lies in T has probability `q=s B/G` by summing geometric lengths. Conditional on this event, the first answer for role f has distribution

```text
A_i(f,T) = p_i [1−B+B f_i] / (B D_f)      for i in T.
```

Indeed each rejected ticket in T contributes total mass `Σ p_i (1−f_i)=1−D_f`. A stop at i contributes `s p_i` and a nonterminal acceptance there contributes `p_i(f_i−s) q` for a tail also staying in T. Divide by q. All lists remain independent conditional on staying in T and both score functions are fixed.

Alternate the signs of the following terms over nonempty subsets T, with sign `(−1)^(|S|−|T|)`. The sum of `q^K` is the exact set probability. The sum of

```text
q^K K(K−1) A_i(m,T) A_j(x,T)
```

is its unnormalized ordered cross count, taking zero when i or j is missing. Divide by the set probability and use the [same edge rule](cuts.md). This is inclusion and exclusion applied to the event that **every** label in S appears. The [reference](estimate.py) uses fractions. Direct floating sums can suffer arbitrarily severe cancellation.

## Counterexample to Switching Estimators

Take two equiprobable labels, K=2, s=1/2, m=(1,1) and x=(1/2,1). The true first coordinate is 1/6. Each singleton set occurs with probability 1/9 and gives zero. The full set occurs with probability 7/9, so its estimator must give 3/14. The two discovery orders have probability 7/18 each, giving 13/56 and 11/56 respectively for the order-only estimate. Replacing the answer by the dense derivative on the full set would lose 2/9 of the true gradient in expectation. Knowing every score on one branch does not imply that an unbiased estimator on the whole experiment remains unbiased after such substitution.
