# When a Suffix Can Change the Answer

The [identity](identity.md) compares two estimates of one fixed policy on the same public records. Each of these [finite tests](test_relink.py) changes one assumption or the quantity of interest.

## A Missing Cue

Suppose an initial choice determines a public cue. With cue zero a hidden success bit has probability 1/4. With cue one it has probability 3/4. There is one continuation action and its reward is the bit. Send one independent path down each route. Pooling at a common key that omits the cue changes the expected action difference from 1/2 to zero. Matching a visible location or a scalar prediction does not suffice.

In the [32-step model](protocol.md), the cue Y captures all the information on type Z before the final reward. Conditional on Y, neither proposed modes nor realized mode transitions use Z. Earlier public modes therefore cannot further change its conditional law. This justifies grouping at equal time, Y, and X. If a failed update also revealed type information, a sufficient key could need the whole record of attempts. A latent state equality check would require access the planner does not have.

## Correct Marginals with Dependent Randomness

Draw two independent fair bits U and V. The first trajectory observes U and the second V as its state. The first terminal reward is one for equal bits. The second is one for unequal bits. Each reward is fair conditional on its own state. Each trajectory alone has the correct law. The two trajectories have a common source of randomness.

The raw difference, second minus first, is equally likely to be −1 or +1. Only the negative case reaches a common state. Averaging there gives zero, raising the mean difference from zero to 1/2. Conditional on the complete batch of states the two suffixes are no longer interchangeable. A shared simulator seed, a copied ancestor, or a persistent unknown regime shared by requests needs a separate argument.

## Different Proposals after Meeting

Consider fixed incoming weights 1/2 and 3/2. The target always takes a paying action. One proposal chooses it with probability 1/2 and the other always takes it, using an omitted part of the prefix. The corrected future scores are X, equally likely to be zero or two, and a constant one. Both means are one. The original weighted mean `(X/2 + 3/2)/2` has variance 1/16. Averaging the incoming weights gives `(X + 1)/2` with variance 1/4. Correct conditional means alone cannot justify the variance claim.

Keep the root identity and incoming factor even when future proposals match. Let separate initial keys yield action ratios 1/2 and 3/2, then meet before a certain payoff one. The two incoming vectors are `(1/2, 0)` and `(0, 3/2)`. Their mean is `(1/4, 3/4)`. Both records contribute this mean, retaining the observed gap of one. Pooling only scalar weights and returning the same value to both roots would erase that gap. Prefix rewards already earned stay with their original roots.

## Lower Error Can Increase Regret

Two forced actions meet before a single independent success bit per trajectory, each with probability 3/4. The first action pays 5/16 plus half the outcome. The second pays the full outcome. With independent outcomes X and Y the true difference is 1/16. The estimates are

```text
Path    Y − X/2 − 5/16
Pool    (X + Y)/4 − 5/16.
```

Both are unbiased. Pool cuts variance from 15/64 to 3/128. Path correctly chooses the second action whenever Y is one. Pool needs both successes. The chance of being wrong rises from 4/16 to 7/16 and expected regret rises from 1/64 to 7/256. A proof for the squared error of a training label cannot decide which rule to deploy.
