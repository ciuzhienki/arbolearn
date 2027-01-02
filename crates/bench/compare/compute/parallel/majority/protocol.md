# Frozen Mechanism Check

No hidden data, model fitting, random trial comparison, or timing is involved. The following identities were derived before implementation. The example at t = 1/2 was chosen to compare exact mechanisms in the previously proposed two-decision model. It is a development case.

## Target

Take two root actions with equal prior, reverse penalty λ > 0 and a gap λ t x. Use the raw expectation under the local posterior for every upstream value. An independent repeatable oracle returns signs with mean x in [−1,1]. Announce all sign requests before seeing their answers. Output one action without a score.

Set a = sqrt(1+t²). Return a fair action without a request unless an initial coin with probability p = (a−1)/t succeeds. Upon success choose U uniformly on [1,a], J the number of failures before a success of probability 1/U², and request 2J+1 signs. Return the majority. The hypotheses are exact signed mean t x / (1+sqrt(1+t² x²)), minimal positive-call probability p and expected number p(2a²+2a−1)/3. The zero gap scale t = 0 needs no requests. Derive the mixture by comparing derivatives in x. Bound the possible benefit of any better sample-size law under the same information restrictions.

## Checks

1. Verify small majority polynomials and their derivatives by enumeration. Test the distribution and its tail with rational arithmetic, including a rational a, zero and near-zero signed means, and both deterministic endpoints. Implement rational-interval decisions for irrational probabilities driven by independent fair bits.
2. Compose the rule with a preplanned binary contest on an arbitrary discrete child prior. The root compares the child value with 1/2. Child scores lie in [0,1]. Use child penalty four. Report root penalties 2, 1, 1/2, 1/4 and 1/8. Include uniform widths 1, 16 and 362 and a concentrated case. Charge both leaf occurrences and distinct deterministic score rows. Expose the effect of duplicate reads and unpredictable batch width.
3. Compare the analytic odd power expansion where it is valid, fixed and dense controls, and the existing single-level reverse KL sampler. Separate forward KL rejection, ordinary multilevel correction and the proposed delete-one construction from any claim of a new cost order. Record non-equivalence under noisy duplicate reuse, adaptation, hard caps, shifted priors and scored output.
4. Check for directly relevant prior work and avoid priority claims. No claim about model latency or default selection follows. A later extension must be marked after this boundary.
