# Sharpness of the Execution Bound

Write $W=\sum_t\operatorname{span}_{s,a}e_t(s,a)$ and measure the signed difference $V-J$ from one starting state. Either sign is possible. No constant below one works uniformly as a multiplier of $W$.

Consider the raw reverse KL rule with finite scores, fixed positive penalties, and fixed priors of full support. Its posterior and derivative both have strictly positive entries. Integrate the derivative along the segment between the true and supplied scores in each row. The resulting action distributions define a policy $v$. Subtracting the two raw recursions and expanding gives $U-V=\mathbb E_v\sum_t e_t$. Direct policy evaluation gives $U-J=\mathbb E_p\sum_t e_t$. Thus $V-J=C(p)-C(v)$. Both trajectory laws have the same support. When $W>0$, their expectations cannot occupy opposite endpoints of an interval of length $W$ containing all possible sums. The inequality is strict on every such finite model.

## One Decision

Use penalty $\lambda=1/4$, prior probability $u^4$ on action one, and $0<u\le1/2$. Action zero pays $1/4$. Action one pays that amount plus either $d_0=\lambda$ or $d_1=\lambda(1+u+u^2)$. With gap $d$, the posterior probability $p$ satisfies $d p(1-p)=\lambda(p-u^4)$. The two solutions are $u^2$ and $u$, respectively.

Take one gap as true and supply the other. Only action one's score changes, so $W=d_1-d_0$. With true gap $d_1$ the signed ratio is $(1-u^3)/(1+u)$. With true gap $d_0$ it is $-(1-u)/(1+u)$. At $u=1/10$ these are $999/1100$ and $-9/11$. They approach opposite unit limits as the prior mass and the perturbation shrink.

## Two States With Uniform Priors

Here the prior, penalty, and error span stay fixed as the horizon grows. Use penalty one for the calculation. Both states have two actions at every decision. Terminal values are $(0,1)$. State zero always stays at zero with zero reward. Choose an integer $M\ge3$, a sign $\sigma=\pm1$, and $N=\lfloor M^{3/2}\rfloor$. In state one the layers run in this order.

1. For $N$ decisions, action zero exits to state zero for no reward. Action one stays and pays $b=M/(2M+1)$.
2. At one intermediate decision both actions stay for no reward.
3. For $M+\sigma-1$ decisions both actions stay and earn one.

The last block has exact entry value $M+\sigma$. At the intermediate decision supply successor difference $M$ instead. Supply $M$ throughout the first block and use exact differences in the last block. This is a specified input to a readout. It makes no assumption about which guesses a particular iterative solver produces.

For a continuation difference $x$, the first block uses

$$
f(x)=R(0,x+b)=(y-1+\sqrt{1+y^2})/2,\qquad y=x+b.
$$

We have $f(M)=M$ and the posterior stay probability is $p=M/(M+b)=(2M+1)/(2M+2)$. Thus the only score error is $e(s,a)=-\sigma s$ at the intermediate decision. It has span one across the layer and **zero action span within every state**. Taking a maximum of separate action spans would give an invalid zero bound.

The executed return at the root in state one is $M+\sigma p^N$. The true raw value is $f^N(M+\sigma)$, with the power denoting iteration. On $[M-1,M+1]$, the derivative is between $c=1-1/[4(M-1)^2]$ and one, since $1-f'(x)=1/[2\sqrt{1+y^2}(\sqrt{1+y^2}+y)]\le 1/(4y^2)$. This interval maps into itself and $c>p$. Consequently

$$
0<c^N-p^N\le \sigma(V-J)<1.
$$

As $M$ grows, $N(1-c)$ tends to zero while $N(1-p)$ diverges. The lower bound tends to one. The following ratios are rounded to nine places.

| M | N | Positive Case | Negative Case |
| ---: | ---: | ---: | ---: |
| 3 | 5 | 0.410618168 | −0.359367950 |
| 100 | 1,000 | 0.968793913 | −0.968319254 |
| 400 | 8,000 | 0.987592839 | −0.987531726 |

To make even the perturbed rewards strictly positive, map each reward and terminal payoff $x$ to $1/2+x/4$, set the penalty to $1/4$, and divide all supplied differences and score errors by four. All rewards in both models lie in $[1/4,3/4]$. Each layer adds a common offset, the policies are unchanged, and the signed ratios are identical.

Run the [fraction and integer checks](test_limits.py) from the repository root with Python 3.11 or newer.

    python3 -BS crates/bench/compare/compute/parallel/payoff/test_limits.py

The tests evaluate $p^N$ exactly and enclose the true recursion on a grid of spacing $2^{-128}$. Monotonicity permits rounding the reward and square root outwards at each endpoint. Both endpoints must round to the displayed ratio. No trajectory sampling or stored measurements enter the calculation.
