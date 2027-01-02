# Sharpness over Finite Models

The error bound for one complete tangent solve has the best possible dependence on the initial maximum error $m$ and the uniform curvature constant $C$ alone. This construction allows both the number of states and the horizon to grow.

Use two actions with equal prior, $\lambda>0$ and $C=2/\lambda$. The raw value is

$$
R(x,y)=(x+y-\lambda+\sqrt{(x-y)^2+\lambda^2})/2.
$$

Fix $m>0$, an integer $N\ge1$ and $h=m/N$. Each of $H$ decision layers has states $j=0,\ldots,N$. Start the solve at $V=0$, with zero terminal payoff. On the last decision both rewards are $e_j=jh$. Earlier layers use these rows.

* State zero loops at zero reward.
* At $0<j<N$ the actions move down and up one state. Their rewards are $(0,-h)-R(0,-h)\mathbf{1}$.
* At $N$ the actions move down and stay, with rewards $(h,0)$.

The residual at zero is nonnegative. The exact values are $e_j$ throughout. Adding the successor values in the interior exchanges the two scores and shifts both by $e_j$. The top scores both become $m$.

## The Tangent Solve

Write $s=\sqrt{h^2+\lambda^2}$, $b=(1+h/s)/2$, $a=1-b$ and $r=R(h,0)$. The derivative puts weight $b$ on moving down. The solved last layer is $u=e$. Each preceding layer maps $u$ to zero at state zero, $b u_{j-1}+a u_{j+1}$ in the interior and $r+b u_{N-1}+a u_N$ at the top.

As $H$ grows this affine iteration converges. Each block of $N$ steps has probability at least $b^N$ of reaching zero, so it contracts differences with zero boundary by a factor at most $1-b^N$. At the fixed point the increments $v_j=u_j-u_{j-1}$ satisfy $v_N=r/b$ and $v_j=(a/b)v_{j+1}$. Consequently

$$
u_N=\frac{r}{b-a}\left(1-(a/b)^N\right).
$$

Now let $N$ grow at fixed $m$. We have $r/(b-a)=rs/h\to\lambda/2$ and $\log(a/b)/h\to-2/\lambda$. The top error thus approaches $m-(1-\exp(-Cm))/C$. For each tolerance choose $N$ first and then a sufficiently large finite $H$. Taking $m$ down to zero afterwards also proves sharpness of the quadratic coefficient $C/2$. At $m=0$ the original zero iterate is exact.

## Obtaining Zero From a Previous Solve

The example can start from the output of one earlier tangent solve with arbitrary input guesses. Replace each final reward pair by $(k_j,-k_j)$, where $k_j=\sqrt{e_j(e_j+\lambda)}$. Give the two actions separate dummy successors with one remaining zero reward decision. This preserves $R(k_j,-k_j)=e_j$. In the earlier solve choose dummy input guesses $(-k_j,k_j)$ so the input scores tie. The solved dummy values are zero, so the uniform tangent returns zero too.

For every earlier layer let its successor guesses depend only on parity. The interior successors have equal parity, preserving the zero intercept. At the top choose the difference of guesses so the input score gap, down minus stay, is $\lambda(1-w^2)/(2w)$ for $w=1+\sqrt{2h/\lambda}$. The down derivative is $z=1/(1+w^2)$. At solved zero successors the tangent gives $zh-\lambda(1/2-\sqrt{z(1-z)})=0$. Thus the previous solve returns zero everywhere.

## Starting at Zero With Bounded Rewards

Call those previous guesses $G$. Subtract a common constant from each layer, working backwards from the unchanged terminal, to get guesses $g$ with $g_t(s)\le r_t(s,a)+P_{t,s,a}g_{t+1}$ for every action. Such shifts preserve every score difference and every tangent plane. Replace each reward by $r+Pg'-g$, where the prime denotes the next layer. This change of coordinates subtracts $g$ from all values and iterates, preserving all errors. The new guesses are zero and all rewards are nonnegative.

For large $N$ every row has reward spread at most one. The possible spreads are zero, $h$, and $\lambda(w^2-1)/(2w)$, all tending to zero. Pay only the excess over the row minimum immediately. Pay that common minimum along a chain after each action in installments of at most one, with two identical actions at every added step. Pad all chains to equal length with zeros. From zero guesses the first derivatives are unchanged because both scores lost the same amount. Every complete solve restores that amount along the chain, so later solves agree on the original states. Added states inherit the error at the destination. Thus starting at zero with rewards in $[0,1]$, the first solve has maximum error $m$ and the second can approach $m-(1-\exp(-Cm))/C$.

The companion test checks rational rows, short recursions, and the limiting formula using exact fractions. At $\lambda=1$, $h=3/4$ and $N=2$, the stationary values are $(0,5/32,25/32)$.
