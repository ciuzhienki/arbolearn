# A Change of Optimal Action

Take position p in [0.095, 0.098] and velocity v in [−0.1705, −0.1695]. Also take the image under simultaneous sign reversal. Reject training inputs with either sign of the first coordinate in [0.09499, 0.09801] and opposite signed second coordinate of magnitude in [0.16949 / 0.4, 0.17051 / 0.4]. These margins exceed f32 rounding of the cart view. The evaluation grid crosses four equally spaced points per physical axis including both endpoints, then takes both signs.

The [environment](../../../../../burn/examples/braking.rs) updates v′ = 0.75v + 0.12(action − 1), then p′ = p + v′. It pays |p| − |p′| − 0.04 plus 1.2 if |p′| ≤ 0.13 and |v′| ≤ 0.12. A position magnitude above 1.6 instead ends play with a penalty of 1. Both terminal cases include the step reward.

## First Two Steps

Consider the positive position case. Write a = −0.75v, between 0.127125 and 0.127875. Immediate right thrust leaves position p + 0.12 − a positive and small, with a speed less than 0.008. It stops and pays 1.04 + a before any thrust charge. The left thrust cannot stop on the first or second step because even an opposing thrust on step two leaves a negative position below −0.13. In fact the largest possible position after those two actions is 0.098 − 1.75 × 0.127125 − 0.09.

Coasting first leaves position p − a negative, with speed a above 0.12. A second coast stops at p − 1.75a. Right thrust also stops at p + 0.12 − 1.75a. Both positions are negative. Left thrust on step two cannot stop. With discount 0.95 the return for two coasts is

```text
2p − a − 0.04 + 0.95(1.16 − 0.75a).
```

Right thrust on the second step adds 0.95 × 0.12 before charges. Thus two coasts return between 1.032 and 1.041, while coast then right returns less than 1.155. Immediate right returns at least 1.167. With a charge of 0.20, immediate right returns at most 0.968. Right thrust on step two now loses 0.076 against coasting twice.

## Longer Trajectories

For n steps the discounted difference of consecutive absolute positions is at most p. The largest possible bonus is 1.2 on the final step. For n at least three, the unpriced return cannot exceed

```text
0.098 − 0.04(1 + 0.95 + 0.95²) + 1.2 × 0.95² = 1.0669.
```

This bound covers exits and time limits too. With charges, every trajectory that takes at least three steps must have used thrust on the first or second step. Its return is at most 1.0669 − 0.19. The optimal first action therefore changes from right thrust to coasting throughout this box. Reflection interchanges left and right. Regret here means optimal return minus the complete greedy rollout return. A first-action hit alone does not prove an optimal continuation.
