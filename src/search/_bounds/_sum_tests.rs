//! Exact terminal totals can disappear on the way to a decision.

use crate::driver::Uniform;
use crate::game::{Game, GeneralSum, Utility};
use crate::search::{Config, Noise, Search, Spec, Status, StopReason};

const E: f64 = 1. / ((1_u64 << 54) as f64);

fn check<G: Game<Action = u8>>(root: G, estimate: G::Utility, action: u8, payoffs: &[f64]) {
    let mut search = Search::new(root, Config::default());
    search
        .begin(Spec {
            noise: Noise::Zero,
            ..Spec::halving(64)
        })
        .unwrap();
    let mut requests = Vec::new();
    for _ in 0..70 {
        let report = search.step(1, &mut requests);
        if matches!(report.status, Status::Finished(_)) {
            break;
        }
        for r in requests.drain(..) {
            let mut row = Uniform::predict(&r.state);
            row.value = estimate;
            search.resolve(r.token, row.as_evaluation()).unwrap();
        }
    }
    let answer = search.outcome();
    assert_eq!(answer.stop_reason(), Some(StopReason::Solved));
    assert_eq!(answer.played_action(), Some(action));
    assert_eq!(payoffs.len(), usize::from(G::Utility::PLAYERS));
    for (player, &payoff) in (0..G::Utility::PLAYERS).zip(payoffs) {
        let (low, high) = answer.bounds_for(player).unwrap();
        assert!(
            low <= payoff && payoff <= high,
            "player {player}: {low} <= {payoff} <= {high}"
        );
    }
}

#[derive(Clone)]
struct Split<const STRICT: bool, const SUM: bool>(u8);

impl<const STRICT: bool, const SUM: bool> Game for Split<STRICT, SUM> {
    type Action = u8;
    type Utility = GeneralSum<3>;
    const ENCLOSE_RETURNS: bool = STRICT;

    fn to_move(&self) -> u8 {
        self.0.min(2)
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.0 < 3 {
            out.extend([0, 1]);
        }
    }
    fn play(&mut self, a: u8) {
        self.0 = [[3, 1], [4, 2], [5, 6]][usize::from(self.0)][usize::from(a)];
    }
    fn outcome(&self) -> Option<Self::Utility> {
        match self.0 {
            3 => Some(GeneralSum([0.5, 0., 0.5])),
            4 => Some(GeneralSum([0.625, 0.125 + E / 2., 0.25 - E / 2.])),
            5 => Some(GeneralSum([0.375 - E, 0.125 + E, 0.5])),
            6 => Some(GeneralSum([0.375 - E, 0.25 + E, 0.375])),
            _ => None,
        }
    }
    fn constant_sum(&self) -> Option<f64> {
        SUM.then_some(1.)
    }
    fn utility_range(&self) -> Option<(Self::Utility, Self::Utility)> {
        Some((
            GeneralSum([0.375 - E, 0., 0.25 - E / 2.]),
            GeneralSum([0.625, 0.25 + E, 0.5]),
        ))
    }
}

#[test]
fn adding_two_lower_bounds_cannot_eliminate_a_strictly_better_reply() {
    // Player two prefers leaf 5 to 6. Player one prefers 5 to 4 by E/2.
    // Player zero should therefore take leaf 3, gaining 1/8 + E.
    // Rounding (3/8 - E) + 1/2 to 7/8 falsely caps player one at 1/8.
    let value = GeneralSum([0.5, 0., 0.5]);
    check(Split::<false, false>(0), value, 0, &value.0);
    check(Split::<true, false>(0), value, 0, &value.0);
    check(Split::<true, true>(0), value, 0, &value.0);
    check(Split::<false, true>(0), value, 0, &value.0);
}

#[derive(Clone)]
struct Draw<const STRICT: bool, const SUM: bool>(u8);

impl<const STRICT: bool, const SUM: bool> Game for Draw<STRICT, SUM> {
    type Action = u8;
    type Utility = GeneralSum<2>;
    const ENCLOSE_RETURNS: bool = STRICT;

    fn to_move(&self) -> u8 {
        u8::from(self.0 == 1)
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.0 < 3 {
            out.extend(0..[2, 1, 3][usize::from(self.0)]);
        }
    }
    fn play(&mut self, a: u8) {
        assert!(self.0 < 3);
        self.0 = match self.0 {
            0 => [3, 1][usize::from(a)],
            1 => 2,
            _ => 4 + a,
        };
    }
    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        if self.0 != 2 {
            return false;
        }
        out.extend([(0, 0.5), (1, 0.375 - E), (2, 0.125 + E)]);
        true
    }
    fn outcome(&self) -> Option<Self::Utility> {
        match self.0 {
            3 => Some(GeneralSum([0.125, 0.875])),
            4 | 5 => Some(GeneralSum([0., 1.])),
            6 => Some(GeneralSum([1., 0.])),
            _ => None,
        }
    }
    fn constant_sum(&self) -> Option<f64> {
        SUM.then_some(1.)
    }
    fn utility_range(&self) -> Option<(Self::Utility, Self::Utility)> {
        Some((GeneralSum([0., 0.]), GeneralSum([1., 1.])))
    }
}

#[test]
fn an_exact_subtraction_cannot_restore_a_rounded_chance_coordinate() {
    // The chance of leaf 6 is exactly 1/8 + E. Its complement rounds to 7/8.
    // A forced move by player one must preserve the original player zero bound.
    let value = GeneralSum([0.125, 0.875]);
    let payoffs = &[0.125 + E, 0.875];
    check(Draw::<false, false>(0), value, 1, payoffs);
    check(Draw::<true, false>(0), value, 1, payoffs);
    check(Draw::<true, true>(0), value, 1, payoffs);
    check(Draw::<false, true>(0), value, 1, payoffs);
}

#[test]
fn projection_preserves_dyadic_endpoints_in_both_directions() {
    // The only way to maintain the total on this face is to keep 1/8 + E for player zero. Adding the two lower limits loses E.
    for sign in [-1., 1.] {
        let ordered = |a: f64, b: f64| if sign < 0. { (-b, -a) } else { (a, b) };
        let mut bounds = [
            ordered(0.125 + E, 0.25 + E),
            ordered(0.5, 0.5),
            ordered(0.375 - E, 0.375 - E),
        ];
        super::narrow(&mut bounds, &mut [(0., 0.); 3], sign);
        let (lo, hi) = bounds[0];
        assert!(lo <= sign * (0.125 + E) && hi >= sign * (0.125 + E));
        assert!(hi - lo <= f64::EPSILON);
    }
}

#[test]
fn projection_can_lose_precision_on_cancellation_without_losing_a_feasible_return() {
    for sign in [-1., 1.] {
        let x = sign * f64::MAX;
        let mut bounds = [(-1., 1.), (x, x), (x, x), (-x, -x), (-x, -x)];
        super::narrow(&mut bounds, &mut [(0., 0.); 5], sign);
        assert_eq!(bounds[0], (-1., 1.));
    }
}

#[test]
fn a_declared_total_checks_proofs_even_when_it_cannot_remove_ties() {
    let rounded = Search::new(Draw::<false, true>(0), Config::default());
    assert_eq!(rounded.store.sum, Some(1.));
    assert!(!rounded.prune_ties());
    let enclosed = Search::new(Draw::<true, true>(0), Config::default());
    assert!(enclosed.prune_ties());
}

#[test]
fn the_projection_contains_every_explicit_witness_even_with_cancellation() {
    // Each positive power appears with its opposite, plus a representable total.
    let powers = [
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        E,
        0.125,
        1.,
        E.recip(),
        f64::MAX / 2.,
    ];
    for x in powers {
        for y in powers {
            for total in [x, -x, y, -y, 0.] {
                let mut payoffs = [total, x, y, -x, -y];
                for _ in 0..payoffs.len() {
                    payoffs.rotate_left(1);
                    let mut ranges = payoffs.map(|p| (p.next_down(), p.next_up()));
                    super::narrow(&mut ranges, &mut [(0., 0.); 5], total);
                    for (p, (lo, hi)) in payoffs.into_iter().zip(ranges) {
                        assert!(lo <= p && p <= hi);
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Shares(GeneralSum<3>);

impl Utility for Shares {
    const PLAYERS: u8 = 3;
    fn fixed_sum() -> Option<f64> {
        Some(1.)
    }
    fn zero() -> Self {
        Self(GeneralSum::zero())
    }
    fn of(&self, p: u8) -> f64 {
        self.0.of(p)
    }
    fn from_coordinates(f: impl Fn(u8) -> f64) -> Self {
        Self(GeneralSum::from_coordinates(f))
    }
    fn plus_scaled(self, other: Self, weight: f64) -> Self {
        Self(self.0.plus_scaled(other.0, weight))
    }
    fn scaled(self, weight: f64) -> Self {
        Self(self.0.scaled(weight))
    }
}

#[derive(Clone)]
struct ShareDraw(Option<u8>);

impl Game for ShareDraw {
    type Action = u8;
    type Utility = Shares;
    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.0.is_none() {
            out.extend([0, 1, 2]);
        }
    }
    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        if self.0.is_some() {
            return false;
        }
        out.extend([(0, 1.), (1, 1.), (2, 1.)]);
        true
    }
    fn play(&mut self, a: u8) {
        self.0 = Some(a);
    }
    fn outcome(&self) -> Option<Shares> {
        self.0
            .map(|a| Shares::from_coordinates(|p| f64::from(u8::from(p == a))))
    }
    fn utility_range(&self) -> Option<(Shares, Shares)> {
        Some((Shares::zero(), Shares(GeneralSum([1.; 3]))))
    }
}

#[test]
fn a_three_way_split_can_lose_the_fixed_total_of_a_custom_type() {
    let mut draw = Search::new(ShareDraw(None), Config::default());
    assert_eq!(draw.store.sum, Some(1.));
    assert_eq!(draw.proof_sum(), None);
    assert!(!draw.prune_ties());
    draw.begin(Spec::halving(16)).unwrap();
    crate::driver::single(&mut draw, &mut Uniform, 1, || false).unwrap();
    let third = Shares::from_coordinates(|_| 1. / 3.);
    for p in 0..3 {
        assert_eq!(
            draw.outcome().bounds_for(p),
            Some((third.of(p), third.of(p)))
        );
    }
    assert!(1. - third.of(0) - third.of(1) > third.of(2));
}
