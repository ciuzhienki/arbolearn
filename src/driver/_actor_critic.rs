//! Evaluate the same states with separate sources of policy priors and values.

use super::{Evaluated, Evaluator, Game, Proof};

/// Use the action order and priors of `actor` and the values and proofs of `critic`.
///
/// Both evaluators see the same states in the same batch order, including any chance afterstates. The critic can list actions in a different order. Only its fixed-coordinate value and any proof of that value are read. This works with the ordinary drivers and as the evaluator inside `rl::planning::GameModel`. It costs two evaluations per state. If both outputs come from the same network, supply that evaluator directly.
///
/// ```
/// use arbolearn::driver::{ActorCritic, Evaluator};
/// use arbolearn::game::Game;
///
/// fn split<G: Game>(policy: impl Evaluator<G>, values: impl Evaluator<G>) -> impl Evaluator<G> {
///     ActorCritic::new(policy, values)
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct ActorCritic<P, V> {
    pub actor: P,
    pub critic: V,
}

impl<P, V> ActorCritic<P, V> {
    pub fn new(actor: P, critic: V) -> Self {
        Self { actor, critic }
    }
}

impl<G: Game, P: Evaluator<G>, V: Evaluator<G>> Evaluator<G> for ActorCritic<P, V> {
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Evaluated<G::Action, G::Utility>>) {
        if batch.is_empty() {
            return;
        }
        self.actor.evaluate(batch, out);
        if out.len() != batch.len() {
            return;
        }
        // Drain proof slots even when the critic fails later. The actor's proof belongs to the discarded value.
        for i in 0..batch.len() {
            let _ = self.actor.take_proof(i);
        }
        let mut values = Vec::with_capacity(batch.len());
        self.critic.evaluate(batch, &mut values);
        if values.len() != batch.len() {
            out.clear();
            return;
        }
        for (policy, estimate) in out.iter_mut().zip(values) {
            policy.value = estimate.value;
        }
    }

    fn take_proof(&mut self, index: usize) -> Option<Proof<G::Action>> {
        self.critic.take_proof(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::_testing::tictactoe::TicTacToe;
    use crate::game::ZeroSum;

    #[derive(Default)]
    struct Stub {
        side: u8,
        fail: bool,
        calls: usize,
        proofs: Vec<usize>,
    }

    impl Evaluator<TicTacToe> for Stub {
        fn evaluate(&mut self, batch: &[&TicTacToe], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
            assert!(out.is_empty());
            self.calls += 1;
            if self.fail {
                return;
            }
            for s in batch {
                let mut actions = Vec::new();
                s.legal_moves(&mut actions);
                if self.side == 1 {
                    actions.reverse();
                }
                out.push(Evaluated {
                    value: ZeroSum(f64::from(self.side) - f64::from(s.to_move)),
                    priors: vec![f32::from(self.side + 1); actions.len()],
                    actions,
                });
            }
        }
        fn take_proof(&mut self, index: usize) -> Option<Proof<u8>> {
            self.proofs.push(index);
            Some(Proof::decision(self.side, 1))
        }
    }

    #[test]
    fn only_the_value_source_can_certify_the_backup() {
        let mut pair = ActorCritic::new(
            Stub::default(),
            Stub {
                side: 1,
                ..Stub::default()
            },
        );
        let a = TicTacToe::default();
        let mut b = a;
        b.play(4);
        let mut rows = Vec::new();
        pair.evaluate(&[], &mut rows);
        assert_eq!(pair.actor.calls, 0);
        pair.evaluate(&[&a, &b], &mut rows);
        assert_eq!(rows[0].actions, (0..9).collect::<Vec<_>>());
        assert_eq!(rows[1].priors, [1.; 8]);
        assert_eq!(rows[0].value, ZeroSum(1.));
        assert_eq!(rows[1].value, ZeroSum(0.));
        assert_eq!(pair.actor.proofs, [0, 1]);
        assert!(pair.critic.proofs.is_empty());
        for i in 0..2 {
            assert_eq!(pair.take_proof(i).unwrap().action, Some(1));
        }
        assert_eq!(pair.critic.proofs, [0, 1]);
        rows.clear();
        pair.critic.fail = true;
        pair.evaluate(&[&b], &mut rows);
        assert!(rows.is_empty());
        assert_eq!(pair.actor.proofs, [0, 1, 0]);
        pair.actor.fail = true;
        pair.evaluate(&[&b], &mut rows);
        assert!(rows.is_empty());
        assert_eq!(pair.critic.calls, 2);
    }
}
