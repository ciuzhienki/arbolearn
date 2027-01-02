//! Use a finite table as rules for the core graph search. All access
//! below uses validated states, action slots and coordinate strides.
#![allow(clippy::indexing_slicing)]

use super::{Error, PackedTable, single};
use crate::plan::Precision;
use arbolearn::{
    driver::{Evaluated, Evaluator},
    game::{Game, Player, Utility},
    utility::Backup,
};

/// A position borrowing the transitions, predictions and terminal payoffs
/// of an acyclic table. State indices give exact transposition keys.
/// [`TableEvaluator`] supplies the stored predictions to the host driver.
/// Use [`PackedTable::game`] once and [`Self::at`] for additional roots.
#[derive(Clone, Copy, Debug)]
pub struct TableGame<'a, U, F = f64> {
    table: &'a PackedTable<F>,
    state: usize,
    range: (U, U),
    share: bool,
    prove: bool,
}

/// Evaluate [`TableGame`] positions in their own immutable snapshots.
/// Search handles terminals and chance probabilities directly.
#[derive(Clone, Copy, Debug, Default)]
pub struct TableEvaluator;

impl<F: Precision> PackedTable<F> {
    /// Share transpositions and prove decisions in the host MCTS engine.
    /// This checks the whole table once. Each row without legal actions is
    /// a real terminal. Any learned estimates at those rows must therefore
    /// be valid terminal rewards for the model being solved.
    ///
    /// The pass computes a common utility range over all terminal returns
    /// and possible discounted paths, without selecting any actions. It
    /// requires linear temporary storage in the number of states apart
    /// from the utility coordinates. It retains no additional transitions.
    /// The host driver uses double-precision backups and `f32` decision priors.
    ///
    /// ```
    /// use arbolearn::{driver, game::Game, search::{Config, Search, Spec}};
    /// use arbolearn_device::{Table, State, Edge, TableEvaluator};
    /// let terminal = State{player:0,chance:false,value:vec![2.],actions:vec![None;2]};
    /// let edge = |r| Some(Edge{child:1,prior:1.,reward:vec![r],discount:0.5});
    /// let root = State{value:vec![0.], actions:vec![edge(0.),edge(3.)],..terminal.clone()};
    /// let table=Table::new(&[root,terminal])?;
    /// let game=table.game::<f64>(0)?;
    /// assert_eq!(game.at(1)?.outcome(),Some(2.));
    /// let mut search=Search::new(game,Config::default());
    /// search.begin(Spec::halving(32))?;
    /// driver::single(&mut search,&mut TableEvaluator,1,||false)?;
    /// assert_eq!(search.outcome().played_action(),Some(1));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects cycles (including zero-prior cycles), an unknown state,
    /// incompatible utility coordinates, positive decision priors that
    /// underflow in `f32` or non-finite path returns. Cyclic tables can
    /// still use [`Self::search_forest`] with a finite budget.
    pub fn game<U: Utility>(&self, state: usize) -> Result<TableGame<'_, U, F>, Error> {
        if self.players != usize::from(U::PLAYERS) || self.players == 0 {
            return Err(Error::Dimensions);
        }
        let mut game = TableGame {
            table: self,
            state,
            range: (U::zero(), U::zero()),
            share: true,
            prove: true,
        }
        .at(state)?;
        game.range = game.validate()?;
        Ok(game)
    }
}

impl<U: Utility, F: Precision> TableGame<'_, U, F> {
    /// Start from another state in the same graph.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Model`] if the state is absent.
    pub fn at(mut self, state: usize) -> Result<Self, Error> {
        if state >= self.table.states {
            return Err(Error::Model { state });
        }
        self.state = state;
        Ok(self)
    }

    /// The current row in the original table.
    #[must_use]
    pub fn state(&self) -> usize {
        self.state
    }

    /// Disable keys for independent search paths. Enabled by default.
    #[must_use]
    pub fn with_sharing(mut self, enabled: bool) -> Self {
        self.share = enabled;
        self
    }

    /// Disable bounds, pruning and proof-based stopping. Enabled by default.
    #[must_use]
    pub fn with_proofs(mut self, enabled: bool) -> Self {
        self.prove = enabled;
        self
    }

    fn header(&self) -> &[u32] {
        let n = self.table.actions + 2;
        &self.table.index[self.state * n..(self.state + 1) * n]
    }

    fn slots(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.table
            .priors(self.state)
            .enumerate()
            .filter(|&(_, p)| p >= 0.)
    }

    fn values(&self) -> &[F] {
        let n = self.table.players;
        &self.table.values[self.state * n..(self.state + 1) * n]
    }

    fn edge(&self, a: usize) -> &[F] {
        let slot = self.state * self.table.actions + a;
        let n = self.table.players + 1;
        &self.table.data[slot * n..(slot + 1) * n]
    }

    fn utility(row: &[F]) -> U {
        U::from_coordinates(|p| row[usize::from(p)].into())
    }

    fn check_payoff(&self, row: &[F]) -> Result<(), Error> {
        let u = Self::utility(row);
        if (0..U::PLAYERS).any(|p| u.of(p) != row[usize::from(p)].into()) {
            return Err(Error::Model { state: self.state });
        }
        Ok(())
    }
}

impl<U: Utility, F: Precision> Game for TableGame<'_, U, F> {
    type Action = usize;
    type Utility = U;
    const REWARDS: bool = true;
    const ENCLOSE_RETURNS: bool = true;

    fn to_move(&self) -> Player {
        self.header()[0] as Player
    }
    fn legal_actions(&self, out: &mut Vec<usize>) {
        out.extend(self.slots().map(|(a, _)| a))
    }
    fn play(&mut self, a: usize) {
        assert!(
            a < self.table.actions
                && self.table.weights[self.state * self.table.actions + a].into() >= 0.
        );
        self.state = self.header()[2 + a] as usize;
    }
    fn outcome(&self) -> Option<U> {
        self.slots()
            .next()
            .is_none()
            .then(|| Self::utility(self.values()))
    }
    fn reward(&self, a: usize) -> (U, f64) {
        let e = self.edge(a);
        (Self::utility(&e[1..]), e[0].into())
    }
    fn chance_outcomes(&self, out: &mut Vec<(usize, f64)>) -> bool {
        if self.header()[1] == 0 {
            return false;
        }
        out.extend(self.slots());
        !out.is_empty()
    }
    fn key(&self) -> Option<u128> {
        self.share.then_some(self.state as u128)
    }
    fn utility_range(&self) -> Option<(U, U)> {
        self.prove.then_some(self.range)
    }
}

impl<U: Utility, F: Precision> Evaluator<TableGame<'_, U, F>> for TableEvaluator {
    fn evaluate(&mut self, batch: &[&TableGame<'_, U, F>], out: &mut Vec<Evaluated<usize, U>>) {
        out.extend(batch.iter().map(|game| {
            let (actions, priors) = game.slots().map(|(a, p)| (a, p as f32)).unzip();
            Evaluated {
                value: TableGame::<'_, U, F>::utility(game.values()),
                actions,
                priors,
            }
        }));
    }
}

mod validation;
