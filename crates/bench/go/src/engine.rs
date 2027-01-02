//! A Go player built on the search: the real game, a search that follows it from move to move, and the choice of a move.

use arbolearn::alloc::Sigma;
use arbolearn::driver::{Evaluated, Evaluator, single};
use arbolearn::game::{Game, Player, Step, ZeroSum};
use arbolearn::rng::Rng;
use arbolearn::search::{
    Config, Error, Interior, Noise, RootPolicy, Search, Spec, Statistics, Transform,
};

use crate::go::{Color, Go, PASS, Rollouts};

/// Go with its key hidden, so that the search builds a tree; the path check still applies.
#[derive(Clone, Debug)]
pub struct Keyless(pub Go);

impl Game for Keyless {
    type Action = u16;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.0.to_move()
    }

    fn legal_actions(&self, out: &mut Vec<u16>) {
        self.0.legal_actions(out);
    }

    fn play(&mut self, mv: u16) {
        self.0.play(mv);
    }

    fn try_play(&mut self, mv: u16) -> Step<ZeroSum> {
        self.0.try_play(mv)
    }

    fn outcome(&self) -> Option<ZeroSum> {
        self.0.outcome()
    }
}

/// A state that wraps a game of Go, so that one engine serves Go with and without keys.
pub trait GoState: Game<Action = u16, Utility = ZeroSum> {
    fn from_go(go: Go) -> Self;
    fn go(&self) -> &Go;
}

impl GoState for Go {
    fn from_go(go: Go) -> Self {
        go
    }

    fn go(&self) -> &Go {
        self
    }
}

impl GoState for Keyless {
    fn from_go(go: Go) -> Self {
        Keyless(go)
    }

    fn go(&self) -> &Go {
        &self.0
    }
}

/// Evaluates any Go state with random playouts.
pub struct Playouts(pub Rollouts);

impl<G: GoState> Evaluator<G> for Playouts {
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Evaluated<G::Action, ZeroSum>>) {
        let inner: Vec<&Go> = batch.iter().map(|g| g.go()).collect();
        self.0.evaluate(&inner, out);
    }
}

/// The settings of a player.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Visits per move.
    pub visits: u32,
    /// Playouts per evaluation.
    pub playouts: u32,
    /// Visits per evaluation round of the single-tree driver, which caps it further.
    pub packet: u32,
    /// Opening plies played by sampling in proportion to the new visits, so that games differ.
    pub sample_plies: u32,
    /// The root: sequential halving over this many Gumbel candidates, or the interior rule for zero.
    pub candidates: u32,
    pub seed: u64,
    /// The rule of interior nodes.
    pub interior: Interior,
    /// Restrict interior allocation to a growing prefix in prior order.
    pub progressive_widening: bool,
    /// The prior strength of the improved policy.
    pub sigma: Sigma,
    /// Random order among edges without visits, by jittered priors.
    pub jitter: bool,
    /// Visits of a second search with the interior rule at the root and the statistics of the first kept, as a caller that extends the budget after sequential halving ends.
    pub extend: u32,
    /// Plays uniformly random legal moves that fill no own eye, without search: the opponent of the precondition of `docs/verification.md`.
    pub random: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            visits: 800,
            playouts: 1,
            packet: 1,
            sample_plies: 8,
            candidates: 16,
            seed: 0,
            interior: Interior::Tracking,
            progressive_widening: false,
            sigma: Sigma::default(),
            jitter: false,
            extend: 0,
            random: false,
        }
    }
}

impl Settings {
    // The CLI validates the same parameters before starting any games.
    pub(crate) fn config(&self, seed: u64) -> Config {
        Config {
            seed,
            interior: self.interior,
            progressive_widening: self.progressive_widening,
            sigma: self.sigma,
            // The transform of the recorded runs, which predate the standardized default.
            transform: Transform::Gumbel,
            ..Config::default()
        }
    }

    pub(crate) fn spec(&self, ply: u32) -> Spec<u16> {
        Spec {
            root: RootPolicy::from_candidates(self.candidates),
            // Gumbel draws only while sampling the opening.
            noise: if ply < self.sample_plies {
                Noise::Drawn
            } else {
                Noise::Zero
            },
            ..Spec::halving(self.visits)
        }
    }
}

/// A player of one game at a time.
pub struct Engine<G: GoState> {
    pub settings: Settings,
    go: Go,
    search: Option<Search<G>>,
    evaluator: Playouts,
    rng: Rng,
}

impl<G: GoState> Engine<G> {
    pub fn new(go: Go, settings: Settings) -> Self {
        Self {
            evaluator: Playouts(Rollouts {
                jitter: settings.jitter,
                ..Rollouts::new(settings.seed, settings.playouts)
            }),
            rng: Rng::new(settings.seed ^ 0xA5A5),
            settings,
            go,
            search: None,
        }
    }

    pub fn go(&self) -> &Go {
        &self.go
    }

    /// Starts a new game.
    pub fn reset(&mut self, go: Go) {
        self.go = go;
        self.search = None;
    }

    /// Change scoring without losing the position or superko history. The cached evaluations depend on komi. Reject nonfinite values unchanged.
    pub fn set_komi(&mut self, komi: f32) -> bool {
        if self.go.komi() != komi {
            if self.go.0.set_komi(komi).is_err() {
                return false;
            }
            self.search = None;
        }
        true
    }

    /// Accept either color for a GTP command. Reject an illegal move without changing the turn or the cached search.
    pub fn play(&mut self, color: Color, mv: u16) -> bool {
        if self.go.is_over() {
            // Some referees acknowledge a finished game with an extra pass.
            return mv == PASS;
        }
        if self.go.color_to_move() != color {
            let mut next = self.go.clone();
            if next.0.set_to_move(color).is_err() || next.0.play(mv).is_err() {
                return false;
            }
            self.reset(next);
            return true;
        }
        if self.go.0.play(mv).is_err() {
            return false;
        }
        if let Some(search) = self.search.as_mut()
            && search.advance(mv).is_err()
        {
            self.search = None;
        }
        true
    }

    /// Searches and plays a move for `color`.
    ///
    /// # Errors
    ///
    /// A search failure discards the incomplete tree and leaves the board and random streams unchanged, including an implicit out-of-turn pass.
    pub fn genmove(&mut self, color: Color) -> Result<u16, Error> {
        if self.go.is_over() {
            return Ok(PASS);
        }
        let before = if self.go.color_to_move() != color {
            let before = self.go.clone();
            self.go
                .0
                .set_to_move(color)
                .map_err(|_| Error::IllegalAction)?;
            self.search = None;
            Some(before)
        } else {
            None
        };
        let streams = (self.rng.clone(), self.evaluator.0.rng.clone());
        self.choose(color)
            .and_then(|mv| {
                self.play(color, mv)
                    .then_some(mv)
                    .ok_or(Error::IllegalAction)
            })
            .inspect_err(|_| {
                self.search = None;
                if let Some(go) = before {
                    self.go = go;
                }
                (self.rng, self.evaluator.0.rng) = streams;
            })
    }

    fn choose(&mut self, color: Color) -> Result<u16, Error> {
        if self.settings.random {
            let mut moves = Vec::new();
            self.go.legal_actions(&mut moves);
            let board = *self.go.board();
            moves.retain(|&m| m != PASS && !board.is_eye(color, m) && self.go.is_legal(m));
            let chosen = if moves.is_empty() {
                PASS
            } else {
                let pick = (self.rng.next_u64() % moves.len() as u64) as usize;
                moves.get(pick).copied().unwrap_or(PASS)
            };
            return Ok(chosen);
        }
        let seed = self.rng.next_u64();
        let search = self.search.get_or_insert_with(|| {
            Search::new(G::from_go(self.go.clone()), self.settings.config(seed))
        });
        search.begin(self.settings.spec(self.go.ply()))?;
        single(search, &mut self.evaluator, self.settings.packet, || false)?;
        if self.settings.extend != 0 {
            search.begin(Spec {
                root: RootPolicy::Interior,
                statistics: Statistics::Keep,
                ..Spec::halving(self.settings.extend)
            })?;
            single(search, &mut self.evaluator, self.settings.packet, || false)?;
        }
        if self.go.ply() < self.settings.sample_plies {
            // Completed visits include the extension. With no visits use the root readout.
            let visits: Vec<(u16, f64)> = search
                .outcome()
                .actions()
                .iter()
                .map(|a| (a.action, f64::from(a.visits)))
                .collect();
            if let Some(mv) = sample(&visits, &mut self.rng) {
                return Ok(mv);
            }
        }
        Ok(search.outcome().played_action().unwrap_or(PASS))
    }
}

/// Draws an action in proportion to its weight.
fn sample(policy: &[(u16, f64)], rng: &mut Rng) -> Option<u16> {
    let total: f64 = policy.iter().map(|&(_, p)| p).sum();
    if total <= 0.0 {
        return None;
    }
    let mut x = rng.open01() * total;
    for &(mv, p) in policy {
        if x < p {
            return Some(mv);
        }
        x -= p;
    }
    policy.last().map(|&(mv, _)| mv)
}

#[test]
fn changing_komi_discards_only_the_cached_search() -> Result<(), Error> {
    let settings = Settings {
        visits: 4,
        ..Settings::default()
    };
    let mut engine = Engine::<Go>::new(Go::new(3, 0.5).unwrap(), settings);
    engine.genmove(Color::Black)?;
    let position = engine.go().clone();
    assert!(!engine.set_komi(f32::NAN));
    assert!(engine.set_komi(0.5));
    assert!(engine.search.is_some());
    assert!(engine.set_komi(6.5));
    assert!(engine.search.is_none());
    assert_eq!(engine.go().board(), position.board());
    assert_eq!(engine.go().key(), position.key());
    assert_eq!(engine.go().ply(), position.ply());
    assert_eq!(engine.go().score(), position.score() - 6.);
    Ok(())
}

#[test]
fn search_errors_preserve_the_turn_and_random_streams() -> Result<(), Error> {
    let settings = Settings {
        visits: 4,
        jitter: true,
        ..Settings::default()
    };
    let mut engine = Engine::<Go>::new(Go::new(3, 0.5).unwrap(), settings);
    let mut reference = Engine::<Go>::new(Go::new(3, 0.5).unwrap(), settings);
    engine.settings.interior = Interior::Uct { c: -1.0 };
    assert_eq!(engine.genmove(Color::Black), Err(Error::InvalidExploration));
    engine.settings = settings;
    // Force a nonfinite mean after the evaluator has randomized its priors.
    engine.evaluator.0.playouts = 0;
    assert_eq!(engine.genmove(Color::White), Err(Error::NonFiniteValue));
    assert!(engine.search.is_none());
    assert_eq!(engine.go().ply(), 0);
    assert_eq!(engine.go().color_to_move(), Color::Black);
    assert_eq!(engine.rng, reference.rng);
    assert_eq!(engine.evaluator.0.rng, reference.evaluator.0.rng);
    engine.evaluator.0.playouts = 1;
    assert_eq!(
        engine.genmove(Color::White)?,
        reference.genmove(Color::White)?
    );
    Ok(())
}

#[test]
fn rejecting_an_out_of_turn_move_does_not_commit_a_pass() {
    let mut engine = Engine::<Go>::new(Go::new(3, 0.5).unwrap(), Settings::default());
    assert!(engine.play(Color::Black, 0));
    assert!(!engine.play(Color::Black, 0));
    assert_eq!(engine.go().color_to_move(), Color::White);
    assert_eq!(engine.go().ply(), 1);
    assert!(engine.play(Color::White, PASS));
    assert!(!engine.go().is_over());
    assert!(engine.play(Color::Black, 1));
    assert!(engine.play(Color::Black, 2));
    assert_eq!(engine.go().ply(), 5);
    assert_eq!(engine.go().board().stone(2), Some(Color::Black));
}
