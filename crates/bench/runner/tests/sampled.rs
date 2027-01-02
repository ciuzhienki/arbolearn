//! Compare the public one-shot and resumable APIs on different action spaces.

use arbolearn::game::{Player, ZeroSum};
use arbolearn::rng::Rng;
use arbolearn::sampled::{Config, Error, Game, Outcome, Session, Turn, Width, rollouts};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
enum Case {
    Hidden,
    Joint,
    Sparse,
    Generated,
}

use Case::{Generated, Hidden, Joint, Sparse};

struct Trial {
    case: Case,
    secret: usize,
    phase: u8,
    bid: usize,
    score: f64,
}

impl Game for Trial {
    type Action = usize;
    type Utility = ZeroSum;
    type Key = (u8, usize);

    fn information(&self, player: Player) -> Self::Key {
        (self.phase, if player == 1 { self.secret } else { self.bid })
    }
    fn turn(&self) -> Turn<ZeroSum> {
        match (self.case, self.phase) {
            (Joint, 0) => Turn::Simultaneous,
            (_, 0) => Turn::Decision(0),
            (Hidden, 1) => Turn::Decision(1),
            (Hidden, 2) => Turn::Chance,
            _ => Turn::Terminal(ZeroSum(self.score)),
        }
    }
    fn generated(&self, _: Player) -> bool {
        matches!(self.case, Generated)
    }
    fn action_count(&self, _: Player) -> usize {
        match self.case {
            Hidden => 3,
            Joint => 9,
            Sparse => usize::MAX,
            Generated => 0,
        }
    }
    fn action(&self, _: Player, index: usize) -> usize {
        index
    }
    fn chance(&self, rng: &mut Rng) -> Option<usize> {
        Some((rng.next_u64() % 3) as usize)
    }
    fn play(&mut self, actions: &[usize]) {
        let Some(&first) = actions.first() else {
            return;
        };
        if self.phase == 0 {
            self.bid = first;
        }
        self.score = match self.case {
            Hidden => {
                let hit = (self.secret + first) % 3 == self.bid;
                0.5 * self.score + if hit { 0.5 } else { -0.5 }
            }
            Joint if actions.get(1) == Some(&first) => 1.0,
            Joint => -1.0,
            Sparse | Generated => 2.0 * (first % 97) as f64 / 96.0 - 1.0,
        };
        self.phase += 1;
    }
}

fn measure(case: Case, config: Config, chunked: bool) -> Result<(Outcome<usize>, Duration), Error> {
    let sample = |rng: &mut Rng| Trial {
        case,
        secret: (rng.next_u64() % 3) as usize,
        phase: 0,
        bid: 0,
        score: 0.0,
    };
    let start = Instant::now();
    let outcome = if chunked {
        let mut search = Session::new(0, config)?;
        while search.remaining() > 0 {
            search.rollouts(256, sample)?;
        }
        search.outcome().ok_or(Error::InvalidRoot)?
    } else {
        rollouts(0, config, sample)?
    };
    Ok((outcome, start.elapsed()))
}

fn compare(full: bool) -> Result<(), Error> {
    for case in [Hidden, Joint, Sparse, Generated] {
        for width in [Width::All, Width::Ranked, Width::Progressive] {
            let simulations = match (case, width) {
                _ if !full => 513,
                (Generated, _) | (Sparse, Width::Ranked | Width::Progressive) => 8192,
                _ => 65536,
            };
            let (mut single, mut resumed) = (Duration::ZERO, Duration::ZERO);
            for seed in 0..4 {
                let config = Config {
                    simulations,
                    width,
                    seed,
                    ..Config::default()
                };
                let (a, b) = if seed % 2 == 0 {
                    (measure(case, config, false)?, measure(case, config, true)?)
                } else {
                    let b = measure(case, config, true)?;
                    (measure(case, config, false)?, b)
                };
                assert_eq!(a.0, b.0, "{case:?} {width:?}, seed {seed}");
                single += a.1;
                resumed += b.1;
            }
            if full {
                println!(
                    "{case:?} {width:?} {simulations} × 4, single {single:?}, resumed {resumed:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn partial_last_chunk_preserves_every_report() -> Result<(), Error> {
    compare(false)
}

#[test]
#[ignore = "wall time for four seeds per case and width"]
fn compare_session_costs() -> Result<(), Error> {
    compare(true)
}
