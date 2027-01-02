//! Calibrate a controller at each cost ceiling with a single streaming
//! pass. Labels enter the score only after choosing the move.

use super::*;
use arbolearn_validation::{PairedGate, Panel, Screen};

const BUDGETS: [u32; 5] = [10, 50, 100, 500, 1000];
const NAMES: [&str; 4] = ["played", "keep", "covered", "learned"];
const CANDIDATES: usize = BUDGETS.len() * NAMES.len();

fn row(p: Position, noise: f64, reader: &Readout) -> Result<[f64; CANDIDATES]> {
    let mut tree = Search::new(
        p,
        Config {
            interior: Interior::Uct {
                c: std::f64::consts::SQRT_2,
            },
            ..Config::default()
        },
    );
    let mut scores = [0.; CANDIDATES];
    let [_, keep, _, _, _, _, _, covered, _] = policies();
    let rules = [keep, covered];
    for (budget, dest) in BUDGETS
        .into_iter()
        .zip(scores.as_chunks_mut::<{ NAMES.len() }>().0)
    {
        extend(&mut tree, noise, budget)?;
        let out = tree.outcome();
        let [a, b]: [_; 2] = out
            .tree_targets_many(&rules)?
            .try_into()
            .map_err(|_| "missing tree policy")?;
        let actions = [
            out.played_action(),
            chosen(a),
            chosen(b),
            Some(reader.choice(&out)?.action),
        ];
        for (score, action) in dest.iter_mut().zip(actions) {
            *score = f64::from(preserves(p, action.ok_or("missing action")?));
        }
    }
    Ok(scores)
}

// Compare three different safety questions. Each analysis has its own
// 5% family risk, split equally between games. Choose the reference
// convention before calibration. Choosing among the three from the
// test scores would invalidate the guarantee.
const RISK: f64 = 0.025;

struct AtCap {
    // The played move at this cap comes first. Break any remaining
    // ties by increasing cost and then by the fixed reader order.
    order: Vec<usize>,
    panel: Panel,
}

impl AtCap {
    fn new(cap: usize) -> Result<Self> {
        let total: usize = (1..=BUDGETS.len()).map(|i| i * NAMES.len() - 1).sum();
        let base = cap * NAMES.len();
        let n = base + NAMES.len();
        let order = std::iter::once(base)
            .chain((0..n).filter(|&i| i != base))
            .collect();
        let risk = RISK * (n - 1) as f64 / total as f64;
        let panel = PairedGate::new(0. ..=1., risk)?.panel(n)?;
        Ok(Self { order, panel })
    }

    fn observe(&mut self, row: &[f64; CANDIDATES]) -> Result<()> {
        let mut scores = [0.; CANDIDATES];
        for (slot, &index) in scores.iter_mut().zip(&self.order) {
            *slot = *row.get(index).ok_or("unknown candidate")?;
        }
        self.panel.observe(scores.split_at(self.order.len()).0)?;
        Ok(())
    }

    fn choose(&self) -> Result<usize> {
        let screen = self.panel.screen()?;
        let winner = screen.incumbents().last().ok_or("empty cap")?;
        Ok(*self.order.get(winner).ok_or("unknown winner")?)
    }
}

fn calibrate(
    seeds: std::ops::Range<u64>,
    mixed: bool,
    noise: f64,
    reader: &Readout,
    checkpoints: &[u32],
) -> Result<Vec<Frozen>> {
    let mut snapshots = Vec::new();
    let mut at = checkpoints.iter().copied().peekable();
    let costs = BUDGETS
        .into_iter()
        .flat_map(|b| [b; NAMES.len()])
        .collect::<Vec<_>>();
    let mut panel = PairedGate::new(0. ..=1., RISK)?.budget_panel(&costs)?;
    let mut caps = (0..BUDGETS.len())
        .map(AtCap::new)
        .collect::<Result<Vec<_>>>()?;
    for seed in seeds {
        let p = Position {
            mixed,
            ..Position::new(seed)
        };
        let scores = row(p, noise, reader)?;
        panel.observe(&scores)?;
        for cap in &mut caps {
            cap.observe(&scores)?;
        }
        if let Some(samples) = at.next_if(|&n| u64::from(n) == panel.rows()) {
            let screen = panel.baseline().screen()?;
            let previous = panel
                .choices()?
                .into_iter()
                .map(|choice| choice.index)
                .collect();
            let fixed = selected(&screen).collect();
            let at_cap = caps.iter().map(AtCap::choose).collect::<Result<Vec<_>>>()?;
            snapshots.push(Frozen {
                samples,
                screen,
                winners: [fixed, at_cap, previous],
                reports: Default::default(),
            });
        }
    }
    if at.next().is_some() {
        return Err("missing calibration prefix".into());
    }
    Ok(snapshots)
}

struct Frozen {
    samples: u32,
    screen: Screen,
    winners: [Vec<usize>; 3],
    reports: [[[u32; 7]; BUDGETS.len()]; 3],
}

fn selected(screen: &Screen) -> impl Iterator<Item = usize> + '_ {
    screen
        .incumbents()
        .skip(NAMES.len() - 1)
        .step_by(NAMES.len())
}

pub(in super::super) fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let start = args.next().as_deref().unwrap_or("0").parse::<u32>()?;
    let samples = args.next().as_deref().unwrap_or("1000").parse::<u32>()?;
    let noise = args.next().as_deref().unwrap_or("0.2").parse::<f64>()?;
    let checkpoints = match args.next() {
        Some(lengths) => lengths
            .split(',')
            .map(str::parse::<u32>)
            .collect::<std::result::Result<Vec<_>, _>>()?,
        None => vec![samples],
    };
    if samples == 0
        || !(0. ..=0.5).contains(&noise)
        || args.next().is_some()
        || checkpoints.contains(&0)
        || !checkpoints.is_sorted_by(|a, b| a < b)
    {
        return Err(
            "expected --screen [start [samples [flip [increasing calibration sizes]]]]".into(),
        );
    }
    let first = u64::from(start);
    let last = u64::from(start.checked_add(samples).ok_or("seed overflow")?);
    let calibration = u64::from(
        start
            .checked_add(*checkpoints.last().ok_or("missing calibration size")?)
            .ok_or("calibration seed overflow")?,
    );
    let split = |id: u64| (id << 32) + first..(id << 32) + if id == 2 { calibration } else { last };
    println!(
        "Train {:?}, calibrate {:?}, test {:?}, flip {noise}",
        split(1),
        split(2),
        split(0)
    );
    println!(
        "game samples reference cap reader visits calibration_hits test_hits played_at_cap gained lost previous_hits gained_previous lost_previous"
    );
    for (mixed, name) in [(false, "single"), (true, "mixed")] {
        let reader = train(split(1), mixed, &Estimate { noise })?;
        let mut frozen = calibrate(split(2), mixed, noise, &reader, &checkpoints)?;
        for seed in split(0) {
            let p = Position {
                mixed,
                ..Position::new(seed)
            };
            let scores = row(p, noise, &reader)?;
            for snapshot in &mut frozen {
                snapshot.evaluate(&scores)?;
            }
        }
        for snapshot in frozen {
            snapshot.report(name)?;
        }
    }
    Ok(())
}

impl Frozen {
    fn evaluate(&mut self, scores: &[f64; CANDIDATES]) -> Result<()> {
        for (winners, report) in self.winners.iter().zip(&mut self.reports) {
            let mut last = *scores.first().ok_or("missing fallback")? > 0.;
            for ((base, &winner), counts) in scores
                .as_chunks::<{ NAMES.len() }>()
                .0
                .iter()
                .zip(winners)
                .zip(report)
            {
                let played = *base.first().ok_or("missing reference")? > 0.;
                let hit = *scores.get(winner).ok_or("missing selection")? > 0.;
                for (total, event) in counts.iter_mut().zip([
                    hit,
                    played,
                    hit && !played,
                    !hit && played,
                    last,
                    hit && !last,
                    !hit && last,
                ]) {
                    *total += u32::from(event);
                }
                last = hit;
            }
        }
        Ok(())
    }
    fn report(self, name: &str) -> Result<()> {
        let samples = self.samples;
        for ((reference, indices), report) in ["first", "cap", "previous"]
            .into_iter()
            .zip(self.winners)
            .zip(self.reports)
        {
            for ((cap, index), counts) in BUDGETS.into_iter().zip(indices).zip(report) {
                let reader = NAMES.get(index % NAMES.len()).ok_or("unknown reader")?;
                let visits = BUDGETS.get(index / NAMES.len()).ok_or("unknown budget")?;
                let mean = self
                    .screen
                    .branches()
                    .get(index)
                    .ok_or("missing validation score")?
                    .value;
                let hits = (mean * f64::from(self.samples)).round() as u32;
                let [test, played, gained, lost, prev, up, down] = counts;
                println!(
                    "{name} {samples} {reference} {cap} {reader} {visits} {hits} {test} {played} {gained} {lost} {prev} {up} {down}"
                );
            }
        }
        Ok(())
    }
}

#[test]
fn nested_search_scores_match_searches_from_scratch() -> Result<()> {
    let noise = 0.2;
    for mixed in [false, true] {
        let reader = Readout::known(mixed, noise);
        let p = Position {
            mixed,
            ..Position::new(921)
        };
        let scores = row(p, noise, &reader)?;
        for (budget, actual) in BUDGETS
            .into_iter()
            .zip(scores.as_chunks::<{ NAMES.len() }>().0.iter())
        {
            let tree = search(p, std::f64::consts::SQRT_2, noise, budget)?;
            let out = tree.outcome();
            let [_, keep, _, _, _, _, _, covered, _] = policies();
            let moves = [
                out.played_action(),
                chosen(out.tree_targets(keep)?),
                chosen(out.tree_targets(covered)?),
                Some(reader.choice(&out)?.action),
            ];
            assert_eq!(
                *actual,
                moves.map(|a| f64::from(a.is_some_and(|x| preserves(p, x))))
            );
        }
    }
    Ok(())
}

#[test]
fn each_cap_falls_back_to_its_own_action_and_can_choose_a_cheaper_one() -> Result<()> {
    for rank in 0..BUDGETS.len() {
        let mut cap = AtCap::new(rank)?;
        let base = rank * NAMES.len();
        let mut scores = [0.; CANDIDATES];
        scores.split_at_mut(base + NAMES.len()).1.fill(1.);
        cap.observe(&scores)?;
        assert_eq!(cap.choose()?, base);
        let challenger = usize::from(rank == 0);
        *scores.get_mut(challenger).ok_or("missing challenger")? = 1.;
        for _ in 0..64 {
            cap.observe(&scores)?;
        }
        assert_eq!(cap.choose()?, challenger);
    }
    Ok(())
}

#[test]
fn report_tracks_both_played_and_the_previous_choice() -> Result<()> {
    let mut panel = PairedGate::new(0. ..=1., RISK)?.panel(CANDIDATES)?;
    let mut scores = [0.; CANDIDATES];
    *scores.get_mut(1).ok_or("missing reader")? = 1.;
    panel.observe(&scores)?;
    let mut snapshot = Frozen {
        samples: 1,
        screen: panel.screen()?,
        winners: std::array::from_fn(|_| vec![1, 1, 8, 8, 8]),
        reports: Default::default(),
    };
    snapshot.evaluate(&scores)?;
    for [first, same, lower, _, _] in snapshot.reports {
        assert_eq!(first, [1, 0, 1, 0, 0, 1, 0]);
        assert_eq!(same, [1, 0, 1, 0, 1, 0, 0]);
        assert_eq!(lower, [0, 0, 0, 0, 1, 0, 1]);
    }
    Ok(())
}
