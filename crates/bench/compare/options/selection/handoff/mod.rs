//! Add both priority orders of two discovered skills to a balanced validation menu. Pay for every rollout, including orders that never use their backup.

use super::{
    BranchSamples, CAPS, Demonstration, LIMIT, Mdp, Menu, RangeInclusive, Result, Round, Skills,
    Study, Target, View, charge_round, labels, masked_argmax, oracle, prefix, present, run,
    settle_round, validation_seed,
};
use crate::adapt::{Score, prioritized};
use arbolearn::rl::{options::Combined, planning::InferenceCounts};

pub(super) mod reuse;
mod tests;

type Pair<'a> = Combined<&'a Skills<usize>, &'a Skills<usize>>;

// Each discovery slot uses ID 4 in isolation. Fit the same paths with a fresh ID for the second controller and verify that only the ID changed.
fn distinct(menu: &Menu, paths: &[Demonstration<usize>]) -> Result<Option<Skills<usize>>> {
    if menu.width() < 2 {
        return Ok(None);
    }
    let [_, _, route] = Skills::discovery_menu(paths, &[5])?;
    let mut expected = menu.k.entries().first().ok_or("missing route")?.clone();
    expected.id = 5;
    assert_eq!(route.entries(), [expected]);
    Ok(Some(route))
}

#[derive(Default)]
struct Extra {
    gains: BranchSamples,
    work: usize,
    decisions: usize,
    used: usize,
    starts: usize,
}

impl Extra {
    fn add(&mut self, (score, starts): (Score, usize), base: f64, alone: f64) -> Result<()> {
        let gain = score.value - base;
        if starts == 0 {
            // A different option ID or menu width must not change the fallback draws when this priority order never switches.
            assert_eq!(gain.to_bits(), alone.to_bits());
        }
        self.gains.observe(gain)?;
        self.work += score.steps;
        self.decisions += score.decisions;
        self.used += usize::from(starts > 0);
        self.starts += starts;
        Ok(())
    }

    fn mean(&self) -> Result<f64> {
        Ok(if self.gains.visits() == 0 {
            0.
        } else {
            self.gains.branch(())?.value
        })
    }

    fn report(&self) -> String {
        format!(
            "{},{},{},{}",
            self.work, self.decisions, self.used, self.starts
        )
    }
}

struct Validation<'a> {
    block: u64,
    pair: Option<Pair<'a>>,
    // The two caps share exactly the same prefix of validation starts.
    played: Vec<[(Score, usize); 2]>,
}

impl Validation<'_> {
    // H uses the same U, O, and K episodes as C, plus two complete trajectories per round for the two possible priority orders.
    fn choose(
        &mut self,
        task: &impl Target,
        menu: &Menu,
        shared: &[Round],
        cap: usize,
    ) -> Result<(usize, String)> {
        let expanded = self.pair.is_some();
        assert_eq!(expanded, menu.width() == 2);
        let bound = if expanded {
            5 * LIMIT
        } else {
            menu.quote(true)
        };
        let mut remaining = cap as u64;
        let mut ok = Extra::default();
        let mut ko = Extra::default();
        let mut n = 0;
        let mut decisions = 0;
        while let Some(order) = charge_round(&mut remaining, bound) {
            let sample = shared.get(n).ok_or("short shared prefix")?;
            let mut cost = sample.steps;
            decisions += sample.decisions;
            if let Some(pair) = &self.pair {
                if n == self.played.len() {
                    let seed = validation_seed(self.block, n);
                    self.played.push([
                        prioritized(task, pair.clone(), &[4, 5], seed)?,
                        prioritized(task, pair.clone(), &[5, 4], seed)?,
                    ]);
                }
                let &[left, right] = self.played.get(n).ok_or("missing order")?;
                ok.add(left, sample.baseline, sample.o)?;
                ko.add(right, sample.baseline, sample.k)?;
                cost += left.0.steps + right.0.steps;
                decisions += left.0.decisions + right.0.decisions;
            }
            settle_round(order, cost)?;
            n += 1;
        }
        let spent = cap - remaining as usize;
        let matched = shared.get(..n).ok_or("short matched prefix")?;
        let common = matched.iter().map(|r| r.steps).sum::<usize>();
        assert_eq!(spent, common + ok.work + ko.work);
        assert!(bound == 0 || cap - spent < bound);
        let [_, o, k] = Menu::scores(matched)?;
        let (a, b) = (ok.mean()?, ko.mean()?);
        let legal = [true, present(&menu.o), present(&menu.k), expanded, expanded];
        let (winner, _) = masked_argmax(&[0., o, k, a, b], None, Some(&legal))?;
        let pick = ["u", "o", "k", "ok", "ko"]
            .get(winner)
            .ok_or("unknown order")?;
        Ok((
            n,
            format!(
                "{n},{spent},{decisions},{o},{k},{a},{b},{pick},{},{}",
                ok.report(),
                ko.report()
            ),
        ))
    }
}

// Count physical states using their actual masks after freezing the choices.
// Two distinct hidden states can therefore contribute the same visible key.
fn coverage(model: &Mdp, project: fn(View) -> View, menu: &Menu) -> Result<[usize; 4]> {
    let (mut left, mut right, mut both, mut conflict) = (0, 0, 0, 0);
    for state in 0..model.states() {
        let legal = model.legal(state).ok_or("missing state")?;
        let view = project(View::new(state, legal.to_vec()));
        match (
            oracle::primitive(&menu.o, &view, false)?,
            oracle::primitive(&menu.k, &view, false)?,
        ) {
            (Some(a), Some(b)) => {
                both += 1;
                conflict += usize::from(a != b);
            }
            (Some(_), None) => left += 1,
            (None, Some(_)) => right += 1,
            (None, None) => {}
        }
    }
    Ok([left, right, both, conflict])
}

pub(super) fn trial(
    name: &str,
    block: u64,
    task: &impl Target,
    model: &Mdp,
    project: fn(View) -> View,
    paths: &[Demonstration<usize>],
    counts: InferenceCounts,
) -> Result<()> {
    let menu = Menu::fit(paths)?;
    let route = distinct(&menu, paths)?;
    let mut validation = Validation {
        block,
        pair: route
            .as_ref()
            .map(|k| Combined::new(&menu.o, k))
            .transpose()?,
        played: Vec::new(),
    };
    let split = menu.stream(task, block, false)?;
    let shared = menu.stream(task, block, true)?;
    let mut reports = Vec::new();
    for cap in CAPS {
        let disjoint = prefix(&split, cap, menu.quote(false))?;
        let common = prefix(&shared, cap, menu.quote(true))?;
        let (n, h) = validation.choose(task, &menu, common, cap)?;
        // F removes both orders while keeping the very same paid O/K pairs.
        let matched = common.get(..n).ok_or("short control")?;
        let d = menu.decide(disjoint)?;
        let c = menu.decide(common)?;
        let f = menu.decide(matched)?;
        reports.push(format!("{cap},{d},{c},{f},{h}"));
    }

    let audit = oracle::Audit::new(model.clone(), project);
    let route = route.as_ref().unwrap_or(&menu.k);
    let u = audit.value(None)?;
    let o = audit.value(Some(&menu.o))?;
    let k = audit.value(Some(&menu.k))?;
    let ok = audit.prioritized(&[&menu.o, route])?;
    let ko = audit.prioritized(&[route, &menu.o])?;
    let [left, right, both, conflict] = coverage(model, project, &menu)?;
    if right == 0 {
        assert_eq!(ok, o);
    }
    if left == 0 {
        assert_eq!(ko, k);
    }
    let a = labels(&menu.o, model.states())?;
    let b = labels(&menu.k, model.states())?;
    for report in reports {
        println!(
            "{name},{block},{},{},{a},{b},{u},{o},{k},{ok},{ko},{left},{right},{both},{conflict},{report}",
            counts.initial_rows, counts.recurrent_rows
        );
    }
    Ok(())
}

fn panel(blocks: RangeInclusive<u64>) -> Result<()> {
    let mut fields = String::from(
        "task,block,steps,rows,o,k,u_j,o_j,k_j,ok_j,ko_j,o_only,k_only,both,conflict,cap",
    );
    for arm in ["d", "c", "f"] {
        for metric in ["n", "work", "decisions", "o", "k", "pick"] {
            fields.push_str(&format!(",{arm}_{metric}"));
        }
    }
    fields.push_str(",h_n,h_work,h_decisions,h_o,h_k,h_ok,h_ko,h_pick");
    for arm in ["h_ok", "h_ko"] {
        for metric in ["work", "decisions", "used", "starts"] {
            fields.push_str(&format!(",{arm}_{metric}"));
        }
    }
    println!("\n{fields}");
    run(blocks, Study::Handoff)
}

#[test]
#[ignore = "independent smoke"]
fn smoke() -> Result<()> {
    panel(999..=999)
}

#[test]
#[ignore = "first skill handoff panel"]
fn first() -> Result<()> {
    panel(1001..=1064)
}

#[test]
#[ignore = "second skill handoff panel"]
fn second() -> Result<()> {
    panel(1065..=1128)
}
