//! Compare each candidate with its own primitive actor. Keep rejected policies and episodes without an invocation.

use super::{Fit, Play, Result, paired};
use arbolearn::root::Branch;

const LABELS: [(char, char, char); 6] = [
    ('u', 'u', 'u'),
    ('p', 'p', 'u'),
    ('g', 'g', 'p'),
    ('w', 'g', 'g'),
    ('l', 'p', 'p'),
    ('n', 'p', 'p'),
];

#[derive(Default)]
pub(super) struct Summary {
    raw: Vec<f64>,
    returns: Vec<f64>,
    changes: Vec<f64>,
    contrast: Vec<f64>,
    steps: usize,
    decisions: usize,
    offers: usize,
    queries: u64,
    starts: usize,
    option_steps: usize,
    active: usize,
    checks: usize,
    interrupts: usize,
    failures: usize,
    timeouts: usize,
    recovered: usize,
    forgone: usize,
}

impl Summary {
    pub fn add(&mut self, attempt: Play, base: Play, other: Play) {
        let gain = difference(attempt, base);
        let original = difference(other, base);
        self.changes.push(gain);
        self.contrast.push(difference(attempt, other));
        self.raw.push(attempt.score.raw);
        self.returns.push(attempt.score.value);
        self.steps += attempt.score.steps;
        self.decisions += attempt.score.decisions;
        self.offers += attempt.offers;
        self.queries += attempt.queries;
        self.starts += attempt.starts;
        self.option_steps += attempt.option_steps;
        self.active += usize::from(attempt.starts > 0);
        self.checks += attempt.checks;
        self.interrupts += attempt.interrupts;
        // Lakes and the door pay one on success. Every completed cliff episode reaches the goal with negative reward.
        self.failures += usize::from(!attempt.terminated || attempt.score.raw == 0.);
        self.timeouts += usize::from(!attempt.terminated);
        self.recovered += usize::from(original < 0. && gain >= 0.);
        self.forgone += usize::from(original > 0. && gain <= 0.);
    }

    pub fn costs(&self, review: bool) -> String {
        let mut out = format!(
            "{},{},{},{},{},{},{}",
            self.steps,
            self.decisions,
            self.offers,
            self.queries,
            self.starts,
            self.option_steps,
            self.active
        );
        if review {
            out.push_str(&format!(",{},{}", self.checks, self.interrupts));
        }
        out
    }

    pub fn gain(&self) -> Result<f64> {
        Ok(Branch::from_returns((), &self.changes)?.value)
    }

    pub fn report(&self, first: u64, review: bool) -> Result<String> {
        let raw = Branch::from_returns((), &self.raw)?.value;
        let j = Branch::from_returns((), &self.returns)?.value;
        let (delta, se) = paired::estimate(&self.changes);
        let (index, worst) = self
            .changes
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .ok_or("no pairs")?;
        let seed = first + 20_000 + index as u64;
        let wins = self.changes.iter().filter(|&&v| v > 0.).count();
        let losses = self.changes.iter().filter(|&&v| v < 0.).count();
        let ties = self.changes.len() - wins - losses;
        let (gain, error) = paired::estimate(&self.contrast);
        let better = self.contrast.iter().filter(|&&v| v > 0.).count();
        let worse = self.contrast.iter().filter(|&&v| v < 0.).count();
        let mut out = format!(
            "{raw},{j},{},{},{},{delta},{se},{wins},{ties},{losses},{seed},{worst},{gain},{error},{better},{worse}",
            self.costs(review),
            self.failures,
            self.timeouts
        );
        if review {
            out.push_str(&format!(",{},{}", self.recovered, self.forgone));
        }
        Ok(out)
    }
}

pub(super) fn difference(a: Play, b: Play) -> f64 {
    let gain = a.score.value - b.score.value;
    // Regrouping the very same primitive rewards can change the last bits.
    let tol = 64. * f64::EPSILON * (1. + a.score.value.abs() + b.score.value.abs());
    if gain.abs() <= tol { 0. } else { gain }
}

fn summarize(rows: &[[Play; 6]]) -> [Summary; 6] {
    let mut totals: [Summary; 6] = Default::default();
    for &[u, p, g, w, l, n] in rows {
        let pairs = [(u, u), (p, u), (g, p), (w, g), (l, p), (n, p)];
        for (total, (attempt, base)) in totals.iter_mut().zip(pairs) {
            total.add(attempt, base, w);
        }
    }
    totals
}

#[derive(Default)]
pub(super) struct Choice {
    selected: char,
    gain: f64,
    steps: usize,
    active: usize,
}

pub(super) fn select(validation: &[[Play; 6]]) -> Result<[Choice; 6]> {
    let mut choices: [Choice; 6] = Default::default();
    for ((choice, trial), (label, actor, _)) in
        choices.iter_mut().zip(summarize(validation)).zip(LABELS)
    {
        let gain = trial.gain()?;
        *choice = Choice {
            selected: if gain > 0. { label } else { actor },
            gain,
            steps: trial.steps,
            active: trial.active,
        };
    }
    Ok(choices)
}

pub(super) fn header() {
    println!(
        "\ntask,block,train_steps,p_keys,p_covered,g_keys,g_covered,arm,actor,base,validation_n,validation_steps,validation_active,validation_gain,selected,test_n,raw,j,steps,decisions,offers,queries,starts,option_steps,active,failures,timeouts,delta,se,wins,ties,losses,worst_seed,worst_delta,vs_w,vs_w_se,vs_w_wins,vs_w_losses"
    );
}

pub(super) fn rows(
    name: &str,
    block: u64,
    fit: &Fit,
    validation: &[[Play; 6]],
    choices: &[Choice; 6],
    test: &[[Play; 6]],
) -> Result<()> {
    let training = format!(
        "{},{},{},{},{}",
        fit.steps,
        fit.full.keys,
        fit.full.best.len(),
        fit.global.keys,
        fit.global.best.len()
    );
    for (((label, actor, base), choice), total) in
        LABELS.into_iter().zip(choices).zip(summarize(test))
    {
        let valid = format!(
            "{},{},{},{},{}",
            validation.len(),
            choice.steps,
            choice.active,
            choice.gain,
            choice.selected
        );
        let results = total.report(block * 100_000, false)?;
        println!(
            "{name},{block},{training},{label},{actor},{base},{valid},{},{results}",
            test.len()
        );
    }
    Ok(())
}
