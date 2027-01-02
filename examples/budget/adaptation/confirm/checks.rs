//! Fixed comparisons from docs/performance/budget/menus/checks/protocol.md.
//! The two candidate actions come from a single unmodified search.

use super::{Fit, Mean, Record, Result, TASKS, Task, Trial, Write, draw_seed, io, run};
use crate::tasks::{GAMMA, solve};
use arbolearn::rl::mdp::Mdp;

fn base(block: u64, task: usize, stream: u64) -> u64 {
    0x6368_6563_0000_0000 + block * 10_000_000 + task as u64 * 1_000_000 + stream * 4096
}

// Both sets of scores use the same continuation values. Aggregate every legal root row before seeing the actions that the search will propose.
fn cache(observed: &Mdp, t: &Trial) -> Result<(Vec<f64>, usize)> {
    let mut values = Vec::with_capacity(t.forecast.len());
    let mut terms = 0;
    for &a in observed.legal(t.root).ok_or("missing root")? {
        assert_eq!(a, values.len());
        terms += observed.outcomes(t.root, a).ok_or("missing row")?.len();
        values.push(observed.action_value(t.root, a, GAMMA, &t.critic)?);
    }
    assert_eq!(values.len(), t.forecast.len());
    Ok((values, terms))
}

// Attribution only. Zero-frequency outcomes disappeared during fitting.
fn minimum(observed: &Mdp, t: &Trial, action: usize) -> Result<f64> {
    let mut low = f64::INFINITY;
    for e in observed.outcomes(t.root, action).ok_or("missing action")? {
        assert!(e.probability > 0.);
        let next = if observed
            .legal(e.next)
            .ok_or("missing successor")?
            .is_empty()
        {
            0.
        } else {
            *t.critic.get(e.next).ok_or("missing critic")?
        };
        low = low.min(e.reward + GAMMA * e.discount * next);
    }
    assert!(low.is_finite());
    Ok(low)
}

#[derive(Debug, PartialEq)]
struct Checks {
    search: Record,
    model: [f64; 2],
    critic: [f64; 2],
    rows: usize,
    terms: usize,
    minima: [f64; 2],
}

fn decide([p, f, greedy, draw]: [usize; 4], model: [f64; 2], critic: [f64; 2]) -> [usize; 3] {
    let compare = |[old, new]: [f64; 2]| if new > old { f } else { p };
    [
        if greedy == p { p } else { draw },
        compare(model),
        compare(critic),
    ]
}

fn checks(fit: &Fit, task: Task, t: &Trial, seed: u64) -> Result<Checks> {
    let observed = task.critic_observations(seed)?;
    let (scores, terms) = cache(&observed, t)?;
    if task == Task::Contracts {
        assert_eq!(t.forecast, scores);
    }
    let search = run(Mean::Exact, fit, task, t, seed)?;
    let [p, f, ..] = search.actions();
    let pair = |values: &[f64]| -> Result<_> {
        Ok([
            *values.get(p).ok_or("missing prefix")?,
            *values.get(f).ok_or("missing full")?,
        ])
    };
    Ok(Checks {
        search,
        model: pair(&t.forecast)?,
        critic: pair(&scores)?,
        rows: scores.len(),
        terms,
        minima: [minimum(&t.fitted, t, f)?, minimum(&observed, t, f)?],
    })
}

const INDEX: &str =
    "block,task,stream,offset,prefix,full,greedy,draw16,veto,model,critic,lower,full_minus_prefix";
const HEADER: &str = concat!(
    "checks_root,block,task,stream,offset,fit_seed,eval_seed,draw_seed,width,",
    "prefix_visits,prefix_rows,visits,rows,prefix,full,greedy,draw16,veto,model,critic,",
    "model_prefix,model_full,critic_prefix,critic_full,model_min,critic_min,",
    "draw_prefix,draw_full,draws,veto_draws,cache_rows,cache_terms,prefix_regret,full_regret,full_minus_prefix"
);

struct Row {
    key: String,
    fit: u64,
    seed: u64,
    checks: Checks,
    decisions: [usize; 3],
    regret: [f64; 2],
}

impl Row {
    fn index(&self) -> Option<String> {
        let [p, f, g, d] = self.checks.search.actions();
        let [v, m, c] = self.decisions;
        let [a, b] = self.checks.minima;
        let [x, y] = self.regret;
        (p != f || g != f).then(|| {
            format!(
                "{},{p},{f},{g},{d},{v},{m},{c},{},{}",
                self.key,
                u8::from(b < a),
                y - x
            )
        })
    }

    fn write(&self, out: &mut impl Write) -> Result<()> {
        let run = &self.checks.search;
        write!(
            out,
            "checks_root,{},{},{},{},{}",
            self.key,
            self.fit,
            self.seed,
            draw_seed(self.seed),
            run.width
        )?;
        for c in [run.prefix, run.full] {
            write!(out, ",{},{}", c.visits, c.rows)?;
        }
        for a in run.actions().into_iter().chain(self.decisions) {
            write!(out, ",{a}")?;
        }
        for [a, b] in [self.checks.model, self.checks.critic, self.checks.minima] {
            write!(out, ",{a},{b}")?;
        }
        let draws = if let Some(pair) = run.pairs.last() {
            write!(out, ",{},{}", pair.prefix, pair.full)?;
            2 * pair.n
        } else {
            write!(out, ",-,-")?;
            0
        };
        let veto_draws = if run.greedy == run.prefix.action {
            0
        } else {
            draws
        };
        let [x, y] = self.regret;
        writeln!(
            out,
            ",{draws},{veto_draws},{},{},{x},{y},{}",
            self.checks.rows,
            self.checks.terms,
            y - x
        )?;
        Ok(())
    }
}

fn panel(mut emit: impl FnMut(Row) -> Result<()>) -> Result<()> {
    for block in 0..2 {
        for (id, task) in TASKS.into_iter().enumerate() {
            for stream in 0..32 {
                let fit_seed = base(block, id, stream);
                let fit = Fit::new(task, fit_seed)?;
                for offset in 0..128 {
                    let seed = fit_seed + 1024 + offset;
                    let t = task.trial(seed)?;
                    let checks = checks(&fit, task, &t, seed)?;
                    let actions = checks.search.actions();
                    let decisions = decide(actions, checks.model, checks.critic);
                    let [p, f, ..] = actions;
                    emit(Row {
                        key: format!("{block},{task:?},{stream},{offset}"),
                        fit: fit_seed,
                        seed,
                        checks,
                        decisions,
                        regret: [t.regret(p)?, t.regret(f)?],
                    })?;
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "both preregistered blocks of veto and cache comparisons"]
fn confirm_checks_panel() -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "{HEADER}")?;
    panel(|row| row.write(&mut out))?;
    out.flush()?;
    Ok(())
}

#[test]
#[ignore = "recreate all disagreements, including equal returns and greedy-only changes"]
fn replay_confirm_checks_cases() -> Result<()> {
    let archive = crate::tests::archived("docs/performance/budget/menus/checks/cases.csv")?;
    let mut cases = archive.lines();
    assert_eq!(cases.next(), Some(INDEX));
    panel(|row| {
        if let Some(actual) = row.index() {
            assert_eq!(cases.next(), Some(actual.as_str()));
        }
        Ok(())
    })?;
    assert!(cases.next().is_none());
    Ok(())
}

#[test]
fn confirm_checks_skip_only_on_positive_support_for_prefix() {
    let equal = [1., 1.];
    let better = [1., 1.0_f64.next_up()];
    assert_eq!(decide([2, 1, 2, 1], equal, better), [2, 2, 1]);
    assert_eq!(decide([2, 1, 0, 1], better, equal), [1, 1, 2]);
    assert_eq!(decide([2, 1, 1, 2], equal, equal), [2, 2, 2]);
}

#[test]
fn confirm_checks_reconstruct_the_original_critic() -> Result<()> {
    for task in TASKS {
        for seed in 510_000..510_004 {
            let t = task.trial(seed)?;
            let observed = task.critic_observations(seed)?;
            assert_eq!(solve(&observed)?, t.critic);
            assert_eq!(cache(&t.fitted, &t)?.0, t.forecast);
            if task == Task::Contracts {
                assert_eq!(cache(&observed, &t)?.0, t.forecast);
            }
        }
    }
    Ok(())
}

#[test]
fn confirm_checks_do_not_use_evaluation_labels_on_old_reversals() -> Result<()> {
    let task = Task::Cliff;
    for (stream, offset) in [(18, 70), (21, 100), (22, 70)] {
        let old = 0x7461_696c_0000_0000 + 1_000_000 + stream * 4096;
        let fit = Fit::new(task, old)?;
        let seed = old + 1024 + offset;
        let mut t = task.trial(seed)?;
        let expected = checks(&fit, task, &t, seed)?;
        assert_eq!(expected.search.prefix.action, 0);
        assert_eq!(expected.search.full.action, 3);
        assert_eq!(expected.search.greedy, 0);
        t.truth.clear();
        t.verifier.clear();
        assert_eq!(checks(&fit, task, &t, seed)?, expected);
    }
    Ok(())
}

// Retrospective diagnostic on the largest Veto loss. Freeze the tree and continuation, then change one part of the cached comparison at a time.
#[test]
fn confirm_checks_missing_fall_on_the_incumbent() -> Result<()> {
    use arbolearn::rl::mdp::Branch;

    let task = Task::Cliff;
    let start = base(1, 1, 16);
    let seed = start + 1024 + 107;
    let t = task.trial(seed)?;
    let row = checks(&Fit::new(task, start)?, task, &t, seed)?;
    let actions = row.search.actions();
    assert_eq!(actions, [2, 0, 2, 0]);
    assert_eq!(decide(actions, row.model, row.critic), [2, 2, 0]);
    let [p, f, ..] = actions;
    assert!(t.regret(p)? > 33. && t.regret(f)? == 0.);

    let observed = task.critic_observations(seed)?;
    let covered = |left: &[Branch], right: &[Branch]| {
        left.iter().filter(|e| e.reward != -100.).all(|e| {
            right
                .iter()
                .any(|r| (e.next, e.reward, e.discount) == (r.next, r.reward, r.discount))
        })
    };
    for action in [p, f] {
        let a = t.fitted.outcomes(t.root, action).ok_or("missing fit")?;
        let b = observed
            .outcomes(t.root, action)
            .ok_or("missing observations")?;
        assert!(covered(a, b) && covered(b, a));
        assert!(a.iter().all(|e| e.reward != -100.));
        if action == f {
            assert!(b.iter().all(|e| e.reward != -100.));
        }
    }
    let mut mass = 0.;
    let fall = minimum(&observed, &t, p)?;
    for e in observed.outcomes(t.root, p).ok_or("missing prefix")? {
        if e.reward == -100. {
            assert_eq!(
                e.reward + GAMMA * e.discount * t.critic.get(e.next).ok_or("missing value")?,
                fall
            );
            mass += e.probability;
        }
    }
    assert!(mass > 0. && mass < 1.);
    let [old_p, old_f] = row.model;
    let [new_p, new_f] = row.critic;
    let restored = (1. - mass) * old_p + mass * fall;
    let without = (new_p - mass * fall) / (1. - mass);
    assert!(old_p > old_f && restored < old_f);
    // Changing P's ordinary frequencies alone keeps P. Changing F's frequencies reverses the comparison even without a fall in P.
    assert!(without > old_f && new_f > old_p && new_f > without);
    println!(
        "incumbent,{},{mass},{fall},{restored},{without},{old_p},{old_f},{new_p},{new_f}",
        t.root
    );
    Ok(())
}
