//! Compare the population update with the public root rules and a separate moment calculation.

use super::*;
use crate::root::{Branch, Rule};

fn ref_gaussian<A: AsRef<[f64]>>(
    policy: &[(A, f64)],
    dim: usize,
    floor: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let active: Vec<(&[f64], f64)> = policy
        .iter()
        .filter(|(_, p)| *p > 0.0)
        .map(|(a, p)| (a.as_ref(), *p))
        .collect();
    let total: f64 = active.iter().map(|(_, p)| *p).sum();
    let (mut mu, mut dev, mut scales) = (vec![0.0; dim], vec![0.0; dim], vec![0.0_f64; dim]);
    for j in 0..dim {
        let s = active.iter().fold(0.0_f64, |m, (a, _)| m.max(a[j].abs()));
        let k = if s > 1e100 {
            2.0_f64.powi(-600)
        } else if s > 0.0 && s < 1e-100 {
            2.0_f64.powi(600)
        } else {
            1.0
        };
        let m: f64 = active.iter().map(|(a, p)| (*p / total) * (a[j] * k)).sum();
        let v: f64 = active
            .iter()
            .map(|(a, p)| (*p / total) * (a[j] * k - m).powi(2))
            .sum();
        (mu[j], dev[j], scales[j]) = (m / k, (v.sqrt() / k).min(s).max(floor), s);
    }
    (mu, dev, scales)
}
fn assert_moments(cem: &CrossEntropy, mu: &[f64], dev: &[f64], scales: &[f64]) {
    let floor = cem.config().floor;
    assert_eq!(
        (cem.center().len(), cem.deviation().len()),
        (mu.len(), dev.len())
    );
    for (i, ((&c, &d), (&m, &e))) in cem
        .center()
        .iter()
        .zip(cem.deviation())
        .zip(mu.iter().zip(dev))
        .enumerate()
    {
        let tol = 1e-11 * scales[i].max(floor).max(1e-30);
        assert!(
            c.is_finite()
                && (c - m).abs() <= tol
                && d.is_finite()
                && d >= floor
                && (d - e).abs() <= tol,
            "coord {i}: ({c},{d}) vs ({m},{e})"
        );
    }
}
fn check_distill<A: AsRef<[f64]>>(
    base: &CrossEntropy,
    target: &TrainingTargets<A>,
) -> (CrossEntropy, Vec<f64>) {
    let mut cem = base.clone();
    cem.distill(target).unwrap();
    assert_eq!(
        (cem.state().stream, cem.config()),
        (base.state().stream, base.config())
    );
    let (mu, dev, scales) = ref_gaussian(&target.policy, base.center().len(), base.config().floor);
    assert_moments(&cem, &mu, &dev, &scales);
    (cem, scales)
}
fn check_step_vs_elite(mut stepped: CrossEntropy, scores: &[f64]) {
    let (before, mut pop) = (stepped.clone(), Vec::new());
    let out = stepped
        .step_batch(|xs, _| {
            pop = xs.to_vec();
            Ok::<_, ()>(scores.to_vec())
        })
        .unwrap();
    assert_ne!(stepped.state().stream, before.state().stream);
    if scores.iter().all(|&q| q == scores[0]) {
        assert_eq!(
            (stepped.center(), stepped.deviation()),
            (before.center(), before.deviation())
        );
        let mut alt = before.clone();
        let alt_out = alt
            .step_batch(|xs, _| Ok::<_, ()>((0..xs.len()).map(|i| i as f64).collect()))
            .unwrap();
        assert_eq!(
            (out.best, out.cutoff, out.seed, stepped.state().stream),
            (scores[0], scores[0], alt_out.seed, alt.state().stream)
        );
        return;
    }
    let target = Rule::Elite(before.config().elite)
        .targets(
            0,
            pop.iter()
                .zip(scores)
                .map(|(x, &q)| Branch::new(x.as_slice(), q)),
        )
        .unwrap();
    let (distilled, scales) = check_distill(&before, &target);
    assert_moments(&stepped, distilled.center(), distilled.deviation(), &scales);
}

#[test]
fn distill_matches_reference_on_sparse_and_mcts_targets() {
    let cfg = CemConfig {
        population: 6,
        elite: 2,
        floor: 0.3,
    };
    let base = CrossEntropy::new([1.0, -2.0, 0.5], 1.2, cfg, 7).unwrap();
    let sparse = TrainingTargets {
        policy: vec![
            ([1e200, -1e200, 1e200], 0.0),
            ([2.0, 5.0, -1.0], 0.125),
            ([2.0, 5.0, -1.0], 0.25),
            ([-4.0, 5.0, -0.9], 0.625),
            ([-1e150, 9e9, 0.0], 0.0),
        ],
        value: None::<f64>,
    };
    let (a, _) = check_distill(&base, &sparse);
    let (b, _) = check_distill(
        &base,
        &TrainingTargets {
            policy: vec![([2.0, 5.0, -1.0], 0.375), ([-4.0, 5.0, -0.9], 0.625)],
            value: None::<f64>,
        },
    );
    assert_eq!((a.deviation()[1], a.deviation()[2]), (cfg.floor, cfg.floor));
    assert_moments(&a, b.center(), b.deviation(), &[4.0, 5.0, 1.0]);
    let (ext, _) = check_distill(
        &CrossEntropy::new([0.0], 1.0, cfg, 9).unwrap(),
        &TrainingTargets {
            policy: vec![([f64::MAX], 0.5), ([-f64::MAX], 0.5), ([0.0], 0.0)],
            value: None::<f64>,
        },
    );
    assert_eq!(
        (ext.center(), ext.deviation()),
        (&[0.0][..], &[f64::MAX][..])
    );
    let branches = [
        Branch {
            action: [-3.0, 1.0, 4.0],
            value: 2.0,
            visits: 0,
        },
        Branch {
            action: [1.0, -2.0, 0.0],
            value: 5.0,
            visits: 3,
        },
        Branch {
            action: [5.0, 4.0, -2.0],
            value: 5.0,
            visits: 1,
        },
        Branch {
            action: [2.0, 0.0, 1.0],
            value: 2.0,
            visits: 0,
        },
    ];
    for rule in [
        Rule::Visits,
        Rule::GREEDY,
        Rule::EpsilonGreedy(0.25),
        Rule::Boltzmann(0.75),
        Rule::Elite(3),
    ] {
        check_distill(&base, &rule.targets(0, branches).unwrap());
    }
}

#[test]
fn step_batch_matches_elite_on_every_three_score_population_through_five() {
    for (idx, scores) in [
        [3.5; 6],
        [6., 5., 4., 3., 2., 1.],
        [5., 5., 5., 5., 1., 0.],
        [9., 4., 4., 4., 1., 0.],
        [9., 8., 1., 1., 1., 1.],
        [2., 5., 2., 5., 2., 0.],
    ]
    .iter()
    .enumerate()
    {
        for elite in [1, 2, 3, 5] {
            check_step_vs_elite(
                CrossEntropy::new(
                    [-1.0, 0.0, 2.0],
                    1.5,
                    CemConfig {
                        population: 6,
                        elite,
                        floor: 0.4,
                    },
                    10 + idx as u64,
                )
                .unwrap(),
                scores,
            );
        }
    }
    for (pop, elite) in (2..=5).flat_map(|p| (1..p).map(move |e| (p, e))) {
        for mask in 0..3_usize.pow(pop as u32) {
            let scores: Vec<f64> = (0..pop)
                .map(|i| ((mask / 3_usize.pow(i as u32)) % 3) as f64)
                .collect();
            check_step_vs_elite(
                CrossEntropy::new(
                    [0.5, -0.5],
                    1.2,
                    CemConfig {
                        population: pop,
                        elite,
                        floor: 0.25,
                    },
                    (pop * 17 + elite + mask) as u64,
                )
                .unwrap(),
                &scores,
            );
        }
    }
}

#[test]
fn one_visit_per_candidate_uses_the_same_distribution_as_a_root() {
    for population in [7, 95] {
        let config = CemConfig {
            population,
            elite: 3,
            floor: 0.02,
        };
        let base = CrossEntropy::new([0.5, -0.2], 0.4, config, 51).unwrap();
        let scores: Vec<_> = (0..population).map(|i| (i % 4) as f64 - 2.).collect();
        for rule in [
            Rule::Argmax,
            Rule::GREEDY,
            Rule::EpsilonGreedy(0.7),
            Rule::Visits,
            Rule::Boltzmann(0.3),
            Rule::Elite(3),
            Rule::Elite(population),
        ] {
            let mut batch = base.clone();
            let mut targets = None;
            let mut winner = None;
            let report = batch
                .step_batch_with_rule(rule, |xs, _| {
                    let branches = xs
                        .iter()
                        .zip(&scores)
                        .map(|(x, &q)| Branch::new(x.clone(), q));
                    targets = Some(rule.targets(0, branches).unwrap());
                    winner = Some(xs[3].clone());
                    Ok::<_, ()>(scores.clone())
                })
                .unwrap();
            let targets = targets.unwrap();
            let (mu, dev, scales) = ref_gaussian(&targets.policy, 2, config.floor);
            assert_moments(&batch, &mu, &dev, &scales);
            let cutoff = scores
                .iter()
                .zip(&targets.policy)
                .filter_map(|(&q, (_, p))| (*p > 0.).then_some(q))
                .reduce(f64::min)
                .unwrap();
            assert_eq!(report.cutoff, cutoff);
            assert_eq!(report.winner, winner.unwrap());
            assert_eq!(report.best, 1.);
            let mut scalar = base.clone();
            let mut one = scores.iter();
            let same = scalar
                .step_with_rule(rule, |_, seed| {
                    assert_eq!(seed, report.seed);
                    Ok::<_, ()>(*one.next().unwrap())
                })
                .unwrap();
            assert_eq!(same, report);
            assert_eq!(scalar, batch);
            if rule == Rule::Elite(config.elite) {
                let mut old = base.clone();
                assert_eq!(
                    old.step_batch(|_, _| Ok::<_, ()>(scores.clone())).unwrap(),
                    report
                );
                assert_eq!(old, batch);
            }
        }
    }
}

#[test]
fn invalid_rules_do_not_score_or_change_the_stream_and_flat_batches_skip_fitting() {
    let base = CrossEntropy::new([2., -1.], 1., CONFIG, 41).unwrap();
    let mut optimizer = base.clone();
    for bad in [
        Rule::Elite(0),
        Rule::Elite(CONFIG.population + 1),
        Rule::Boltzmann(0.),
        Rule::EpsilonGreedy(f64::NAN),
    ] {
        assert_eq!(
            optimizer
                .step_batch_with_rule::<()>(bad, |_, _| panic!("invalid rule reached evaluator")),
            Err(Error::InvalidPolicy)
        );
        assert_eq!(optimizer, base);
    }
    for rule in [
        Rule::Argmax,
        Rule::Boltzmann(0.2),
        Rule::Visits,
        Rule::Elite(1),
    ] {
        let mut s = base.clone();
        assert_eq!(
            s.step_with_rule(rule, |_, _| Ok::<_, ()>(f64::NAN)),
            Err(Error::NonFinite)
        );
        assert_eq!(s, base);
        assert_eq!(
            s.step_batch_with_rule(rule, |_, _| Err(2)),
            Err(Error::Evaluation(2))
        );
        assert_eq!(s, base);
        let report = s.step_with_rule(rule, |_, _| Ok::<_, ()>(0.)).unwrap();
        assert_eq!((report.best, report.cutoff), (0., 0.));
        assert_eq!(s.center(), base.center());
        assert_eq!(s.deviation(), base.deviation());
        assert_ne!(s.state().stream, base.state().stream);
    }
}
