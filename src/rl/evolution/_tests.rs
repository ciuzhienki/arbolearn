use super::*;
use crate::root::Elite;

mod _differential;
#[cfg(feature = "search")]
mod _halving;
#[cfg(feature = "search")]
mod _outcome;

const CONFIG: CemConfig = CemConfig {
    population: 48,
    elite: 8,
    floor: 0.01,
};

#[test]
fn scalar_and_batch_scores_learn_the_same_off_center_optimum() {
    let mut scalar = CrossEntropy::new([0.0; 3], 2.0, CONFIG, 17).unwrap();
    let mut batch = scalar.clone();
    let objective = |x: &[f64]| {
        -x.iter()
            .zip([-1.5, 0.2, 3.5])
            .map(|(v, t)| (v - t).powi(2))
            .sum::<f64>()
    };
    for _ in 0..18 {
        let mut seeds = Vec::new();
        let a = scalar
            .step(|x, seed| {
                seeds.push(seed);
                Ok::<_, ()>(objective(x))
            })
            .unwrap();
        let b = batch
            .step_batch(|xs, seed| {
                assert_eq!(seeds, vec![seed; CONFIG.population]);
                Ok::<_, ()>(xs.iter().map(|x| objective(x)).collect())
            })
            .unwrap();
        assert_eq!(a, b);
        assert_eq!(a.best, objective(&a.winner));
        assert!(a.best >= a.cutoff);
        assert_eq!(scalar, batch);
    }
    assert!(objective(scalar.center()) > -0.001);
    assert_eq!(scalar.config(), CONFIG);
    assert!(scalar.deviation().iter().all(|&d| d >= CONFIG.floor));
}

#[test]
fn split_ties_match_fractional_weights_and_fit_extreme_coordinates() {
    let cfg = CemConfig {
        population: 4,
        elite: 2,
        floor: 0.25,
    };
    let ranked = [
        (2.0, vec![0.0, 0.0]),
        (1.0, vec![2.0, 0.0]),
        (1.0, vec![6.0, 0.0]),
        (0.0, vec![100.0, 2.0]),
    ];
    let elite = Elite::select(&[2., 1., 1., 0.], 2);
    let (mu, d) = moments(
        ranked
            .iter()
            .filter(|(s, _)| *s >= elite.cutoff)
            .map(|(s, x)| (elite.weight(*s), x.as_slice())),
        2,
        2.,
        cfg.floor,
    );
    assert_eq!(mu, [2.0, 0.0]);
    assert_eq!(d[1], cfg.floor);
    assert!((d[0] - 6.0_f64.sqrt()).abs() < 1e-12);
    let (mean, dev) = moments(
        [(1., &[f64::MAX][..]), (1., &[-f64::MAX][..])].into_iter(),
        1,
        2.,
        cfg.floor,
    );
    assert_eq!(mean, [0.0]);
    assert_eq!(dev, [f64::MAX]);
}

#[test]
fn a_failed_generation_does_not_advance_the_draw_stream() {
    let mut search = CrossEntropy::new([1.0, 2.0], 1.0, CONFIG, 1).unwrap();
    let start = search.clone();
    assert_eq!(search.step::<u8>(|_, _| Err(5)), Err(Error::Evaluation(5)));
    assert_eq!(
        search.step_batch(|_, _| Ok::<_, ()>(vec![])),
        Err(Error::ScoreCount)
    );
    assert_eq!(
        search.step(|_, _| Ok::<_, ()>(f64::INFINITY)),
        Err(Error::NonFinite)
    );
    assert_eq!(search, start);
    for (v, error) in [
        (vec![], Error::EmptyParameters),
        (vec![f64::NAN], Error::NonFinite),
    ] {
        assert_eq!(CrossEntropy::new(v, 1.0, CONFIG, 0).unwrap_err(), error);
    }
    assert_eq!(
        CrossEntropy::new([1.0], 0.0, CONFIG, 0).unwrap_err(),
        Error::InvalidDeviation
    );
    for elite in [0, CONFIG.population] {
        assert_eq!(
            CrossEntropy::new([1.0], 1.0, CemConfig { elite, ..CONFIG }, 0).unwrap_err(),
            Error::InvalidPopulation
        );
    }
}

#[test]
fn zero_scores_report_the_first_candidate_before_sorting_for_the_fit() {
    let config = CemConfig {
        population: 2,
        elite: 1,
        ..CONFIG
    };
    let mut search = CrossEntropy::new([0.], 1., config, 37).unwrap();
    let mut first = None;
    let report = search
        .step_batch(|xs, _| {
            first = xs.first().cloned();
            Ok::<_, ()>(vec![-0., 0.])
        })
        .unwrap();
    assert_eq!(Some(report.winner), first);
    assert_eq!(search.center(), [0.]);
    assert_eq!(search.deviation(), [1.]);
}

#[test]
fn no_preference_advances_only_the_draw_stream() {
    let mut search = CrossEntropy::new([-1., 2.], 1.5, CONFIG, 37).unwrap();
    for i in 0..200 {
        let mut rng = search.rng.clone();
        let expected = rng.next_u64();
        let first = search.sample::<2>(&mut rng).unwrap();
        let report = search.step(|_, _| Ok::<_, ()>(i as f64)).unwrap();
        assert_eq!(report.winner, first);
        assert_eq!(report.seed, expected);
        assert_eq!(search.center(), [-1., 2.]);
        assert_eq!(search.deviation(), [1.5; 2]);
    }
    assert_eq!(search.sample::<1>(&mut Rng::new(1)), Err(Error::Width));
}

#[test]
fn one_teacher_matches_the_root_under_cancellation() {
    use crate::rl::training::Learner;
    let teacher = TrainingTargets {
        policy: vec![
            ([-1.], 0.625),
            ([5.], 0.125),
            ([0.], 0.25 + f64::EPSILON),
            ([1e308], 0.),
        ],
        value: None::<f64>,
    };
    let (center, deviation) = teacher.action_moments().unwrap();
    assert_eq!(center, [0.]);
    let mut direct = CrossEntropy::new([12.], 4., CONFIG, 4).unwrap();
    let mut batched = direct.clone();
    direct.distill(&teacher).unwrap();
    batched.update(&[&teacher]).unwrap();
    assert_eq!(direct, batched);
    batched.update(&[&teacher, &teacher]).unwrap();
    assert_eq!(batched.center(), center);
    assert_eq!(direct.center(), center);
    assert_eq!(direct.deviation(), deviation);
}

#[test]
fn pooling_preserves_the_spread_of_a_rare_proposal() {
    use crate::rl::training::Learner;
    let p = f64::from_bits(1);
    let teacher = TrainingTargets {
        policy: vec![([0.], 1.), ([1e170], p)],
        value: None::<f64>,
    };
    let mut learner = CrossEntropy::new([0.], 1., CONFIG, 0).unwrap();
    for count in [1, 2, 3, 65] {
        learner.update(&vec![&teacher; count]).unwrap();
        let expected = 1e170 * p.sqrt();
        assert!((learner.deviation()[0] / expected - 1.).abs() < 1e-14);
    }
}

#[test]
fn invalid_distillation_is_atomic() {
    let mut search = CrossEntropy::new([0., 0.], 1., CONFIG, 1).unwrap();
    let before = search.clone();
    for (policy, why) in [
        (vec![], Error::InvalidPolicy),
        (vec![(vec![0.], 1.)], Error::Width),
        (vec![(vec![f64::NAN, 0.], 1.)], Error::NonFinite),
        (vec![(vec![1., 2.], 0.75)], Error::InvalidPolicy),
        (vec![(vec![1., 2.], f64::NAN)], Error::InvalidPolicy),
        (vec![(vec![1., 2.], -0.25)], Error::InvalidPolicy),
        (
            vec![(vec![1., 2.], 0.75), (vec![3., 4.], 0.5)],
            Error::InvalidPolicy,
        ),
    ] {
        assert_eq!(
            search.distill(&TrainingTargets {
                policy,
                value: None::<f64>
            }),
            Err(why)
        );
        assert_eq!(search, before);
    }
}

#[test]
fn replay_learns_a_mixture_of_roots_including_between_root_spread() {
    use crate::rl::training::{Learner, ReplayConfig, ReplayTrainer};
    use crate::rl::{Step, Transition};

    let mut learner = CrossEntropy::new([-8., 3.], 7., CONFIG, 5).unwrap();
    let stream = learner.state().stream;
    let teacher = |policy| TrainingTargets {
        policy,
        value: None::<f64>,
    };
    let low = teacher(vec![([0., 7.], 1. - 5e-11)]);
    let high = teacher(vec![([4., 7.], 0.25), ([4., 7.], 0.75), ([19., 2.], 0.)]);
    learner.update(&[&low, &high]).unwrap();
    assert_eq!(learner.center(), [2., 7.]);
    assert_eq!(learner.deviation(), [2., CONFIG.floor]);
    // A change of support within one root contributes its full variance too.
    let spread = teacher(vec![([2., 7.], 0.5), ([6., 7.], 0.5)]);
    let wide = [&low, &spread].repeat(40);
    learner.update(&wide).unwrap();
    assert!((learner.center()[0] - 2.).abs() < 1e-13);
    assert_eq!(learner.center()[1], 7.);
    assert!((learner.deviation()[0] - 6f64.sqrt()).abs() < 1e-13);
    let saved = learner.clone();
    let invalid = teacher(vec![([8., 7.], 1.), ([f64::NAN, 0.], 0.)]);
    assert_eq!(learner.update(&[&high, &invalid]), Err(Error::NonFinite));
    assert_eq!(learner.update(&wide[..0]), Err(Error::InvalidPolicy));
    assert_eq!(learner, saved);

    let mut direct = learner.clone();
    direct.distill(&spread).unwrap();
    let mut replay = ReplayTrainer::new(
        ReplayConfig {
            capacity: 1,
            warmup: 1,
            every: 1,
            updates: 1,
            batch_size: 1,
        },
        3,
    )
    .unwrap();
    replay.push(Transition {
        observation: 0,
        action: 42,
        info: spread,
        next: Step::terminal(1, -99.),
    });
    assert_eq!(replay.update(&mut learner), Ok(Some(())));
    assert_eq!(learner, direct);
    assert_eq!(learner.state().stream, stream);
}
