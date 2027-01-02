//! Check in original units. An ordinary absolute tolerance would accept an all-zero answer.

use arbolearn::root::Rule;
use arbolearn_device::RootScores;

fn fixture(n: usize, rule: Rule) -> RootScores {
    let u = f64::from_bits(1);
    let mut scores = Vec::new();
    let mut visits = Vec::new();
    let mut eligible = Vec::new();
    for sign in [1., -1.] {
        for i in 0..n {
            scores.push(sign * if i % 2 == 0 { u } else { 3. * u });
            visits.push(1);
            eligible.push(true);
        }
        scores.push(-f64::MAX);
        visits.push(0);
        eligible.push(rule == Rule::Visits);
    }
    RootScores {
        actions: n + 1,
        scores,
        visits,
        eligible,
    }
}

fn verify(mut eval: impl FnMut(RootScores, Rule) -> (Vec<f64>, Vec<f64>)) {
    let x = f64::from_bits(2);
    for n in [8, 32, 130] {
        for rule in [
            Rule::Visits,
            Rule::EpsilonGreedy(1.),
            Rule::Boltzmann(1.),
            Rule::Elite(n),
        ] {
            let inputs = fixture(n, rule);
            let (full, values) = eval(inputs, rule);
            assert_eq!(values, [x, -x], "{n} {rule:?}");
            assert_eq!(full, [x, -x], "{n} {rule:?}");
        }
    }
}

#[test]
fn scalar_and_vectorized_cpu_rows_keep_the_mean() {
    verify(|input, rule| {
        (
            input.targets(rule, 1).unwrap().value,
            input.values(rule, 1).unwrap(),
        )
    });
}

#[cfg(feature = "cuda")]
#[test]
fn warp_reduction_keeps_the_mean() {
    verify(|input, rule| {
        let mut batch = arbolearn_device::cuda::CudaRootBatch::from_scores(
            input.actions,
            &input.scores,
            Some(&input.visits),
            Some(&input.eligible),
            0,
        )
        .unwrap();
        (batch.run(rule).unwrap().value, batch.values(rule).unwrap())
    });
}
