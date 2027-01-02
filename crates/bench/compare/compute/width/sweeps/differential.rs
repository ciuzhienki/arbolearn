//! Compare every public output bit against the unchanged implementation.

use base::rl::mdp::Branch;
use base::rng::Rng;

type Table = Vec<Vec<Vec<Branch>>>;
type Signature = Result<(Vec<u64>, Vec<Option<usize>>, usize, u64), String>;

macro_rules! run {
    ($lib:ident,$rows:expr,$keep:expr,$gamma:expr,$tol:expr,$limit:expr) => {{
        use $lib::rl::mdp::{Branch, Mdp};
        let table = $rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|law| {
                        law.iter()
                            .map(|edge| Branch {
                                probability: edge.probability,
                                next: edge.next,
                                reward: edge.reward,
                                discount: edge.discount,
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let model = Mdp::new(0, table).unwrap();
        let model = if $keep.is_empty() {
            model
        } else {
            model.policy_union($keep).unwrap()
        };
        let result: Signature = model
            .value_iteration($gamma, $tol, $limit)
            .map(|r| {
                (
                    r.values.iter().map(|x| x.to_bits()).collect(),
                    r.actions,
                    r.sweeps,
                    r.residual.to_bits(),
                )
            })
            .map_err(|e| format!("{e:?}"));
        result
    }};
}

fn compare(
    rows: &Table,
    keep: &[Vec<Option<usize>>],
    gamma: f64,
    tol: f64,
    limit: usize,
) -> Signature {
    let reference = run!(base, rows, keep, gamma, tol, limit);
    assert_eq!(
        run!(trial, rows, keep, gamma, tol, limit),
        reference,
        "gamma={gamma} tol={tol} limit={limit} rows={rows:?}"
    );
    reference
}

fn edge(s: usize, reward: f64, discount: f64) -> Vec<Branch> {
    vec![Branch {
        discount,
        ..Branch::new(1., s, reward)
    }]
}

fn regressions() {
    // Withholding zero from the largest increment would drop the constant action.
    let negative = vec![vec![edge(0, -1., 1.), edge(0, -2.5, 0.)]];
    let winner = compare(&negative, &[], 1., 0., 3).unwrap();
    assert_eq!(winner.0, [(-2.5_f64).to_bits()]);
    assert_eq!(winner.1, [Some(1)]);

    // The third update must reconsider an earlier negative zero after scoring positive zero first.
    let zero = vec![
        vec![vec![], edge(0, -0., 0.), vec![], edge(1, 1., 1.)],
        vec![vec![], vec![], edge(2, 0., 1.), vec![]],
        vec![edge(2, -1., 0.), vec![], vec![], vec![]],
    ];
    let winner = compare(&zero, &[], 1., 0., 3).unwrap();
    assert_eq!(winner.0[0], (-0_f64).to_bits());
    assert_eq!(winner.1, [Some(1), Some(2), Some(0)]);

    // A masked-out action with a higher reward cannot count as a rival.
    let masked = vec![
        vec![
            edge(0, 20., 1.),
            edge(1, 0., 1.),
            edge(1, 9., 1.),
            edge(0, 1., 1.),
        ],
        vec![vec![]; 4],
    ];
    let keep = [vec![Some(3), None], vec![Some(1), None]];
    let winner = compare(&masked, &keep, 0.9, 1e-12, 128).unwrap();
    assert_eq!(winner.1, [Some(3), None]);

    // Enter dense mode before a late overflow. A losing action must still be scored.
    let late = vec![vec![
        edge(0, -f64::MAX / 32., 1.),
        edge(0, -f64::MAX / 16., 1.),
    ]];
    assert_eq!(compare(&late, &[], 1., 0., 48), Err("NonFinite".into()));
    let huge = vec![vec![edge(0, 1., 1.), edge(0, f64::MAX, 1.)]];
    assert_eq!(compare(&huge, &[], 1., 0., 3), Err("NonFinite".into()));

    for (gamma, tolerance, limit) in [
        (f64::NAN, 1e-5, 3),
        (1., f64::INFINITY, 3),
        (0.5, 0., 0),
        (-1., 0., 1),
        (1., -1., 8),
    ] {
        assert_eq!(
            compare(&negative, &[], gamma, tolerance, limit),
            Err("Iteration".into())
        );
    }
}

fn main() {
    regressions();
    let mut rng = Rng::new(0x7dbf_8312_7c26_619d);
    let scales = [
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1e-160,
        1.,
        1e130,
        f64::MAX / 16.,
        f64::MAX,
    ];
    let mut checks = 0;
    for scale in scales {
        for sample in 0..24 {
            let mut table = vec![vec![Vec::new(); 7]; 5];
            for (s, row) in table.iter_mut().enumerate().take(4) {
                for (a, law) in row.iter_mut().enumerate() {
                    if a > 0 && rng.next_u64() % 5 == 0 {
                        continue;
                    }
                    let weights: &[f64] = match rng.next_u64() % 5 {
                        0 => &[1.],
                        1 => &[0.5, 0.5],
                        2 => &[1. / 3., 1. / 3., 1. / 3.],
                        3 => &[f64::from_bits(1), 1.],
                        _ => &[1e-24, 0.4, 0.6],
                    };
                    for &weight in weights {
                        let draw = [0., -0., -1., 1., 0.5, -0.5, 1_f64.next_down()]
                            [rng.next_u64() as usize % 7];
                        let next = (s + rng.next_u64() as usize % 5) % 5;
                        let discount = if sample % 2 == 0 {
                            1.
                        } else {
                            [0., 0.5, 1., 1_f64.next_down()][rng.next_u64() as usize % 4]
                        };
                        law.push(Branch {
                            probability: weight,
                            next,
                            reward: scale * draw,
                            discount,
                        });
                    }
                }
                if sample % 3 == 0 {
                    row[6] = row[0].clone();
                }
            }
            for gamma in [0., 0.9, 1_f64.next_down(), 1.] {
                for limit in [1, 2, 3, 4, 11, 32] {
                    let _ = compare(&table, &[], gamma, 0., limit);
                    checks += 1;
                }
            }
        }
    }
    println!("directed cases and {checks} differential solves agree");
}
