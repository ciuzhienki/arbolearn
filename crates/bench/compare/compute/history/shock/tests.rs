use crate::{
    model::{SHALLOW, initial},
    optimizer::Fit,
    task::{BLOCK, DATES, ROWS, STEPS, TRAIN, simulate},
    trial,
};
use std::array;

fn tickets(k: u64, a: usize, arm: u8) -> Vec<crate::task::Tickets> {
    (0..STEPS / BLOCK)
        .flat_map(|b| crate::task::tickets(k, a, arm, b))
        .collect()
}
fn sample(flag: bool, t: &[crate::task::Tickets]) -> Vec<crate::optimizer::Batch> {
    t.iter().map(|x| crate::task::sample(flag, x)).collect()
}

#[test]
fn price_and_successor_respect_timing() {
    let after = simulate(true, 1, 2, 78);
    assert_eq!(after.reward, 0.);
    assert_eq!(after.next, Some(9));
    assert_eq!(simulate(false, 0, 1, 18).reward, 0.125);
    assert_eq!(simulate(false, 0, 1, 17).reward, -0.15625);
    let last = simulate(false, 31, 2, 0);
    assert_eq!(last.reward, -0.25);
    assert!(last.next.is_none());
}

#[test]
fn exact_decks_and_anchor() {
    for anchor in 0..3 {
        let [i, c, s, b, f] = (*b"ICSBF").map(|name| tickets(384, anchor, name));
        assert_ne!(i, c);
        assert_ne!(s, c);
        assert_ne!(b, f);
        for t in 0..STEPS {
            for row in 0..TRAIN {
                assert_eq!(c[t][row], [i[t][row][anchor]; 3]);
                assert_eq!(b[t][row], [f[t][row][anchor]; 3]);
                assert_eq!(c[t][row][anchor], s[t][row][anchor]);
            }
        }
        for start in (0..STEPS).step_by(BLOCK) {
            for row in 0..TRAIN {
                for a in 0..3 {
                    let ordered = |data: &Vec<crate::task::Tickets>| {
                        let mut deck = data[start..start + BLOCK]
                            .iter()
                            .map(|x| x[row][a])
                            .collect::<Vec<_>>();
                        deck.sort_unstable();
                        deck
                    };
                    assert_eq!(ordered(&c), ordered(&s));
                    assert_eq!(ordered(&b), ordered(&f));
                    assert!(
                        ordered(&b)
                            .into_iter()
                            .enumerate()
                            .all(|(j, x)| x as usize / 8 == j)
                    );
                }
            }
        }
    }
}

#[test]
fn repeated_key_restores_each_update() {
    let base = initial::<SHALLOW>(249);
    let run = |left: usize, right: usize, fit: &mut Fit<SHALLOW>| {
        let frames = sample(false, &tickets(31, 1, b'F'));
        let ids: [usize; ROWS] = array::from_fn(|i| i);
        for f in &frames[left..right] {
            fit.advance(f, &ids);
            fit.add();
        }
    };
    let mut first = Fit::new(base, 18);
    let mut resumed = first.clone();
    run(0, DATES[0], &mut first);
    run(0, 13, &mut resumed);
    let mut restored = resumed.clone();
    run(13, DATES[0], &mut restored);
    assert_eq!(first, restored);
}

#[test]
fn learner_consumes_96_rows() {
    let mut tape = sample(true, &tickets(5, 1, b'C'));
    let mut a = Fit::new(initial::<SHALLOW>(456), 3);
    let mut b = a.clone();
    let ids: [usize; ROWS] = array::from_fn(|i| i);
    a.advance(&tape[0], &ids);
    tape[0][31][2].reward += 1000.;
    b.advance(&tape[0], &ids);
    assert_ne!(a.m, b.m);
    assert_ne!(a.adam, b.adam);
}

#[test]
fn same_multiset_yields_same_table() {
    let body = trial("clinic 91 125 1 C:3 S:3 B:3 F:3");
    let plan = body
        .lines()
        .filter(|x| x.starts_with("P "))
        .map(|x| x.split_ascii_whitespace().last().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(plan.len(), 8);
    for i in [0, 1, 4, 5] {
        assert_eq!(plan[i], plan[i + 2]);
    }
}
