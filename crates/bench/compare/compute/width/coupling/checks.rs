use super::*;
fn plant() -> Plant {
    Plant {
        damage: 4,
        repair: 6,
        reset: 21,
        low: 2,
        high: 1,
        left: 20,
        chance: false,
    }
}

#[test]
fn chance_and_point_costs() {
    let mut g = plant();
    assert_eq!(g.advance(1), 16);
    assert!(g.shock());
    for i in 0..8 {
        let mut copy = g;
        assert_eq!(copy.advance(i), 0);
        assert_eq!(copy.damage, 2 + u8::from(i >= 2) + u8::from(i == 7));
        assert_eq!(copy.clock(), 38);
    }
    assert_eq!(plant().advance(2), 7);
}

#[test]
fn suffix_once_per_action_group() {
    let g = plant();
    let mut x = Engine::new(9, Rule::Join);
    let mut y = Engine::new(9, Rule::Map);
    let mut values = Vec::new();
    let mut all = Vec::new();
    for engine in [&mut x, &mut y] {
        engine.evaluate(&[(g, START)], &mut all);
    }
    let rows = [(g, 0), (g, 1), (g, 0), (g, 1)];
    let done = x.evaluate(&rows, &mut values);
    let full = y.evaluate(&rows, &mut all);
    assert_eq!(all, values);
    assert_eq!(values[0], values[1]);
    assert_eq!(values[2], values[3]);
    assert_eq!(done.hits, 2);
    assert_eq!(done.choices * 2, full.choices);
    assert_eq!(done.shocks * 2, full.shocks);
    assert_eq!(done.peak, 78);
}

#[test]
fn singleton_keeps_the_same_draws() {
    let mut set = vec![];
    for rule in RULES {
        let mut engine = Engine::new(249, rule);
        let mut values = vec![];
        engine.evaluate(&[(plant(), START)], &mut values);
        engine.evaluate(&[(plant(), 0)], &mut values);
        set.push(values);
    }
    assert!(set.windows(2).all(|x| x[0] == x[1]));
}

#[test]
fn both_tasks() {
    for visits in [128, 256] {
        let job = Job {
            visits,
            search: 871,
            draws: 89,
            shuffle: 838,
        };
        let mut out = Vec::new();
        run(plant(), job, &mut out).unwrap();
        run(Dots::<2>::random_position(3, 3, 8, 6), job, &mut out).unwrap();
        assert_eq!(std::str::from_utf8(&out).unwrap().lines().count(), 22);
    }
}

#[test]
fn fewer_correct_moves_with_less_variance() {
    let differences = |join: bool| {
        let mut wins = 0;
        let mut sum = 0;
        let mut squares = 0;
        for event in 0..4 {
            for u in [-5, 5] {
                for v in [-5, 5] {
                    let a = if event == 0 { 10 } else { u };
                    let b = 1 + if join && event != 0 { u } else { v };
                    let d = a - b;
                    sum += d;
                    squares += d * d;
                    wins += i32::from(d > 0);
                }
            }
        }
        // Variance in units of 1 / (16 * 16 * 100).
        (wins, 16 * squares - sum * sum)
    };
    assert_eq!(differences(false), (7, 16000));
    assert_eq!(differences(true), (4, 6400));
}

#[test]
fn extra_turn_and_different_scores() {
    let game = Dots::<2> {
        edges: (1 << 24) - 2,
        rows: 3,
        cols: 3,
        scores: [4, 4],
        mover: 0,
    };
    let mut other = game;
    other.mover = 1;
    let mut third = game;
    third.scores = [3, 5];
    let inputs = [(game, 2), (other, 3), (third, 4), (game, 5)];
    let mut results = vec![];
    for method in [Rule::Map, Rule::Join] {
        let mut e = Engine::new(8, method);
        let mut vals = vec![];
        e.evaluate(&[(game, START)], &mut vals);
        let c = e.evaluate(&inputs, &mut vals);
        assert_eq!(c.hits, u32::from(method == Rule::Join));
        assert_eq!(vals, [[5, 4], [4, 5], [4, 5], [5, 4]]);
        results.push(vals);
    }
    assert_eq!(results[0], results[1]);
    other.play(0);
    assert_eq!(other.mover, 1);
}

#[test]
fn time_and_damage() {
    let mut g = plant();
    g.damage = 7;
    g.advance(0);
    g.advance(7);
    assert_eq!(g.damage, 7);
    let mut short = g;
    short.left -= 1;
    assert_ne!(g.code(), short.code());
    assert_ne!(g.clock(), short.clock());
    let mut shock = g;
    shock.chance = true;
    assert_ne!(shock.code(), g.code());
}

#[test]
fn rejection_and_endpoints() {
    let mut words = [0, u64::MAX].into_iter();
    assert_eq!(simulate::slot(3, || words.next().unwrap()), 2);
    assert_eq!(words.next(), None);
    for n in 1u8..=8 {
        for j in 0..n {
            let x = (((2 * u128::from(j) + 1) << 63) / u128::from(n)) as u64;
            assert_eq!(simulate::slot(n, || x), j);
        }
    }
}

#[test]
fn clock_shares_between_distinct_sites() {
    let mut g = plant();
    g.repair = 5;
    g.reset = 24;
    let mut h = g;
    h.damage = 7;
    g.left = 1;
    h.left = 1;
    let mut distinct = [0; 3];
    for seed in 0..64 {
        for (j, method) in [Rule::Clock, Rule::Separate, Rule::Map]
            .into_iter()
            .enumerate()
        {
            let mut e = Engine::new(seed, method);
            let mut values = vec![];
            e.evaluate(&[(g, START)], &mut values);
            let k = Plant { damage: 5, ..g };
            e.evaluate(&[(g, 0), (h, 1), (k, 2)], &mut values);
            // Fees and damage make every action's payoff identifiable here.
            let ids: Vec<_> = [g, h, k]
                .into_iter()
                .zip(values)
                .map(|(state, p)| {
                    (0..3)
                        .find(|&i| {
                            let mut trial = state;
                            trial.advance(i) == p[0]
                        })
                        .unwrap()
                })
                .collect();
            distinct[j] += i32::from(ids[0] != ids[1] || ids[0] != ids[2]);
        }
    }
    assert_eq!(distinct[0], 0);
    assert!(distinct[1] > 0 && distinct[2] > 0);
}
