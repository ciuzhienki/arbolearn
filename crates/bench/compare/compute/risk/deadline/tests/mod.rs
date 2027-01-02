use super::*;
use crate::observation::BYTES;

fn reset() -> Task {
    Task {
        limit: 22,
        checkpoint: false,
    }
}

#[test]
fn release_at_deadline_and_unseen_late_fall() {
    let mut m = Model::default();
    m.lag[1] = 1.;
    m.lag[3] = 1.;
    let menu = Table::literal(31);
    let x = checked(reset(), &m, menu, true);
    assert_eq!((x.ticks, x.goal, x.partial, x.issues), (22., 1., 0., 5.));
    m.lag[9] = 1.;
    m.fall[9] = 1.;
    let z = checked(reset(), &m, menu, true);
    assert_eq!(
        (z.ticks, z.goal, z.any, z.cut, z.partial),
        (22., 0., 0., 1., 2.)
    );
}

#[test]
fn falls_in_place_and_dead_time_are_separate() {
    let mut m = Model::default();
    m.fall[1] = 1.;
    let x = checked(reset(), &m, Table::literal(31), true);
    assert_eq!((x.issues, x.reset, x.idle, x.cut), (5., 22., 12., 0.));
    assert_eq!((x.any, x.repeat, x.two, x.shortfall), (1., 4., 1., 317.));
}

#[test]
fn checkpoint_preserves_progress() {
    let mut m = Model::default();
    m.fall[9] = 1.;
    let menu = Table::literal(31);
    let x = checked(reset(), &m, menu, true);
    let y = checked(
        Task {
            checkpoint: true,
            ..reset()
        },
        &m,
        menu,
        true,
    );
    assert_eq!((x.two, y.two), (0., 1.));
    assert!(x.reset > y.reset);
}

#[test]
fn calibration_and_discarded_fragments_pay_the_cap() {
    let (mut dropped, mut partial) = (0, 0);
    for fill in [0, 85] {
        let mut bytes = [0u8; BYTES];
        for j in 0..10 {
            bytes[160 + j] = j as u8;
        }
        bytes[170..].fill(fill);
        let bank = Bank::read(&bytes);
        for cap in [200, 300] {
            for scheme in 0..7 {
                let bill = bank.paid(cap, scheme);
                assert_eq!(bill.paid, cap);
                assert_eq!(bill.calibration, if fill == 0 { 100 } else { 180 });
                assert_eq!(
                    bill.rows.iter().map(|r| r.ticks).sum::<usize>() + bill.tail,
                    cap
                );
                dropped += bill.dropped;
                partial += bill.censored;
            }
        }
    }
    assert!(dropped > 0 && partial > 0);
}

#[test]
fn renewal_menu_matches_independent_root_enumeration() {
    let m = Model {
        fall: [
            0.002, 0.04, 0.002, 0.04, 0.002, 0.08, 0.002, 0.04, 0.002, 0.08,
        ],
        lag: [0.35; 10],
    };
    let mut interior = false;
    for h in H {
        let task = Task {
            limit: h,
            checkpoint: false,
        };
        let (code, route) = task.fixed(&m);
        let free = task.solve(&m, 0., None);
        let blend = task.constrained(&m, route, free);
        assert!(score::certificate(
            task,
            &m,
            route.policy,
            free.policy,
            &blend
        ));
        if blend.weight > 0.0 && blend.weight < 1.0 {
            let mut forged = blend;
            forged.weight = 0.;
            assert!(!score::certificate(
                task,
                &m,
                route.policy,
                free.policy,
                &forged
            ));
            let bogus = policy::Blend::single(route);
            assert!(!score::certificate(
                task,
                &m,
                route.policy,
                free.policy,
                &bogus
            ));
        }
        assert!(!blend.failed);
        assert!(blend.value().goal + 1e-8 >= route.value.goal);
        assert!(blend.value().cost <= route.value.cost + 1e-8);
        let a = checked(task, &m, blend.left.policy, true);
        let b = checked(task, &m, blend.right.policy, true);
        let mix = a.mix(b, blend.weight);
        assert!((mix.reward() + blend.value().cost).abs() < 1e-8);
        assert!(mix.goal <= checked(task, &m, task.finish(&m), true).goal + 1e-8);
        assert_eq!(
            task.refresh(&m).action(h, 0),
            Table::literal(code).action(h, 0)
        );
        for candidate in 0..32 {
            let alternative = checked(task, &m, Table::literal(candidate), true);
            assert!(alternative.reward() <= -route.value.cost + 1e-8);
        }
        interior |= blend.weight > 0. && blend.weight < 1.;
    }
    assert!(interior);
}

#[test]
fn zero_variance_pools_even_after_a_local_event() {
    let h = History::read(&[0; BYTES]);
    let mut bill = Ledger::default();
    let before = h.fit(&bill);
    bill.rows[1].n = 1;
    bill.rows[1].falls = 1;
    assert!(History::concentration(&h.fall, 1).is_infinite());
    assert_eq!(before.fall, h.fit(&bill).fall);
}

#[test]
fn rare_pairs_can_reverse_pooling() {
    let mut h = History::read(&[0; BYTES]);
    h.fall = [crate::observation::Prior {
        n: 768,
        events: 4,
        doubles: 0,
    }; 10];
    let mut b = Ledger::default();
    b.rows[0].n = 2;
    b.rows[0].falls = 1;
    assert!(h.fit(&b).fall[0] < 0.003);
    h.fall[0].doubles = 1;
    let k = History::concentration(&h.fall, 0);
    assert!((10.0..11.0).contains(&k));
    assert!(History::concentration(&h.fall, 1).is_infinite());
    assert!(h.fit(&b).fall[0] < 0.09 && h.fit(&b).fall[0] > 0.07);
}
