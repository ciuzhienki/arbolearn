//! Assertions run on small artificial batches only. No development seeds.

use super::super::replay::{Sample, config, price, protected};
use super::*;

fn batch() -> Vec<Sample> {
    let view = |position| Discrete::new([position, 0.25], [0, 1, 2]);
    vec![
        Sample {
            observation: view(0.5),
            action: 1,
            info: (),
            next: Step::new(view(-0.12), 1.),
        },
        Sample {
            observation: view(0.25),
            action: 2,
            info: (),
            next: Step::terminal(view(0.), 0.7),
        },
        Sample {
            observation: view(-0.7),
            action: 0,
            info: (),
            next: Step::new(view(-0.4), -0.2),
        },
    ]
}

fn equal(left: &Controller, right: &Controller) {
    assert_eq!(left.step, right.step);
    assert_eq!(left.age, right.age);
    assert_eq!(bits(left.z()), bits(right.z()));
    assert_eq!(bits(&left.auxiliary), bits(&right.auxiliary));
    if let (Fast::Adam(x), Fast::Adam(y)) = (&left.online, &right.online) {
        assert_eq!(bits(&x.first), bits(&y.first));
        assert_eq!(bits(&x.second), bits(&y.second));
        assert_eq!(x.updates, y.updates);
    }
}

// Only the bias for the selected action can move. Check the scalar recurrence separately.
fn bias_reference() -> Result<()> {
    let mut row = batch().remove(0);
    row.next.reward = 0.25;
    let mut plan = MlpSchedule::new(2, 3, config())?;
    plan.push(&[&row])?;
    let mut initial = vec![0.; 195];
    initial[193] = 0.3;
    for method in [Y, Sgd, Momentum, Soft] {
        let mut ctl = Controller::new(method, 2, &initial);
        let mut scratch = Scratch::new(195)?;
        let mut z = initial[193];
        let mut x = z;
        let mut target = z;
        let mut m = 0.;
        let mut adam = State::new(initial.clone());
        for t in 1..=5 {
            let y = if method == Y { 0.9 * x + 0.1 * z } else { z };
            let back = if method == Soft { target } else { y };
            let value = 0.25 + 0.95 * back;
            let delta = y - value;
            assert!(delta.abs() < 1. && y > 0.);
            let loss = ctl.advance(&plan.batches[0], &mut scratch)?;
            assert_eq!(scratch.work.targets[0], value);
            assert_eq!(loss, 0.5 * delta * delta);
            if method == Soft {
                let mut g = vec![0.; 195];
                g[193] = delta;
                adam.advance(&g, 0.004)?;
                z = adam.weights[193];
                target += (z - target) * (2. / 51.);
            } else {
                m = 0.9 * m + 0.1 * delta;
                z -= 0.1 * (if method == Momentum { m } else { delta });
            }
            x = if t == 1 {
                z
            } else {
                x + (z - x) * (1. / t as f32)
            };
            assert_eq!(ctl.z()[193], z);
        }
    }
    Ok(())
}

fn witness() -> Result<()> {
    let mut rng = Rng::new(0);
    for &origin in &starts(0)?[128..] {
        let brake = if origin.position > 0. { 2 } else { 0 };
        let a = 0.75 * origin.velocity.abs();
        let coasts = 2. * origin.position.abs() - a - 0.04 + 0.95 * (1.16 - 0.75 * a);
        let mut cart = origin;
        let first = cart.step(&brake, &mut rng)?;
        assert!(cart.stopped());
        assert!((first.reward - (1.04 + a)).abs() < 1e-12);
        assert!(first.reward > coasts + 0.95 * 0.12 && first.reward - 0.2 < coasts);
        for second in [1, brake] {
            let mut cart = origin;
            let a = cart.step(&1, &mut rng)?;
            assert!(!a.end.done());
            let b = cart.step(&second, &mut rng)?;
            assert!(cart.stopped());
            let premium = if second == 1 { 0. } else { 0.95 * 0.12 };
            assert!((a.reward + 0.95 * b.reward - coasts - premium).abs() < 1e-12);
        }
    }
    Ok(())
}

pub(super) fn verify() -> Result<()> {
    bias_reference()?;
    witness()?;
    let mut rows = batch();
    price(&mut rows);
    for (r, expected) in rows.iter().zip([1., 0.7 - 0.2, -0.4]) {
        assert_eq!(r.next.reward, expected);
    }
    assert!(protected([0.095, -0.17 / 0.4]));
    assert!(protected([-0.098, 0.1705 / 0.4]));
    assert!(!protected([0.095, 0.17 / 0.4]));
    let w = initialize(321)?;
    for &cart in &starts(0)? {
        let mut hidden = [0.; 32];
        SHAPE.hidden(&w, &cart.view().state, &mut hidden);
        let mut greedy = 0;
        for action in 1..3 {
            if SHAPE.value(&w, &hidden, action) > SHAPE.value(&w, &hidden, greedy) {
                greedy = action;
            }
        }
        assert_eq!(policy(&w, &cart)?, greedy);
    }
    assert_eq!(policy(&[0.; 195], &Cart::default())?, 0);
    for (method, sync) in [
        (H1, 1),
        (H50, 50),
        (H100, 100),
        (Soft, 0),
        (Y, 0),
        (Sgd, 0),
        (Momentum, 0),
    ] {
        let mut current = Controller::new(method, 2, &w);
        let mut cfg = config();
        cfg.learning_rate = current.rate;
        cfg.sync_every = sync.max(1);
        let mut plan = MlpSchedule::new(2, 3, cfg)?;
        for t in 0..137 {
            let take = if t % 3 == 0 { 1 } else { 3 };
            plan.push(&rows[..take].iter().collect::<Vec<_>>())?;
        }
        let mut scratch = Scratch::new(w.len())?;
        let mut losses = Vec::new();
        let mut saved = None;
        let mut mean = vec![0.; w.len()];
        let mut ema = mean.clone();
        let mut reads = Reads::new(&current, "LME");
        let mut reference = w.clone();
        for (i, batch) in plan.batches.iter().enumerate() {
            if method == Y {
                let y = current.query(&mut scratch.query);
                for j in 0..w.len() {
                    let expected = if i == 0 { w[j] } else { mean[j] };
                    assert_eq!(y[j], 0.9 * expected + 0.1 * current.z()[j]);
                }
            }
            losses.push(current.advance(batch, &mut scratch)?);
            reads.update(&current);
            for j in 0..w.len() {
                let z = current.z()[j];
                mean[j] = if i == 0 {
                    z
                } else {
                    mean[j] + (z - mean[j]) * (1. / (i + 1) as f32)
                };
                ema[j] = if i == 0 {
                    z
                } else {
                    ema[j] + (z - ema[j]) * (2. / 51.)
                };
                if method == Soft {
                    reference[j] += (z - reference[j]) * (2. / 51.);
                }
            }
            assert_eq!(reads.get(&current, 'M'), mean);
            assert_eq!(reads.get(&current, 'E'), ema);
            if method == Soft {
                assert_eq!(current.auxiliary, reference);
            }
            if i == 56 {
                saved = Some(current.clone());
            }
        }
        let mut recovered = saved.ok_or("missing checkpoint")?;
        let mut resumed = Scratch::new(w.len())?;
        for batch in &plan.batches[57..] {
            recovered.advance(batch, &mut resumed)?;
        }
        equal(&current, &recovered);
        if sync != 0 {
            let actual = plan.fit_cpu(&SHAPE.export(&w)?)?;
            assert_eq!(SHAPE.pack(&actual.online), current.z());
            assert_eq!(
                SHAPE.pack(&actual.target),
                if sync == 1 {
                    current.z()
                } else {
                    &current.auxiliary
                }
            );
            assert_eq!(
                actual.updates.iter().map(|x| x.loss).collect::<Vec<_>>(),
                losses
            );
        }
        recovered.reset();
        assert_eq!(recovered.age, 0);
        assert_eq!(recovered.step, current.step);
        assert_eq!(recovered.z(), current.z());
        if method == Y {
            assert_eq!(recovered.auxiliary, recovered.z());
        } else {
            assert_eq!(recovered.auxiliary, current.auxiliary);
        }
        recovered.advance(&plan.batches[0], &mut resumed)?;
        reads.update(&recovered);
        assert_eq!(reads.get(&recovered, 'M'), recovered.z());
        assert_eq!(reads.get(&recovered, 'E'), recovered.z());
        let first = recovered.z().to_vec();
        recovered.advance(&plan.batches[1], &mut resumed)?;
        reads.update(&recovered);
        for ((&u, &v), &x) in first
            .iter()
            .zip(recovered.z())
            .zip(reads.get(&recovered, 'M'))
        {
            assert_eq!(x, u + (v - u) * 0.5);
        }
    }
    Ok(())
}
