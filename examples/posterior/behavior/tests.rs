use super::{Context, Plan};
use arbolearn::rng::Rng;

fn from_word<A: Copy + Eq>(
    actions: &[A],
    prior: &[u64],
    (low, high): (u64, u64),
    paid: &[usize],
    m: &[u64],
    row: &[usize],
) -> Result<Context<A>, &'static str> {
    let plan = Plan {
        size: actions.len(),
        low,
        high,
        total: prior.iter().sum(),
        prior: paid
            .iter()
            .map(|&i| prior.get(i).copied().ok_or("missing prior"))
            .collect::<Result<_, _>>()?,
        needs: paid.to_vec(),
        rows: vec![row.to_vec()],
    };
    Context::new(actions, &plan, m)
}

#[test]
fn hidden_ticket_changes_the_winner_law() -> Result<(), &'static str> {
    let context = from_word(&[0, 1], &[1, 1], (1, 3), &[0, 1], &[2, 1], &[0, 0, 1])?;
    assert_eq!(context.probability(&0), Some(4.0 / 5.0));
    assert_eq!(context.probability(&1), Some(1.0 / 5.0));
    Ok(())
}

#[test]
fn only_the_first_word_has_support_but_all_priors_count() -> Result<(), &'static str> {
    let context = from_word(
        &[91, 10, 20, 99],
        &[1; 4],
        (1, 3),
        &[1, 2, 3],
        &[2, 1, 3],
        &[0, 0, 1],
    )?;
    assert_eq!(context.probability(&91), Some(0.0));
    assert_eq!(context.probability(&99), Some(0.0));
    assert_eq!(context.probability(&20), Some(5.0 / 22.0));
    Ok(())
}

#[test]
fn deterministic_endpoints_match_finish_after_consuming_plan() -> Result<(), &'static str> {
    let mut rng = Rng::new(9);
    let mut next = || rng.next_u64();
    let actions = [31, 45, 8, 59, 2];
    let prior = [1, 2, 3, 4, 5];
    for x in [1, 3] {
        let plan = Plan::draw(&prior, 1, 3, 4, &mut next)?;
        let paid = plan.needs().to_vec();
        let m = vec![x; paid.len()];
        let context = Context::new(&actions, &plan, &m)?;
        assert!(Context::new(&actions, &plan, &[]).is_err());
        assert!(Context::new(&actions, &plan, &vec![4; paid.len()]).is_err());
        assert!(Context::<usize>::new(&[], &plan, &m).is_err());
        let winners = plan.finish(&m, &mut next)?;
        let index = paid
            .get(*winners.first().ok_or("no winner")?)
            .ok_or("missing label")?;
        for (i, action) in actions.iter().enumerate() {
            assert_eq!(context.probability(action), Some(f64::from(*index == i)));
        }
    }
    Ok(())
}

#[test]
fn subtract_before_rounding_nearly_full_width_masses() -> Result<(), &'static str> {
    let h = u64::MAX;
    let context = from_word(
        &[0, 1],
        &[h - 1, 1],
        (1, h),
        &[0, 1],
        &[h - 1, 1],
        &[0, 0, 1],
    )?;
    let pass = 2 * u128::from(h) - 1;
    let total = u128::from(h).pow(2) - u128::from(h - 1);
    let expected = pass as f64 / total as f64 / ((h - 1) as f64).powi(2);
    let actual = context.probability(&1).ok_or("lost positive support")?;
    assert!((actual / expected - 1.0).abs() <= 1e-15);
    Ok(())
}

#[test]
fn subnormal_underflow_and_structural_zero_are_distinct() -> Result<(), &'static str> {
    let h = 1 + (1_u64 << 60);
    let labels: Vec<_> = (0..19).collect();
    let mut m = [h - 1; 19];
    for (gap, expected) in [(64, Some(f64::from_bits(1))), (32, None), (0, Some(0.0))] {
        *m.get_mut(17).ok_or("missing penultimate label")? = h - gap;
        let context = from_word(&labels, &[1; 19], (1, h), &labels, &m, &labels)?;
        assert_eq!(context.probability(&18), expected);
    }
    Ok(())
}

// Propagate exact integer branch masses forward. Discover gap labels from both slices independently.
fn branches(word: &[usize], m: &[u64; 3]) -> Result<([u128; 3], u128), &'static str> {
    let mut totals = [0_u128; 3];
    let mut live = 1_u128;
    let mut norm = 1_u128;
    let mut split = |den: u128, accepted: [u128; 3]| {
        for (total, weight) in totals.iter_mut().zip(accepted) {
            *total = *total * den + live * weight;
        }
        live *= den - accepted.iter().sum::<u128>();
        norm *= den;
    };
    for (j, &slot) in word.iter().enumerate() {
        let (left, right) = word.split_at_checked(j).ok_or("invalid split")?;
        let mut rejected = 0_u128;
        let mut gap = [0; 3];
        for (i, ((p, &x), mass)) in [1_u128, 2, 1].into_iter().zip(m).zip(&mut gap).enumerate() {
            if left.contains(&i) && right.contains(&i) {
                rejected += p * u128::from(3 - x);
                *mass = p * u128::from(x - 1);
            }
        }
        split(12 - rejected, gap);
        let mut explicit = [0; 3];
        *explicit.get_mut(slot).ok_or("unpaid slot")? = if j + 1 == word.len() {
            2
        } else {
            u128::from(*m.get(slot).ok_or("missing multiplier")? - 1)
        };
        split(2, explicit);
    }
    assert_eq!(live, 0);
    assert_eq!(totals.iter().sum::<u128>(), norm);
    Ok((totals, norm))
}

#[test]
fn every_three_label_word_and_reply_matches_integer_branches() -> Result<(), &'static str> {
    let labels = [0, 1, 2];
    let mut cases = 0;
    for n in 1..=6 {
        for mut code in 0..3_usize.pow(n) {
            let word: Vec<_> = (0..n)
                .map(|_| {
                    let digit = code % 3;
                    code /= 3;
                    digit
                })
                .collect();
            if labels
                .iter()
                .any(|i| word.iter().filter(|j| *j == i).count() > 2)
            {
                continue;
            }
            for k in 0..27 {
                let m = [1 + k % 3, 1 + k / 3 % 3, 1 + k / 9];
                let context = from_word(&labels, &[1, 2, 1], (1, 3), &labels, &m, &word)?;
                let (totals, norm) = branches(&word, &m)?;
                for (i, total) in totals.into_iter().enumerate() {
                    let p = context.probability(&i).ok_or("missing mass")?;
                    assert_eq!(p == 0.0, total == 0);
                    assert!((0.0..=1.0).contains(&p));
                    assert!(
                        (p - total as f64 / norm as f64).abs() < 2e-15,
                        "{word:?} {m:?} {i}"
                    );
                }
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 270 * 27);
    Ok(())
}
