use super::*;

fn stream(mut state: u64) -> impl FnMut() -> u64 {
    move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(2685821657736338717)
    }
}

#[test]
fn a_deleted_middle_can_win_before_the_last_appearance() {
    // Word [0, 0, 1], H = 3, L = 1, m = [2, 1]. Reject first and last retained copies of 0. A hidden 0 wins with probability 1/5.
    let mut wins = 0;
    for digit in 0..5 {
        let mut tape = [(2, 1), (5, digit), (2, 1)].into_iter();
        let mut choose = |n| {
            let (base, value) = tape.next().unwrap();
            assert_eq!(n, base);
            value
        };
        let i = winner(&[0, 0, 1], &[1, 1], &[2, 1], 1, 3, 6, &mut choose);
        wins += usize::from(i == Some(0));
    }
    assert_eq!(wins, 1);
}

#[test]
fn a_terminal_label_can_span_a_singleton() {
    // Both gaps in [0, 1, 0] can hide 0. Neither can hide 1.
    let mut tape = [(2, 1), (5, 4), (2, 1), (5, 4)].into_iter();
    let i = winner(&[0, 1, 0], &[1, 1], &[2, 2], 1, 3, 6, &mut |n| {
        let (base, digit) = tape.next().unwrap();
        assert_eq!(base, n);
        digit
    });
    assert_eq!(i, Some(0));
    assert!(tape.next().is_none());
}

#[test]
fn bad_menu_and_replies_fail_without_acceptance_words() {
    let never = || panic!("unexpected random word");
    for (prior, low, high, k) in [
        (&[][..], 1, 2, 1),
        (&[0], 1, 2, 1),
        (&[1], 0, 2, 1),
        (&[1], 2, 2, 1),
        (&[1], 1, 2, 0),
        (&[u64::MAX, 1], 1, 2, 1),
    ] {
        assert!(Plan::draw(prior, low, high, k, &mut never.clone()).is_err());
    }
    for m in [&[][..], &[0], &[4], &[3, 2]] {
        let plan = Plan::draw(&[7], 1, 3, 4, &mut stream(4)).unwrap();
        assert!(plan.finish(m, &mut never.clone()).is_err());
    }
}

#[test]
fn maximum_integer_products_and_loose_envelopes_do_not_expand_the_lists() {
    let max = u64::MAX;
    for (low, high) in [(1, max), (max - 1, max), (5, 31)] {
        for prior in [
            &[max][..],
            &[1, max - 3, 2],
            &[max / 2, 1, max / 2],
            &[1; 97],
        ] {
            for k in [1, 4, 7] {
                let mut next = stream(k as u64);
                let plan = Plan::draw(prior, low, high, k, &mut next).unwrap();
                assert_eq!(plan.lists().len(), k);
                let paid = plan.needs().to_vec();
                assert!(paid.windows(2).all(|a| a[0] < a[1]));
                let mut union = vec![false; paid.len()];
                for list in plan.lists() {
                    assert!(!list.is_empty());
                    let mut counts = vec![0; paid.len()];
                    for &slot in list {
                        counts[slot] += 1;
                        assert!(counts[slot] <= 2);
                        union[slot] = true;
                    }
                }
                assert!(!union.contains(&false));
                let m: Vec<_> = paid
                    .iter()
                    .map(|i| if i % 2 == 0 { high } else { low })
                    .collect();
                let won = plan.finish(&m, &mut next).unwrap();
                assert_eq!(won.len(), k);
                assert!(won.iter().all(|&i| i < paid.len()));
            }
        }
    }
}

#[test]
fn bounded_integer_draws_reject_the_short_tail() {
    let mut small = [0, u64::MAX].into_iter();
    assert_eq!(below(&mut || small.next().unwrap(), 3), 2);
    assert!(small.next().is_none());
    let mut large = [0, 0, u64::MAX, u64::MAX].into_iter();
    let limit = u128::from(u64::MAX) * u128::from(u64::MAX);
    assert_eq!(
        below(&mut || large.next().unwrap(), limit),
        u128::MAX % limit
    );
    assert!(large.next().is_none());
}
