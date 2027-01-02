use super::*;

#[test]
fn work_units_cannot_reverse_the_next_visit() -> Result<(), Error> {
    let choose = |a: u64, b: u64, second: f64| -> Result<u64, Error> {
        let mut root = WorkRoot::new([b, a], a + 2 * b);
        let quote = |&price: &u64| NonZeroU64::new(price);
        let bonus = crate::sampled::DEFAULT_EXPLORATION * Math::Portable.log_count(3.).sqrt();
        for (price, gain) in [(a, 1.), (b, second)] {
            let job = root.allocate(quote).ok_or(Error::NoRequest)?;
            assert_eq!(*job.action(), price);
            assert_eq!((gain - bonus) + bonus, gain);
            job.observe(gain - bonus)?;
        }
        let chosen = root.allocate(quote).ok_or(Error::NoRequest)?;
        Ok(*chosen.action())
    };
    // The binary64 value of 1.6 exceeds 8/5. At unit scale both quotients and both cross products round to a tie.
    for unit in [1, 7, u64::MAX / 21] {
        assert_eq!(choose(5 * unit, 8 * unit, 1.6)?, 8 * unit);
        // Exact equality still favors the cheaper job even when it occurs later in action order.
        assert_eq!(choose(4 * unit, 6 * unit, 1.5)?, 4 * unit);
    }
    // Casting these prices to binary64 reverses the ordering. The second cross product wins by 2^-52.
    let n = 1_u64 << 53;
    assert_eq!(choose(n + 1, n + 3, 1_f64.next_up())?, n + 3);
    Ok(())
}

#[test]
fn unit_cost_coverage_needs_one_quote_per_purchase_even_after_failures() -> Result<(), Error> {
    let width = 1024_u64;
    let mut root = WorkRoot::new(0..width, width + 2);
    let mut calls = 0_u64;
    let mut quote = |_: &u64| {
        calls += 1;
        Some(NonZeroU64::MIN)
    };
    for i in 0..width {
        if i == width / 2 {
            let abandoned = root.allocate(&mut quote).ok_or(Error::NoRequest)?;
            assert_eq!(*abandoned.action(), i);
            let failed = root.allocate(&mut quote).ok_or(Error::NoRequest)?;
            assert_eq!(*failed.action(), i);
            assert_eq!(failed.observe(f64::NAN), Err(Error::InvalidUtility));
        }
        let job = root.allocate(&mut quote).ok_or(Error::NoRequest)?;
        assert_eq!(*job.action(), i);
        job.observe(0.)?;
    }
    assert_eq!(calls, width + 2);
    assert_eq!(root.remaining(), 0);
    for (branch, charge) in root.branches() {
        assert_eq!(branch.visits, 1);
        assert_eq!(charge, if *branch.action == width / 2 { 3 } else { 1 });
    }
    Ok(())
}

#[test]
fn a_priced_menu_only_requotes_unobserved_jobs_during_coverage() -> Result<(), Error> {
    let mut root = WorkRoot::new([7, 6, 5, 4, 3, 2], 27);
    for price in 2_u64..=7 {
        let mut calls = 0_u64;
        let job = root
            .allocate(|&cost| {
                calls += 1;
                NonZeroU64::new(cost)
            })
            .ok_or(Error::NoRequest)?;
        assert_eq!(*job.action(), price);
        assert_eq!(calls, 8 - price);
        job.observe(1.)?;
    }
    assert_eq!(root.remaining(), 0);
    Ok(())
}

// Compare against all affordable indices, including infinite first visits.
fn full_scan(root: &WorkRoot<usize>, prices: &[u64]) -> Option<(usize, NonZeroU64)> {
    let n = root.branches().map(|(b, _)| b.visits).sum::<u64>();
    let factor =
        crate::sampled::DEFAULT_EXPLORATION * Math::Portable.log_count(1. + n as f64).sqrt();
    root.branches()
        .filter_map(|(b, _)| {
            let cost = NonZeroU64::new(prices[*b.action])?;
            let gain = crate::alloc::uct_marginal(b.value, factor, b.visits as u32, 0);
            (cost.get() <= root.remaining() && gain > 0.).then_some((
                *b.action,
                cost,
                gain / cost.get() as f64,
            ))
        })
        .max_by(|a, b| a.2.total_cmp(&b.2).then(b.1.cmp(&a.1)).then(b.0.cmp(&a.0)))
        .map(|(slot, cost, _)| (slot, cost))
}

#[test]
fn changing_prices_holes_and_refunds_match_a_full_scan() -> Result<(), Error> {
    let budget = 90;
    let mut root = WorkRoot::new(0..4, budget);
    let menus = [
        [0, 3, 4, 3],
        [0, 2, 1, 4],
        [0, 3, 0, 2],
        [0, 2, 3, 4],
        [0, 0, 0, 0],
        [5, 2, 1, 2],
        [7, 1, 1, 1],
        [1, 3, 1, 0],
    ];
    let mut spent = 0;
    for prices in menus.into_iter().cycle().take(112) {
        let expected = full_scan(&root, &prices);
        let mut called = [false; 4];
        let job = root.allocate(|&i| {
            assert!(!called[i]);
            called[i] = true;
            NonZeroU64::new(prices[i])
        });
        assert_eq!(job.as_ref().map(|j| (*j.action(), j.cost())), expected);
        if let Some(job) = job {
            let used = NonZeroU64::new(job.cost().get().div_ceil(2)).ok_or(Error::InvalidConfig)?;
            let gain = [-1., 0., 0.25, 0.75][*job.action()];
            job.settle(used, gain)?;
            spent += used.get();
        }
        assert_eq!(root.remaining(), budget - spent);
        assert_eq!(root.branches().map(|(_, cost)| cost).sum::<u64>(), spent);
    }
    assert_eq!(root.remaining(), 0);
    Ok(())
}

#[test]
fn admission_handles_holes_maximum_charges_and_nested_splits() -> Result<(), Error> {
    let mut root = WorkRoot::new([0, 1, 2, 3], u64::MAX);
    let peek = |i: &u64| NonZeroU64::new(if *i < 2 { 0 } else { u64::MAX });
    let job = root.allocate(peek).ok_or(Error::NoRequest)?;
    assert_eq!(*job.action(), 2);
    let mut nested = WorkRoot::new(['a', 'b'], job.cost().get() - 1);
    let price = u64::MAX / 2;
    for action in ['a', 'b'] {
        let sub = nested
            .allocate(|_| NonZeroU64::new(price))
            .ok_or(Error::NoRequest)?;
        assert_eq!(*sub.action(), action);
        sub.observe(1.)?;
    }
    assert_eq!(nested.remaining(), 0);
    job.observe(0.5)?;
    assert_eq!(root.remaining(), 0);
    assert!(root.allocate(|_| Some(NonZeroU64::MIN)).is_none());
    assert_eq!(root.branches().map(|(_, cost)| cost).sum::<u64>(), u64::MAX);
    assert!(
        WorkRoot::<bool>::new([], 1)
            .allocate(|_| Some(NonZeroU64::MIN))
            .is_none()
    );
    Ok(())
}

#[test]
fn aborted_and_invalid_jobs_pay_without_corrupting_statistics() -> Result<(), Error> {
    let mut root = WorkRoot::new([()], 7);
    let unit = |_: &()| Some(NonZeroU64::MIN);
    let _discarded = root.allocate(unit);
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.01, -1.01] {
        assert_eq!(
            root.allocate(unit)
                .ok_or(Error::NoRequest)?
                .observe(invalid),
            Err(Error::InvalidUtility)
        );
    }
    root.allocate(unit).ok_or(Error::NoRequest)?.observe(-1.)?;
    assert_eq!(root.remaining(), 0);
    assert_eq!(root.branches().next(), Some((Branch::new(&(), -1.), 7)));
    Ok(())
}

#[test]
fn observed_cost_efficiency_changes_the_schedule_without_changing_means() -> Result<(), Error> {
    let mut root = WorkRoot::new(["small", "large"], 1000);
    let quote = |a: &&str| NonZeroU64::new(if *a == "small" { 1 } else { 8 });
    while let Some(job) = root.allocate(quote) {
        let reward = if *job.action() == "large" {
            0.875
        } else {
            0.25
        };
        job.observe(reward)?;
    }
    let mut entries = root.branches();
    let (small, a) = entries.next().ok_or(Error::NoRequest)?;
    let (large, b) = entries.next().ok_or(Error::NoRequest)?;
    assert!(small.visits > large.visits && large.visits > 0);
    assert!(a > b);
    assert_eq!((small.value, large.value), (0.25, 0.875));
    assert_eq!((a, b), (small.visits, large.visits * 8));
    assert_eq!(a + b, 1000);
    Ok(())
}

#[test]
fn skip_insufficient_budget_and_stop_on_adverse_evidence() -> Result<(), Error> {
    let mut root = WorkRoot::new([200, 1], 100);
    while let Some(job) = root.allocate(|&price| NonZeroU64::new(price)) {
        assert_eq!(*job.action(), 1);
        job.observe(-1.)?;
    }
    assert!((1..100).contains(&root.remaining()));
    // Newly affordable, untried work is still visible.
    let new = root
        .allocate(|_| NonZeroU64::new(1))
        .ok_or(Error::NoRequest)?;
    assert_eq!(*new.action(), 200);
    new.observe(0.5)
}

#[test]
fn only_successful_bounded_jobs_return_unused_credit() -> Result<(), Error> {
    let mut root = WorkRoot::new([()], u64::MAX);
    let job = root
        .allocate(|_| NonZeroU64::new(u64::MAX))
        .ok_or(Error::NoRequest)?;
    job.settle(NonZeroU64::MIN, -0.5)?;
    assert_eq!(root.remaining(), u64::MAX - 1);
    let job = root
        .allocate(|_| NonZeroU64::new(20))
        .ok_or(Error::NoRequest)?;
    assert_eq!(job.settle(NonZeroU64::MAX, 0.), Err(Error::InvalidConfig));
    let job = root
        .allocate(|_| NonZeroU64::new(30))
        .ok_or(Error::NoRequest)?;
    assert_eq!(
        job.settle(NonZeroU64::MIN, f64::NAN),
        Err(Error::InvalidUtility)
    );
    let (branch, actual) = root.branches().next().ok_or(Error::NoRequest)?;
    assert_eq!((actual, branch.visits, branch.value), (51, 1, -0.5));
    assert_eq!(root.remaining() + actual, u64::MAX);
    Ok(())
}
