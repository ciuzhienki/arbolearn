#[test]
fn separate_reward_and_continuation() {
    let big = 2f64.powi(60);
    for (mass, sign) in [(1., 1.), (3., 1.), (3., -1.)] {
        let g = Graph::new(
            &[0, 1, 2],
            &[(0., 0., 1., 2), (1., 1., 1., 2)],
            &[(1., 2), (1., 3)],
            &[
                (1., mass * big, sign, 1),
                (mass, -big, sign, 1),
                (1., sign * 0.5, 0., 1),
            ],
        )
        .unwrap();
        check(&g);
        assert_eq!(run::<f32>(&g, true).unwrap()[1].q[0], sign);
        assert_eq!(run::<f64>(&g, false).unwrap()[2].q[0], sign);
    }
}

#[test]
fn unscaled_accumulation_can_overflow() {
    let g = Graph::new(
        &[0, 1, 2],
        &[(0., 0., 1., 1), (0., 1., 1., 1)],
        &[(1., 2)],
        &[(1., f64::MAX, 0., 1), (1., f64::MAX / 2., 0., 1)],
    )
    .unwrap();
    assert_eq!(run::<f64>(&g, true).unwrap()[0].q[0], 0.75 * f64::MAX);
}
