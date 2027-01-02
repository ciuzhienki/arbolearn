use arbolearn_device::{BatchedModel, Config, Error, Prediction, Root, Transition, nn};

#[test]
fn scale_over_live_logits_before_packing_a_decision() {
    let make =
        |logits| Prediction::from_logits((), 0, vec![4.], &[true, false, true, true], logits);
    let node = make(vec![2., f64::NAN, 3., f64::NEG_INFINITY]).unwrap();
    assert_eq!(
        node.priors,
        [Some((-1_f64).exp()), None, Some(1.), Some(0.)]
    );
    let mut empty = [];
    assert!(!nn::logit_weights(&mut empty));
    for x in [f64::NAN, f64::INFINITY] {
        assert_eq!(
            make(vec![2., 0., x, 3.]).err(),
            Some(Error::Model { state: 0 })
        );
        let mut slots = [-100., x, 10.];
        assert!(!nn::logit_weights(&mut slots));
        assert_eq!((slots[0], slots[2]), (-100., 10.));
    }
    assert_eq!(make(vec![1.]).err(), Some(Error::Dimensions));
    let mut huge = [-f64::MAX, f64::MAX, f64::MAX];
    assert!(nn::logit_weights(&mut huge));
    assert_eq!(huge, [0., 1., 1.]);
}

#[test]
fn zero_logits_and_terminal_padding_have_distinct_tree_behavior() {
    let no = f64::NEG_INFINITY;
    let a =
        Prediction::from_logits((), 0, vec![0.], &[true, false, true], vec![no, 4., no]).unwrap();
    let b = Prediction::from_logits(
        (),
        0,
        vec![0.],
        &[true, false, true],
        vec![9., f64::INFINITY, 9.],
    )
    .unwrap();
    let terminal =
        Prediction::from_logits((), 0, vec![7.], &[false; 3], vec![f64::NAN; 3]).unwrap();
    let model = BatchedModel::new(vec![a, b, terminal.clone()]).unwrap();
    let roots = [Root::new(0), Root::new(1), Root::new(2)];
    let out = model
        .search(
            &roots,
            Config {
                budget: 8,
                ..Default::default()
            },
            |batch, replies| {
                for input in batch {
                    assert_ne!(input.action, 1);
                    replies.push(Transition {
                        child: terminal.clone(),
                        reward: vec![0.],
                        discount: 1.,
                    });
                }
                Ok::<_, ()>(())
            },
        )
        .unwrap();
    assert_eq!(out[0], out[1]);
    assert_eq!(out[2].action, None);
    assert_eq!(out[2].value, [7.]);
}
