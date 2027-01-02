use super::*;

#[allow(dead_code)]
#[path = "../learn.rs"]
mod original;

#[test]
fn read_before_the_update_and_leave_every_parameter_unchanged() {
    let mut original = original::Learner::new(14, loss::Loss::Huber);
    let mut candidate = Learner::new(14, loss::Loss::Huber);
    let mut seen = Vec::new();
    for t in 0..336 {
        let batch = Task::Dispatch.batch(32, t, [t >= 244; 5]);
        candidate.advance(&batch, |q| {
            seen.push(t);
            for (i, r) in q.iter().enumerate() {
                assert_eq!(r.map(|x| x as f32), original::scores(&original.online, i));
            }
        });
        original.advance(&batch);
        assert_eq!(candidate.online, original.online);
    }
    assert_eq!(seen, (0..336).step_by(28).collect::<Vec<_>>());
}

#[test]
fn no_final_prediction_in_a_two_checkpoint_prefix() {
    let mut s = Stream::new(336, [0, 3]);
    for t in 0..=336 {
        let rows = [[if t == 308 { 1. } else { -1. }, 0., -2.]; 30];
        s.observe(t, &rows);
    }
    assert_eq!(s.policies[0], [1; 30]);
    assert_eq!(s.policies[1], [0; 30]);
}

#[test]
fn paired_variance_and_tie() {
    assert_eq!(choose(&[0.; 28]).2, 0);
    assert_eq!(choose(&[0., 1.]).2, 0);
    assert_eq!(choose(&[1e-11; 28]).2, 0);
    assert_eq!(choose(&[1.; 28]), (1., 0., 1));
    let batch = Task::Reserve.batch(114, 87, [false; 5]);
    assert_eq!(difference(&[[0; 30]; 2], &batch), 0.);
}
