use super::*;

#[test]
fn indicator_counts_only_observed_high_successors() {
    let empty = Sample {
        reward: f64::NEG_INFINITY,
        next: None,
    };
    let mut tape = [[[empty; 3]; 30]; 2];
    tape[1][0][1].next = Some(3);
    tape[0][0][0] = Sample {
        reward: -0.5,
        next: Some(3),
    };
    tape[1][0][0] = Sample {
        reward: 1.,
        next: Some(2),
    };
    tape[0][5][2] = Sample {
        reward: 1.5,
        next: None,
    };
    let sums = block(&tape);
    assert_eq!(sums[0], [0.5, 1.25, 1., -0.5]);
    assert_eq!(sums[1], [0.; 4]);
    assert_eq!(sums[17], [1.5, 2.25, 0., 0.]);
}

#[test]
fn record_requested_values_at_both_endpoints() {
    let mut report = Report {
        values: (0..16).map(|i| [[i as f32; 3]; TRAIN]).collect(),
        ..Report::default()
    };
    report.emit_values(3, &[3, 7, 3, 4]);
    let data = report.data.as_chunks::<4>().0;
    assert_eq!(data.len(), 180);
    assert!(data[..90].iter().all(|&v| f32::from_le_bytes(v) == 7.));
    assert!(data[90..].iter().all(|&v| f32::from_le_bytes(v) == 12.));
}

#[test]
#[should_panic]
fn reject_a_short_tape() {
    Report::default().moments(&[]);
}
