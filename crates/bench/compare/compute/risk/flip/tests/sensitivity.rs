use super::*;

fn events(input: &[u8]) -> Row {
    let mut row = Row::default();
    for &e in input {
        row.add(e);
    }
    row
}

#[test]
fn one_more_fall_must_change_the_decision() {
    let rows = [events(&[1, 1]), events(&[64, 64]), events(&[0, 0])];
    let mut local = Recheck::new(Rule::Flip, 3, &[0., 0.], &[1., 0., 0.]);
    local.refresh(0, &rows);
    assert_eq!(local.scores, [1. / 3., 0., 0.]);
    assert_eq!((local.meter.tests, local.meter.changes), (1, 1));
    assert_eq!(rows[0].next, [1, 1]);
    assert_eq!(rows[0].hits, 0);
    let rows = [events(&[1, 1]), events(&[64, 64]), events(&[64, 64])];
    local.refresh(0, &rows);
    assert_eq!(local.scores, [0.; 3]);
    assert_eq!((local.meter.tests, local.meter.changes), (2, 1));
    local.rule = Rule::Local;
    local.refresh(0, &rows);
    assert_eq!(local.scores[0], 1. / 3.);
}

#[test]
fn paid_evidence_only() {
    let rows = [events(&[1, 1]), events(&[0, 0])];
    let mut local = Recheck::new(Rule::Flip, 2, &[0., 0.], &[1., 0.]);
    local.refresh(0, &rows);
    assert_eq!(local.meter.tests, 0);
    let rows = [events(&[1; 8]), events(&[64, 64])];
    local.refresh(0, &rows);
    assert_eq!(local.meter.tests, 0);
    let mut zero = Recheck::new(Rule::Flip, 2, &[0., 0.], &[0.; 2]);
    zero.refresh(0, &[events(&[1, 1]), events(&[64, 0])]);
    assert_eq!(zero.meter.tests, 0);
}

#[test]
fn never_consume_an_unpaid_suffix() {
    for rule in [Rule::Skip, Rule::Local, Rule::Flip] {
        let mut n = [0; 6];
        let paid = spend(2, 0, &[0, 1, 2, 3, 4, 5], 13, (Occupied, rule), |i, t| {
            assert_eq!(n[i], t);
            n[i] += 1;
            [1, 64, 3, 64, 2, 2][i]
        });
        assert_eq!(n.iter().sum::<usize>(), 25);
        assert_eq!(&n[..2], &[8, 8]);
        assert_eq!(paid.read(true).trace.len(), 13);
        assert_eq!(paid.meter.updates, 3 * usize::from(rule != Rule::Skip));
    }
}
