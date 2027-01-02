use super::*;

#[test]
fn local_changes_affect_only_the_given_contexts() {
    for task in [Task::Dispatch, Task::Reserve] {
        let mut changed = [false; 5];
        for x in 0..5 {
            changed[x] = true;
            let mut differences = 0;
            for i in 0..35 {
                let before = task.batch(34, i, [false; 5]);
                let after = task.batch(34, i, [true; 5]);
                let mixed = task.batch(34, i, changed);
                for j in 0..30 {
                    for a in 0..3 {
                        let obs = mixed[j][a];
                        let expected = if j / 6 == x { after } else { before }[j][a];
                        assert_eq!(obs.reward, expected.reward);
                        assert_eq!(obs.next, expected.next);
                        differences += usize::from(obs.reward != before[j][a].reward);
                    }
                }
            }
            assert!(differences > 0);
            changed[x] = false;
        }
    }
}

#[test]
fn repeated_contexts_with_equal_clock_match_synchronous_tickets() {
    let times = [204; 5];
    for step in 202..205 {
        let mixed = Task::Dispatch.batch(311, step, times.map(|t| step + 1 >= t));
        let reference = Task::Dispatch.batch(311, step, [step >= 203; 5]);
        for (x, y) in mixed.iter().flatten().zip(reference.iter().flatten()) {
            assert_eq!(x.next, y.next);
            assert_eq!(x.reward, y.reward);
        }
    }
}
