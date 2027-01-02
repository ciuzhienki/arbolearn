use super::*;

#[test]
fn repeated_observations_and_nonbinding_limits_preserve_evidence() -> Result<()> {
    for task in [Task::Cart, Task::Pendulum] {
        let sample = match task {
            Task::Cart => task.collect(cart(), 13, 4)?,
            Task::Pendulum => task.collect(swing(), 13, 4)?,
        };
        let (rows, noise) = diagnose(task, &sample, 1)?;
        assert_eq!(noise.len(), 4);
        assert!(rows.iter().all(|p| p["matched"].is_array()));
    }
    Ok(())
}

#[test]
fn physical_priority_breaks_ties_independently_of_counts() -> Result<()> {
    let row = |v: Vec<u64>, q: Vec<f64>| -> Result<Record> {
        Ok(Record {
            row: Evidence {
                play: 0,
                top: Top::new(&q)?,
                q,
                visits: v,
            },
            predictions: 64,
        })
    };
    let first = row(vec![27, 27, 10], vec![2., 1., 0.])?;
    let second = row(vec![10, 27, 27], vec![0., 1., 2.])?;
    let actions = pooled(&first, Some(&second))?;
    assert_eq!(choices(&actions, &[2, 1, 0])?, (1, 2));
    assert_eq!(choices(&actions, &[0, 1, 2])?, (1, 0));
    assert_eq!(choices(&pooled(&first, Some(&first))?, &[2, 1, 0])?, (0, 0));
    Ok(())
}

fn along_path(task: Task, draw: &Draw, stream: Layout, path: &[usize]) -> Result<Vec<Vec<usize>>> {
    use arbolearn::model::{Evaluator, Input, Prediction};
    let mut model = tree(task, 64, stream)?.planner.evaluator;
    let root = draw.root(task, stream);
    let mut initial = Vec::new();
    model.initial(&[&root], &mut initial);
    let mut node = initial.pop().ok_or("missing root")?;
    let mut menus = Vec::new();
    let mut actions = path.iter();
    loop {
        let Prediction::Decision {
            handle,
            actions: menu,
            ..
        } = node
        else {
            return Err("unexpected leaf".into());
        };
        menus.push(menu);
        let Some(&action) = actions.next() else {
            return Ok(menus);
        };
        let mut results = Vec::new();
        model.evaluate(
            &[&Input {
                parent: handle,
                action,
            }],
            &mut results,
        );
        node = results.pop().ok_or("missing child")?.child;
    }
}

#[test]
fn reversal_tracks_physical_actions_instead_of_expansion_order() -> Result<()> {
    let task = Task::Pendulum;
    let mut rng = Rng::new(134);
    let mut seen = std::collections::HashSet::new();
    for row in task.collect(swing(), 87, 8)? {
        let draw = Draw::new(task, row.observation, &mut rng);
        for path in [&[1, 2, 0, 0, 1], &[0, 1, 1, 2, 0]] {
            let mut menus = along_path(task, &draw, Layout::Single, path)?;
            seen.extend(menus.iter().skip(1).cloned());
            for actions in &mut menus {
                actions.reverse();
            }
            assert_eq!(menus, along_path(task, &draw, Layout::Reverse, path)?);
        }
    }
    assert!(seen.len() > 1);
    Ok(())
}

fn check_lanes(b: Block<impl Control>, readout: Readout, cap: Option<u32>) -> Result<()> {
    for arm in [
        Layout::Single,
        Layout::Repeat,
        Layout::Fresh,
        Layout::Reverse,
    ] {
        let run = |lanes| b.split_budget(arm, readout, cap, 3, lanes);
        let a = run(1)?;
        let c = run(3)?;
        for field in ["score", "replaced", "disagree"] {
            assert_eq!(a[field], c[field], "{arm:?}: {field}");
        }
        for field in ["roots", "transitions"] {
            assert_eq!(a["audit"]["work"][field], c["audit"]["work"][field]);
        }
    }
    Ok(())
}

#[test]
fn episode_results_do_not_depend_on_lane_count() -> Result<()> {
    check_lanes(
        Block {
            task: Task::Cart,
            env: cart(),
            seed: 2041,
        },
        Readout::Visits,
        Some(SHORT),
    )?;
    check_lanes(
        Block {
            task: Task::Pendulum,
            env: swing(),
            seed: 101,
        },
        Readout::Value,
        None,
    )
}
