//! Compare the same resident model and precision, including the final short block.

use super::*;
use arbolearn::root::normalize_vector_policy;

fn bits(out: &Outcome) -> Vec<u64> {
    out.value
        .iter()
        .chain(&out.improved)
        .chain(&out.policy_value)
        .chain(out.qvalues.iter().flatten())
        .map(|x| x.to_bits())
        .collect()
}

#[test]
fn cuda_sparse_menus_match_explicit_exclusions_bit_for_bit() -> Result<(), Error> {
    let table = Table::new(&[state()])?;
    let gpu = table.cuda(0);
    let small = gpu.to_f32()?.with_compensated_backups();
    for scale in [0., 2f64.powi(-160), 0.875] {
        let cfg = config(scale);
        for mixed in [false, true] {
            let mut rows = vec![menu(None); 33];
            if mixed {
                rows[17] = menu(Some(31));
            }
            let roots = explicit(&rows, cfg);
            let mut narrow = small.search(&roots, cfg)?;
            // The public f32 planner normalizes the imported training targets.
            for out in &mut narrow {
                normalize_vector_policy(
                    &mut out.improved,
                    &out.qvalues,
                    &mut out.policy_value,
                    1e-6,
                )
                .unwrap();
            }
            for (planners, reference) in [
                (
                    [gpu.planner(cfg), gpu.planner_bounded(cfg, 7)],
                    gpu.search(&roots, cfg)?,
                ),
                ([small.planner(cfg), small.planner_bounded(cfg, 7)], narrow),
            ] {
                for mut planner in planners {
                    let got = reanalyze(&mut planner, seeds(&rows)).unwrap();
                    assert_eq!(got.len(), reference.len());
                    for (choice, want) in got.iter().zip(&reference) {
                        assert_eq!(Some(choice.action), want.action);
                        assert_eq!(&choice.info, want);
                        assert_eq!(bits(&choice.info), bits(want));
                    }
                }
            }
        }
    }
    Ok(())
}
