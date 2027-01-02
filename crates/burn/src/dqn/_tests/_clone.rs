use super::*;
use burn::{module::ModuleMapper, optim::GradientsParams};

#[test]
fn interleaved_clones_match_independent_adam_and_target_histories()
-> Result<(), Box<dyn std::error::Error>> {
    let d = device();
    let config = DqnConfig {
        sync_every: 3,
        learning_rate: 0.01,
        ..Default::default()
    };
    let create = |seed| Dqn::new(Mlp::new(1, 8, 3, &d, seed)?, &d, config);
    let mut source = create(17)?;
    source.update(&[&row()])?;
    assert_ne!(source.model().export()?, source.target().export()?);
    let checkpoint = source.checkpoint()?;
    let mut controls = [create(3)?, create(7)?];
    for control in &mut controls {
        control.restore(&checkpoint)?;
    }

    let copy = source.clone();
    let mut branches = [source, copy];
    // Opposing gradients on the same action expose both shared and reset
    // moments. Each branch bootstraps again after its own target copy.
    for i in [1, 0, 0, 1, 1, 0] {
        let mut item = row();
        item.next.reward = if i == 0 { 8. } else { -8. };
        let report = branches[i].update(&[&item])?;
        assert_eq!(report, controls[i].update(&[&item])?);
        assert_eq!(report.synced, report.step == 3);
        for (branch, control) in branches.iter().zip(&controls) {
            assert_eq!(branch.config(), config);
            assert_eq!(branch.updates(), control.updates());
            assert_eq!(branch.model().export()?, control.model().export()?);
            assert_eq!(branch.target().export()?, control.target().export()?);
        }
    }
    assert_ne!(
        branches[0].target().export()?,
        branches[1].target().export()?
    );
    Ok(())
}

struct FreezeHidden;
impl ModuleMapper for FreezeHidden {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        match param.val().dims().as_slice() {
            [1, 4] | [4] => param.set_require_grad(false),
            _ => param,
        }
    }
}

#[test]
fn restored_training_preserves_frozen_layers_or_rejects_the_template()
-> Result<(), Box<dyn std::error::Error>> {
    let d = device();
    let create = |freeze, seed| {
        let model = Mlp::new(1, 4, 3, &d, seed)?;
        let model = if freeze {
            model.map(&mut FreezeHidden)
        } else {
            model
        };
        Dqn::new(model, &d, DqnConfig::default())
    };
    for frozen in [true, false] {
        let mut source = create(frozen, 7)?;
        source.update(&[&row()])?;
        let saved = crate::Checkpoint::from_bytes(source.checkpoint()?.to_bytes()?)?;
        let mut wrong = create(!frozen, 1)?;
        let before = wrong.model().export()?;
        assert!(matches!(
            wrong.restore(&saved),
            Err(crate::RecordError::Validation(_))
        ));
        assert_eq!(wrong.model().export()?, before);
        assert_eq!(wrong.updates(), 0);
        let mut resumed = create(frozen, 2)?;
        resumed.restore(&saved)?;
        assert_eq!(source.update(&[&row()])?, resumed.update(&[&row()])?);
        assert_eq!(source.model().export()?, resumed.model().export()?);
    }
    Ok(())
}

#[test]
fn clone_has_its_own_autodiff_graph_and_preserves_frozen_layers_and_replicas() -> Result<(), Error>
{
    let d = device();
    let mut initial = Mlp::new(1, 4, 3, &d, 5)?.export()?;
    initial.data.fill(0.25);
    let model = Mlp::from_weights(&initial, &d)?.map(&mut FreezeHidden);
    let mut source = Dqn::new(model, &d, DqnConfig::default())?;
    source.set_replicas(std::slice::from_ref(&d));
    let batch = source.prepare_returns(&[&row(), &row()], &[4., 4.])?;
    let mut copy = source.clone();

    // Parameter IDs must still address Adam slots, but gradient nodes must
    // not alias. Only the output weight and bias participate in backward.
    let input = Tensor::from_data([[1f32]], &d.autodiff());
    let mut tape = copy.model().forward(input).sum().backward();
    assert!(GradientsParams::from_module(&mut tape, source.model()).is_empty());
    assert_eq!(GradientsParams::from_grads(tape, copy.model()).len(), 2);

    let report = copy.update_prepared(&batch)?;
    let updated = copy.model().export()?;
    assert_eq!(initial.data[..8], updated.data[..8]);
    assert_ne!(initial.data[8..], updated.data[8..]);
    assert_eq!(source.model().export()?, initial);
    copy.set_replicas(&[]);
    assert_eq!(copy.update_prepared(&batch), Err(Error::Dimensions));
    assert_eq!(source.update_prepared(&batch)?, report);
    assert_eq!(source.model().export()?, updated);
    Ok(())
}

#[test]
fn repeated_fits_from_one_source_preserve_its_pending_tape_and_frozen_scores() -> Result<(), Error>
{
    let d = device();
    let config = DqnConfig {
        sync_every: 3,
        learning_rate: 0.01,
        ..Default::default()
    };
    let mut source = Dqn::new(Mlp::new(1, 5, 3, &d, 211)?, &d, config)?;
    let data = row();
    let positive = source.prepare_returns(&[&data], &[8.])?;
    let negative = source.prepare_returns(&[&data], &[-8.])?;
    source.update_prepared(&positive)?;
    let before = source.model().export()?;
    let target = source.target().export()?;
    assert_ne!(before, target);
    let saved = source.policy(RootRule::Argmax);
    let scores = saved.values(&[&data.observation])?;

    // Keep the source graph live while independent copies cross a target sync.
    let input = Tensor::from_data([[1f32]], &d.clone().autodiff());
    let pending = source.model().forward(input).sum();
    let mut expected = None;
    for _ in 0..3 {
        let mut branch = source.clone();
        let reports = branch.fit_prepared([&negative, &negative, &positive])?;
        let result = (reports, branch.model().export()?, branch.target().export()?);
        assert_ne!(result.1, before);
        assert_eq!(&result, expected.get_or_insert_with(|| result.clone()));
        assert_eq!(source.model().export()?, before);
        assert_eq!(source.target().export()?, target);
    }

    let gradients = pending.backward();
    assert_eq!(
        GradientsParams::from_grads(gradients, source.model()).len(),
        4
    );
    let reports = source.fit_prepared([&negative, &negative, &positive])?;
    assert_eq!(
        Some((reports, source.model().export()?, source.target().export()?)),
        expected
    );
    assert_eq!(saved.values(&[&data.observation])?, scores);
    Ok(())
}
