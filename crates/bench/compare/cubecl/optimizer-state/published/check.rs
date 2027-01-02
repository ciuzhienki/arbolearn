//! Flex executes all K rows on a throwaway optimizer in place of graph replay.
//! No head/tail call is made on the active learner. Compare all persisted leaves.
use super::{Dqn, DqnConfig, PreparedBatch, Row, Rule, Update, session::Session};
use crate::{_adam::bridge::Template, Checkpoint, Error, Mlp, RecordError};
use burn::optim::OptimizerRecord;
use burn_pack::{Bytes, Reader};
use mcts::{
    rl::{Discrete, Step},
    root::Rule::Argmax,
};

type Agent = Dqn<Mlp>;
const AFTER_BIND: usize = usize::MAX - 1;
impl Session {
    fn advance(
        &mut self,
        steps: &[(&PreparedBatch, f64)],
        fail_after: usize,
    ) -> Result<Vec<Update>, Error> {
        if steps.is_empty() || self.agent.updates.checked_add(steps.len() as u64).is_none() {
            return Err(Error::InvalidInterval);
        }
        let end = self
            .bank
            .clock
            .checked_add(steps.len())
            .ok_or(Error::InvalidInterval)?;
        i32::try_from(end).map_err(|_| Error::Dimensions)?;
        for &(batch, rate) in steps {
            crate::_network::check_rate(rate)?;
            self.agent.compatible(batch)?;
        }

        let mut temp = self.agent.stage();
        let (optimizer, watch) = self.template.bind(&temp.online, &self.bank, usize::MAX)?;
        temp.optimizer = optimizer;
        let mut reports = Vec::with_capacity(steps.len());
        let mut output = None;
        for (index, &(batch, rate)) in steps.iter().enumerate() {
            reports.push(temp.at_rate(rate).prepared(batch)?);
            let bank = watch.observe(&temp.online)?;
            if bank.clock != self.bank.clock + 1 + index {
                return Err(Error::InvalidInterval);
            }
            output = Some(bank);
        }
        drop(watch);
        let output = output.ok_or(Error::EmptyBatch)?;
        // Destroy the temporary optimizer before transferring the observed
        // states through the same per-ID replacement path used by CUDA.
        temp.optimizer = crate::_adam::optimizer();
        let bank = self.bank.copy_from(&temp.online, &output)?;
        self.publish(temp, bank, fail_after)?;
        Ok(reports)
    }
}

pub(crate) fn adam_record(
    saved: &Checkpoint,
) -> Result<OptimizerRecord, Box<dyn std::error::Error>> {
    let (_name, _dtype, _shape, _id, bytes) = Reader::from_bytes(saved.to_bytes()?)?
        .into_tensors()?
        .into_iter()
        .find(|t| t.name == "adam")
        .ok_or("missing Adam")?
        .into_parts()?;
    Ok(OptimizerRecord::from_bytes(bytes)?)
}

pub(crate) fn equal(a: Bytes, b: Bytes, count: usize) -> Result<(), RecordError> {
    let (a, b) = (Reader::from_bytes(a)?, Reader::from_bytes(b)?);
    assert_eq!(a.scalars(), b.scalars());
    assert_eq!(a.metadata(), b.metadata());
    let [a, b] = [a.into_tensors()?, b.into_tensors()?].map(|mut rows| {
        rows.sort_by(|a, b| a.name.cmp(&b.name));
        rows
    });
    assert_eq!((a.len(), b.len()), (count, count));
    for (a, b) in a.into_iter().zip(b) {
        let (n, t, s, id, x) = a.into_parts()?;
        let (nn, tt, ss, ii, y) = b.into_parts()?;
        assert_eq!((n, t, s, id), (nn, tt, ss, ii));
        assert_eq!(x, y);
    }
    Ok(())
}

fn compare(a: &Agent, b: &Agent) -> Result<(), RecordError> {
    use burn::module::Module;
    assert_eq!(a.updates(), b.updates());
    let save = |n: &Mlp| n.clone().into_record().into_bytes();
    equal(save(a.model())?, save(b.model())?, 4)?;
    equal(save(a.target())?, save(b.target())?, 4)?;
    equal(a.optimizer.into_bytes()?, b.optimizer.into_bytes()?, 8)
}

pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    let d = crate::default_device();
    let mut cases = 0;
    let mut faults = 0;
    for rule in [Rule::Dqn, Rule::Double] {
        for sync_every in [1, 4, 13] {
            for from_disk in [false, true] {
                let cfg = DqnConfig {
                    rule,
                    sync_every,
                    ..Default::default()
                };
                let new = |seed| Agent::new(Mlp::new(3, 7, 4, &d, seed)?, &d, cfg);
                let mut reference = new(11)?;
                let a = Row {
                    observation: Discrete::new([0.5, -0.4, 1.], [3, 0, 1]),
                    action: 0,
                    info: (),
                    next: Step::new(Discrete::new([0.2, 0.8, -0.1], [1, 3]), 0.25),
                };
                let b = Row {
                    observation: Discrete::new([-0.2, 0.3, 0.75], [2, 3]),
                    action: 3,
                    info: (),
                    next: Step::terminal(Discrete::new([0., 0., 0.], []), -0.25),
                };
                let x = reference.prepare_with_rule(&[&a, &b, &a], Argmax)?;
                let y = reference.prepare_returns(&[&b, &a, &b], &[1.25, -0.125, -0.75])?;
                let steps = [
                    (&x, 0.011),
                    (&y, 0.003),
                    (&x, 0.005),
                    (&x, 0.002),
                    (&y, 0.013),
                ];
                assert!(matches!(
                    Template::adopt(&reference.online, &d, reference.optimizer.to_record()),
                    Err(Error::NoGradient)
                ));
                for _ in 0..2 {
                    reference
                        .at_rate(0.01)
                        .with_target_sync(false)
                        .prepared(&x)?;
                }
                // Decouple the learner clock from all slot clocks.
                reference.updates = 9;
                let before_adoption = reference.clone();
                let source = Checkpoint::from_bytes(reference.checkpoint()?.to_bytes()?)?;
                let mut unrelated = new(701)?;
                assert!(Template::adopt(&unrelated.online, &d, adam_record(&source)?).is_err());
                let mut live = if from_disk {
                    unrelated.restore(&source)?;
                    Session::adopt(unrelated, adam_record(&source)?)?
                } else {
                    Session::new(reference.clone())?
                };
                compare(&live.agent, &reference)?;
                assert_eq!(live.bank.clock, 2);
                // The marker is a genuine, self-contained fresh state. Two independent
                // optimizers start on identical warm parameters, both without history.
                let mut vacant = live.agent.clone();
                vacant.optimizer = live.template.round_trip_empty()?;
                let mut zero = reference.clone();
                zero.optimizer = crate::_adam::optimizer();
                assert_eq!(vacant.update_prepared(&x)?, zero.update_prepared(&x)?);
                compare(&vacant, &zero)?;
                faults += live.template.check_faults(&live.agent.online, &live.bank)?;
                compare(&live.agent, &reference)?;
                // Check both clocks before submitting a single operation. Each trial
                // has its own counters and shares only immutable state handles.
                for (updates, clock, why) in [
                    (u64::MAX - 2, 2, Error::InvalidInterval),
                    (9, usize::MAX - 2, Error::InvalidInterval),
                    (9, i32::MAX as usize - 2, Error::Dimensions),
                ] {
                    let mut agent = live.agent.clone();
                    agent.updates = updates;
                    let mut bank = live.bank.clone();
                    bank.clock = clock;
                    let mut trial = Session {
                        agent,
                        template: live.template.clone(),
                        bank,
                    };
                    assert_eq!(trial.advance(&steps[..3], usize::MAX), Err(why));
                    compare(&live.agent, &reference)?;
                    faults += 1;
                }
                for k in [1, 5, 3] {
                    let prior = live.agent.clone();
                    let before = reference.clone();
                    let group = steps.get(..k).ok_or(Error::Dimensions)?;
                    let mut bad = group.to_vec();
                    bad.first_mut().ok_or(Error::EmptyBatch)?.1 = 0.;
                    assert_eq!(live.advance(&bad, usize::MAX), Err(Error::InvalidRate));
                    compare(&live.agent, &before)?;
                    bad = group.to_vec();
                    bad.last_mut().ok_or(Error::EmptyBatch)?.1 = f64::NAN;
                    assert_eq!(live.advance(&bad, usize::MAX), Err(Error::InvalidRate));
                    compare(&live.agent, &before)?;
                    faults += 2;
                    for stop in [1, 2, 4, AFTER_BIND] {
                        assert_eq!(live.advance(group, stop), Err(Error::Output));
                        compare(&live.agent, &before)?;
                        compare(&prior, &before)?;
                        faults += 1;
                    }
                    let reports = live.advance(group, usize::MAX)?;
                    assert_eq!(reports.len(), k);
                    for (report, &(batch, rate)) in reports.into_iter().zip(group) {
                        assert_eq!(report, reference.at_rate(rate).prepared(batch)?);
                    }
                    compare(&live.agent, &reference)?;
                    compare(&prior, &before)?;
                    let mut branch = prior.clone();
                    let mut control = before.clone();
                    assert_eq!(
                        branch.fit_prepared([&x, &y])?,
                        control.fit_prepared([&x, &y])?
                    );
                    compare(&branch, &control)?;
                    compare(&prior, &before)?;
                    compare(&live.agent, &reference)?;
                    cases += 1;
                    if k == 5 {
                        // Interleave an ordinary step and then immediately re-enter
                        // a full-width group without a cold optimizer export.
                        let old = live.agent.clone();
                        let control = reference.clone();
                        assert_eq!(live.update_prepared(&y)?, reference.update_prepared(&y)?);
                        compare(&live.agent, &reference)?;
                        compare(&old, &control)?;
                    }
                }

                // Resume a published state into an ordinary learner and a fresh live session.
                let published = Checkpoint::from_bytes(live.agent.checkpoint()?.to_bytes()?)?;
                let mut restored = new(888)?;
                restored.restore(&published)?;
                compare(&restored, &reference)?;
                let mut resumed = Session::adopt(restored.clone(), adam_record(&published)?)?;
                let saved = live.agent.clone();
                let expected = reference.clone();
                // Direct ordinary handoff, no record conversion and no capture attached.
                let mut ordinary = live.into_agent();
                for batch in [&y, &x] {
                    let report = reference.update_prepared(batch)?;
                    assert_eq!(ordinary.update_prepared(batch)?, report);
                    assert_eq!(restored.update_prepared(batch)?, report);
                    compare(&ordinary, &reference)?;
                    compare(&restored, &reference)?;
                }
                let updates = resumed.advance(
                    &[(&y, cfg.learning_rate), (&x, cfg.learning_rate)],
                    usize::MAX,
                )?;
                assert_eq!(updates.len(), 2);
                compare(&resumed.agent, &reference)?;
                compare(&saved, &expected)?;
                let mut reloaded = new(444)?;
                reloaded.restore(&source)?;
                compare(&reloaded, &before_adoption)?;
                cases += 1;
                println!("PASS {rule:?} sync={sync_every} from_disk={from_disk}");
            }
        }
    }
    println!("PASS Mlp groups={cases}, rejected={faults}");
    crate::planning::probe_policy::spatial()?;
    Ok(())
}
