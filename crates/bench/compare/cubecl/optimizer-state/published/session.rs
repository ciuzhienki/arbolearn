//! One owner per continuing DQN. The bank and its matching learner advance together.
use super::{Dqn, PreparedBatch, Update};
use crate::{
    _adam::bridge::{Bank, Template},
    Error, Mlp,
};
use burn::optim::OptimizerRecord;

#[derive(Clone)]
pub struct Session {
    pub(super) agent: Dqn<Mlp>,
    pub(super) template: Template,
    pub(super) bank: Bank,
}

// A mutable view would let an ordinary step advance only the learner.
impl std::ops::Deref for Session {
    type Target = Dqn<Mlp>;
    fn deref(&self) -> &Self::Target {
        &self.agent
    }
}

impl Session {
    /// Adopt a learner with a complete, uniform Adam history.
    pub fn new(agent: Dqn<Mlp>) -> Result<Self, Error> {
        // One cold read for a pre-trained bare learner. Keep it outside the timer.
        let record = agent.optimizer.to_record();
        Self::adopt(agent, record)
    }

    pub(super) fn adopt(mut agent: Dqn<Mlp>, history: OptimizerRecord) -> Result<Self, Error> {
        if agent.optimizer.has_gradient_clipping() {
            return Err(Error::Dimensions);
        }
        let (template, bank) = Template::adopt(&agent.online, &agent.device, history)?;
        let (optimizer, capture) = template.bind(&agent.online, &bank, usize::MAX)?;
        drop(capture);
        agent.optimizer = optimizer;
        Ok(Self {
            agent,
            template,
            bank,
        })
    }

    pub(super) fn publish(
        &mut self,
        mut next: Dqn<Mlp>,
        bank: Bank,
        fail_after: usize,
    ) -> Result<(), Error> {
        let n = next
            .updates
            .checked_sub(self.agent.updates)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or(Error::InvalidInterval)?;
        if n == 0 || self.bank.clock.checked_add(n) != Some(bank.clock) {
            return Err(Error::InvalidInterval);
        }
        let (optimizer, watch) = self.template.bind(&next.online, &bank, fail_after)?;
        drop(watch);
        next.optimizer = optimizer;
        #[cfg(feature = "cpu")]
        if fail_after == usize::MAX - 1 {
            return Err(Error::Output);
        }
        self.agent = next;
        self.bank = bank;
        Ok(())
    }

    /// Resume ordinary training without any extra state conversion.
    pub fn into_agent(self) -> Dqn<Mlp> {
        self.agent
    }

    /// Run one ordinary step and retain the new history for later replay.
    pub fn update_prepared(&mut self, batch: &PreparedBatch) -> Result<Update, Error> {
        let mut next = self.agent.stage();
        let (optimizer, watch) = self.template.bind(&next.online, &self.bank, usize::MAX)?;
        next.optimizer = optimizer;
        let report = next.update_prepared(batch)?;
        let bank = watch.observe(&next.online)?;
        drop(watch);
        if self.bank.clock.checked_add(1) != Some(bank.clock) {
            return Err(Error::InvalidInterval);
        }
        self.agent = next;
        self.bank = bank;
        Ok(report)
    }
}
