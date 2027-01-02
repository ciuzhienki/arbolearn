//! A separate stochastic replay check. The sampler belongs to the caller.

use super::{
    Device, Discrete, Dqn, DqnConfig, EpsilonGreedy, Mlp, Result,
    history::{Average, Rule},
};
use arbolearn::{
    rl::{Step, Transition},
    rng::Rng,
};
use arbolearn_burn::{Checkpoint, dqn::Update};

const RULES: [Rule; 3] = [Rule::Ema(0.25), Rule::Swa(5), Rule::Stable];

struct Run {
    agent: Dqn<Mlp>,
    rng: Rng,
    averages: [Average; 3],
}

fn states() -> [Discrete<[f32; 2], usize>; 2] {
    [
        Discrete::new([1., 0.], [1, 0]),
        Discrete::new([0., 1.], [2, 0]),
    ]
}

fn check_history(avg: &Average, rule: Rule, seen: usize) -> Result<()> {
    let menus = &[2, 2];
    avg.validate_for(rule, 9, seen, 99, menus)?;
    let other = match rule {
        Rule::Ema(_) => Rule::Ema(0.5),
        Rule::Swa(_) => Rule::Swa(4),
        _ => Rule::Uniform,
    };
    assert!(avg.validate_for(other, 9, seen, 99, menus).is_err());
    assert!(avg.validate_for(rule, 8, seen, 99, menus).is_err());
    assert!(avg.validate_for(rule, 9, seen + 1, 99, menus).is_err());
    assert!(avg.validate_for(rule, 9, seen, 98, menus).is_err());
    // Only the stable window uses the probe menus here.
    if rule == Rule::Stable {
        assert!(avg.validate_for(rule, 9, seen, 99, &[1, 3]).is_err());
    }
    Ok(())
}

impl Run {
    fn new(device: &Device, seed: u64) -> Result<Self> {
        let config = DqnConfig {
            gamma: 0.9,
            learning_rate: 0.01,
            sync_every: 7,
            ..DqnConfig::default()
        };
        Ok(Self {
            agent: Dqn::new(Mlp::new(2, 16, 3, device, seed)?, device, config)?,
            rng: Rng::new(37),
            averages: RULES.map(|rule| Average::new(rule, 9)),
        })
    }

    fn tick(&mut self) -> Result<(u64, Update)> {
        let word = self.rng.next_u64();
        let bonus = if word >> 63 == 0 { 1. } else { -1. };
        let [start, later] = states();
        let row = |observation, action, next| Transition {
            observation,
            action,
            next,
            info: (),
        };
        let end = |payoff| Step::terminal(Discrete::new([0., 0.], []), payoff);
        let batch = [
            row(start.clone(), 0, Step::new(later.clone(), 0.04)),
            row(start, 1, Step::new(later.clone(), 0.)),
            row(later.clone(), 0, end(bonus)),
            row(later, 2, end(0.1 - bonus)),
        ];
        let report = self.agent.update(&batch.each_ref())?;
        if (32..=96).contains(&report.step) && report.step.is_multiple_of(8) {
            let model = self.agent.model().export()?;
            let q = self
                .agent
                .policy(EpsilonGreedy::GREEDY)
                .values(&states().each_ref())?;
            for avg in &mut self.averages {
                avg.push(&model.data, &q)?;
            }
        }
        Ok((word, report))
    }

    fn restored(&self, device: &Device) -> Result<Self> {
        let seen = match self.agent.updates() {
            53 => 3,
            69 => 5,
            _ => return Err("unexpected pause".into()),
        };
        let mut copy = Self::new(device, 12)?;
        let online = self.agent.model().export()?;
        let target = self.agent.target().export()?;
        assert_ne!(online, target);
        assert_ne!(copy.agent.model().export()?, online);
        assert_ne!(copy.agent.target().export()?, target);
        let bytes = self.agent.checkpoint()?.to_bytes()?;
        let size = bytes.len();
        copy.agent.restore(&Checkpoint::from_bytes(bytes)?)?;
        assert_eq!(self.agent.updates(), copy.agent.updates());
        assert_eq!(copy.agent.model().export()?, online);
        assert_eq!(copy.agent.target().export()?, target);
        copy.rng = Rng::from_state(self.rng.state()).ok_or("invalid stream")?;
        assert_eq!(copy.rng.state(), self.rng.state());
        let mut sizes = Vec::new();
        for ((out, avg), rule) in copy.averages.iter_mut().zip(&self.averages).zip(RULES) {
            let mut bytes = Vec::new();
            avg.write(&mut bytes)?;
            sizes.push(bytes.len());
            *out = Average::read(&mut bytes.as_slice())?;
            check_history(out, rule, seen)?;
            assert_eq!(avg, out);
        }
        assert_eq!(copy.averages[1].weights().is_some(), seen >= 5);
        println!(
            "Restored {size} learner bytes and {sizes:?} average bytes after {seen} reads at step {}",
            copy.agent.updates()
        );
        Ok(copy)
    }

    fn gaps(&self, d: &Device) -> Result<[f64; 3]> {
        let mut w = self.agent.model().export()?;
        let mut gaps = [0.; 3];
        for (gap, avg) in gaps.iter_mut().zip(&self.averages) {
            w.data
                .copy_from_slice(avg.weights().ok_or("missing average")?);
            let learner = Dqn::new(Mlp::from_weights(&w, d)?, d, self.agent.config())?;
            let q = learner
                .policy(EpsilonGreedy::GREEDY)
                .values(&states().each_ref())?;
            *gap = q[1][0] - q[1][1];
            assert!(gap.is_finite());
        }
        Ok(gaps)
    }
}

pub fn check() -> Result<()> {
    let d = Device::flex();
    let mut plain = Run::new(&d, 11)?;
    for _ in 0..49 {
        plain.tick()?;
    }
    let mut frozen = plain.agent.model().export()?;
    for _ in 50..=53 {
        plain.tick()?;
    }
    assert_eq!(plain.agent.target().export()?, frozen);
    let mut resumed = plain.restored(&d)?;
    // The negative control changes only the sampler after update 53.
    let mut wrong = plain.restored(&d)?;
    wrong.rng = Rng::new(37);
    let mut copies = 0;
    let mut bits = [0u64; 2];
    for i in 54..=112 {
        let a = plain.tick()?;
        let b = resumed.tick()?;
        let c = wrong.tick()?;
        assert_eq!(a, b);
        assert_eq!(a.1.step, i);
        assert_eq!(a.1.synced, i.is_multiple_of(7));
        assert_eq!((c.1.step, c.1.synced), (i, a.1.synced));
        let online = plain.agent.model().export()?;
        assert_eq!(online, resumed.agent.model().export()?);
        if a.1.synced {
            frozen = online.clone();
            copies += 1;
        }
        assert_eq!(plain.agent.target().export()?, frozen);
        assert_eq!(resumed.agent.target().export()?, frozen);
        assert_eq!(plain.averages, resumed.averages);
        if i == 69 {
            resumed = resumed.restored(&d)?;
        }
        // The first different reward arrives on update 58. Its target effect waits until 63.
        if i <= 58 {
            assert_eq!(b.0 >> 63 == c.0 >> 63, i < 58);
            assert_eq!(wrong.agent.model().export()? == online, i < 58);
        }
        if i <= 63 {
            assert_eq!(wrong.agent.target().export()? == frozen, i < 63);
        }
        if i <= 65 {
            bits[0] = bits[0] * 2 + (b.0 >> 63);
            bits[1] = bits[1] * 2 + (c.0 >> 63);
        }
    }
    assert_eq!(copies, 9);
    assert_eq!(bits, [0b010100100110, 0b010110011000]);
    println!(
        "Next twelve high bits after restoring {:012b} and reseeding {:012b}",
        bits[0], bits[1]
    );
    let gaps = resumed.gaps(&d)?;
    assert_eq!(gaps, plain.gaps(&d)?);
    let changed = wrong.gaps(&d)?[1];
    assert_ne!(resumed.averages[1].weights(), wrong.averages[1].weights());
    assert_ne!(gaps[1], changed);
    println!(
        "SWA gap after restoring {} and after reseeding {changed}",
        gaps[1]
    );
    Ok(())
}
