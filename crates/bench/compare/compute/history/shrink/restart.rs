//! Supplementary process restart test. Compile this module with the frozen worker as described in the study notes.

use super::*;
use std::io::Read;
use std::process::{Command, Stdio};

const BREAKS: [usize; 22] = [
    0, 1, 27, 28, 29, 111, 112, 139, 140, 167, 168, 169, 224, 279, 280, 281, 299, 335, 336, 337,
    671, 672,
];
const VERSION: &[u8; 4] = b"RSP\x02";

fn word(input: &mut impl Read) -> io::Result<u64> {
    let mut bytes = [0; 8];
    input.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

struct Trial {
    task: Task,
    replay: u64,
    initial: u64,
    fit: Learner,
    streams: [Stream; 2],
}

impl Trial {
    fn new(task: Task, replay: u64, initial: u64) -> Self {
        let short = if task == Task::Dispatch {
            Rule::Swa(7)
        } else {
            Rule::Ema(0.25)
        };
        Self {
            task,
            replay,
            initial,
            fit: Learner::new(initial, LOSSES[0]),
            streams: [Stream::new(336, short), Stream::new(672, Rule::Ema(0.25))],
        }
    }

    fn through(&mut self, end: usize) -> io::Result<()> {
        while self.fit.step < end {
            let batch = self.task.batch(self.replay, self.fit.step);
            for stream in &mut self.streams {
                stream.observe(&batch);
            }
            self.fit.advance(&batch);
            let mut probe = None;
            for stream in &mut self.streams {
                stream.snapshot(&self.fit, &mut probe, None)?;
            }
        }
        Ok(())
    }

    fn image(&self) -> io::Result<Vec<u8>> {
        let mut bytes = VERSION.to_vec();
        bytes.extend((self.task as u64).to_le_bytes());
        bytes.extend(self.replay.to_le_bytes());
        bytes.extend(self.initial.to_le_bytes());
        self.fit.write(&mut bytes)?;
        for stream in &self.streams {
            bytes.extend((stream.seen as u64).to_le_bytes());
            for mean in stream.parameters.iter().chain(&stream.proxies) {
                mean.write(&mut bytes)?;
            }
            for x in stream.frozen {
                bytes.extend(x.to_le_bytes());
            }
            for b in stream.blocks {
                bytes.extend((b.count as u64).to_le_bytes());
                bytes.extend(b.mean.to_le_bytes());
                bytes.extend(b.m2.to_le_bytes());
            }
        }
        Ok(bytes)
    }

    fn resume(input: &mut impl Read) -> io::Result<Self> {
        let mut version = [0; 4];
        input.read_exact(&mut version)?;
        assert_eq!(&version, VERSION);
        let task = match word(input)? {
            0 => Task::Dispatch,
            1 => Task::Reserve,
            2 => Task::Service,
            _ => return Err(io::Error::other("unknown task")),
        };
        let mut trial = Self::new(task, word(input)?, word(input)?);
        trial.fit.restore(input)?;
        let step = trial.fit.step;
        for stream in &mut trial.streams {
            let length = stream.budget / 12;
            let first = stream.budget / 3;
            stream.seen = word(input)? as usize;
            assert_eq!(
                stream.seen,
                (0..READS).filter(|i| step >= first + i * length).count()
            );
            for (pair, size) in [
                (&mut stream.parameters, learn::PARAMS),
                (&mut stream.proxies, SLOTS),
            ] {
                for (mean, rule) in pair.iter_mut().zip([Rule::Uniform, stream.fixed]) {
                    *mean = Average::read(input)?;
                    mean.validate_for(rule, READS, stream.seen, size, &[])?;
                }
            }
            for x in &mut stream.frozen {
                *x = f64::from_bits(word(input)?);
            }
            for (i, b) in stream.blocks.iter_mut().enumerate() {
                b.count = word(input)? as usize;
                b.mean = f64::from_bits(word(input)?);
                b.m2 = f64::from_bits(word(input)?);
                let begin = first + (1 + i) * length;
                let expected = if i == 0 && stream.fixed == Rule::Swa(7) {
                    0
                } else {
                    step.saturating_sub(begin).min(length)
                };
                assert_eq!(b.count, expected);
            }
        }
        Ok(trial)
    }

    fn result(&self) -> io::Result<Vec<u8>> {
        let mut bytes = self.image()?;
        for stream in self.streams.clone() {
            stream.record(&mut bytes, &[], STATES)?;
        }
        Ok(bytes)
    }
}

#[test]
fn full_state() -> io::Result<()> {
    // The test harness owns command-line parsing. Only the child process receives the checkpoint pipe marker.
    const PIPE: &str = "ARBOLEARN_HISTORY_TEST_PIPE";
    if std::env::var_os(PIPE).is_some() {
        let mut bytes = Vec::new();
        io::stdin().read_to_end(&mut bytes)?;
        let mut input = bytes.as_slice();
        let mut resumed = Vec::new();
        for breakpoint in BREAKS {
            let before = input;
            let mut trial = Trial::resume(&mut input)?;
            assert_eq!(trial.fit.step, breakpoint);
            assert_eq!(trial.image()?, before[..before.len() - input.len()]);
            trial.through(672)?;
            resumed.push(trial.result()?);
        }
        assert!(resumed.iter().all(|v| v == input));
        return Ok(());
    }
    for task in [Task::Dispatch, Task::Reserve, Task::Service] {
        for (replay, initial) in [(78101, 201432), (90204, 301776)] {
            compare(Trial::new(task, replay, initial), PIPE)?;
        }
    }
    Ok(())
}

fn compare(mut continuous: Trial, pipe: &str) -> io::Result<()> {
    let mut packet = Vec::new();
    for breakpoint in BREAKS {
        continuous.through(breakpoint)?;
        packet.extend(continuous.image()?);
    }
    continuous.through(672)?;
    packet.extend(continuous.result()?);
    let mut child = Command::new(std::env::current_exe()?)
        .args(["--exact", "restart::full_state"])
        .env(pipe, "1")
        .stdin(Stdio::piped())
        .spawn()?;
    child.stdin.take().unwrap().write_all(&packet)?;
    assert!(child.wait()?.success());
    Ok(())
}
