//! Four workers collect samples ahead of the learner. Interrupt a write and check that new processes can resume and publish later generations.

use super::*;
use arbolearn::rl::{RunnerPool, collect_batch};
use std::{
    collections::VecDeque,
    io::{self, ErrorKind},
    path::{Path, PathBuf},
};

const LANES: usize = 4;
const HORIZON: usize = 2;
const CUTS: [usize; 4] = [28, 33, 34, 35];
const END: usize = 120;
const WRITING: &str = "ARBOLEARN_POOL_WRITER";
const GENERATION: &str = "ARBOLEARN_POOL_GENERATION";
const INTERRUPTED: i32 = 86;

type Sample = Row<[f32; 2]>;

enum Workers {
    Sequential(Vec<Runner<Cart>>),
    Parallel(RunnerPool<Cart>),
}

struct Group {
    workers: Workers,
    // Divide the zero-based position by `LANES` to obtain the step. The remainder identifies the lane.
    waiting: VecDeque<(u64, Sample)>,
    replay: ReplayTrainer<Sample>,
    agent: Dqn<Mlp>,
}

#[derive(Serialize, Deserialize)]
struct Generation {
    // The original envelope owns lane zero and the one shared learner.
    shared: Snapshot,
    others: Vec<(usize, Lane)>,
    waiting: Vec<(u64, Experience)>,
}

#[derive(Debug, PartialEq)]
struct Record {
    row: Sample,
    update: Option<Update>,
    replay: ReplayState,
    online: MlpWeights,
    target: MlpWeights,
}

impl Group {
    fn new(rule: Rule, parallel: bool) -> Result<Self> {
        let Run {
            runner,
            replay,
            agent,
        } = Run::new(rule)?;
        let mut runners = vec![runner];
        for index in 1..LANES {
            let limit = NonZeroUsize::new(4 + index).ok_or("empty lane")?;
            runners.push(
                Runner::new(Cart(CartState::default()), 52 + index as u64).with_time_limit(limit),
            );
        }
        let workers = if parallel {
            Workers::Parallel(RunnerPool::new(runners)?)
        } else {
            Workers::Sequential(runners)
        };
        Ok(Self {
            workers,
            waiting: VecDeque::new(),
            replay,
            agent,
        })
    }

    fn advance(&mut self) -> Result<Record> {
        let next = self.replay.state().seen;
        if self.waiting.is_empty() {
            let mut policy = self.agent.policy(EpsilonGreedy::new(0.8)?);
            let mut lanes = Vec::new();
            match &mut self.workers {
                Workers::Sequential(runners) => {
                    collect_batch(runners, &mut policy, HORIZON, &mut lanes)?
                }
                Workers::Parallel(pool) => pool.collect(&mut policy, HORIZON, &mut lanes)?,
            }
            // Order by time and then by lane. Worker completion order cannot change replay sampling or the pace of Adam.
            for t in 0..HORIZON {
                for (i, lane) in lanes.iter().enumerate() {
                    let position = next
                        .checked_add((t * LANES + i) as u64)
                        .ok_or("collection counter exhausted")?;
                    let row = lane.get(t).ok_or("missing row")?.clone();
                    self.waiting.push_back((position, row));
                }
            }
        }
        let (position, row) = self.waiting.pop_front().ok_or("empty collection")?;
        if position != next {
            return Err("wrong next collection row".into());
        }
        self.replay.push(row.clone());
        let update = self.replay.update(&mut self.agent)?;
        Ok(Record {
            row,
            update,
            replay: self.replay.state(),
            online: self.agent.model().export()?,
            target: self.agent.target().export()?,
        })
    }

    fn freeze(self) -> Result<Generation> {
        let runners = match self.workers {
            Workers::Sequential(runners) => runners,
            Workers::Parallel(pool) => pool
                .into_runners()
                .into_iter()
                .map(|lane| lane.map_err(|_| "worker panic"))
                .collect::<Result<Vec<_>, _>>()?,
        };
        let mut lanes = runners.into_iter().enumerate();
        let (_, runner) = lanes.next().ok_or("no workers")?;
        let shared = Run {
            runner,
            replay: self.replay,
            agent: self.agent,
        }
        .save()?;
        Ok(Generation {
            shared: Snapshot::from(shared),
            others: lanes
                .map(|(index, lane)| (index, Lane::capture(lane.env().0, lane.state())))
                .collect(),
            waiting: self
                .waiting
                .into_iter()
                .map(|(position, row)| (position, Experience::from(row)))
                .collect(),
        })
    }

    fn resume(rule: Rule, saved: Generation) -> Result<Self> {
        let Generation {
            shared,
            others,
            waiting,
        } = saved;
        let width = LANES * HORIZON;
        let next = shared.seen;
        let cursor = (next % width as u64) as usize;
        if others.len() != LANES - 1 || waiting.len() != (width - cursor) % width {
            return Err("incomplete collection generation".into());
        }
        let waiting = waiting
            .into_iter()
            .enumerate()
            .map(|(i, (position, row))| {
                if Some(position) != next.checked_add(i as u64) {
                    return Err("out-of-order staged row".into());
                }
                Ok((position, row.row()?))
            })
            .collect::<Result<_>>()?;
        let Run {
            runner,
            replay,
            agent,
        } = Run::resume(rule, shared.decode()?)?;
        let mut lanes = vec![runner];
        for (id, encoded) in others {
            if id != lanes.len() {
                return Err("out-of-order runner".into());
            }
            let (env, state) = encoded.decode();
            lanes.push(Runner::from_state(Cart(env), state)?);
        }
        Ok(Self {
            workers: Workers::Parallel(RunnerPool::new(lanes)?),
            waiting,
            replay,
            agent,
        })
    }
}

fn stage(dir: &Path, bytes: &[u8]) -> Result<PathBuf> {
    // An interrupted writer may leave a partial file. Only reopen or delete files we created.
    for slot in 0..=u64::MAX {
        let path = dir.join(format!("generation-{slot}.tmp"));
        let mut output = match fs::File::create_new(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        };
        output.write_all(bytes)?;
        output.sync_all()?;
        return Ok(path);
    }
    Err("no staging slot available".into())
}

fn committed(dir: &Path, cut: usize) -> PathBuf {
    dir.join(format!("generation-{cut}.json"))
}

fn publish(dir: &Path, cut: usize, snapshots: &[Generation]) -> Result<()> {
    let pending = stage(dir, &serde_json::to_vec(snapshots)?)?;
    // Link the synced file without replacing an existing entry. Readers ignore any temporary name left by a crash.
    let linked = fs::hard_link(&pending, committed(dir, cut));
    let removed = fs::remove_file(pending);
    finish_publication(linked, removed, || {
        #[cfg(unix)]
        fs::File::open(dir)?.sync_all()?;
        Ok(())
    })?;
    Ok(())
}

fn finish_publication(
    linked: io::Result<()>,
    removed: io::Result<()>,
    sync_dir: impl FnOnce() -> io::Result<()>,
) -> io::Result<()> {
    // A failed link is the primary error even when staging cleanup failed.
    linked?;
    // The final name is already visible. Sync the directory even if the temporary name remains. Never roll back the link.
    let sync = sync_dir().err();
    let cleanup = removed.err();
    let Some(primary) = sync.as_ref().or(cleanup.as_ref()) else {
        return Ok(());
    };
    let mut message = String::from("generation is visible");
    if let Some(error) = &sync {
        message.push_str(&format!(", directory sync failed ({error})"));
    }
    if let Some(error) = &cleanup {
        message.push_str(&format!(", staging cleanup failed ({error})"));
    }
    Err(io::Error::new(primary.kind(), message))
}

#[test]
fn publication_errors_distinguish_a_visible_generation() {
    let cleanup_failure = || Err(io::Error::from(ErrorKind::PermissionDenied));
    let collision = finish_publication(
        Err(ErrorKind::AlreadyExists.into()),
        cleanup_failure(),
        || panic!("no new link to sync"),
    )
    .unwrap_err();
    assert_eq!(collision.kind(), ErrorKind::AlreadyExists);

    let mut attempted = false;
    let cleanup = finish_publication(Ok(()), cleanup_failure(), || {
        attempted = true;
        Ok(())
    })
    .unwrap_err();
    assert!(attempted);
    assert_eq!(cleanup.kind(), ErrorKind::PermissionDenied);
    assert!(cleanup.to_string().contains("generation is visible"));

    for removed in [Ok(()), cleanup_failure()] {
        let failed = removed.is_err();
        let sync =
            finish_publication(Ok(()), removed, || Err(ErrorKind::StorageFull.into())).unwrap_err();
        assert_eq!(sync.kind(), ErrorKind::StorageFull);
        let message = sync.to_string();
        assert!(message.contains("generation is visible"));
        assert!(message.contains("directory sync failed"));
        assert_eq!(message.contains("staging cleanup failed"), failed);
    }
}

fn read_generation(bytes: &[u8], cut: usize) -> Result<Vec<Generation>> {
    let saved: Vec<Generation> = serde_json::from_slice(bytes)?;
    if saved.len() != RULES.len() || saved.iter().any(|s| s.shared.seen != cut as u64) {
        return Err("wrong checkpoint generation".into());
    }
    Ok(saved)
}

fn advance_groups(groups: Vec<Group>, count: usize) -> Result<Vec<Generation>> {
    groups
        .into_iter()
        .map(|mut group| {
            for _ in 0..count {
                group.advance()?;
            }
            group.freeze()
        })
        .collect()
}

fn restore_groups(snapshots: Vec<Generation>) -> Result<Vec<Group>> {
    RULES
        .into_iter()
        .zip(snapshots)
        .map(|(rule, saved)| Group::resume(rule, saved))
        .collect()
}

fn writer(dir: &Path) -> Result<()> {
    let index = env::var(GENERATION)?.parse::<usize>()?;
    let cut = *CUTS.get(index).ok_or("unknown checkpoint")?;
    if index == 0 {
        let groups = RULES
            .into_iter()
            .map(|rule| Group::new(rule, true))
            .collect::<Result<_>>()?;
        let snapshots = advance_groups(groups, cut)?;
        publish(dir, cut, &snapshots)?;
        let later = advance_groups(restore_groups(snapshots)?, 11)?;
        let next = serde_json::to_vec(&later)?;
        stage(dir, &next[..next.len() / 2])?;
        std::process::exit(INTERRUPTED)
    }
    let previous = CUTS[index - 1];
    let saved = read_generation(&fs::read(committed(dir, previous))?, previous)?;
    let recovered = advance_groups(restore_groups(saved)?, cut - previous)?;
    publish(dir, cut, &recovered)
}

fn run_writer(dir: &Path, index: usize) -> Result<()> {
    let status = Command::new(env::current_exe()?)
        .args([
            "--exact",
            "process::parallel::interrupt_during_parallel_collection",
            "--test-threads=1",
        ])
        .env(WRITING, dir)
        .env(GENERATION, index.to_string())
        .status()?;
    assert_eq!(
        status.code(),
        Some(if index == 0 { INTERRUPTED } else { 0 })
    );
    Ok(())
}

fn recover(dir: &Path) -> Result<Vec<Vec<u8>>> {
    run_writer(dir, 0)?;
    let interrupted = dir.join("generation-0.tmp");
    let partial = fs::read(&interrupted)?;
    assert!(serde_json::from_slice::<Vec<Generation>>(&partial).is_err());
    let unrelated = stage(dir, b"unrelated temporary file")?;
    let original = fs::read(committed(dir, CUTS[0]))?;
    let mut records = vec![original];
    for (index, &cut) in CUTS.iter().enumerate().skip(1) {
        run_writer(dir, index)?;
        records.push(fs::read(committed(dir, cut))?);
    }
    // Publishing different bytes to an existing generation must leave the committed file and all unrelated staging names intact.
    let last = CUTS.len() - 1;
    let latest = read_generation(&records[last], CUTS[last])?;
    let collision = publish(dir, CUTS[0], &latest).unwrap_err();
    assert_eq!(
        collision.downcast_ref::<std::io::Error>().map(|e| e.kind()),
        Some(ErrorKind::AlreadyExists)
    );
    assert_eq!(fs::read(interrupted)?, partial);
    assert_eq!(fs::read(unrelated)?, b"unrelated temporary file");
    for (cut, bytes) in CUTS.into_iter().zip(&records) {
        assert_eq!(&fs::read(committed(dir, cut))?, bytes);
    }
    Ok(records)
}

fn reject_reordered(bytes: &[u8], cut: usize) -> Result<()> {
    let saved = || -> Result<_> { Ok(read_generation(bytes, cut)?.remove(0)) };
    let mut missing = saved()?;
    missing.waiting.pop();
    assert!(Group::resume(Rule::Dqn, missing).is_err());
    let mut swapped = saved()?;
    swapped.others.swap(0, 1);
    assert!(Group::resume(Rule::Dqn, swapped).is_err());
    let count = saved()?.waiting.len();
    assert_eq!(count, LANES * HORIZON - cut % (LANES * HORIZON));
    // Exercise every duplicate lane in a queue of five to seven rows.
    for (a, b) in std::iter::once((0, 1)).chain((LANES..count).map(|i| (i - LANES, i))) {
        let mut reordered = saved()?;
        reordered.waiting.swap(a, b);
        let Err(error) = Group::resume(Rule::Dqn, reordered) else {
            return Err("reordered staged rows accepted".into());
        };
        assert_eq!(error.to_string(), "out-of-order staged row");
    }
    Ok(())
}

fn verify(dir: &Path) -> Result<()> {
    let records = recover(dir)?;
    for (cut, bytes) in CUTS.into_iter().zip(&records) {
        reject_reordered(bytes, cut)?;
    }
    for (index, rule) in RULES.into_iter().enumerate() {
        let mut serial = Group::new(rule, false)?;
        let mut uninterrupted = Group::new(rule, true)?;
        let mut resumed = None;
        let mut syncs = 0;
        for i in 0..END {
            if let Some(k) = CUTS.iter().position(|&cut| cut == i) {
                let snapshot = read_generation(&records[k], i)?.remove(index);
                if k == 0 {
                    assert!(snapshot.shared.pending > 0);
                }
                let restored = Group::resume(rule, snapshot)?;
                assert_eq!(restored.waiting, serial.waiting);
                assert!(
                    restored
                        .replay
                        .replay()
                        .iter()
                        .eq(serial.replay.replay().iter())
                );
                assert_eq!(restored.replay.state(), serial.replay.state());
                assert_eq!(
                    restored.agent.model().export()?,
                    serial.agent.model().export()?
                );
                assert_eq!(
                    restored.agent.target().export()?,
                    serial.agent.target().export()?
                );
                if k == 0 {
                    assert_ne!(
                        restored.agent.model().export()?,
                        restored.agent.target().export()?
                    );
                }
                resumed = Some(restored);
            }
            let expected = serial.advance()?;
            assert_eq!(uninterrupted.advance()?, expected, "parallel round {i}");
            if let Some(restored) = &mut resumed {
                assert_eq!(restored.advance()?, expected, "resumed round {i}");
                syncs += usize::from(expected.update.is_some_and(|u| u.synced));
            }
        }
        assert!(syncs > 10);
        let a = serial.freeze()?;
        let b = resumed.ok_or("missing recovery")?.freeze()?;
        assert_eq!(
            serde_json::to_vec(&a.others)?,
            serde_json::to_vec(&b.others)?
        );
        assert_eq!(
            serde_json::to_vec(&a.shared.lane)?,
            serde_json::to_vec(&b.shared.lane)?
        );
        assert_eq!(
            serde_json::to_vec(&a.shared.rows)?,
            serde_json::to_vec(&b.shared.rows)?
        );
    }
    Ok(())
}

#[test]
fn interrupt_during_parallel_collection() -> Result<()> {
    if let Some(dir) = env::var_os(WRITING) {
        return writer(Path::new(&dir));
    }
    let dir = env::temp_dir().join(format!("arbolearn-parallel-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let result = verify(&dir);
    fs::remove_dir_all(dir)?;
    result
}
