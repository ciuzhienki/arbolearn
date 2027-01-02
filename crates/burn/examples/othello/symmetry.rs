//! Square symmetries act on observations and physical actions. The mover, utility coordinates, and pass action are fixed.

use super::{Move, Othello, PASS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Symmetry(u8);

impl Symmetry {
    // The examples are already shuffled. Rotate the assignment by one place per update so a fixed batch slot visits each orientation.
    pub(super) fn at(step: usize, slot: usize) -> Self {
        Self(((step.wrapping_add(slot)) & 7) as u8)
    }

    pub(super) fn action(self, square: Move) -> Move {
        if square == PASS {
            return PASS;
        }
        let (mut row, mut col) = (square / 8, square % 8);
        if self.0 & 1 != 0 {
            std::mem::swap(&mut row, &mut col);
        }
        if self.0 & 2 != 0 {
            col = 7 - col;
        }
        if self.0 & 4 != 0 {
            row = 7 - row;
        }
        row * 8 + col
    }

    pub(super) fn apply(self, board: Othello) -> Othello {
        let map = |bits| {
            let x = if self.0 & 1 == 0 {
                bits
            } else {
                transpose(bits)
            };
            reflect(x, self.0 >> 1)
        };
        Othello::from_parts(
            map(board.own()),
            map(board.opp()),
            board.to_move(),
            board.passes(),
        )
    }
}

impl arbolearn::driver::Symmetry<Othello> for Symmetry {
    fn transform(&self, state: &Othello) -> Othello {
        self.apply(*state)
    }

    fn transform_action(&self, _: &Othello, action: Move) -> Move {
        self.action(action)
    }
}

// Use subgroups of the same eight training views. The empty slice keeps the ordinary identity evaluation free of transforms and normalization.
#[derive(Clone, Copy, Default)]
pub(super) struct Views<'a> {
    group: &'static [Symmetry],
    root_only: bool,
    interior: bool,
    root_power: Option<f64>,
    adjustment: Option<&'a super::calibration::Heads>,
}

impl<'a> Views<'a> {
    pub(super) fn parse(args: &[String]) -> super::Result<(Self, &[String])> {
        let root_only = match args.first().map(String::as_str) {
            Some("--views") => false,
            Some("--root-views") => true,
            _ => return Ok((Self::default(), args)),
        };
        let [_, count, rest @ ..] = args else {
            return Err("missing view count".into());
        };
        if rest
            .first()
            .is_some_and(|s| matches!(s.as_str(), "--views" | "--root-views"))
        {
            return Err("specify one view option".into());
        }
        const ALL: [Symmetry; 8] = [
            Symmetry(0),
            Symmetry(6),
            Symmetry(3),
            Symmetry(5),
            Symmetry(1),
            Symmetry(2),
            Symmetry(4),
            Symmetry(7),
        ];
        let group = match count.as_str() {
            "1" => &ALL[..0],
            "2" => &ALL[..2],
            "4" => &ALL[..4],
            "8" => &ALL[..],
            _ => return Err("use 1, 2, 4 or 8 views".into()),
        };
        Ok((
            Self {
                group,
                root_only,
                interior: false,
                ..Self::default()
            },
            rest,
        ))
    }

    // Apply an intervention after symmetry averaging. Leave predictions below the initial decision alone, including transposed roots.
    pub(super) fn power(mut self, beta: &str) -> super::Result<Self> {
        let beta: f64 = beta.parse()?;
        if !beta.is_finite() || beta < 0. {
            return Err("expected a finite nonnegative root power".into());
        }
        self.root_power = Some(beta);
        Ok(self)
    }

    pub(super) fn calibrated(mut self, heads: &'a super::calibration::Heads) -> Self {
        self.adjustment = Some(heads);
        self
    }

    pub(super) fn below_root(mut self) -> Self {
        if self.root_only {
            self.group = &[];
        }
        self.root_power = None;
        self.interior = true;
        self
    }

    pub(super) fn count(self) -> usize {
        self.group.len().max(1)
    }

    pub(super) fn report(self) {
        if let Some(beta) = self.root_power {
            println!("root_power={beta}");
        }
        if self.count() > 1 {
            let label = if self.root_only {
                "root_views"
            } else {
                "views"
            };
            println!("{label}={}", self.count());
        }
    }

    /// One initial request plus up to one network evaluation per visit.
    /// Rounding down leaves less than one interior evaluation unused.
    pub(super) fn visits(self, rows: u32) -> super::Result<u32> {
        let root = u32::try_from(self.count())?;
        let interior = u32::try_from(self.below_root().count())?;
        let visits = rows.saturating_sub(root) / interior;
        if visits == 0 {
            return Err("a row budget must cover the root and one visit".into());
        }
        Ok(visits)
    }

    pub(super) fn predict<M>(
        self,
        model: &super::Prediction<M, super::Planes>,
        states: &[&Othello],
    ) -> super::Result<Vec<arbolearn::driver::Evaluated<Move, super::ZeroSum>>> {
        let mut rows = if self.group.is_empty() {
            model.predict(states)?
        } else {
            arbolearn::driver::evaluate_symmetries(
                states,
                self.group,
                |inputs| -> super::Result<_> { Ok(model.predict(inputs)?) },
            )?
        };
        if let Some(heads) = self.adjustment {
            heads.apply(self.interior, states, &mut rows)?;
        }
        if let Some(beta) = self.root_power.filter(|&b| b != 1.) {
            use arbolearn::root::{LogPolicy, PriorUpdate};
            let mut log = LogPolicy::default();
            let mut output = Vec::new();
            for row in &mut rows {
                if row.actions.is_empty() {
                    continue;
                }
                log.record(&row.priors)?;
                output.resize(row.priors.len(), 0.);
                log.write(PriorUpdate::new(beta), &mut output)?;
                for (prior, &p) in row.priors.iter_mut().zip(&output) {
                    *prior = p as f32;
                }
            }
        }
        Ok(rows)
    }
}

fn reflect(x: u64, kind: u8) -> u64 {
    match kind {
        0 => x,
        1 => x.reverse_bits().swap_bytes(),
        2 => x.swap_bytes(),
        _ => x.reverse_bits(),
    }
}

fn transpose(mut bits: u64) -> u64 {
    let mut output = 0;
    while bits != 0 {
        let i = bits.trailing_zeros();
        output |= 1_u64 << ((i % 8) * 8 + i / 8);
        bits &= bits - 1;
    }
    output
}

pub(super) fn canonical(state: Othello) -> (u64, u64) {
    let mut key = (state.own(), state.opp());
    // Compute each transpose only once, including during split checks.
    for (a, b) in [key, (transpose(state.own()), transpose(state.opp()))] {
        for kind in 0..4 {
            key = key.min((reflect(a, kind), reflect(b, kind)));
        }
    }
    key
}

#[test]
fn rotations_and_reflections_commute_with_play() -> super::Result<()> {
    for case in super::dataset(12, 2718)? {
        let board = case.root.state;
        let mut seen = std::collections::HashSet::new();
        for k in 0..8 {
            let map = Symmetry::at(k, 0);
            let other = map.apply(board);
            seen.insert((other.own(), other.opp()));
            assert_eq!(canonical(board), canonical(other));
            assert_eq!(map.action(PASS), PASS);
            let mut legal = Vec::new();
            other.legal_moves(&mut legal);
            let mut mapped = case
                .root
                .actions
                .iter()
                .map(|&a| map.action(a))
                .collect::<Vec<_>>();
            mapped.sort_unstable();
            assert_eq!(mapped, legal);
            for &a in &case.root.actions {
                let mut expected = board;
                expected.play(a);
                let mut child = other;
                child.play(map.action(a));
                assert_eq!(map.apply(expected), child);
            }
        }
        assert_eq!(seen.len(), 8);
    }
    Ok(())
}

#[test]
fn averaging_all_views_commutes_with_board_transforms() -> super::Result<()> {
    use super::*;
    for bad in [
        "--views",
        "--views 0",
        "--views 3",
        "--views 16",
        "--root-views 7",
        "--views 1 --root-views 2",
        "--root-views 8 --root-views 4",
    ] {
        let args = bad.split_whitespace().map(String::from).collect::<Vec<_>>();
        assert!(Views::parse(&args).is_err());
    }
    let device = default_device();
    let model = ResidualNet::new(config(4, 0), &device, 212)?;
    let evaluator = PolicyValue::for_mover(model, Planes, &device, 0.001)?.evaluator();
    let cases = dataset(2, 714)?;
    let board = cases.first().ok_or("no test board")?.root.state;
    let args = ["--views", "8", "--value-errors"].map(str::to_owned);
    let (views, rest) = Views::parse(&args)?;
    assert_eq!(rest, ["--value-errors"]);
    let states = views
        .group
        .iter()
        .map(|s| s.apply(board))
        .collect::<Vec<_>>();
    let inputs = states.iter().collect::<Vec<_>>();
    let estimates = views.predict(&evaluator, &inputs)?;
    assert_eq!(estimates.len(), 8);
    assert_eq!(
        Views::default().predict(&evaluator, &inputs)?,
        evaluator.predict(&inputs)?
    );
    let first = estimates.first().ok_or("no estimate")?;
    for (s, row) in views.group.iter().zip(&estimates) {
        assert!((row.value.0 - first.value.0).abs() < 1e-6);
        for (&a, &p) in first.actions.iter().zip(&first.priors) {
            let mapped = row
                .actions
                .iter()
                .position(|&b| b == s.action(a))
                .and_then(|i| row.priors.get(i))
                .ok_or("action missing from view")?;
            assert!((p - mapped).abs() < 1e-6);
        }
    }
    Ok(())
}

#[test]
fn root_power_changes_only_the_initial_policy_after_views() -> super::Result<()> {
    use super::*;
    for bad in ["NaN", "inf", "-1"] {
        assert!(Views::default().power(bad).is_err());
    }
    let device = default_device();
    let model = ResidualNet::new(config(4, 0), &device, 213)?;
    let net = PolicyValue::for_mover(model, Planes, &device, 0.001)?.evaluator();
    let cases = dataset(4, 716)?;
    let inputs = cases.iter().map(|c| &c.root.state).collect::<Vec<_>>();
    let (original, _) = Views::parse(&["--root-views".into(), "2".into()])?;
    let raw = original.predict(&net, &inputs)?;
    assert_eq!(raw, original.power("1")?.predict(&net, &inputs)?);
    let sharp = original.power("2")?;
    assert_eq!(
        sharp.below_root().predict(&net, &inputs)?,
        Views::default().predict(&net, &inputs)?
    );
    let result = sharp.predict(&net, &inputs)?;
    assert_eq!(result.len(), raw.len());
    for (before, after) in raw.iter().zip(result) {
        assert_eq!(before.value, after.value);
        assert_eq!(before.actions, after.actions);
        let total = before.priors.iter().map(|p| p * p).sum::<f32>();
        for (&p, q) in before.priors.iter().zip(after.priors) {
            assert!((p * p / total - q).abs() < 1e-6);
        }
    }
    Ok(())
}
