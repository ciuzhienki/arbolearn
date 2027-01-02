//! CPU half of `crates/bench/compare/python/host_bench.py`. Handles index device states from zero for each group of roots.
//!
//! Write the low byte first. A prediction is 67 floats giving the mover, value for player zero, and 65 weights. A weight of -1 marks an illegal action.
//!
//! The driver writes a `u32` count and that many `(parent, action)` pairs. A zero count precedes the final move and 65 visit counts per tree. All output fields use `u32`.

use arbolearn::game::ZeroSum;
use arbolearn::model::{self, Evaluator, Input, ModelSearch, Prediction, Transition};
use arbolearn::search::{Config, Error, Noise, Spec};
use std::io::{self, BufRead, BufWriter, Read, Write};

const ACTIONS: usize = 65;
type Position = Prediction<u32, u8, ZeroSum>;
type Reply = Transition<u32, u8, ZeroSum>;

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn rejected(error: Error) -> io::Error {
    invalid(&format!("model search rejected a prediction: {error:?}"))
}

fn prediction(input: &mut impl Read, handle: u32) -> io::Result<Position> {
    let mut bytes = [0; (ACTIONS + 2) * 4];
    input.read_exact(&mut bytes)?;
    let mut fields = [0.0; ACTIONS + 2];
    for (field, word) in fields.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *field = f32::from_le_bytes(*word);
    }
    let [mover, first, weights @ ..] = fields;
    if !matches!(mover, 0.0 | 1.0) || !(-1.0..=1.0).contains(&first) {
        return Err(invalid("invalid mover or value"));
    }
    let value = ZeroSum(f64::from(first));
    let mut actions = Vec::new();
    let mut priors = Vec::new();
    for (action, weight) in weights.into_iter().enumerate() {
        if weight == -1.0 {
            continue;
        }
        if !weight.is_finite() || weight < 0.0 {
            return Err(invalid("invalid policy weight"));
        }
        actions.push(action as u8);
        priors.push(weight);
    }
    if actions.is_empty() {
        Ok(Prediction::Terminal(value))
    } else {
        Ok(Prediction::Decision {
            handle,
            player: mover as u8,
            value,
            actions,
            priors,
        })
    }
}

struct Inference<R, W> {
    reader: R,
    writer: W,
    next: u32,
    failure: Option<io::Error>,
}

impl<R: Read, W: Write> Inference<R, W> {
    fn request(&mut self, batch: &[&Input<u32, u8>], out: &mut Vec<Reply>) -> io::Result<()> {
        self.writer.write_all(&(batch.len() as u32).to_le_bytes())?;
        for row in batch {
            self.writer.write_all(&row.parent.to_le_bytes())?;
            self.writer
                .write_all(&u32::from(row.action).to_le_bytes())?;
        }
        self.writer.flush()?;
        for _ in batch {
            let child = prediction(&mut self.reader, self.next)?;
            self.next += 1;
            out.push(Transition {
                reward: ZeroSum(0.0),
                discount: 1.0,
                child,
            });
        }
        Ok(())
    }
}

impl<R: Read, W: Write> Evaluator<u32, u8, ZeroSum> for Inference<R, W> {
    fn evaluate(&mut self, batch: &[&Input<u32, u8>], out: &mut Vec<Reply>) {
        // A short batch stops the driver. Return the I/O error to the caller.
        self.failure = self.request(batch, out).err();
    }
}

#[derive(Clone, Copy)]
struct Settings {
    batch: u32,
    budget: u32,
    packet: u32,
    rows: u32,
}

impl Settings {
    fn parse(args: impl Iterator<Item = String>) -> io::Result<Self> {
        let fields = args
            .map(|item| item.parse::<u32>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| invalid("expected positive integer arguments"))?;
        let &[batch, budget, packet, rows] = fields.as_slice() else {
            return Err(invalid("usage: recurrent BATCH BUDGET PACKET ROWS"));
        };
        if fields.contains(&0)
            || batch
                .checked_mul(budget)
                .and_then(|n| n.checked_add(batch))
                .is_none()
        {
            return Err(invalid("invalid batch dimensions or too many handles"));
        }
        Ok(Self {
            batch,
            budget,
            packet,
            rows,
        })
    }
}

fn serve(input: impl BufRead, output: impl Write, settings: Settings) -> io::Result<()> {
    let Settings {
        batch,
        budget,
        packet,
        rows,
    } = settings;
    let mut model = Inference {
        reader: input,
        writer: BufWriter::new(output),
        next: 0,
        failure: None,
    };
    while !model.reader.fill_buf()?.is_empty() {
        let mut trees = Vec::new();
        for handle in 0..batch {
            let root = prediction(&mut model.reader, handle)?;
            if matches!(root, Prediction::Terminal(_)) {
                return Err(invalid("expected nonterminal roots"));
            }
            let mut tree = ModelSearch::new_ordered(&root, Config::default()).map_err(rejected)?;
            tree.begin(Spec {
                noise: Noise::Zero,
                ..Spec::halving(budget)
            })
            .map_err(rejected)?;
            trees.push(tree);
        }
        model.next = batch;
        let result =
            model::lockstep_bounded(&mut trees, &mut model, packet, rows as usize, || false);
        if let Some(error) = model.failure.take() {
            return Err(error);
        }
        result.map_err(rejected)?;
        model.writer.write_all(&0_u32.to_le_bytes())?;
        for tree in trees {
            let out = tree.outcome();
            let action = out
                .played_action()
                .ok_or_else(|| invalid("no chosen move"))?;
            let mut counts = [0_u32; ACTIONS];
            for (slot, visits, _) in out.visit_counts() {
                *counts
                    .get_mut(usize::from(slot))
                    .ok_or_else(|| invalid("invalid action"))? =
                    u32::try_from(visits).map_err(io::Error::other)?;
            }
            model.writer.write_all(&u32::from(action).to_le_bytes())?;
            for count in counts {
                model.writer.write_all(&count.to_le_bytes())?;
            }
        }
        model.writer.flush()?;
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let settings = Settings::parse(std::env::args().skip(1))?;
    serve(io::stdin().lock(), io::stdout().lock(), settings)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode(mover: f32, value: f32, priors: &[(usize, f32)]) -> Vec<u8> {
        let mut weights = [-1.0; ACTIONS];
        for &(a, w) in priors {
            weights[a] = w;
        }
        [mover, value]
            .into_iter()
            .chain(weights)
            .flat_map(f32::to_le_bytes)
            .collect()
    }

    fn settings() -> Settings {
        Settings {
            batch: 2,
            budget: 1,
            packet: 1,
            rows: 2,
        }
    }

    #[test]
    fn masks_include_zero_weights_and_preserve_the_player_zero_value() {
        let row = encode(1.0, -0.5, &[(5, 0.0), (8, 1.0)]);
        let root = prediction(&mut row.as_slice(), 37).unwrap();
        assert_eq!(
            root,
            Prediction::Decision {
                handle: 37,
                player: 1,
                value: ZeroSum(-0.5),
                actions: vec![5, 8],
                priors: vec![0.0, 1.0],
            }
        );
        let end = encode(1.0, 1.0, &[]);
        assert_eq!(
            prediction(&mut end.as_slice(), 38).unwrap(),
            Prediction::Terminal(ZeroSum(1.0))
        );
        for invalid in [
            encode(2.0, 0.0, &[]),
            encode(0.0, f32::NAN, &[]),
            encode(0.0, 1.1, &[]),
            encode(0.0, 0.0, &[(3, -0.1)]),
            encode(0.0, 0.0, &[(6, f32::INFINITY)]),
        ] {
            assert!(prediction(&mut invalid.as_slice(), 0).is_err());
        }
    }

    #[test]
    fn two_groups_can_share_a_pipe_and_restart_parent_numbers() {
        let mut input = Vec::new();
        let mut expected = Vec::new();
        for (a, b) in [(2, 17), (8, 7)] {
            input.extend(encode(0.0, 0.0, &[(a, 1.0), (21, 0.2)]));
            input.extend(encode(1.0, 0.0, &[(b, 1.0), (21, 0.2)]));
            input.extend(encode(1.0, 1.0, &[]));
            input.extend(encode(0.0, -1.0, &[]));
            expected.extend([2, 0, a as u32, 1, b as u32, 0]);
            for action in [a, b] {
                expected.push(action as u32);
                expected.extend((0..ACTIONS).map(|i| u32::from(i == action)));
            }
        }
        let mut output = Vec::new();
        serve(input.as_slice(), &mut output, settings()).unwrap();
        assert_eq!(
            output,
            expected
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn forced_passes_send_no_queries_and_spend_no_visits() {
        let input = encode(0.0, 0.0, &[(64, 1.0)]);
        let mut output = Vec::new();
        serve(
            input.as_slice(),
            &mut output,
            Settings {
                batch: 1,
                ..settings()
            },
        )
        .unwrap();
        let mut expected = vec![0_u32, 64];
        expected.extend([0; ACTIONS]);
        assert_eq!(
            output,
            expected
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn incomplete_predictions_report_the_source_error() {
        let mut input = encode(0.0, 0.0, &[(1, 1.0), (21, 0.2)]);
        input.extend(encode(1.0, 0.0, &[(3, 1.0), (21, 0.2)]));
        input.extend(encode(1.0, 1.0, &[]));
        input.extend([0, 1, 2]);
        let error = serve(input.as_slice(), io::sink(), settings()).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
        let terminal = encode(0.0, 0.0, &[]);
        let error = serve(terminal.as_slice(), io::sink(), settings()).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn invalid_sizes_are_rejected_before_reading_the_stream() {
        for bad in [
            "",
            "1 1 1",
            "1 1 1 0",
            "1 1 1 1 1",
            "1 2 -1 4",
            "65536 65535 1 1",
        ] {
            assert!(Settings::parse(bad.split_whitespace().map(str::to_owned)).is_err());
        }
        assert!(Settings::parse("8 16 1 8".split_whitespace().map(str::to_owned)).is_ok());
    }
}
