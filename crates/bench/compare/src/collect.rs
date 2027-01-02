use crate::Result;
use crate::measure::Record;
use std::collections::HashSet;
use std::io::{BufRead, Write};

#[derive(serde::Serialize)]
struct Archive {
    schema: u32,
    runs: Vec<Record>,
}

pub fn write(input: impl BufRead, mut output: impl Write) -> Result<()> {
    let archive = read(input)?;
    serde_json::to_writer_pretty(&mut output, &archive)?;
    writeln!(output)?;
    Ok(())
}

fn read(input: impl BufRead) -> Result<Archive> {
    let mut runs: Vec<Record> = Vec::new();
    let mut endgames = None;
    for (index, line) in input.lines().enumerate() {
        let line_number = index + 1;
        let invalid = |message: &str| format!("line {line_number}: {message}");
        let line = line.map_err(|err| invalid(&err.to_string()))?;
        if !line.trim_start().starts_with('{') {
            return Err(invalid("expected a JSON record object").into());
        }
        let record: Record =
            serde_json::from_str(&line).map_err(|err| invalid(&err.to_string()))?;
        if [
            &record.library,
            &record.metric,
            &record.version,
            &record.commit,
            &record.date,
            &record.machine,
        ]
        .into_iter()
        .any(|field| field.trim().is_empty())
            || record.budget == 0
            || record.batch == 0
            || record.value < 0.0
            || record.interval.is_some_and(|(low, high)| low > high)
        {
            return Err(invalid("invalid benchmark record").into());
        }
        if let Some(first) = runs.first() {
            if record.machine != first.machine {
                return Err(invalid("mixed machines in one run").into());
            }
            if record.harness != first.harness {
                return Err(invalid("mixed benchmark harnesses in one run").into());
            }
        }
        if record.metric == "endgame_optimal_rate" {
            let count = record
                .endgames
                .filter(|&count| count > 0)
                .ok_or_else(|| invalid("endgame_optimal_rate needs a positive sample size"))?;
            if record.value > 100.0 {
                return Err(invalid("endgame_optimal_rate exceeds 100 percent").into());
            }
            if *endgames.get_or_insert(count) != count {
                return Err(invalid("mixed endgame sample sizes").into());
            }
        }
        runs.push(record);
    }
    if runs.is_empty() {
        return Err("no benchmark records on standard input".into());
    }
    let mut keys = HashSet::new();
    for (index, record) in runs.iter().enumerate() {
        let key = (&record.library, &record.metric, record.budget, record.batch);
        if !keys.insert(key) {
            return Err(format!(
                "line {}: duplicate record for {} {} {} x{}",
                index + 1,
                record.library,
                record.metric,
                record.budget,
                record.batch
            )
            .into());
        }
    }
    Ok(Archive { schema: 1, runs })
}

#[cfg(test)]
mod tests {
    use super::*;

    const RUST: &str = r#"{"library":"mcts","metric":"visits_per_second","budget":800,"batch":1,"value":6423.5,"interval":null,"version":"0.1.0","commit":"abc1234","dirty":true,"date":"2026-12-28","machine":"test"}"#;
    const PYTHON: &str = r#"{"library": "mctx", "metric": "endgame_optimal_rate", "budget": 64, "batch": 1, "value": 80, "interval": [49, 94], "version": "0.0.6", "commit": "pypi", "dirty": false, "date": "2026-12-28", "machine": "test", "endgames": 10, "note": "example"}"#;

    #[test]
    fn preserves_rust_and_python_rows_in_input_order() {
        let input = format!("{PYTHON}\n{RUST}\n");
        let mut output = Vec::new();
        write(input.as_bytes(), &mut output).unwrap();
        let archive: serde_json::Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(archive["schema"], 1);
        let expected: Vec<Record> = [PYTHON, RUST]
            .map(|line| serde_json::from_str(line).unwrap())
            .into();
        let actual: Vec<Record> = serde_json::from_value(archive["runs"].clone()).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn rates_round_trip_from_the_original_binary64_values() {
        let mut record: Record = serde_json::from_str(RUST).unwrap();
        for i in 1..=256 {
            record.value = 10_000.0 / (i as f64 + 0.083);
            let input = serde_json::to_vec(&record).unwrap();
            let collected = read(input.as_slice()).unwrap();
            assert_eq!(collected.runs, [record.clone()]);
        }
    }

    #[test]
    fn rejects_invalid_input_before_writing_output() {
        let other_size = PYTHON.replace("\"endgames\": 10", "\"endgames\": 1000");
        let other_budget = other_size.replace("\"budget\": 64", "\"budget\": 256");
        for (input, error) in [
            (String::new(), "no benchmark records"),
            (format!("{RUST}\n\n"), "line 2"),
            (format!("{RUST}\n{{"), "line 2"),
            (format!("{RUST}\n{RUST}"), "duplicate record"),
            (
                format!(
                    "{RUST}\n{}",
                    PYTHON.replacen('{', r#"{"harness":"abc1234+dirty","#, 1)
                ),
                "mixed benchmark harnesses",
            ),
            (
                format!("{RUST}\n{}", PYTHON.replace("\"test\"", "\"other\"")),
                "mixed machines",
            ),
            (
                PYTHON.replace("\"endgames\": 10, ", ""),
                "positive sample size",
            ),
            (
                PYTHON.replace("\"endgames\": 10", "\"endgames\": 0"),
                "positive sample size",
            ),
            (
                format!("{PYTHON}\n{other_budget}"),
                "mixed endgame sample sizes",
            ),
        ] {
            let mut output = Vec::new();
            let err = write(input.as_bytes(), &mut output).unwrap_err();
            assert!(err.to_string().contains(error), "{err}");
            assert!(output.is_empty());
        }
    }
}
