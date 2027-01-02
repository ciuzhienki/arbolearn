// Append to `endgame.rs` only when building the supplemental test.
#[cfg(test)]
mod replay {
    use super::*;

    fn endpoint(log: &str) -> Vec<&str> {
        // Keep the stop reason, counts, move, and every edge. Omit the clock.
        log.lines()
            .next_back()
            .unwrap()
            .split('\t')
            .enumerate()
            .filter_map(|(i, field)| (i > 3 && i != 9).then_some(field))
            .collect()
    }

    fn first_value(trial: &Trial) -> Result<i32> {
        // Only the half-budget snapshot serializes edge values. Read after one visit.
        let mut log = String::new();
        trial.run(&mut log, 2, 0, &[1, 48])?;
        let mut seen = log
            .lines()
            .next()
            .unwrap()
            .split('\t')
            .skip(10)
            .filter_map(|field| {
                let (action, value) = field.split_once(":1:")?;
                Some((action, value))
            });
        let (action, value) = seen.next().ok_or("no first estimate")?;
        assert!(seen.next().is_none());

        // Replay from the child and score for the mover without using `ZeroSum`.
        let mut child = trial.board;
        child.play(action.parse()?);
        let key = child.key().unwrap();
        let seed = Rng::new(trial.leaf ^ key as u64).next_u64() ^ (key >> 64) as u64;
        let mut rng = Rng::new(seed);
        while !child.is_over() {
            child.play(child.pick(rng.next_u64()));
        }
        let answer = child.result_for(trial.board.to_move);
        assert_eq!(value.parse::<i32>()?, 1_000_000 * answer);
        Ok(answer)
    }

    #[test]
    fn pause_and_mover() -> Result<()> {
        let mut counts = [[0; 3]; 2];
        for empty in [9, 10] {
            for id in 0..512 {
                let board = draw(empty, 900_001 + id).0;
                let trial = Trial {
                    board,
                    search: 401 + id,
                    leaf: 17 + 9001 * id,
                };
                for b in [32, 64] {
                    let mut paused = String::new();
                    let mut uninterrupted = String::new();
                    let end = 3 * b / 2;
                    trial.run(&mut paused, b, 0, &[b / 4, b / 2, b, end])?;
                    trial.run(&mut uninterrupted, b, 0, &[end])?;
                    assert_eq!(endpoint(&paused), endpoint(&uninterrupted));
                }
                counts[board.to_move as usize][(1 + first_value(&trial)?) as usize] += 1;
            }
        }
        assert!(counts.iter().flatten().all(|&n| n > 0));
        println!("Mover loss, draw and win counts {counts:?}");
        Ok(())
    }
}
