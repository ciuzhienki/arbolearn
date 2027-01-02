// Append these cases to the shared trial helpers from the original protocol.

fn locate(mut draw: Draw) -> (Rows, Solve) {
    let mut index = [[0; 17]; 16];
    let mut count = 0;
    for (i, row) in index.iter_mut().enumerate() {
        for id in row.iter_mut().skip(i + 1) {
            *id = count;
            count += 1;
        }
    }
    assert_eq!(index[0][16], 15);
    let mut rows = Vec::with_capacity(count);
    for i in 0..16 {
        for j in i + 1..=16 {
            let mut row = vec![vec![]; 15];
            for cut in i + 1..j {
                let reward = -((8 + draw.below(16)) as f64) / 16.;
                let law = &mut row[cut - 1];
                if j - i < 16 {
                    law.push(Branch::new(1. - (j - i) as f64 / 16., index[i][j], reward));
                }
                law.push(Branch::new((cut - i) as f64 / 16., index[i][cut], reward));
                law.push(Branch::new((j - cut) as f64 / 16., index[cut][j], reward));
            }
            rows.push(row);
        }
    }
    (
        rows,
        Solve {
            gamma: 1.,
            tolerance: 2_f64.powi(-27),
            limit: 256,
        },
    )
}

fn three(mut draw: Draw, exact: bool) -> (Rows, Solve) {
    let parity = draw.below(2);
    let mut rows = Vec::new();
    for i in 0..96 {
        let gap = (1 + draw.below(7)) as f64 / 8.;
        let penalty = (1024 + draw.below(1024)) as f64;
        let legal = if i == 1 - parity { 4 } else { 3 };
        let mut row = vec![vec![]; 8];
        for (a, law) in row.iter_mut().take(legal).enumerate() {
            let p = (1 + draw.below(7)) as f64 / 8.;
            let (reward, discount) = if exact {
                if a + 1 == legal {
                    (-penalty, 0.)
                } else {
                    (-1., 1.)
                }
            } else {
                match a {
                    0 | 1 => (-1., 1.),
                    2 if (i + parity) % 2 == 1 => (-1. - gap, 1.),
                    _ => (-penalty, 0.),
                }
            };
            for (probability, next) in [(p, 0), (1. - p, 95)] {
                law.push(Branch {
                    probability,
                    next,
                    reward,
                    discount,
                });
            }
        }
        rows.push(row);
    }
    (
        rows,
        Solve {
            gamma: 1.,
            tolerance: 0.,
            limit: 128,
        },
    )
}

fn order(seed: u64) -> Vec<&'static str> {
    let mut cases = vec!["radio", "route", "margin", "locate", "three"];
    let mut rank = (seed % 120) as usize;
    [24, 6, 2, 1, 1]
        .into_iter()
        .map(|n| {
            let i = rank / n;
            rank %= n;
            cases.remove(i)
        })
        .collect()
}

fn main() {
    preflight();
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let mut out = io::stdout().lock();
    let mut seeds = BTreeSet::new();
    for (group, line) in input.lines().enumerate() {
        let (index, seed) = line.split_once('\t').unwrap();
        assert_eq!(index.parse::<usize>().unwrap(), group);
        let seed = seed.parse::<u64>().unwrap();
        assert!(group < 40 && seeds.insert(seed));
        for family in order(seed).into_iter().chain(["edge"]) {
            let (rows, solve) = match family {
                "radio" => radio(Draw(seed)),
                "route" => route(Draw(seed)),
                "margin" => margin(Draw(seed)),
                "locate" => locate(Draw(seed)),
                "three" => three(Draw(seed), false),
                "edge" => three(Draw(seed), true),
                _ => unreachable!(),
            };
            let start = if family == "locate" { 15 } else { 0 };
            let pair = Pair::at(rows, start);
            assert_eq!(pair.model.start(), pair.prior.start());
            assert_eq!(pair.model.start(), start);
            let answer = oracle(&pair.model, solve).unwrap();
            for &arm in ORDERS[group % ORDERS.len()] {
                pair.checked(arm, solve, &answer);
            }
            let mut times = [0_u128; 90];
            let mut sequence = String::with_capacity(45);
            for (j, block) in times.chunks_exact_mut(10).enumerate() {
                let order = ORDERS[(group + j) % ORDERS.len()];
                sequence.push_str(std::str::from_utf8(order).unwrap());
                for (slot, &arm) in block.iter_mut().zip(order.iter().chain(order.iter().rev())) {
                    let start = Instant::now();
                    pair.checked(arm, solve, &answer);
                    *slot = start.elapsed().as_nanos();
                    assert!(*slot > 0);
                }
            }
            let value = answer
                .values
                .iter()
                .map(|x| format!("{:016x}", x.to_bits()))
                .collect::<Vec<_>>()
                .join(",");
            let actions = answer
                .actions
                .iter()
                .map(|x| x.map_or_else(|| "-".to_owned(), |a| a.to_string()))
                .collect::<Vec<_>>()
                .join(",");
            write!(out, "{group}\t{seed}\t{family}\t{sequence}\t{}\t{}\t{}\t{}\t{:016x}\t{}\t{:016x}\t{value}\t{actions}",
                 pair.model.states(), pair.model.actions(), pair.legal,
                 pair.outcomes, pair.fingerprint, answer.sweeps, answer.residual.to_bits()).unwrap();
            for ns in times {
                write!(out, "\t{ns}").unwrap();
            }
            writeln!(out).unwrap();
            out.flush().unwrap();
        }
    }
    assert_eq!(seeds.len(), 40);
}
