//! Check recorded prefix executions against complete skill histograms and replay Joint.

include!("histograms.rs");
mod order;

fn prefix(trace: &str, row: &Row, cap: usize) {
    let mut counts = [[0; 18]; 2];
    for (event, count) in row {
        counts[usize::from(event.fall)][event.length - 1] += count;
    }
    let mut total = 0;
    for digit in trace.chars() {
        assert!(total < cap / 4);
        let key = digit.to_digit(36).unwrap() as usize;
        let n = &mut counts[key / 18][key % 18];
        assert!(*n > 0);
        *n -= 1;
        total += key % 18 + 1;
    }
    assert!(total >= cap / 4 && total + 24 <= cap);
}

fn main() {
    let count: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    let mut expected = BTreeMap::new();
    let (mut n, mut cap, mut checked) = (0, 0, 0);
    let mut setup = vec![];
    let mut calls = vec![];
    let mut prefixes = vec![];
    let mut orders = vec![];
    let mut paired = vec![];
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let fields: Vec<_> = line.split(',').collect();
        match fields[0] {
            "case" => {
                assert!(expected.is_empty());
                cap = fields[3].parse::<usize>().unwrap();
                n = if fields[2].parse::<usize>().unwrap() < 2 {
                    37
                } else {
                    18
                };
                paired.clear();
            }
            "setup" => setup = decode(fields[1], n, false),
            "calls" => {
                calls.clear();
                prefixes.clear();
                orders.clear();
                for token in &fields[2..] {
                    let (ledger, trace) = token.rsplit_once(':').unwrap();
                    calls.push(ledger.split(':').map(|x| x.parse().unwrap()).collect());
                    let (trace, order) = trace.split_once('|').unwrap_or((trace, ""));
                    prefixes.push(trace.to_owned());
                    orders.push(order.to_owned());
                }
                if fields[1] == "p" {
                    paired.clone_from(&prefixes);
                } else if fields[1] == "g" {
                    assert_eq!(paired, prefixes);
                }
            }
            "evidence" => {
                let mode = fields[1];
                let h: Vec<_> = fields[2..]
                    .iter()
                    .enumerate()
                    .map(|(i, text)| decode(text, n, i == 0))
                    .collect();
                audit(n, &setup, &h, &calls);
                for (s, trace) in prefixes.iter().enumerate() {
                    if matches!(mode, "p" | "g") && (n == 18 || (24..35).contains(&s)) {
                        prefix(trace, &h[0][5 * s + if n == 18 { 3 } else { 4 }], cap);
                    } else {
                        assert!(trace.is_empty());
                    }
                    if matches!(mode, "u" | "g") {
                        order::replay(&orders[s], trace, s, &h[0], cap, &calls[s]);
                    } else {
                        assert!(orders[s].is_empty());
                    }
                }
                let [_, joint] = decide(&setup, &merge(&h, &[1, 2]));
                assert!(expected.insert(mode.to_owned(), joint).is_none());
                let [_, tail] = decide(&setup, &merge(&h, &[1, 2, 3]));
                assert!(expected.insert(format!("tail{mode}"), tail).is_none());
            }
            "policy" => {
                assert_eq!(expected.remove(fields[1]).as_deref(), Some(fields[2]));
                checked += 1;
            }
            _ => panic!("unexpected record"),
        }
    }
    assert_eq!(checked, count);
    assert!(checked > 0 && expected.is_empty());
}
