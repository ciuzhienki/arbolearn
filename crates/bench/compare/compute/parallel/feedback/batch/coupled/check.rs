//! Interpret one case per line and expose all stream boundaries.
mod edge;
use arbolearn::{rng::Rng, root::VisitSampler};
use std::io::{self, BufRead, Write};

fn main() {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for row in io::stdin().lock().lines() {
        let words = row.unwrap();
        let mut data = words
            .split_ascii_whitespace()
            .map(|s| s.parse::<u64>().unwrap());
        let mut read = || data.next().unwrap();
        let seed = read();
        let k = read() as usize;
        let lo = read();
        let hi = read();
        let n = read() as usize;
        let mut block = || (0..n).map(|_| read()).collect::<Vec<_>>();
        let mut prior: VisitSampler = block().into_iter().collect();
        let student = block();
        let teacher = block();
        assert!(data.next().is_none());
        let saved = prior.clone();
        let mut rng = Rng::new(seed);
        let plan = prior.posterior(k, lo..=hi, &mut rng).unwrap();
        assert_eq!(prior, saved);
        let m = plan.slots().iter().map(|&i| student[i]).collect::<Vec<_>>();
        let x = plan.slots().iter().map(|&i| teacher[i]).collect::<Vec<_>>();
        let mut trace = vec![plan.slots().len() as u64];
        trace.extend(plan.slots().iter().map(|&s| s as u64));
        trace.extend(rng.state());
        let before = rng.clone();
        for (a, b) in [(&m, &x), (&x, &m)] {
            let mut bad = a.clone();
            bad.push(hi);
            assert_eq!(plan.coupled(&bad, b, &mut rng), None);
            bad.truncate(a.len() - 1);
            assert_eq!(plan.coupled(b, &bad, &mut rng), None);
            bad.push(lo - 1);
            assert_eq!(plan.coupled(&bad, b, &mut rng), None);
            if let Some(high) = hi.checked_add(1) {
                bad[0] = high;
                assert_eq!(plan.coupled(b, &bad, &mut rng), None);
            }
        }
        assert_eq!(before, rng);
        let pairs = plan.coupled(&m, &x, &mut rng).unwrap();
        assert_eq!(pairs.len(), k);
        trace.extend(pairs.iter().flatten().map(|&s| s as u64));
        trace.extend(rng.state());
        let count = trace.len();
        trace.push(0);
        edge::updates(&pairs, &m, &x, &mut rng, |update| {
            trace[count] += 1;
            trace.extend([
                update.plus as u64,
                update.minus as u64,
                update.mass.to_bits(),
            ]);
        });
        trace.extend(rng.state());
        // The extra calls neither consume the original plan nor change an ordinary finish.
        let mut original = Rng::new(seed);
        let other = prior.posterior(k, lo..=hi, &mut original).unwrap();
        let mut resumed = before;
        let got = plan.finish(&m, &mut resumed).unwrap();
        assert_eq!(got, other.finish(&m, &mut original).unwrap());
        assert_eq!(prior, saved);
        assert_eq!(resumed, original);
        for word in trace {
            out.write_all(&word.to_le_bytes()).unwrap();
        }
    }
    out.flush().unwrap();
}
