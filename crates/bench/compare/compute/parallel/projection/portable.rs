//! Generated integer menus. Compare the coupled actions and every floating readout on two architectures.

mod certify;
#[path = "../../../../../../examples/posterior/sampler.rs"]
pub mod sampler;

use arbolearn::rng::Rng;
use sampler::Plan;

fn main() {
    let top = u64::MAX;
    for (id, (n, low, high)) in [
        (1, 1, top),
        (4, 1, top),
        (64, 1, top),
        (64, 13, 37),
        (31, top - 1, top),
        (361, 6_171_993, 45_605_201),
        (128, 1, 1024),
        (17, 50, 100),
    ]
    .into_iter()
    .enumerate()
    {
        for seed in 0..24 {
            let mut source = Rng::new(192 * id as u64 + seed);
            let mut p = (0..n)
                .map(|_| source.next_u64() % 10000 + 1)
                .collect::<Vec<_>>();
            if seed % 3 == 0 {
                let extra = top - p.iter().sum::<u64>();
                p[source.index(n).unwrap()] += extra;
            }
            let mut rng = Rng::new(seed + 857);
            let plan = Plan::draw(&p, low, high, 4, &mut || rng.next_u64()).unwrap();
            let ids = plan.needs();
            let m = ids
                .iter()
                .map(|&i| {
                    if n == 64 && low == 1 {
                        top >> i
                    } else {
                        low + (source.next_u64() % (high - low + 1))
                    }
                })
                .collect::<Vec<_>>();
            let scores = m
                .iter()
                .map(|&w| 2. * ((w - low) as f64 / (high - low) as f64) - 1.)
                .collect::<Vec<_>>();
            let mut arbitrary = scores.clone();
            source.shuffle(&mut arbitrary);
            let gain = plan.improvement(&m, &scores).unwrap();
            let other = plan.improvement(&m, &arbitrary).unwrap();
            let all = plan.improvement_on(&m, &scores, &[0, 1, 2, 3]).unwrap();
            assert!(gain >= -1e-11 && all >= -1e-11);
            let reverse = plan.redistribute(&p, &m).unwrap();
            let (start, play) = reverse.play(&mut || source.next_u64()).unwrap();
            let sum = (0..n).map(|i| reverse.probability(i).unwrap()).sum::<f64>();
            assert!((sum - 1.).abs() < 1e-12);
            let counts = ids.iter().map(|&i| p[i]).collect::<Vec<_>>();
            let cert = certify::proposal(p.iter().sum(), &counts, &m, low, high);
            let (k, bound) = cert.unwrap_or((0, 0.));
            print!(
                "{id} {seed} {} {start} {play} {k} {:016x} {:016x} {:016x} {:016x} {:016x}",
                ids.len(),
                bound.to_bits(),
                gain.to_bits(),
                all.to_bits(),
                other.to_bits(),
                sum.to_bits()
            );
            for pair in plan.paired(&m, &mut || rng.next_u64()).unwrap() {
                let action = pair.play(&mut || source.next_u64());
                let prob = pair.probability(action);
                assert!(prob > 0. && m[action] >= m[pair.first()]);
                print!(
                    " {}:{}:{action}:{:016x}:{:016x}",
                    pair.first(),
                    pair.winner(),
                    prob.to_bits(),
                    pair.gain(&scores).unwrap().to_bits()
                );
            }
            println!(" {:?} {:?}", rng.state(), source.state());
        }
    }
}
