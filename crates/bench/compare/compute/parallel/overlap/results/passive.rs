//! Upper bound on the expected net gain of I All over I T. See passive.md.

type Int = i128;
const Q: Int = 65536;
const R: Int = 4 * Q;
const V: Int = 24 * Q;
const STEP: Int = Q / 64;
const TOTAL: Int = 4 * Q * Q / (STEP * STEP);
const PRICES: [Int; 5] = [-2, -1, 0, 1, 2];
const NOISE_MASS: Int = 2 * 8_i128.pow(4);
const SUBSETS: [[usize; 4]; 6] = [
    [0, 1, 2, 3],
    [0, 2, 1, 3],
    [0, 3, 1, 2],
    [1, 2, 0, 3],
    [1, 3, 0, 2],
    [2, 3, 0, 1],
];

#[derive(Clone, Copy)]
struct Cell {
    mass: [Int; 2],
    displacement: [Int; 2],
    payoff: [Int; 2],
    impulse: Int,
}

fn payoff(q: Int, hit: Int) -> Int {
    -2 * V * hit
        - (1..=24)
            .map(|i| ((q - Q / 2).abs() - i * Q / 32).max(0))
            .sum::<Int>()
}

fn geometry(tilt: Int, edge: bool) -> (Vec<Cell>, [Int; 5]) {
    // On this oriented grid the target and gate edges coincide with cuts.
    let start = Q / 2 + if edge { 28 * STEP } else { -STEP };
    let gate = start..start + 2 * STEP;
    let mut cuts: Vec<_> = (0..=64)
        .filter(|i| *i <= 24 || *i % 2 == 0)
        .map(|i| i * STEP)
        .collect();
    cuts.extend([gate.start, gate.end]);
    cuts.sort_unstable();
    cuts.dedup();
    let mut cells = Vec::new();
    let mut gap = 0;
    for w in cuts.windows(2) {
        let (a, b) = (w[0], w[1]);
        let hit = Int::from(gate.contains(&a));
        let mut mass = [0, 0];
        for j in a..b {
            let q = 2 * j + 1 - Q;
            let d = tilt * q;
            gap += 2 * d * payoff(q, hit);
            mass[0] += R + d;
            mass[1] += R - d;
        }
        let endpoints = [2 * a + 1 - Q, 2 * b - 1 - Q];
        let mut y = endpoints.map(|q| payoff(q, hit));
        y.sort_unstable();
        cells.push(Cell {
            mass: mass.map(|m| {
                assert_eq!(m % (STEP * STEP), 0);
                m / (STEP * STEP)
            }),
            displacement: endpoints.map(|q| tilt * q),
            payoff: y,
            impulse: (1 + 4 * hit) * (V / 32),
        });
    }
    (cells, PRICES.map(|c| gap - c * (4 * Q * Q * V / 8)))
}

// Sum signed label weights and total weight, keeping all tagged subsets.
fn posterior(m: [[Int; 2]; 4]) -> ([Int; 4], Int) {
    let mut weights = [0; 4];
    let mut sum = 0;
    for [i, j, k, h] in SUBSETS {
        let w = m[i][0] * m[j][0] * m[k][1] * m[h][1];
        weights[i] += w;
        weights[j] += w;
        sum += w;
    }
    (weights.map(|v| 2 * v - sum), sum)
}

// The low five bits mark prices c for which score >= c*unit.
fn at_least(score: Int, unit: Int) -> u8 {
    if score < -2 * unit {
        0
    } else if score < -unit {
        1
    } else if score < 0 {
        3
    } else if score < unit {
        7
    } else if score < 2 * unit {
        15
    } else {
        31
    }
}

// Each score is sum(coeff[i]*y[i]) / (2*V*den).
// Mark possible choices on this displacement corner, allowing either on ties.
fn possible(records: &[Cell; 4], coeff: [Int; 4], den: Int, want_a: u8, marks: &mut [u8; 17]) {
    let (mut lo, mut hi, mut offset) = (0, 0, 0);
    let mut shifts = [0; 17];
    for i in 0..4 {
        let c = coeff[i];
        lo += c * records[i].payoff[usize::from(c < 0)];
        hi += c * records[i].payoff[usize::from(c > 0)];
        // Enumerate the 16 impulse patterns by adding one bit at a time.
        let bump = c * records[i].impulse;
        offset += bump;
        for mask in 0..1 << i {
            shifts[mask + (1 << i)] = shifts[mask] - 8 * bump;
        }
    }
    for x in &mut shifts[..16] {
        *x += offset;
    }
    // The last entry retains zero for the noiseless half of all inputs.
    for (mark, delta) in marks.iter_mut().zip(shifts) {
        let a = at_least(hi + delta, den * (V / 4));
        let b = at_least(-lo - delta, den * (V / 4)).reverse_bits() >> 3;
        *mark |= (a & want_a) | (b & !want_a);
    }
}

fn favorable(records: [Cell; 4], tilt: Int, optimal: u8) -> [Int; 5] {
    let mut all_correct = [0; 17];
    let mut t_wrong = [0; 17];
    for bits in 0usize..16 {
        let d: [Int; 4] = std::array::from_fn(|i| records[i].displacement[(bits >> i) & 1]);
        let (all, den) = posterior(d.map(|x| [R + x, R - x]));
        possible(&records, all, den, optimal, &mut all_correct);
        let sum = d.iter().sum::<Int>();
        let t = d.map(|x| 3 * R * (4 * x - sum));
        possible(
            &records,
            t,
            9 * R * R + tilt * tilt * (Q * Q - 1),
            !optimal,
            &mut t_wrong,
        );
    }
    let mut counts = [0; 5];
    for pattern in 0usize..17 {
        let flags = all_correct[pattern] & t_wrong[pattern];
        let mass = if pattern == 16 {
            8_i128.pow(4)
        } else {
            7_i128.pow(4 - pattern.count_ones())
        };
        for (i, n) in counts.iter_mut().enumerate() {
            if flags & (1 << i) != 0 {
                *n += mass;
            }
        }
    }
    counts
}

fn bound(tilt: Int, edge: bool) -> u128 {
    let (cells, margins) = geometry(tilt, edge);
    let mut optimal = 0;
    for (i, m) in margins.iter().enumerate() {
        if *m > 0 {
            optimal |= 1 << i;
        }
    }
    let mut total = 0;
    let mut counts = [0; 5];
    let n = cells.len();
    for i in 0..n {
        for j in i..n {
            for k in j..n {
                for h in k..n {
                    let ids = [i, j, k, h];
                    let rows = ids.map(|index| cells[index]);
                    let repeat = (1..4)
                        .map(|r| {
                            1 + ids[..r].iter().filter(|&&index| index == ids[r]).count() as Int
                        })
                        .product::<Int>();
                    let mass = 4 * posterior(rows.map(|v| v.mass)).1;
                    assert_eq!(mass % repeat, 0);
                    let weight = mass / repeat;
                    total += weight;
                    for (count, hit) in counts.iter_mut().zip(favorable(rows, tilt, optimal)) {
                        *count += weight * hit;
                    }
                }
            }
        }
    }
    assert_eq!(total, TOTAL.pow(4));
    println!("tilt {tilt}, edge {edge}, favorable masses {counts:?}");
    counts
        .into_iter()
        .zip(margins)
        .map(|(n, m)| n as u128 * m.unsigned_abs())
        .sum()
}

fn main() {
    let mut numerator = 0;
    for tilt in [2, 3] {
        for edge in [false, true] {
            numerator += bound(tilt, edge);
        }
    }
    let denominator = 20 * (TOTAL.pow(4) * NOISE_MASS) as u128 * (4 * Q * Q * V) as u128;
    println!("expected gain <= {numerator}/{denominator}");
    assert!(numerator < denominator / 200);
}
