//! Layered tables with distinct root states and varying interior support.

use arbolearn::rng::Rng;

const ROOTS: usize = 1024;
const END: usize = 8 * ROOTS;

pub struct World {
    pub roots: usize,
    pub table: Table,
}

pub struct Table {
    pub player: Vec<u32>,
    pub chance: Vec<u8>,
    pub value: Vec<f64>,
    pub legal: Vec<u8>,
    pub priors: Vec<f64>,
    pub child: Vec<u32>,
    pub reward: Vec<f64>,
    pub discount: Vec<f64>,
}

pub fn players(layout: &str) -> usize {
    match layout {
        "dense" => 1,
        "prefix" => 2,
        "holes" | "chance" => 3,
        _ => panic!("unexpected layout"),
    }
}

pub fn tree_bytes(rows: usize, budget: usize, width: usize, layout: &str, mode: &str) -> usize {
    let real = if mode == "F16" { 4 } else { 8 };
    rows * (budget + 1) * (4 * (6 + width) + real * (1 + 3 * players(layout) + width))
}

fn draw(rng: &mut Rng) -> f64 {
    (rng.index(33).unwrap() as f64 - 16.) / 32.
}

pub fn build(width: usize, seed: u32, layout: &str) -> World {
    let p = players(layout);
    let states = END + 1;
    let edges = states * width;
    let mut t = Table {
        player: vec![0; states],
        chance: vec![0; states],
        value: vec![0.; states * p],
        legal: vec![0; edges],
        priors: vec![0.; edges],
        child: vec![END as u32; edges],
        reward: vec![0.; edges * p],
        discount: vec![1.; edges],
    };
    let stream = |id: u64| Rng::new(id << 32 | u64::from(seed));
    let mut count = stream(1);
    let mut order = stream(2);
    let mut weights = stream(3);
    let mut links = stream(4);
    let mut values = stream(5);
    let mut rewards = stream(6);
    let mut slots = vec![0; width];
    for s in 0..END {
        let (layer, j) = (s / ROOTS, s % ROOTS);
        let chance = layer > 0 && layout == "chance" && j % 8 == (3 * layer) % 8;
        t.player[s] = ((layer + j) % p) as u32;
        t.chance[s] = u8::from(chance);
        for v in &mut t.value[s * p..(s + 1) * p] {
            *v = draw(&mut values);
        }
        let degree = if layer == 0 || layout == "dense" {
            width
        } else {
            1 + count.index(width).unwrap()
        };
        for (i, x) in slots.iter_mut().enumerate() {
            *x = i;
        }
        if layer > 0 && (layout == "holes" || (layout == "chance" && j / 8 % 2 == 1)) {
            for i in (1..width).rev() {
                slots.swap(i, order.index(i + 1).unwrap());
            }
        }
        for (rank, &a) in slots[..degree].iter().enumerate() {
            let k = s * width + a;
            t.legal[k] = 1;
            let weight = weights.index(256).unwrap();
            if layer == 0 || chance || rank == 0 || weight >= 16 {
                t.priors[k] = (weight % 16 + 1) as f64;
            }
            if layer < 7 {
                t.child[k] = ((layer + 1) * ROOTS + links.index(ROOTS).unwrap()) as u32;
            }
            for v in &mut t.reward[k * p..(k + 1) * p] {
                *v = draw(&mut rewards);
            }
        }
    }
    t.legal[END * width..].fill(1);
    t.priors[END * width..].fill(1.);
    World {
        roots: ROOTS,
        table: t,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_masks_and_support() {
        for layout in ["dense", "prefix", "holes", "chance"] {
            for width in [3, 8, 16, 31, 32, 33] {
                let p = players(layout);
                let model = build(width, 817, layout);
                assert_eq!(model.roots, ROOTS);
                let t = model.table;
                let mut degrees = vec![false; width + 1];
                let (mut gaps, mut zeros) = (0, 0);
                for (s, mask) in t.legal.chunks_exact(width).enumerate() {
                    let layer = s / ROOTS;
                    let legal = mask.iter().filter(|&&x| x != 0).count();
                    assert!(legal > 0 && t.player[s] < p as u32);
                    let weights = &t.priors[s * width..(s + 1) * width];
                    assert!(weights.iter().any(|&x| x > 0.));
                    if s < ROOTS || s == END {
                        assert_eq!(t.chance[s], 0);
                        assert_eq!(legal, width);
                        assert!(weights.iter().all(|&x| x > 0.));
                    } else {
                        degrees[legal] = true;
                        gaps += usize::from(mask.windows(2).any(|w| w == [0, 1]));
                    }
                    for (a, &flag) in mask.iter().enumerate() {
                        if flag == 0 {
                            assert_eq!(weights[a], 0.);
                            continue;
                        }
                        if weights[a] == 0. {
                            zeros += 1;
                            assert_eq!(t.chance[s], 0);
                        }
                        let id = t.child[s * width + a] as usize;
                        assert_eq!(id / ROOTS, (layer + 1).min(8));
                    }
                }
                assert!(zeros > 0);
                assert_eq!(gaps > 0, matches!(layout, "holes" | "chance"));
                assert_eq!(degrees[1] && degrees[2], layout != "dense");
                assert!(degrees[width]);
                for band in t.chance[ROOTS..END].as_chunks::<ROOTS>().0 {
                    let n = band.iter().filter(|&&x| x != 0).count();
                    assert_eq!(n, if layout == "chance" { 128 } else { 0 });
                }
                assert!(t.value[END * p..].iter().all(|&v| v == 0.));
                assert!(t.reward[END * width * p..].iter().all(|&v| v == 0.));
                assert!(t.discount.iter().all(|&v| v == 1.));
            }
        }
    }

    #[test]
    fn count_one_tree() {
        assert_eq!(tree_bytes(1, 128, 32, "dense", "T16"), 56_760);
        assert_eq!(tree_bytes(1, 128, 32, "dense", "F16"), 38_184);
    }
}
