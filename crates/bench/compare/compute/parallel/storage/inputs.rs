//! Fixed coordinates for all sampler designs.

use arbolearn::rng::Rng;

pub type Tape = [[u16; 2]; 24];

pub struct Dice {
    stream: Rng,
    pub words: usize,
}

impl Dice {
    pub fn new(key: u64) -> Self {
        Self {
            stream: Rng::new(key),
            words: 0,
        }
    }

    fn word(&mut self) -> u64 {
        self.words += 1;
        self.stream.next_u64()
    }

    pub fn shuffle<T>(&mut self, row: &mut [T]) {
        for i in (1..row.len()).rev() {
            let n = (i + 1) as u64;
            loop {
                let z = self.word();
                if z >= n.wrapping_neg() % n {
                    row.swap(i, (z % n) as usize);
                    break;
                }
            }
        }
    }

    pub fn tape(&mut self) -> Tape {
        std::array::from_fn(|_| std::array::from_fn(|_| (self.word() >> 48) as u16))
    }

    fn latin(&mut self, width: usize, orthogonal: bool) -> Vec<Tape> {
        let mut rows = vec![[[0; 2]; 24]; width];
        let mut masks = Vec::new();
        for coord in 0..48 {
            let mut strata: Vec<_> = (0..width).collect();
            if orthogonal {
                if masks.is_empty() {
                    masks.extend(1..width);
                    self.shuffle(&mut masks);
                }
                let mask = masks.pop().unwrap();
                let shift = (self.word() >> 63) as u32;
                let (low, high) = strata.split_at_mut(width / 2);
                self.shuffle(low);
                self.shuffle(high);
                let mut iters = [low.iter(), high.iter()];
                strata = (0..width)
                    .map(|r| {
                        let side = (r & mask).count_ones() ^ shift;
                        *iters[(side & 1) as usize].next().unwrap()
                    })
                    .collect();
            } else {
                self.shuffle(&mut strata);
            }
            let size = 65536 / width;
            for (row, k) in rows.iter_mut().zip(strata) {
                let jitter = ((self.word() >> 48) as usize) & (size - 1);
                row[coord / 2][coord % 2] = (k * size + jitter) as u16;
            }
        }
        rows
    }
}

pub fn streams(key: u64) -> ([Dice; 8], u64) {
    let mut rng = Rng::new(key);
    (
        std::array::from_fn(|_| Dice::new(rng.next_u64())),
        rng.next_u64(),
    )
}

pub fn design(name: &str, dice: &mut [Dice; 8], width: usize) -> Vec<[Tape; 8]> {
    assert!(matches!(width, 8 | 32));
    if matches!(name, "Latin" | "Array") {
        return dice[0]
            .latin(width, name == "Array")
            .into_iter()
            .map(|t| [t; 8])
            .collect();
    }
    let n = if matches!(name, "Separate" | "Pairs") {
        width / 2
    } else {
        width
    };
    let mut rows = Vec::with_capacity(width);
    for _ in 0..n {
        rows.push(match name {
            "Independent" | "XDD" | "Separate" => std::array::from_fn(|i| dice[i].tape()),
            "Shared" | "Pairs" => [dice[0].tape(); 8],
            _ => panic!("unknown design"),
        });
    }
    if n < width {
        for i in 0..n {
            rows.push(rows[i].map(|t| t.map(|pair| pair.map(|x| !x))));
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strata_and_pairs() {
        for width in [8, 32] {
            for name in ["Array", "Latin"] {
                let rows = design(name, &mut streams(12).0, width);
                for col in 0..48 {
                    let get = |r: usize, k: usize| rows[r][0][k / 2][k % 2] as usize;
                    let mut indices: Vec<_> =
                        (0..width).map(|r| get(r, col) * width / 65536).collect();
                    indices.sort();
                    assert!(indices.into_iter().eq(0..width));
                    if name == "Array" {
                        let start = col / (width - 1) * (width - 1);
                        for other in start..col {
                            let mut counts = [0; 4];
                            for r in 0..width {
                                counts[2 * (get(r, col) >> 15) + (get(r, other) >> 15)] += 1;
                            }
                            assert_eq!(counts, [width / 4; 4]);
                        }
                    }
                }
            }
            let base = design("Independent", &mut streams(2).0, width);
            for name in ["Pairs", "Separate"] {
                let rows = design(name, &mut streams(2).0, width);
                for j in 0..width / 2 {
                    for a in 0..8 {
                        let key = if name == "Pairs" { 0 } else { a };
                        assert_eq!(rows[j][a], base[j][key]);
                        assert_eq!(rows[j + width / 2][a], rows[j][a].map(|x| x.map(|t| !t)));
                    }
                }
            }
        }
    }
}
