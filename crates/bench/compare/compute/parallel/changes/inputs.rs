//! Deterministic complete snapshots. Only the sender knows where a field may change.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Pattern {
    Single,
    Dense,
    Same,
    Cluster,
    Several,
}

pub struct Stream {
    pub input: Vec<u8>,
    key: u64,
    width: usize,
    tick: u64,
}

fn draw(x: u64) -> u64 {
    let x = x.wrapping_add(0x9e3779b97f4a7c15);
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

pub fn generate(key: u64, n: usize, width: usize) -> (Vec<u8>, Vec<u8>, Stream) {
    assert!((2..=super::service::WIDTH).contains(&width));
    assert!((1..=super::service::ORDERS).contains(&n));
    let m = n * width;
    let mut targets = Vec::with_capacity(m);
    let mut weights = Vec::with_capacity(m);
    let mut input = Vec::with_capacity(m);
    for i in 0..m {
        let word = draw(key ^ i as u64);
        targets.push((word & 15) as u8);
        weights.push(1 + ((word >> 8) & 7) as u8);
        input.push(((word >> 16) & 15) as u8);
    }
    (
        targets,
        weights,
        Stream {
            input,
            key,
            width,
            tick: 0,
        },
    )
}

impl Stream {
    pub fn advance(&mut self, pattern: Pattern) {
        self.tick += 1;
        let base = self.key ^ (self.tick << 32);
        let m = self.input.len();
        let width = self.width;
        let n = m / width;
        let mut change = |i: usize| {
            let step = 1 + (draw(base ^ i as u64) % 15) as u8;
            self.input[i] = (self.input[i] + step) & 15;
        };
        match pattern {
            Pattern::Same => {}
            Pattern::Dense => {
                for i in 0..m {
                    change(i);
                }
            }
            Pattern::Single | Pattern::Several => {
                let stride = if pattern == Pattern::Single { width } else { 8 };
                for row in 0..n {
                    for k in (0..width).step_by(stride) {
                        let offset = (draw(base ^ (m + row * width + k) as u64)
                            % (width - k).min(stride) as u64)
                            as usize;
                        change(row * width + k + offset);
                    }
                }
            }
            Pattern::Cluster => {
                let first = draw(base ^ m as u64) as usize % (n + 1 - n.div_ceil(width));
                for k in 0..n {
                    change(first * width + k);
                }
            }
        }
    }
}
