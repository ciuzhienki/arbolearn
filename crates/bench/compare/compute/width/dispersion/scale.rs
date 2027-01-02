//! Instrument one fresh, bounded, serial search. No resets or shared frontiers.
use crate::alloc::Residuals;
use std::cell::Cell;

thread_local! {
    static MODE: Cell<u8> = const { Cell::new(b'T') };
}

pub fn select(mode: u8) {
    MODE.set(mode);
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Probe {
    mode: u8,
    positive: Residuals,
    groups: Vec<(f64, u64)>,
    squares: f64,
    df: u64,
}

impl Probe {
    pub fn new() -> Self {
        Self {
            mode: MODE.get(),
            ..Self::default()
        }
    }

    pub fn guard(&self) -> bool {
        self.mode == b'H'
    }

    pub fn observe(&mut self, id: u32, q: f64, v: f64, native: &mut Residuals) {
        match self.mode {
            b'X' | b'S' => {
                self.positive
                    .observe(std::f64::consts::SQRT_2 * (q - v).max(0.), 0.);
                if self.mode == b'S' {
                    *native = self.positive;
                    return;
                }
            }
            b'C' => {
                let i = id as usize;
                if self.groups.len() <= i {
                    self.groups.resize(i + 1, (0., 0));
                }
                let (mean, n) = &mut self.groups[i];
                *n += 1;
                let delta = q - *mean;
                *mean += delta / *n as f64;
                if *n > 1 {
                    self.squares += delta * (q - *mean);
                    self.df += 1;
                }
            }
            _ => {}
        }
        native.observe(q, v);
    }

    pub fn root(&self, visits: u64, native: Residuals) -> f64 {
        match self.mode {
            b'X' => self.positive.scale(visits),
            b'C' => {
                let s = (self.squares / self.df.max(1) as f64).sqrt();
                (visits as f64).sqrt() / s.max(1e-8)
            }
            _ => native.scale(visits),
        }
    }
}
