//! Target replacement is separate from the online model, Adam, and inference.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clock {
    H7,
    H14,
    H28,
    Fresh,
    Middle,
    Smooth,
    Ends,
}

pub const ORDER: [Clock; 7] = [
    Clock::H7,
    Clock::H14,
    Clock::H28,
    Clock::Fresh,
    Clock::Middle,
    Clock::Smooth,
    Clock::Ends,
];

#[derive(Clone, PartialEq, Debug)]
pub struct History {
    clock: Clock,
    midpoint: Vec<f32>,
    sum: Vec<f64>,
    pub copies: usize,
}

impl History {
    pub fn new(clock: Clock) -> Self {
        Self {
            clock,
            midpoint: Vec::new(),
            sum: Vec::new(),
            copies: 0,
        }
    }

    pub fn after(&mut self, t: usize, online: &[f32], target: &mut [f32]) {
        use Clock::*;
        assert!(t > 0 && online.len() == target.len());
        let copy = match self.clock {
            H7 => t.is_multiple_of(7),
            H14 => t.is_multiple_of(14),
            H28 => t.is_multiple_of(28),
            _ => t >= 28 && t.is_multiple_of(14),
        };
        if !copy {
            if t == 14 && matches!(self.clock, Smooth | Ends) {
                self.sum.extend(online.iter().copied().map(f64::from));
            }
            if t >= 21 && t % 14 == 7 {
                match self.clock {
                    Middle => {
                        self.midpoint.clear();
                        self.midpoint.extend_from_slice(online);
                    }
                    Smooth => {
                        assert_eq!(self.sum.len(), online.len());
                        for (sum, &w) in self.sum.iter_mut().zip(online) {
                            *sum += f64::from(w);
                        }
                    }
                    _ => {}
                }
            }
            return;
        }
        match self.clock {
            Middle => target.copy_from_slice(&self.midpoint),
            Smooth | Ends => {
                let n = if self.clock == Smooth { 3. } else { 2. };
                assert_eq!(self.sum.len(), online.len());
                for ((sum, &x), w) in self.sum.iter_mut().zip(online).zip(target) {
                    *w = ((*sum + f64::from(x)) / n) as f32;
                    *sum = f64::from(x);
                }
            }
            _ => target.copy_from_slice(online),
        }
        self.copies += 1;
    }
}
