//! What the solver of Yahtzee tracks per state: the expected points alone, or the second moment of the points beside them.

/// Values below this difference count as equal when [`Moments`] compares moves, since sums in another order round differently.
const TIE: f64 = 1e-9;

/// The result of optimal play from a state, as the solver combines it.
pub trait Cell: Copy + Send + Sync {
    /// The result of a finished game.
    const ZERO: Self;
    /// A result worse than any other.
    const WORST: Self;
    /// The result after paying `reward` points first.
    fn after(self, reward: f64) -> Self;
    /// The result of six equally likely results.
    fn mean(six: [Self; 6]) -> Self;
    /// The result of choosing the better of two.
    fn better(self, other: Self) -> Self;
}

impl Cell for f64 {
    const ZERO: Self = 0.0;
    const WORST: Self = Self::NEG_INFINITY;

    fn after(self, reward: f64) -> Self {
        reward + self
    }

    fn mean(six: [Self; 6]) -> Self {
        six.iter().sum::<Self>() / 6.0
    }

    fn better(self, other: Self) -> Self {
        self.max(other)
    }
}

/// The expected points of optimal play and the second moment of its points, the least and the greatest over the choices between moves of equal value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moments {
    pub value: f64,
    low: f64,
    high: f64,
}

impl Moments {
    /// The least and the greatest variance of the points of optimal play.
    pub fn variances(self) -> (f64, f64) {
        let square = self.value * self.value;
        (self.low - square, self.high - square)
    }
}

impl Cell for Moments {
    const ZERO: Self = Self {
        value: 0.0,
        low: 0.0,
        high: 0.0,
    };
    const WORST: Self = Self {
        value: f64::NEG_INFINITY,
        ..Self::ZERO
    };

    fn after(self, reward: f64) -> Self {
        let shift = reward * (2.0 * self.value + reward);
        Self {
            value: self.value + reward,
            low: self.low + shift,
            high: self.high + shift,
        }
    }

    fn mean(six: [Self; 6]) -> Self {
        let mean = |f: fn(&Self) -> f64| six.iter().map(f).sum::<f64>() / 6.0;
        Self {
            value: mean(|m| m.value),
            low: mean(|m| m.low),
            high: mean(|m| m.high),
        }
    }

    fn better(self, other: Self) -> Self {
        if self.value > other.value + TIE {
            self
        } else if other.value > self.value + TIE {
            other
        } else {
            Self {
                value: self.value.max(other.value),
                low: self.low.min(other.low),
                high: self.high.max(other.high),
            }
        }
    }
}
