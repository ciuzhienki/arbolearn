// The builder appends these functions to a private copy of the original simulator.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Moments {
    pub yes: u8,
    pub total: [i16; 2],
}

impl Moments {
    pub fn best(self, n: u8) -> u8 {
        if self.yes == 0 || self.yes == n {
            return u8::from(self.yes == n);
        }
        let [a, b] = self.total.map(i32::from);
        u8::from(b * i32::from(n - self.yes) > a * i32::from(self.yes))
    }
}

pub fn moments(h: History, model: Estimate, seed: u64, cost: &mut u32) -> [Moments; 2] {
    let limits = if h.len == 0 { [64, 64] } else { [8, 16] };
    let cfg = Config {
        seed,
        simulations: limits[1],
        joint_range: (-0.125, 1.),
        max_depth: 7,
        ..Config::default()
    };
    let mut session = Session::new_portable(1, cfg).unwrap();
    let steps = Cell::new(0);
    let mut start = 0;
    let result = limits.map(|n| {
        if n != start {
            let used = session
                .rollouts(n - start, |rng| Round {
                    h,
                    model,
                    secret: u8::from(rng.open01() < model.coin),
                    first: h.len,
                    report: None,
                    edge: None,
                    steps: &steps,
                })
                .unwrap();
            assert_eq!(used, n - start);
            start = n;
        }
        assert_eq!(steps.get(), n * u32::from(7 - 2 * h.len));
        let mut values = Moments::default();
        let mut counted = 0;
        for a in session.outcome().unwrap().policy {
            counted += a.visits;
            if a.action == 1 {
                values.yes = a.visits as u8;
            }
            let sum = a.mean * f64::from(a.visits) * f64::from(8 * (4 - h.len));
            let integer = sum.round() as i16;
            assert!((sum - f64::from(integer)).abs() < 1e-8);
            values.total[usize::from(a.action)] = integer;
        }
        assert_eq!(counted, n);
        values
    });
    *cost += steps.get();
    result
}
