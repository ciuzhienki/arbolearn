//! The same visible positions, one-step history and full sensors in each control study.

pub(super) type Features = [f64; 4];

#[derive(Clone, Copy)]
pub(super) struct Frame {
    pub(super) position: [f64; 2],
    pub(super) delta: [f64; 2],
    pub(super) velocity: [f64; 2],
}

pub(super) fn pole(last: &mut Option<[f64; 2]>, state: [f32; 4]) -> Frame {
    let [x, v, angle, omega] = state.map(f64::from);
    let position = [x, angle];
    let [old_x, old_angle] = last.replace(position).unwrap_or(position);
    Frame {
        position,
        delta: [x - old_x, angle - old_angle],
        velocity: [v, omega],
    }
}

pub(super) fn pendulum(last: &mut Option<[f64; 2]>, state: [f32; 3]) -> Frame {
    let [x, y, omega] = state.map(f64::from);
    let position = [x, y];
    let [u, v] = last.replace(position).unwrap_or(position);
    let angle = (y * u - x * v).atan2(x * u + y * v);
    Frame {
        position,
        delta: [angle, 0.],
        velocity: [omega, 0.],
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum View {
    Position,
    History,
    Full,
}

impl View {
    pub(super) fn project(self, frame: Frame) -> Features {
        let [x, y] = frame.position;
        let [u, v] = match self {
            Self::Position => [0.; 2],
            Self::History => frame.delta,
            Self::Full => frame.velocity,
        };
        [x, y, u, v]
    }
}
