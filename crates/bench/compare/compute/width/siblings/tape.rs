//! One fresh, sequential search per decision. Only its first child at each root action uses the tape.

use arbolearn::rng::Rng;
use std::cell::{Cell, RefCell};

type Traces = [Option<(i32, u64)>; 64];

thread_local! {
    static SOURCE: Cell<u64> = const {Cell::new(0)};
    static ORIGIN: Cell<(u64,u8)> = const {Cell::new((0,0))};
    static TRACES: RefCell<Traces> = const {RefCell::new([None;64])};
    static MASKS: Cell<(u64,u64)> = const {Cell::new((0,0))};
    static MODE: Cell<Option<bool>> = const {Cell::new(None)};
}

pub fn source(seed: u64) {
    SOURCE.set(seed);
}

pub fn begin(name: &str) -> (&str, bool) {
    let limited = name.starts_with('c');
    let name = name.strip_prefix('c').unwrap_or(name);
    let balanced = name.starts_with('B');
    arbolearn::redraw::balance(balanced);
    let name = name.strip_prefix('B').unwrap_or(name);
    let (mode, base) = if let Some(m) = name.strip_prefix('S') {
        (Some(true), m)
    } else if let Some(m) = name.strip_prefix('I') {
        (Some(false), m)
    } else {
        (None, name)
    };
    MODE.set(mode);
    origin(0, 0);
    TRACES.with_borrow_mut(|x| x.fill(None));
    MASKS.set((0, 0));
    (if base == "F" { "Z" } else { base }, limited)
}

pub fn origin(mask: u64, player: u8) {
    ORIGIN.set((mask, player));
}

pub fn actor() -> usize {
    usize::from(ORIGIN.get().1)
}

pub fn first(mask: u64) -> Option<u8> {
    let added = mask ^ ORIGIN.get().0;
    (MODE.get().is_some() && added.is_power_of_two()).then(|| added.trailing_zeros() as u8)
}

pub fn stream(edge: u8, copy: u64) -> Rng {
    assert!(copy < 4);
    let tag = if MODE.get().unwrap() {
        0
    } else {
        u64::from(edge) + 1
    };
    Rng::new(SOURCE.get() ^ copy ^ (4 * tag))
}

pub fn save(child: Option<u8>, score: i32, steps: u64) {
    if let Some(a) = child {
        TRACES.with_borrow_mut(|t| assert!(t[usize::from(a)].replace((score, steps)).is_none()));
    }
}

pub fn counts(edge: u8, n: u64) {
    let (a, b) = MASKS.get();
    MASKS.set((
        a | (u64::from(n >= 2) << edge),
        b | (u64::from(n >= 3) << edge),
    ));
}

pub fn report() -> String {
    let (a, b) = MASKS.get();
    let mut text = format!("{a}:{b}");
    TRACES.with_borrow(|t| {
        for (i, x) in t.iter().enumerate() {
            if let Some((q, k)) = x {
                use std::fmt::Write;
                write!(text, ",{i}:{q}:{k}").unwrap();
            }
        }
    });
    text
}

// Restrict a random permutation to the remaining edge IDs.
pub fn ordered(edge: u8, copy: u64, occupied: u32, rest: &mut Vec<u8>) {
    let mut ids = std::array::from_fn::<_, 24, _>(|i| i as u8);
    stream(edge, copy).shuffle(&mut ids);
    rest.clear();
    rest.extend(ids.into_iter().filter(|a| occupied & (1 << a) == 0));
}

// Each step draws a fresh permutation, ignoring unavailable jobs.
pub fn pair(rng: &mut Rng, left: u16) -> (u8, Option<u8>) {
    let mut ids = std::array::from_fn::<_, 12, _>(|i| i as u8);
    rng.shuffle(&mut ids);
    let mut available = ids.into_iter().filter(|a| left & (1 << a) != 0);
    (available.next().unwrap(), available.next())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Unit;
    #[test]
    fn expose_only_first_children() {
        source(97);
        origin(0, 0);
        begin("IM16");
        origin(16, 1);
        assert_eq!(first(16), None);
        assert_eq!(first(24), Some(3));
        assert_eq!(first(25), None);
        assert_ne!(stream(2, 1).next_u64(), stream(4, 1).next_u64());
        begin("cBSM16");
        assert_eq!(stream(2, 1).next_u64(), stream(4, 1).next_u64());
        assert_ne!(stream(2, 1).next_u64(), stream(2, 2).next_u64());
        begin("M16");
        assert_eq!(first(8), None);
    }
    #[test]
    fn two_visits_per_edge_make_the_short_balanced_choices_coincide() {
        source(17);
        let task = Unit::new("D", 77);
        for prefix in ["BI", "BS"] {
            let mut traces = vec![];
            for backup in ["T16", "W16", "M16"] {
                let (play, _) = task.decide(57, true, true, 32, &format!("{prefix}{backup}"));
                assert_eq!((play.visits, play.peak), (32, 2));
                assert_eq!(play.admitted, play.tried);
                assert_eq!(MASKS.get(), (play.tried, 0));
                traces.push((play, report()));
            }
            assert!(traces.windows(2).all(|pair| pair[0] == pair[1]));
        }
    }
    #[test]
    fn cap_and_direct_work() {
        for name in ["G", "D", "J"] {
            let unit = Unit::new(name, 77);
            let p = unit.decide(32, true, true, 128, "cSM16").0;
            assert!(p.rows <= 65 && p.visits <= 128);
            assert!(p.rows == 65 || p.visits == 128 || crate::monitor::reason(p) == "proof");
            if name == "J" {
                let f = unit.decide(32, true, true, 128, "F").0;
                assert_eq!((f.moves, f.rows, f.visits), (144, 1, 0));
            }
        }
    }
}
