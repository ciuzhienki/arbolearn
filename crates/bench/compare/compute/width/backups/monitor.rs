//! Count evaluator inputs including the initial prediction. One decision per worker.
use crate::Play;
use arbolearn::{
    driver::{self, Evaluated, Evaluator},
    game::Game,
    redraw::Method,
    search::{Error, Outcome, Proof, Search, StopReason},
};
use std::cell::Cell;

thread_local! {
    static HIT: Cell<u64> = const { Cell::new(0) };
    static CAP: Cell<u64> = const { Cell::new(u64::MAX) };
    static STOP: Cell<(&'static str, u64)> = const { Cell::new(("unset", 0)) };
}

pub fn setting(name: &str, delivery: bool) -> (Method, &str) {
    HIT.set(0);
    CAP.set(if matches!(name, "TC" | "MC") {
        if delivery { 32 } else { 64 }
    } else {
        u64::MAX
    });
    STOP.set(if name == "Z" {
        ("direct", 1)
    } else {
        ("unset", 0)
    });
    match name {
        "MC" | "M16" => (Method::Greedy, "T16"),
        "M4" => (Method::Greedy, "T4"),
        "W16" => (Method::Redraw, "T16"),
        "W4" => (Method::Redraw, "T4"),
        "TC" | "A16" => (Method::Mean, "T16"),
        "T16" | "T4" | "U16" | "U4" | "V16" | "V4" | "P16" | "P4" | "Q16" | "Q4" | "R16" | "R4"
        | "G16" | "Z" => (Method::Mean, name),
        _ => panic!("unknown method"),
    }
}

pub fn first_limit() -> u64 {
    HIT.get()
}

pub fn limited() -> bool {
    STOP.get().0 == "rows"
}

pub fn reason(p: Play) -> &'static str {
    let (reason, rows) = STOP.get();
    assert_ne!(reason, "unset");
    assert_eq!(p.rows, rows);
    reason
}

struct Counter<'a, E>(&'a mut E, &'a Cell<u64>);

impl<G: Game, E: Evaluator<G>> Evaluator<G> for Counter<'_, E> {
    fn evaluate(&mut self, batch: &[&G], out: &mut Vec<Evaluated<G::Action, G::Utility>>) {
        assert_eq!(batch.len(), 1);
        self.1.set(self.1.get() + 1);
        self.0.evaluate(batch, out);
    }

    fn take_proof(&mut self, index: usize) -> Option<Proof<G::Action>> {
        self.0.take_proof(index)
    }
}

pub fn single_until<G: Game, E: Evaluator<G>>(
    tree: &mut Search<G>,
    eval: &mut E,
    k: u32,
    mut stop: impl FnMut(Outcome<'_, G>) -> bool,
) -> Result<(), Error> {
    let cap = CAP.replace(u64::MAX);
    let rows = Cell::new(0);
    assert_eq!(k, 1);
    driver::single_until(tree, &mut Counter(eval, &rows), k, |s| {
        if rows.get() >= cap {
            assert_eq!(HIT.replace(s.visits().0), 0);
            true
        } else {
            stop(s)
        }
    })?;
    let outcome = tree.outcome();
    let (visits, new) = outcome.visits();
    assert_eq!(visits, new);
    assert_eq!(tree.in_flight(), 0);
    assert!(rows.get() <= cap);
    assert_eq!(first_limit(), if rows.get() == cap { visits } else { 0 });
    let reason = match outcome.stop_reason() {
        Some(StopReason::Budget) => "budget",
        Some(StopReason::Solved) => "proof",
        None if rows.get() == cap => "rows",
        other => panic!("unexpected stop {other:?}"),
    };
    STOP.set((reason, rows.get()));
    Ok(())
}

pub fn run<G: Game, E: Evaluator<G>>(tree: &mut Search<G>, eval: &mut E, b: u32) -> u64 {
    single_until(tree, eval, 1, |s| s.visits().1 >= u64::from(b)).unwrap();
    assert!(limited() || tree.outcome().visits().0 == u64::from(b));
    STOP.get().1
}
