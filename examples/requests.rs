//! Drive a search one request at a time. Simulate a timeout without sleeping.

mod common;

use arbolearn::driver::Uniform;
use arbolearn::search::{Config, Error, Noise, Request, RootPolicy, Search, Spec, Status};
use common::Pile;

fn deliver(search: &mut Search<Pile>, request: &Request<Pile>) -> Result<(), Error> {
    let reply = Uniform::predict(&request.state);
    search.resolve(request.token, reply.as_evaluation())
}

fn run() -> Result<Search<Pile>, Error> {
    let mut search = Search::new(
        Pile {
            stones: 20,
            player: 0,
        },
        Config::default(),
    );
    search.begin(Spec {
        noise: Noise::Zero,
        root: RootPolicy::Interior,
        ..Spec::halving(64)
    })?;

    // The first call requests the root prediction. No visit has been charged.
    let mut requests = Vec::new();
    search.step(2, &mut requests);
    println!(
        "The root needs {} request with {} visits in flight",
        search.pending_requests(),
        search.in_flight()
    );
    let root = requests.pop().ok_or(Error::EvaluationCount)?;
    deliver(&mut search, &root)?;

    // One child times out. Return that visit to the budget, leaving its sibling in flight.
    search.step(2, &mut requests);
    let expired = requests.pop().ok_or(Error::EvaluationCount)?;
    search.cancel_request(expired.token)?;
    search.step(1, &mut requests);
    let before = search.outcome().visits();
    let late = deliver(&mut search, &expired);
    assert_eq!(late, Err(Error::UnknownToken));
    assert_eq!(search.outcome().visits(), before);
    println!(
        "Late response returned {late:?}, {} requests still pending",
        search.pending_requests()
    );

    loop {
        // Pair each result with its own token. The evaluator can reply in any order.
        let replies: Vec<_> = requests
            .drain(..)
            .rev()
            .map(|r| (r.token, Uniform::predict(&r.state)))
            .collect();
        let batch: Vec<_> = replies
            .iter()
            .map(|(token, reply)| (*token, reply.as_evaluation()))
            .collect();
        search.resolve_batch(&batch)?;
        let report = search.step(2, &mut requests);
        if let Status::Finished(reason) = report.status {
            println!(
                "Stopped at {reason:?}, visits {:?}",
                search.outcome().visits()
            );
            return Ok(search);
        }
        // A step can place visits without any requests, for example at terminal nodes.
    }
}

fn main() -> Result<(), Error> {
    let search = run()?;
    println!("Recommended move {:?}", search.outcome().played_action());
    Ok(())
}

#[test]
fn a_late_reply_does_not_use_the_replacement_token() {
    use arbolearn::search::StopReason;
    let search = run().unwrap();
    assert!(search.drained());
    assert_eq!(search.pending_requests(), 0);
    let result = search.outcome();
    let (done, added) = result.visits();
    assert_eq!(done, added);
    assert!(matches!(
        result.stop_reason(),
        Some(StopReason::Solved | StopReason::Budget)
    ));
    assert!((1..=64).contains(&done));
    assert!(matches!(result.played_action(), Some(1 | 2)));
}
