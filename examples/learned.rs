//! Order one or two items before demand is known. Fit a distribution to past orders and plan with recurrent inference.

use arbolearn::game::GeneralSum;
use arbolearn::model::{self, Evaluator, Input, ModelSearch, Prediction, Transition};
use arbolearn::search::{Config, Error, Noise, Spec};

type Profit = GeneralSum<1>;

#[derive(Clone, Copy, Debug)]
enum State {
    Ordering,
    Stocked(u8),
}

struct Forecast {
    demand: Vec<(u8, f64)>,
}

impl Forecast {
    fn fit(history: &[u8]) -> Self {
        let mut demand = Vec::new();
        for units in 0..=2 {
            let count = history.iter().filter(|&&n| n.min(2) == units).count();
            if count > 0 {
                demand.push((units, count as f64));
            }
        }
        Self { demand }
    }
}

impl Evaluator<State, u8, Profit> for Forecast {
    fn evaluate(
        &mut self,
        batch: &[&Input<State, u8>],
        out: &mut Vec<Transition<State, u8, Profit>>,
    ) {
        for input in batch {
            let (reward, child) = match input.parent {
                State::Ordering => {
                    let order = input.action;
                    let afterstate = Prediction::Chance {
                        handle: State::Stocked(order),
                        value: GeneralSum([0.0]),
                        outcomes: self.demand.clone(),
                    };
                    (-f64::from(order), afterstate)
                }
                State::Stocked(stock) => {
                    let sold = stock.min(input.action);
                    (
                        2.0 * f64::from(sold),
                        Prediction::Terminal(GeneralSum([0.0])),
                    )
                }
            };
            out.push(Transition {
                reward: GeneralSum([reward]),
                discount: 1.0,
                child,
            });
        }
    }
}

fn plan(history: &[u8]) -> Result<Option<u8>, Error> {
    let mut model = Forecast::fit(history);
    let initial = Prediction::Decision {
        handle: State::Ordering,
        player: 0,
        value: GeneralSum([0.0]),
        actions: vec![1, 2],
        priors: vec![1.0, 1.0],
    };
    let mut search = ModelSearch::new(&initial, Config::default())?;
    search.begin(Spec {
        noise: Noise::Zero,
        ..Spec::halving(128)
    })?;
    model::single(&mut search, &mut model, 4, || false)?;
    Ok(search.outcome().played_action())
}

fn main() -> Result<(), Error> {
    for history in [[1, 1, 1, 2], [1, 2, 2, 2]] {
        if let Some(order) = plan(&history)? {
            println!("Past demand {history:?}, order {order}.");
        }
    }
    Ok(())
}

#[test]
fn a_second_item_pays_when_it_usually_sells() -> Result<(), Error> {
    assert_eq!(plan(&[1, 1, 1, 2])?, Some(1));
    assert_eq!(plan(&[1, 2, 2, 2])?, Some(2));
    Ok(())
}
