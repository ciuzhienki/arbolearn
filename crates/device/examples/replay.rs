//! Use the same recorded actions for the core evaluator and a batched forest.
use arbolearn::{
    rl::{
        Discrete, Step, Transition,
        returns::{TraceConfig, reanalyze_vtrace},
    },
    root::Rule,
    utility::GeneralSum,
};
use arbolearn_device::{Config, DecisionSteps, Edge, Root, State, Table};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Table::new(&[0, 1].map(|player| {
        State {
            player,
            chance: false,
            value: vec![0., 0.],
            actions: [vec![3., 2.], vec![-1., 6.]]
                .map(|reward| {
                    Some(Edge {
                        prior: 1.,
                        reward,
                        child: 0,
                        discount: 0.,
                    })
                })
                .into(),
        }
    }))?;
    let roots = [0, 1].map(Root::new);
    let config = Config {
        budget: 8,
        max_depth: Some(1),
        ..Default::default()
    };
    let mut forest = model.search_forest(&roots, config, 2)?;
    #[cfg(feature = "cuda")]
    let mut gpu = model.cuda(0).search_forest(&roots, config)?;

    // The reward observed at the end of the episode differs from the model prediction.
    let second = Discrete::new(1, [0, 1]);
    let rows = [
        Transition {
            observation: Discrete::new(0, [0, 1]),
            action: 0,
            info: 0.5,
            next: Step {
                discount: 0.5,
                ..Step::new(second.clone(), GeneralSum([0., 1.]))
            },
        },
        Transition {
            observation: second,
            action: 1,
            info: 0.5,
            next: Step::terminal(Discrete::new(2, []), GeneralSum([4., -2.])),
        },
    ];
    let path = DecisionSteps::from_transitions(
        &rows,
        1,
        |_, row| (row.observation.state, row.action, row.info),
        |_, _| None,
    )?;
    let trace = TraceConfig {
        lambda: 0.5,
        ..Default::default()
    };
    #[cfg(feature = "cuda")]
    let recording = gpu
        .decisions(Rule::Visits, Rule::GREEDY)?
        .record(path.as_steps())?;
    for rule in [Rule::GREEDY, Rule::EpsilonGreedy(1.)] {
        let snapshot = forest.decisions(Rule::Visits, rule)?;
        let mut policy = snapshot.labels().freeze::<GeneralSum<2>>()?;
        let reference = reanalyze_vtrace(&rows, &mut policy, trace, |&mu| mu)?;
        let states: Vec<_> = reference.iter().flat_map(|x| x.target.0).collect();
        let centered: Vec<_> = reference.iter().flat_map(|x| x.advantage.0).collect();
        let TraceConfig { gamma, lambda, .. } = trace;
        assert_eq!(snapshot.returns(path.as_steps(), gamma, lambda, 2)?, states);
        assert_eq!(
            snapshot.advantage_returns(path.as_steps(), gamma, lambda, 2)?,
            centered
        );
        #[cfg(feature = "cuda")]
        {
            let labels = gpu.decisions(Rule::Visits, rule)?;
            assert_eq!(
                recording.read_returns(&labels, gamma, lambda)?.as_slice(),
                states
            );
            assert_eq!(
                recording
                    .read_advantages(&labels, gamma, lambda)?
                    .as_slice(),
                centered
            );
        }
        println!("{rule:?}  targets {states:?}  advantages {centered:?}");
    }
    Ok(())
}
