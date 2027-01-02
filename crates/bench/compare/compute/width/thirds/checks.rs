use crate::rules::Trial;
use crate::world::World;
use arbolearn::search::RootPolicy;

#[test]
fn adaptive_widths() {
    for (budget, width) in [(64, 16), (512, 73)] {
        assert_eq!(
            RootPolicy::adaptive(budget),
            RootPolicy::from_candidates(width)
        );
    }
}

#[test]
fn first_sweep() {
    let menu = World::new("dense", 93, 464);
    let mut test = Trial::new(&menu, 6);
    let pick = test.play("B3", 6, 0, 0);
    let best = (0..3).max_by_key(|&i| (menu.sample(i, 0), 3 - i)).unwrap();
    assert_eq!(pick, best);
    let ids: Vec<_> = test.trace.iter().map(|p| p.0).collect();
    assert_eq!(ids, [0, 1, 2, best, best, 3]);
}

#[test]
#[should_panic(expected = "unfinished promotion")]
fn rejects_unstudied_cut() {
    Trial::new(&World::new("dense", 0, 0), 4).play("B3", 4, 0, 0);
}

#[test]
fn check_limits() {
    for kind in ["dispatch", "stock", "spike", "dense"] {
        let mut menu = World::new(kind, 15, 2);
        menu.permute(921);
        assert!(menu.truth().iter().all(|&x| x <= menu.denominator));
        for method in [
            "ASH", "Cycle", "B3", "T16", "Drawn", "Resume", "Adaptive", "Matched", "Tuned",
        ] {
            let mut short = Trial::new(&menu, 64);
            let mut long = Trial::new(&menu, 512);
            let first = short.play(method, 64, 413, 32);
            let last = long.play(method, 512, 413, 32);
            assert!(short.visits[first] > 0 && long.visits[last] > 0);
            assert_eq!(short.trace.len(), 64);
            assert_eq!(long.trace.len(), 512);
            for (trial, n) in [(&short, 26), (&long, 140)] {
                assert!(trial.trace.iter().all(|&(_, x)| x <= menu.scale));
                assert_eq!(
                    trial.initial,
                    u32::from(!matches!(method, "ASH" | "Cycle" | "B3"))
                );
                if matches!(method, "B3" | "Matched") {
                    for (i, &v) in trial.visits.iter().enumerate() {
                        assert_eq!(v > 0, i < n);
                    }
                }
            }
            if matches!(method, "ASH" | "Cycle" | "B3" | "Resume") {
                assert_eq!(&long.trace[..64], short.trace);
            }
        }
    }
}

#[test]
fn forced_line_and_draws() {
    let mut output = Vec::new();
    crate::run("spike 0 9 13 5 8 3 16 73 Drawn,T16 K73,Resume", &mut output).unwrap();
    let text = std::str::from_utf8(&output).unwrap();
    assert_eq!(text.lines().count(), 5);
    assert!(text.lines().next().unwrap().starts_with("W spike 0 1 4 "));
}
