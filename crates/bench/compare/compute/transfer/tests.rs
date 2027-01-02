//! Checks for the anonymous graph, evidence, and costs.

use super::*;
use policy::{Forecast, Player, match_routes, menus};
use world::{Lab, Trial};

#[test]
fn labels_move_at_every_depth() {
    for seed in 0..32 {
        let mut rng = Rng::new(seed);
        let mut source = Lab::new(&mut rng);
        let mut target = Lab::new(&mut rng);
        let a = source.probe(0, &mut rng);
        let b = target.probe(0, &mut rng);
        let map = match_routes(a, b).unwrap();
        assert_eq!(source.calls + target.calls, 196);
        assert_eq!(source.correct(&target, map), 8);
        for (i, mapped) in map.into_iter().enumerate() {
            assert_eq!(match_routes(b, a).unwrap()[mapped], i);
        }
    }
    let graph = [0, 2, 2, 3, 1, 2, 3, 4];
    let mut broken = graph;
    broken[0] = broken[1];
    assert_eq!(match_routes(graph, broken), None);
    assert_eq!(match_routes([0; 8], [0; 8]), None);
}

#[test]
fn missed_deliveries_are_censored() {
    let mut cue = Forecast::default();
    assert_eq!(cue.predict(0), 0.5);
    cue.observe(true);
    assert!((cue.predict(0) - 2. / 3.).abs() < 1e-14);
    cue.observe(false);
    assert_eq!(cue.predict(1), 1. / 3.);
    assert_eq!(cue.predict(4), 0.5);
    assert!((cue.predict(0) - 4. / 9.).abs() < 1e-14);
    let mut player = Player::default();
    player.update(0, 4, -2);
    assert_eq!(player.forecast.predict(1), 0.5);
    for (cue, plan, reward, aligned) in [
        (0, 4, 2, true),
        (0, 0, -1, true),
        (1, 4, 2, false),
        (1, 0, -1, false),
    ] {
        let mut player = Player::default();
        player.update(cue, plan, reward);
        assert_eq!(player.forecast.predict(1) > 0.5, aligned);
    }
}

#[test]
fn empty_skills_and_failed_alignment_fall_back() {
    let mut rng = Rng::new(27);
    let mut lab = Lab::new(&mut rng);
    let mut paths = lab.demonstrate(&mut rng, 90);
    assert_eq!(lab.calls, 72);
    let target = lab.probe(0, &mut rng);
    let skills = policy::discover(&paths);
    assert_ne!(skills.full, 0);
    let options = menus(&paths, skills, target, None);
    assert_ne!(options[2], options[0]);
    assert!(options[3..].iter().all(|menu| menu == &options[0]));
    for path in &mut paths {
        path.gain = -1.;
    }
    let empty = policy::discover(&paths);
    assert_eq!(empty.full | empty.positive | empty.first, 0);
    let options = menus(&paths, empty, target, Some(std::array::from_fn(|i| i)));
    assert_eq!(options[0], options[7]);
}

#[test]
fn guard_and_drift_stay_inside_the_environment() {
    let mut rng = Rng::new(42);
    let mut game = Lab::new(&mut rng);
    let tape = Trial::draw(48, &mut rng);
    let law = world::BLIND[1];
    let mut score = [-2; 8];
    for (plan, reward) in score.iter_mut().enumerate() {
        *reward = game.play(plan, tape[0], law);
    }
    assert_eq!(game.calls, 24);
    score.sort();
    assert_eq!(score, [-2, -2, -2, -2, -2, -2, -1, 2]);
}

#[test]
fn equal_priors_only_prefer_a_skill_on_a_tie() {
    let terminals = [0, 2, 2, 3, 1, 2, 3, 4];
    let map = Some(std::array::from_fn(|i| i));
    let library = policy::Library {
        first: 16,
        full: 16,
        positive: 16,
    };
    let choices = menus(&[], library, terminals, map);
    let mut neutral = Player::new(choices[6]);
    let mut optimistic = Player::new(choices[7]);
    for player in [&mut neutral, &mut optimistic] {
        assert_eq!(player.choose(0, 4, 0.), 4);
        player.update(0, 4, -2);
    }
    assert_eq!(neutral.choose(0, 4, 0.), 0);
    assert_eq!(optimistic.choose(0, 4, 0.), 4);
    let mut pooled = Player::new(choices[1]);
    pooled.update(0, 0, -2);
    pooled.update(0, 1, -2);
    assert_eq!(pooled.choose(0, 1, 0.), 3);
}
