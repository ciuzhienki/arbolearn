//! A paired change of the two public guard zones.
//! usage: layout FIRST

include!(env!("LAYOUT_GAME"));

fn zones(target: &Target, partition: usize) -> [usize; 8] {
    array::from_fn(|i| {
        let lane = i / 4;
        let node = FORKS[0][lane ^ target.reverse[0]];
        let second_gate = (i / 2 % 2) ^ target.reverse[node];
        match partition {
            0 => lane,
            1 => lane ^ second_gate,
            2 => second_gate ^ target.reverse[0],
            _ => unreachable!(),
        }
    })
}

fn history(seed: u64, out: &mut impl Write) -> io::Result<()> {
    let mut rng = Rng::new(seed);
    let mut source = world::Lab::new(&mut rng);
    let mut target = Target::new(&mut rng);
    let paths = source.demonstrate(&mut rng, if seed.is_multiple_of(2) { 90 } else { 35 });
    let skills = discover(&paths).full;
    let original = source.probe(0, &mut rng);
    let modal = target.probe(&mut rng, 9);
    let mapping = match_routes(original, modal);
    let mut plan = Plan::new(modal, mapping, skills, &paths);
    let trials: [_; 384] = array::from_fn(|_| Trial {
        cue: draw(&mut rng, 2),
        roll: draw(&mut rng, 100),
        flip: draw(&mut rng, 100) < 9,
    });
    let probes = target.calls;
    for (name, paid) in [("AE", [7, 11]), ("BE", [8, 11])] {
        let game = Game {
            horizon: 48,
            trials: &trials,
            guard: [78; 3],
            paid,
        };
        for partition in 0..3 {
            plan.zone = zones(&target, partition);
            let labels: String = plan
                .zone
                .map(|z| if z == 0 { '0' } else { '1' })
                .into_iter()
                .collect();
            let mut row = format!(
                "{seed}\t{name}\t{}\t{labels}\t{}\t{probes}\t{skills}\t{}",
                partition,
                source.calls,
                u8::from(mapping.is_some())
            );
            for (rule, config) in [(RULES[5], 4), (RULES[1], 3)] {
                let run = game.run(&mut target, &plan, config, rule, [Count::default(); 8]);
                write!(row, "\t{run}").expect("string");
            }
            writeln!(out, "{row}")?;
        }
    }
    assert_eq!(target.calls - probes, 12 * 384 * 3);
    Ok(())
}

fn main() -> io::Result<()> {
    let mut args = env::args().skip(1);
    let Some(first) = args.next().and_then(|s| s.parse::<u64>().ok()) else {
        eprintln!("usage: layout FIRST");
        process::exit(2);
    };
    if args.next().is_some() || first.checked_add(384).is_none() {
        process::exit(2);
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    for seed in first..first + 384 {
        history(seed, &mut out)?;
    }
    out.flush()
}

#[test]
fn swap_whole_gates_under_local_permutations() {
    for seed in 0..64 {
        let mut target = Target::new(&mut Rng::new(seed));
        let pay = [7, 8, 11].map(|endpoint| {
            (0..8)
                .find(|&i| target.route(i, false) == endpoint)
                .unwrap()
        });
        for partition in 0..3 {
            let z = zones(&target, partition);
            let [a, b, e] = pay.map(|i| z[i]);
            assert_eq!(z.iter().sum::<usize>(), 4);
            assert_eq!(a == b, partition == 2);
            assert_eq!(a == e, partition == 1);
            assert_eq!(b == e, partition == 0);
            for i in 0..8 {
                assert_eq!(z[i], z[i ^ 1]);
            }
        }
    }
}
