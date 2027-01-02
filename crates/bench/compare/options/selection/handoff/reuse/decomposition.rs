//! Split J(H-extra) - J(C-extra) at the choice made by masking OK and KO
//! on H's complete rounds. This readout never buys, drops or reruns a draw.
//! Both charged schedules are frozen before the exact returns are computed.

use super::{
    BranchSamples, CAPS, Combined, Cost, Demonstration, Draw, LIMIT, Mdp, Menu, NAMES,
    RangeInclusive, Result, Score, Study, Target, Test, View, distinct, exact, masked_argmax, run,
};

const COMMON: [bool; 5] = [true, true, true, false, false];
const H_FIELDS: [&str; 12] = [
    "h_n",
    "h_spent",
    "h_calls",
    "h_base",
    "h_o",
    "h_k",
    "h_ok",
    "h_ko",
    "h_rank",
    "h_pick",
    "short_rank",
    "short_pick",
];

// Apply the actual tie rule to every place, including equal signed zeros.
fn ranking(gains: &[f64; 5], mut legal: [bool; 5]) -> Result<String> {
    let mut order = Vec::new();
    while legal.contains(&true) {
        let (i, _) = masked_argmax(gains, None, Some(&legal))?;
        order.push(*NAMES.get(i).ok_or("unknown arm")?);
        *legal.get_mut(i).ok_or("unknown rank")? = false;
    }
    let winner = order.first().ok_or("empty ranking")?;
    Ok(format!("{},{winner}", order.join("|")))
}

fn short(c: &[Draw], h: &[Draw]) -> Result<String> {
    // Check only the overlap. Never truncate H to C's length, even if the
    // number of affordable rounds changes order under a different schedule.
    let score = |s: Score| (s.value.to_bits(), s.raw.to_bits(), s.steps, s.decisions);
    for (round, (left, right)) in c.iter().zip(h).enumerate() {
        if left.common.map(score) != right.common.map(score)
            || left
                .gains
                .into_iter()
                .zip(right.gains)
                .take(3)
                .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(format!("different shared trajectories in round {round}").into());
        }
    }
    ranking(&Test::means(h)?, COMMON)
}

fn readout(rows: &[Draw], legal: [bool; 5], cap: usize) -> Result<String> {
    let size = legal.into_iter().filter(|&on| on).count();
    let reserve = if size == 1 { 0 } else { size * LIMIT };
    let mut paid = Cost::default();
    let mut uniform = BranchSamples::new();
    for row in rows {
        // Reconstruct the bill from scratch, including the reservation
        // before each draw. An early exit only funds a later round.
        assert!(reserve > 0 && cap - paid.steps >= reserve);
        assert!((1..=row.paid.steps).contains(&row.paid.decisions));
        assert!((size..=row.separate.steps).contains(&row.separate.decisions));
        assert!((row.paid.steps..=reserve).contains(&row.separate.steps));
        assert!(row.paid.decisions <= row.separate.decisions);
        paid.steps += row.paid.steps;
        paid.decisions += row.paid.decisions;
        let [baseline, ..] = row.common;
        uniform.observe(baseline.value)?;
    }
    assert!(reserve == 0 || cap - paid.steps < reserve);
    let n = rows.len();
    let base = if n == 0 {
        String::new()
    } else {
        uniform.branch(())?.value.to_string()
    };
    // These are paired gains over the U episode in each draw. Missing
    // skills have zero gain and are excluded from the ranking.
    let means = Test::means(rows)?;
    let [u, o, k, ok, ko] = means;
    assert_eq!(u, 0.);
    let extra = if size == 5 {
        format!(",{ok},{ko}")
    } else {
        String::new()
    };
    Ok(format!(
        "{n},{},{},{base},{o},{k}{extra},{}",
        paid.steps,
        paid.decisions,
        ranking(&means, legal)?
    ))
}

pub(in super::super::super) fn trial(
    name: &str,
    block: u64,
    task: &impl Target,
    model: &Mdp,
    project: fn(View) -> View,
    paths: &[Demonstration<usize>],
) -> Result<()> {
    let menu = Menu::fit(paths)?;
    let route = distinct(&menu, paths)?;
    let pair = route
        .as_ref()
        .map(|k| Combined::new(&menu.o, k))
        .transpose()?;
    let c = Test {
        menu: &menu,
        pair: pair.clone(),
        expanded: false,
    };
    let h = Test {
        menu: &menu,
        pair,
        expanded: true,
    };
    let (mut narrow, mut wide) = (Vec::new(), Vec::new());
    let mut reports = Vec::new();
    for cap in CAPS {
        let left = c.charged(task, block, cap, &mut narrow)?;
        let mut row = readout(left, c.legal(), cap)?;
        if h.pair.is_some() {
            assert_eq!(c.legal(), COMMON);
            let right = h.charged(task, block, cap, &mut wide)?;
            let full = readout(right, h.legal(), cap)?;
            let masked = short(left, right)?;
            row.push_str(&format!(",{full},{masked}"));
        } else {
            row.push_str(&",".repeat(H_FIELDS.len()));
        }
        reports.push(format!("{cap},{row}"));
    }
    let fit = exact(&menu, route.as_ref(), model, project)?;
    for row in reports {
        println!("{name},{block},{fit},{row}");
    }
    Ok(())
}

fn panel(blocks: RangeInclusive<u64>) -> Result<()> {
    println!(
        "\ntask,block,o,k,u_j,o_j,k_j,ok_j,ko_j,cap,c_n,c_spent,c_calls,c_base,c_o,c_k,c_rank,c_pick,{}",
        H_FIELDS.join(",")
    );
    run(blocks, Study::Decomposition)
}

#[test]
#[ignore = "independent smoke"]
fn smoke() -> Result<()> {
    panel(1600..=1600)
}

#[test]
#[ignore = "first held-out choice decomposition"]
fn first() -> Result<()> {
    panel(1601..=1664)
}

#[test]
#[ignore = "second held-out choice decomposition"]
fn second() -> Result<()> {
    panel(1665..=1728)
}

#[test]
fn mask_uses_the_entire_wide_sample_in_either_length_order() -> Result<()> {
    let draw = |o, k, ok| Draw {
        paid: Cost::default(),
        separate: Cost::default(),
        common: [0., o, k].map(|value| Score {
            value,
            ..Score::default()
        }),
        gains: [0., o, k, ok, 0.],
    };
    let c = [draw(1., 0., 0.), draw(0., 2., 0.)];
    let h = [draw(1., 0., 3.), draw(0., 2., 3.)];
    let [first, _] = &c;
    let [wide, _] = &h;
    assert_eq!(ranking(&Test::means(&h)?, [true; 5])?, "ok|k|o|u|ko,ok");
    assert_eq!(short(&c, std::slice::from_ref(wide))?, "o|u|k,o");
    assert_eq!(short(std::slice::from_ref(first), &h)?, "k|o|u,k");
    assert_eq!(short(&c, &h)?, ranking(&Test::means(&c)?, COMMON)?);
    Ok(())
}

#[test]
fn equal_scores_break_ties_by_slot_but_a_prefix_must_match_bits() -> Result<()> {
    assert_eq!(ranking(&[0., -0., 0., 0., 0.], [true; 5])?, "u|o|k|ok|ko,u");
    let draw = |raw| Draw {
        paid: Cost::default(),
        separate: Cost::default(),
        common: [Score {
            raw,
            ..Score::default()
        }; 3],
        gains: [0.; 5],
    };
    assert!(short(&[draw(0.), draw(0.)], &[draw(0.), draw(-0.)]).is_err());
    assert_eq!(
        readout(&[], [true, false, false, false, false], LIMIT)?,
        "0,0,0,,0,0,u,u"
    );
    Ok(())
}

#[test]
fn the_first_round_refund_sets_the_exact_second_round_threshold() -> Result<()> {
    use super::super::super::round_trip;
    use super::Skills;

    let task = round_trip(false)?;
    let fit = |id, steps, end| -> Result<_> {
        let path = Demonstration {
            steps,
            end,
            gain: 1.,
        };
        Ok(Skills::discover(&[path.clone(), path], [id])?)
    };
    let menu = Menu {
        empty: Skills::discover(&[], [])?,
        o: fit(4, vec![(0, 0), (1, 0)], 2)?,
        k: fit(4, vec![(2, 1), (3, 0), (4, 0)], 5)?,
    };
    let route = fit(5, vec![(2, 1), (3, 0), (4, 0)], 5)?;
    let pair = Combined::new(&menu.o, &route)?;
    let mut narrow = Vec::new();
    let mut wide = Vec::new();
    for (expanded, rows, size) in [(false, &mut narrow, 3), (true, &mut wide, 5)] {
        let test = Test {
            menu: &menu,
            pair: Some(pair.clone()),
            expanded,
        };
        let reserve = size * LIMIT;
        let first = test.charged(&task, 97, reserve, rows)?;
        let [draw] = first else {
            return Err("expected a single round".into());
        };
        let threshold = reserve + draw.paid.steps;
        for (cap, n) in [(reserve - 1, 0), (threshold - 1, 1), (threshold, 2)] {
            let prefix = test.charged(&task, 97, cap, rows)?;
            assert_eq!(prefix.len(), n);
            assert!(
                readout(prefix, test.legal(), cap)?.ends_with(&format!(",{}", test.pick(prefix)?))
            );
        }
    }
    assert_eq!(
        short(&narrow, &wide)?,
        ranking(&Test::means(&narrow)?, COMMON)?
    );
    Ok(())
}
