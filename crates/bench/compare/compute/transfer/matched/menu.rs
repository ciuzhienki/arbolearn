//! Choose the registered policies for each phase without running unused variants.
//! usage: matched (develop|validate|blind) FIRST COUNT MENU12 MENU48

// The generated file combines unmodified game and history items from trust.
include!(env!("MATCHED_GAME"));

struct Study {
    blind: bool,
    menus: [Vec<(Rule, usize)>; 2],
}

impl Study {
    fn variants(&self, index: usize) -> Vec<(Rule, usize)> {
        self.menus[index].clone()
    }
}

fn menu(text: &str) -> Option<Vec<(Rule, usize)>> {
    let mut seen = [[false; 9]; 9];
    text.split(',')
        .map(|item| {
            let (name, index) = item.split_once('.')?;
            let position = match name {
                "target" => 0,
                "quarter" => 1,
                "half" => 2,
                "three_quarters" => 3,
                "source" => 4,
                "evidence" => 5,
                "practice" => 8,
                _ => return None,
            };
            let k = index.parse::<usize>().ok()?;
            if k >= 9 || seen[position][k] {
                return None;
            }
            seen[position][k] = true;
            Some((RULES[position], k))
        })
        .collect()
}

fn parse() -> Option<(Study, std::ops::Range<u64>)> {
    let mut args = env::args().skip(1);
    let blind = match args.next()?.as_str() {
        "blind" => true,
        "develop" | "validate" => false,
        _ => return None,
    };
    let first = args.next()?.parse::<u64>().ok()?;
    let count = args.next()?.parse::<u64>().ok()?;
    let menus = [menu(&args.next()?)?, menu(&args.next()?)?];
    if count == 0 || args.next().is_some() {
        return None;
    }
    Some((Study { blind, menus }, first..first.checked_add(count)?))
}

fn main() -> io::Result<()> {
    let Some((study, range)) = parse() else {
        eprintln!("usage: matched (develop|validate|blind) FIRST COUNT MENU12 MENU48");
        process::exit(2);
    };
    let mut output = io::BufWriter::new(io::stdout().lock());
    for seed in range {
        study.history(seed, &mut output)?;
    }
    output.flush()
}

#[test]
fn dispatch_preserves_roles() {
    let items = menu("evidence.8,practice.1,target.0,quarter.3").unwrap();
    assert!(matches!(items[0], (Rule::Evidence, 8)));
    assert!(matches!(items[1], (Rule::Practice, 1)));
    assert!(matches!(items[2], (Rule::Fixed(0.), 0)));
    assert!(matches!(items[3], (Rule::Fixed(0.25), 3)));
    for invalid in ["evidence.9", "quarter.0,quarter.0", "drop.2", ""] {
        assert!(menu(invalid).is_none());
    }
}
