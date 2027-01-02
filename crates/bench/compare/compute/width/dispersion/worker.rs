// Appended to the model search adapter in the temporary tree.
mod monitor;
#[path = "model.rs"]
mod network;
mod ship;
mod world;
use arbolearn::scale;
use method::plan;

#[derive(Default, Clone, Copy)]
pub struct Play {
    pub action: u8,
    pub visits: u64,
    pub rows: u64,
    pub moves: u64,
    pub admitted: u64,
    pub tried: u64,
    pub peak: u64,
}

fn select(code: &str) -> &str {
    scale::select(code.as_bytes()[0]);
    match code {
        "X16" | "C16" | "S16" => "T16",
        "H16" => "M16",
        _ => code,
    }
}

fn examples() {
    for reverse in [false, true] {
        let mut t = Table::new(6, 4);
        let forecast = [0.5, 0.375, -1., -1.];
        let mut truth = forecast;
        if reverse {
            truth.swap(0, 1);
        }
        t.row(0, 0, 0.5, &[(1, 1, 0.), (2, 2, 0.), (1, 3, 0.), (1, 4, 0.)]);
        for i in 0..4 {
            t.row(i + 1, 0, forecast[i], &[(1, 5, truth[i]); 4]);
        }
        t.row(5, 0, 0., &[(1, 5, 0.); 4]);
        for code in ["T16", "X16", "C16"] {
            let out = search(&t, select(code), 4, 71, 0).0;
            assert_eq!(out.counts, [1, 1, 1, 1]);
            assert_eq!(out.action, usize::from(code != "X16"));
            assert_eq!(truth[out.action] == 0.5, reverse == (code != "X16"));
        }
    }
    for (offset, shift) in [(0., 0.), (0.375, 0.), (0., 0.375)] {
        let mut t = Table::new(4, 2);
        t.row(0, 0, 0.5 + offset, &[(1, 1, 0.), (2, 2, 0.)]);
        t.row(1, 0, 0.5 + shift, &[(1, 3, 0.5); 2]);
        t.row(2, 0, 0.375 + shift, &[(1, 3, 0.375); 2]);
        t.row(3, 0, 0., &[(1, 3, 0.); 2]);
        for code in ["T16", "X16", "C16"] {
            let out = search(&t, select(code), 2, 11, 0).0;
            assert_eq!(out.counts, [1, 1]);
            let flip = match code {
                "T16" => offset > 0. || shift > 0.,
                "X16" => shift > 0.,
                _ => false,
            };
            assert_eq!(out.action, usize::from(flip));
        }
    }
    for payoff in [1., 0.] {
        let mut t = Table::new(4, 2);
        t.row(0, 0, 1., &[(1, 1, 0.), (1, 2, 0.)]);
        t.row(1, 0, 1., &[(2, 3, 0.), (1, 3, payoff)]);
        t.row(2, 0, 0.75, &[(1, 3, 0.75); 2]);
        t.row(3, 0, 0., &[(1, 3, 0.); 2]);
        for code in ["T16", "M16", "H16"] {
            let out = search(&t, select(code), 4, 1, 0).0;
            assert_eq!(out.action, usize::from(code != "H16"));
            assert_eq!(out.counts, [2, 2]);
        }
    }
}

fn sample(t: &Table, s: usize) -> impl Iterator<Item = f64> + '_ {
    (0..t.width).map(move |a| {
        let i = s * t.width + a;
        t.data[i] + t.data[t.edges + t.table[i] as usize]
    })
}

fn maps(methods: &[&str], width: usize, j: u32, net: Option<&network::Model>) {
    let seed = 0xd2100000 + width as u32 * 1024 + j;
    let w = world::build(width, seed);
    let mut t = w.table;
    let priors = t.table[t.edges..2 * t.edges].to_vec();
    for v in 0..=1 {
        if v == 1 {
            let n = t.data.len() - t.edges;
            let alt: Vec<f64> = if width == 4 {
                (0..n)
                    .map(|s| {
                        let sign = if t.table[2 * t.edges + s] == 0 {
                            1.
                        } else {
                            -1.
                        };
                        sign * sample(&t, s)
                            .map(|q| q * sign)
                            .fold(f64::NEG_INFINITY, f64::max)
                    })
                    .collect()
            } else if let Some(model) = net {
                let x = network::features(seed);
                (0..n).map(|s| model.value(&x, s)).collect()
            } else {
                return;
            };
            t.data[t.edges..].copy_from_slice(&alt);
        }
        for p in 0..=1 {
            if p == 0 {
                t.table[t.edges..2 * t.edges].fill(1)
            } else {
                t.table[t.edges..2 * t.edges].copy_from_slice(&priors)
            }
            for i in 0..32 {
                let s = (i * 319 + 17 + j as usize * 257) % w.roots;
                let key = 19 + 4 * i as u32 + j;
                let q = &w.q[s * width..(s + 1) * width];
                let label = q
                    .iter()
                    .map(|x| (x * 32.).to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                let head = sample(&t, s)
                    .enumerate()
                    .reduce(|a, b| if a.1 >= b.1 { a } else { b })
                    .unwrap()
                    .0;
                let start = t.edges + s * width;
                let z = (0..width)
                    .min_by_key(|a| std::cmp::Reverse(t.table[start + a]))
                    .unwrap();
                for b in [32, 128] {
                    print!("{width} {j} {i} {p} {v} {b} {label} {z} {head}");
                    for code in methods {
                        let action = search(&t, select(code), b, key, s).0.action;
                        print!(" {action}");
                    }
                    println!();
                }
            }
        }
    }
}

fn main() {
    examples();
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return;
    }
    let map: Vec<_> = args[0].split_whitespace().collect();
    let routes: Vec<_> = args[1].split_whitespace().collect();
    let net = args
        .get(2)
        .map(|path| network::Model::read(std::path::Path::new(path)).unwrap());
    for width in [4, 32] {
        for j in 0..4 {
            maps(&map, width, j, net.as_ref());
        }
    }
    for line in io::stdin().lock().lines() {
        let fields = line
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse::<u64>().unwrap())
            .collect::<Vec<_>>();
        let [i, seed, key] = fields[..] else { panic!() };
        let panel = ship::Panel::new(seed);
        for p in [false, true] {
            for v in [false, true] {
                for b in [32, 128] {
                    print!("R {i} {} {} {b}", u8::from(p), u8::from(v));
                    for code in &routes {
                        let (rule, alias) = monitor::setting(select(code), true);
                        redraw::select(rule);
                        let play = panel.play(key, p, v, b, alias);
                        assert_eq!(play.visits, u64::from(b));
                        print!(" {}:{}:{}", play.action, play.rows, play.moves);
                    }
                    println!();
                }
            }
        }
        assert_eq!(panel.solve(), 8);
        println!("labels {i} {}", panel.describe());
    }
}
