// The build script places this entry point after the model worker.
mod flat;
mod world;

const TREES: [&str; 14] = [
    "T16", "T4", "R16", "R4", "U16", "V16", "P16", "Q16", "W16", "W4", "M16", "M4", "K0.25", "K1",
];

fn check() {
    for width in [4, 32] {
        let world = world::build(width, 7);
        let mut table = world.table;
        let root = world.roots - 1;
        // No transitions lead to layer zero. Duplicating an initial row in
        // slot zero therefore leaves every subsequent edge unchanged.
        let start = root * width;
        table.table.copy_within(start..start + width, 0);
        let prior = table.edges + start;
        table.table.copy_within(prior..prior + width, table.edges);
        table.data.copy_within(start..start + width, 0);
        table.data[table.edges] = table.data[table.edges + root];
        assert!(
            table.table[..table.edges]
                .iter()
                .all(|&s| s as usize >= world.roots)
        );
        for budget in [32, 128] {
            for name in TREES {
                let (a, padded) = search(&table, name, budget, 33, root);
                let (b, padded_b) = search(&table, name, budget, 33, 0);
                assert_eq!(padded, padded_b);
                assert_eq!((a.action, a.depth), (b.action, b.depth));
                assert_eq!(a.counts, b.counts);
                assert_eq!(a.policy, b.policy);
                assert_eq!(a.value.to_bits(), b.value.to_bits());
                if width == 4 && name.ends_with('4') {
                    let alias = format!("{}16", &name[..1]);
                    let (c, padded_c) = search(&table, &alias, budget, 33, root);
                    assert_eq!(padded, padded_c);
                    assert_eq!((a.action, a.depth), (c.action, c.depth));
                    assert_eq!(a.counts, c.counts);
                    assert_eq!(a.policy, c.policy);
                    assert_eq!(a.value.to_bits(), c.value.to_bits());
                }
            }
            for depth in [4, 8] {
                let v = flat::cpu(&table, &[(root as u32, 33), (0, 33)], budget, depth);
                assert_eq!(v[0], v[1]);
            }
        }
    }
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--check") {
        check();
        return;
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let input: Vec<u32> = line
            .split_ascii_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(input.len(), 66);
        let width = input[0] as usize;
        let world = world::build(width, input[1]);
        let table = &world.table;
        writeln!(out, "{line} {} {}", world.dp_edges, world.dp_bytes).unwrap();
        let starts: Vec<_> = input[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|x| (x[0], x[1]))
            .collect();
        for &(root, _) in &starts {
            let s = root as usize;
            assert!(s < world.roots);
            let off = s * width;
            let p = table.edges + off;
            let q: Vec<_> = world.q[off..off + width]
                .iter()
                .map(|x| (x * 32.) as i32)
                .collect();
            writeln!(
                out,
                "{} {} {}",
                join(&q),
                join(&table.table[p..p + width]),
                table.data[table.edges + s] * 32.
            )
            .unwrap();
        }
        let start = Instant::now();
        for budget in [32, 128] {
            for name in TREES {
                if width == 4 && name.ends_with('4') {
                    continue;
                }
                for (i, &(root, key)) in starts.iter().enumerate() {
                    let (o, pad) = search(table, name, budget, key, root as usize);
                    assert!(o.counts[o.action] > 0 && o.value.is_finite());
                    assert!(o.policy.iter().all(|x| x.is_finite()));
                    write!(
                        out,
                        "{name} {budget} {root} {key} {} {} {} {} {}",
                        o.action,
                        o.depth,
                        pad,
                        o.value,
                        join(&o.counts)
                    )
                    .unwrap();
                    if i == 0 && name.starts_with('K') {
                        write!(out, " {}", join(&o.policy)).unwrap();
                    }
                    writeln!(out).unwrap();
                }
            }
            for depth in [4, 8] {
                let v = flat::cpu(table, &starts, budget, depth);
                writeln!(out, "F{depth} {}", join(&v)).unwrap();
            }
        }
        out.flush().unwrap();
        eprintln!(
            "{} {} {} {} {}",
            width,
            input[1],
            world.table_ns,
            world.dp_ns,
            start.elapsed().as_nanos()
        );
    }
}
