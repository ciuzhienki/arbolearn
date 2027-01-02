"""Insert the same clocks and optional checks into all three application paths."""


def one(src, before, after):
    if src.count(before) != 1:
        raise ValueError((before, src.count(before)))
    return src.replace(before, after)


def prefix(src, anchor, add):
    return one(src, anchor, add + "\n" + anchor)


def suffix(src, anchor, add):
    return one(src, anchor, anchor + "\n" + add)


def generate(work, arm, adapter):
    orig = work / ("new" if arm == "b" else "old")
    dst = work / arm
    (dst / "distill").mkdir(parents=True, exist_ok=True)
    (dst / "distill/audit.rs").write_bytes((orig / "distill/audit.rs").read_bytes())
    code = (orig / "distill.rs").read_text()
    if arm == "r":
        lookup = adapter[
            adapter.index("struct Lookup<'a>") : adapter.index("fn release<T>")
        ]
        lookup = one(lookup, " -> Result<", " -> std::result::Result<")
        code += (
            "\nuse arbolearn::rl::{BatchInput, BatchPolicy};\nuse arbolearn_device::Outcome;\n"
            + lookup
        )
        code = prefix(
            code,
            "    let mut lanes = Vec::new();",
            """    let live: Vec<_> = (0..model.states())
        .filter(|&s| model.legal(s).is_some_and(|a| !a.is_empty())).collect();
    let all: Vec<_> = live.iter().copied().map(Root::new).collect();
    let mut storage = vec![None; 16];
    let outputs = teacher.search(&all, config)?;
    assert_eq!(outputs.len(), live.len());
    for (&state, output) in live.iter().zip(outputs) {
        storage[state] = Some(output);
    }
    drop(all);
    let mut policy = Lookup(&storage);""",
        )
        if code.count("teacher.planner(config)") != 2:
            raise ValueError("lookup selector")
        code = code.replace("&mut teacher.planner(config)", "&mut policy")
        code = one(
            code,
            """    let additional = if missing.is_empty() {
        Vec::new()
    } else {
        teacher.search(&missing, config)?
    };""",
            """    let additional = missing.iter().map(|r| storage[r.state].as_ref().unwrap()).collect::<Vec<_>>();""",
        )
    code = one(
        code, "fn main() -> Result<()> {", "pub(crate) fn main() -> Result<()> {"
    )
    code = prefix(
        code,
        "    let model = FrozenLake::default().model()?;",
        """    let traced = crate::trace_on();
    let mut cost = crate::Cost::start();""",
    )
    code = suffix(
        code,
        "        max_depth: Some(1),\n        ..Default::default()\n    };",
        """    cost.mark("common");
    if traced {assert_eq!(teacher.states(),60);}""",
    )
    code = prefix(code, "    if local {", '    cost.mark("prior");')
    anchor = "        collect_batch("
    code = prefix(code, anchor, '        cost.mark("startup");')
    code = prefix(
        code,
        "    } else {\n        let mut pool = RunnerPool::new(workers(&std::env::current_exe()?)?)?;",
        """        cost.mark("collect");
        if traced {for r in &runners {crate::state(&r.state());}}""",
    )
    code = prefix(code, "        pool.collect(", '        cost.mark("startup");')
    end = next(line for line in code.splitlines() if "pool.collect(" in line)
    code = suffix(
        code,
        end,
        """        cost.mark("collect");
        if traced {
            let finished = pool.into_runners();
            assert_eq!(finished.len(),8);
            for result in finished {crate::state(&result.unwrap().state());}
        }""",
    )
    source = {
        "a": "&row.info",
        "r": "row.info",
        "b": """&labels[roots.iter().position(|r|r.state==row.observation.state).unwrap()]""",
    }[arm]
    anchor = (
        "    }\n\n    // Use one target per state."
        if arm == "b"
        else "    }\n\n    let features = (0..model.states())"
    )
    code = one(
        code,
        anchor,
        """    }
    cost.mark("shutdown");
    if traced {
        assert_eq!(lanes.len(),8);
        for wave in 0..STEPS {
            for (lane, rows) in lanes.iter().enumerate(){
                assert_eq!(rows.len(),STEPS);
                let row=&rows[wave];
                crate::transition(wave,lane,row,@INFO@);
            }
        }
    }

""".replace("@INFO@", source)
        + anchor.split("\n\n", 1)[1],
    )
    code = suffix(code, "    let device = default_device();", '    cost.mark("post");')
    code = prefix(code, "        let observed = fit(", '        cost.mark("filter");')
    code = suffix(
        code,
        "        audit::compare(&model, &reference, &roots, &observed, config)?;",
        '        cost.mark("first_fit_and_audit");',
    )
    code = prefix(
        code,
        "    let fitted = fit(&model, &device, &targets, &roots, &positions)?;",
        """    cost.mark("supplement");
    cost.report();""",
    )
    code = prefix(
        code,
        "    let initial = learner.update_indexed(targets)?;",
        """    let traced = crate::trace_on();
    let mut all = Vec::new();""",
    )
    code = suffix(
        code,
        "    let initial = learner.update_indexed(targets)?;",
        "    if traced {all.push(initial.to_bits());}",
    )
    code = suffix(
        code,
        "        loss = learner.update_indexed(targets)?;",
        "        if traced {all.push(loss.to_bits());}",
    )
    code = suffix(
        code,
        "    let outputs = learner.evaluator().predict_indexed(positions)?;",
        """    if traced {
        crate::fit(targets, &all, &learner.model().export()?.data, &outputs);
    }""",
    )
    (dst / "distill.rs").write_text(code)
