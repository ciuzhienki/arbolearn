"""Small, reproducible summaries. Input actions and traces stay in the archive."""

import statistics as st
from itertools import product

from analysis import action, ceiling, development, gate, rows
from evidence import FIXED, READS
from world import require

HEAD = {
    "information": "task varied movable baseline ceiling gain enough",
    "pairs": "panel task ref gain se low high wins losses sign_p constant loss_inputs gain_inputs changed better worse tied tied_severe severe bonus worst_raw worst_regret few_changes small_gains small_losses rate tied_rate changed_rate pass",
    "examples": "panel task ref input B prior leaf old new ref_value candidate_value optimal denominator",
    "gates": "panel task union_inputs baseline threshold gain32 gain128 read_ratio extra_ns route_gain time_ratio with_extraction pass",
    "summary": "panel gain se pass",
    "cases": "panel task B prior leaf tied flat missed leader_cap T16 PN fixed Z I A KN KQ special",
    "costs": "panel task B method n regret missed within raw rows transitions rollout probes microseconds path_us path_steps path_probes",
    "lines": "panel B choice optimal immediate frozen retained",
    "mechanism": "panel task B fixed same tree propagation final tree_propagation tree_final propagation_final joint overall common_E mean_differences",
}


class Report:
    def __init__(self):
        self.data = {k: [v.replace(" ", "\t")] for k, v in HEAD.items()}

    def emit(self, table, *values):
        require(len(HEAD[table].split()) == len(values), table)
        self.data[table].append(
            "\t".join(f"{x:.10g}" if isinstance(x, float) else str(x) for x in values)
        )

    def panel(self, data, solver, stage, chosen):
        if stage == "dev":
            for task, stats in development(data)[1].items():
                self.emit("information", task, *stats)
        self.emit("summary", stage, *gate(data, chosen, stage, self.emit))
        for task, b in product("LF", (32, 128)):
            group = rows(data, task, b)
            fixed = chosen[task, b][0]
            self.cross(group, stage, task, b, fixed)
            for p, v in product(range(2), repeat=2):
                subset = [s for s in group if (s.p, s.v) == (p, v)]
                tied = sum(len(s.rows["T16"].leaders) > 1 for s in subset)
                flat = sum(max(s.y.values()) == min(s.y.values()) for s in subset)

                def missed(s):
                    covered = max(s.y[a] for a in s.rows["T16"].scores)
                    return (max(s.y.values()) - covered) / (s.span or 1)

                names = ["T16", "PN", "fixed", "Z", "I", "A", "KN", "KQ", "special"]
                self.emit(
                    "cases",
                    stage,
                    task,
                    b,
                    p,
                    v,
                    tied,
                    flat,
                    st.fmean(map(missed, subset)),
                    st.fmean(map(ceiling, subset)),
                    *[
                        st.fmean(s.regret(action(s, chosen, n)) for s in subset)
                        for n in names
                    ],
                )
            names = [
                *FIXED,
                *READS[1:],
                "Z",
                "I",
                "A",
                *(("B1", "B4") if task == "L" else ("AB",)),
            ]
            for n in names:
                variants = n in READS
                method = "T16" if variants else n
                results = [s.rows[method] for s in group]
                work = list(zip(*(r.work for r in results), strict=True))
                pick = n if variants else "ON"
                acts = [r.actions[pick] for r in results]
                regret = st.fmean(s.regret(a) for s, a in zip(group, acts, strict=True))
                missed = (
                    st.fmean(
                        min(s.regret(a) for a in r.scores)
                        for s, r in zip(group, results, strict=True)
                    )
                    if method in FIXED
                    else None
                )
                raw = st.fmean(
                    max(s.y.values()) - s.y[a] for s, a in zip(group, acts, strict=True)
                )
                if n in ("PN", "KN"):
                    ns = st.fmean(r.more[int(n == "KN")] for r in results) / 1000
                else:
                    ns = "-" if variants else st.fmean(r.ns for r in results) / 1000
                path = (
                    st.fmean(r.more[2] for r in results) / 1000
                    if task == "L" and n == "PN"
                    else "-"
                )
                self.emit(
                    "costs",
                    stage,
                    task,
                    b,
                    n,
                    len(group),
                    regret,
                    missed if missed is not None else "-",
                    regret - missed if missed is not None else "-",
                    raw,
                    *map(sum, work),
                    ns,
                    path,
                    sum(r.more[3] for r in results) if path != "-" else "-",
                    sum(r.more[4] for r in results) if path != "-" else "-",
                )
            if b == 32:
                self.emit(
                    "costs",
                    stage,
                    task,
                    "-",
                    "solver",
                    32,
                    0,
                    "-",
                    "-",
                    0,
                    "-",
                    "-",
                    "-",
                    "-",
                    solver[task] / 32000,
                    "-",
                    "-",
                    "-",
                )
            if task == "L":
                for n in READS + ["A"]:
                    values = []
                    for s in group:
                        a = action(s, chosen, n)
                        x = s.rows["T16"].scores[a]
                        values.append((-s.y[a], -x[6], -x[1], -x[4]))
                    self.emit(
                        "lines", stage, b, n, *map(st.fmean, zip(*values, strict=True))
                    )

    def cross(self, group, stage, task, b, fixed):
        def regret(method, rule):
            return st.fmean(s.regret(s.rows[method].actions[rule]) for s in group)

        base = regret("T16", "ON")
        coefs = {}
        for flag in range(1, 8):
            risk = regret(
                fixed if flag & 1 else "T16",
                ("P" if flag & 2 else "O") + ("Q" if flag & 4 else "N"),
            )
            coefs[flag] = (
                base - risk - sum(x for mask, x in coefs.items() if flag & mask == mask)
            )
        self.emit(
            "mechanism",
            stage,
            task,
            b,
            fixed,
            int(fixed == "T16"),
            *(coefs[i] for i in (1, 2, 4, 3, 5, 6, 7)),
            sum(coefs.values()),
            regret("T16", "EN") - regret(fixed, "EN"),
            sum(s.rows["T16"].action != s.rows["T16"].actions["EN"] for s in group),
        )

    def publish(self, output, check):
        for name, rows_ in self.data.items():
            data = ("\n".join(rows_) + "\n").encode()
            target = output / (name + ".tsv")
            if check:
                require(target.read_bytes() == data, "summary mismatch " + name)
            else:
                with target.open("xb") as f:
                    f.write(data)
