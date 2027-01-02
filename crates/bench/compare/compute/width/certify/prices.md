# What If Each Answer Costs Extra?

This [post hoc calculation](test_prices.py) uses the eight-request totals in [the development table](../../../../measurements/samples.md) (`screen.tsv`). Each fixed method costs `work + c × calls`. At each nonnegative price c, take the lowest of these lines. Use one column of work consistently. The table gives the cheapest method before and after each crossing. Both tie at equality. Prices are rounded to two decimal places.

| Task | Eligible Methods | Before | After | Candidate Price | Price with Checks |
| --- | --- | --- | --- | ---: | ---: |
| Jobs | Ordinary and Rival | Ordinary2 | Rival4 | 412 | 1,137.71 |
| Jobs | All certified cuts | Other2 | Other4 | 424.32 | 808.35 |
| Jobs | All exact methods | Other2 | Special | 102.90 | 82.14 |
| Stations | Ordinary and Rival | Rival2 | Rival3 | 2,993.61 | 6,380.77 |
| Stations | All certified cuts | Other2 | Other3 | 1,681.44 | 3,584.43 |
| Stations | All exact methods | Special | Special | No crossing | No crossing |

Candidate counts also tie throughout the first interval for Rival2 in the first and fifth rows. Allowing predictions that matched every development action leaves both all-method results unchanged.

For Jobs with checks, Other4 beats Other2 when `62c > 82,869 − 32,751`. But Special already beats Other2 when `72c > 38,665 − 32,751`. The 808.35 crossing matters only when a paid cut is required or the alternatives have separate charges.

This model adds a fixed external handoff per requested answer. It retains every method's original solve work. Zero handoffs for Full and Special require that both can actually solve locally. If Special also needs s paid answers, Other4 needs `(s − 10)c > 44,204` to beat it alone. Count every route to the service. The study did not measure such counts for a compulsory external service.

As a sensitivity check, charge every recorded exact solver lookup including cache hits and terminals instead. With checks, the exact Jobs winner changes from Other2 to Other4 at 59.88. On Stations the sequence becomes Special, Other2, and Other3 with crossings at 5.77 and 52.24. Admitting the uncertified Predict4 in Jobs replaces the first switch with Other2 to Predict4 at 54.38.

Neither accounting convention gives elapsed time. A common price assumes the same added cost at both depths. With different handoff prices the Jobs cut comparison requires `72c₂ − 10c₄ > 50,118` with checks. The original decision stands.
