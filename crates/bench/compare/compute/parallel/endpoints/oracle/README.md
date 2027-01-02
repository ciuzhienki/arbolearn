# Exact Checks for First and Last Tickets

Let `P = sum(p)`, `U = PH`, and `0 < L < H`. Each ticket has total mass `U`. Label `i` ends the list with mass `B_i = p_i L`. Its other tickets have mass `F_i = p_i (H − L)`, split between acceptance `A_i = p_i (m_i − L)` and rejection `R_i = F_i − A_i`. A terminal ticket always accepts. Record the first success and continue generating tickets until the terminal. Repeating after a rejection gives winner probabilities proportional to `B_i + A_i = p_i m_i`.

## Generating the Endpoints

Keep each label's first and last positions, with one copy for a singleton. This preserves the terminal, the paid set and the order of discovery in either direction, including across concatenated lists. The retained word has at most twice as many positions as paid labels. It does not determine the length or random stream of the original list.

Write `F(S)` for total nonterminal mass on set `S`. After discovering labels `S`, skip their nonterminal repeats. The next discovery has mass `F_i` for each unseen label. Any terminal label has mass `B_i`. Divide by `D = U − F(S)`. Given this next event, each possible skipped word has probability `(D/U) product(F_i/U)` over its letters. The gaps are conditionally independent. Reversal leaves this law unchanged.

Start at the terminal and read each gap backwards. Let `C` contain the labels in `S` already seen on the right. Skip repeats in `C`. The gap ends with probability `D / (U − F(C))`. Each remaining label in `S` contributes its last occurrence with probability `F_i / (U − F(C))`. Update the right side on every such discovery and when crossing the left endpoint of the gap.

## Recovering the Winner

Given the retained word, an omitted ticket can occur in a gap exactly when its label appears on both sides. Any sequence of those labels preserves the word. Summing that geometric series gives a factor `U / (U − F(C))` per gap in the word probability. To find the winner, sum only rejected prefixes. The first success in the gap belongs to label `i` with probability `A_i / (U − R(C))`. The gap has no success with probability `(U − F(C)) / (U − R(C))`. Then test the next retained ticket normally.

For equal priors, bounds `[1,3]` and multipliers `(2,1)`, the retained word `001` has mass `1/36`. Its conditional probability of winner zero is `4/5`. Simply deleting the interior tickets gives `3/4` here and changes the overall probability from `2/3` to `21/32`.

## Independent Check

The [reference](skeletons.py) follows each original ticket, tracking the retained prefix and any winner. A new label or a second copy increases the length. A later copy moves the old last position to the end. If that move crosses a discovery, the latest discovery shifts left. Thus cycles only permute the suffix after the last discovery. Solve the visit equations within each such block, first for paths without a winner, then for each fixed winner. Positive terminal mass makes each internal transition matrix a contraction in total mass. This includes arbitrarily long lists.

Run `python3 -BS -m unittest discover -s crates/bench/compare/compute/parallel/endpoints/oracle` from the project root. The [tests](test_skeletons.py) compare the joint masses for every retained word and winner on menus of up to three labels.
