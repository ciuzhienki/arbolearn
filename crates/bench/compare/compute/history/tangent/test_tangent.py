"""Offline checks of selection, pricing and paired accounting."""

import unittest

import analysis
import checks
import packets
import review
import schedule


def synthetic():
    row = packets.History(1, [1] * 384, [1] * 384)
    q = tuple([0.4, 0.6, 0.2] * 54)
    row.planner = dict.fromkeys(schedule.PLANS, q)
    row.charge = {i: (i, 5, 3) for i in schedule.PLANS}
    row.labels = [[(0.3, 0.5)] * 3] * 30
    row.split = {t: (1, [1.0] * 6) for t in schedule.STOPS}
    for design in schedule.DESIGNS:
        row.init[design] = 0
        fits = row.fits[design] = {}
        for code in range(schedule.LIMIT):
            fit = fits[code] = packets.Fit(1)
            for t in sorted(set(schedule.PLANS) | set(range(6, 769, 6))):
                fit.clocks[t] = (t * 12, t, 0, 0.1, 0)
                for read in "LM":
                    fit.pred[t, read] = q
                    fit.inference[t, read] = (1, 3)
    return row


class Screen(unittest.TestCase):
    def test_seeds_and_selection_labels_have_disjoint_inputs(self):
        seen = schedule.seeds()
        self.assertEqual(len(seen), 4)
        for (panel, task), rows in seen.items():
            self.assertEqual(len(rows), schedule.PANEL[panel])
            if panel == "development":
                x = schedule.command(task, rows, {}, {}).split()
                self.assertTrue(all(str(r[3]).encode() not in x for r in rows))

    def test_each_group_samples_fifteen_different_cells(self):
        for step in [0, 1, 191, 767]:
            order = schedule.permute(42, step)
            self.assertEqual(sorted(order), list(range(90)))
            self.assertEqual(order, schedule.permute(42, step))
            self.assertNotEqual(order, schedule.permute(43, step))

    def test_equal_candidates_use_the_first_last_model(self):
        out = {k: [header.split()] for k, header in review.HEADERS.items()}
        rows = [synthetic()] * 2
        picks, windows = analysis.calibrate("reserve", rows, out, {})
        self.assertEqual(set(picks.values()), {(3, "L")})
        self.assertEqual(windows[96], (84, 96))
        self.assertEqual(windows[768], (708, 768))
        search = analysis.bill(rows)
        self.assertEqual(search, (2 * 16 * (1 + 13 * 768), 2 * 16 * 4, 2 * 16 * 12))
        analysis.screen("reserve", rows, (picks, windows), search, out)
        for table in out.values():
            review.render(table)
        self.assertEqual(out["decision"][-1][2], 3)
        self.assertEqual(out["decision"][-1][-1], 0)

    def test_reused_adam_has_two_distinct_controls(self):
        current = schedule.settings("reserve", schedule.G["reserve"])
        self.assertEqual(current["A"], current["G"])
        self.assertEqual(len({k for k, r in current.values()}), 4)

    def test_the_severe_union_uses_the_whole_history(self):
        early = [-0.025, -0.025] + [0.01] * 22
        self.assertEqual(analysis.pair(early, early)[4], 2)
        self.assertEqual(analysis.pair(early, early)[-1], 1)
        late = early[1:] + early[:1]
        self.assertEqual(analysis.pair(early, late)[4], 3)
        self.assertEqual(analysis.pair(early, late)[-1], 0)

    def test_an_early_drop_can_fail_despite_a_positive_pooled_change(self):
        self.assertEqual(analysis.pair([-0.0021] * 24, [0.1] * 24)[-1], 0)

    def test_new_dynamics_keep_all_starts_out_of_training(self):
        for task in schedule.TASKS:
            base = schedule.truth(task, "inside")
            shift = schedule.truth(task, "shift")
            self.assertEqual(len(base), 24)
            for b, s in zip(base, shift, strict=True):
                self.assertEqual(b[:3], s[:3])
                self.assertGreaterEqual(s[1], 90)
                if s[1] // 3 % 6 < 4:
                    for nom, changed in zip(b[3], s[3], strict=True):
                        self.assertAlmostEqual(0.65 * nom[2] + 0.095, changed[2])

    def test_fixed_target_reuses_the_initial_cache_for_fourteen_steps(self):
        m = checks.model(67, False)
        state = ([], [0.0] * 227, [0.0] * 227)
        frames = [(0.25, 31)] * 90
        ref = None
        for t in range(1, 16):
            checks.step(m, False, [0], frames, state, 7, t)
            if t == 1:
                ref = state[0].copy()
            if t == 14:
                self.assertEqual(state[0], ref)
        self.assertNotEqual(state[0], ref)


if __name__ == "__main__":
    unittest.main()
