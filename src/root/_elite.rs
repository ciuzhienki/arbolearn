//! Select the highest scoring slots, splitting mass at the boundary.

pub(crate) struct Elite {
    pub(crate) cutoff: f64,
    share: f64,
}

impl Elite {
    // At least k scores are finite. Padding may use negative infinity.
    pub(crate) fn select(scores: &[f64], k: usize) -> Self {
        let cutoff = threshold(scores, k);
        let mut above = 0;
        let mut tied = 0;
        for &score in scores {
            above += usize::from(score > cutoff);
            tied += usize::from(score == cutoff);
        }
        Self {
            cutoff,
            share: (k - above) as f64 / tied as f64,
        }
    }

    pub(crate) fn weight(&self, score: f64) -> f64 {
        if score > self.cutoff {
            1.
        } else if score == self.cutoff {
            self.share
        } else {
            0.
        }
    }
}

fn threshold(scores: &[f64], k: usize) -> f64 {
    // A fixed sorting network has no data-dependent branches. Both
    // signs of zero have the same rank when splitting the boundary.
    if scores.len() <= 8 {
        let mut small = [f64::NEG_INFINITY; 8];
        if let Some(dst) = small.get_mut(..scores.len()) {
            dst.copy_from_slice(scores);
            if let Some(&cutoff) = sorted(small).get(k - 1) {
                return cutoff;
            }
        }
    }
    let mut local = [0.; 64];
    let mut wide;
    let sorted = if let Some(work) = local.get_mut(..scores.len()) {
        work.copy_from_slice(scores);
        work
    } else {
        wide = scores.to_vec();
        &mut wide
    };
    *sorted
        .select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a))
        .1
}

// Sort the two halves in descending order. Pairing their opposite
// ends separates the upper four scores from the lower four.
#[inline]
fn sorted([a, b, c, d, e, f, g, h]: [f64; 8]) -> [f64; 8] {
    #[inline]
    fn four(a: f64, b: f64, c: f64, d: f64) -> [f64; 4] {
        let (hi1, lo1) = (a.max(b), a.min(b));
        let (hi2, lo2) = (c.max(d), c.min(d));
        let (x, y) = (hi1.min(hi2), lo1.max(lo2));
        [hi1.max(hi2), x.max(y), x.min(y), lo1.min(lo2)]
    }

    let [a, b, c, d] = four(a, b, c, d);
    let [e, f, g, h] = four(e, f, g, h);
    let [i, j, k, l] = four(a.max(h), b.max(g), c.max(f), d.max(e));
    let [m, n, o, p] = four(a.min(h), b.min(g), c.min(f), d.min(e));
    [i, j, k, l, m, n, o, p]
}

#[test]
fn small_network_splits_ties_and_excludes_padding_for_every_rank() {
    // Exhaust all ternary inputs. Padding exercises heavily masked
    // rows including fewer than eight active actions.
    for mut code in 0..3u32.pow(8) {
        let row: [f64; 8] = std::array::from_fn(|_| {
            let x = match code % 3 {
                0 => f64::NEG_INFINITY,
                1 => -0.,
                _ => 2.,
            };
            code /= 3;
            x
        });
        let mut reference = row;
        reference.sort_by(|a, b| b.total_cmp(a));
        assert_eq!(sorted(row), reference);
        let live = row.iter().filter(|x| x.is_finite()).count();
        for k in 1..=live {
            let elite = Elite::select(&row, k);
            let total = row.iter().map(|&x| elite.weight(x)).sum::<f64>();
            assert!((total - k as f64).abs() < 4e-15);
            assert_eq!(elite.weight(f64::NEG_INFINITY), 0.);
        }
    }
}
