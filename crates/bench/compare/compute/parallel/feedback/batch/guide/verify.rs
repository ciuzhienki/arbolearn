//! Run with rustc --edition=2024 -O -Coverflow-checks=yes --test verify.rs.

mod guide;
use guide::{Bands, Guide};

#[test]
fn enumerate_integer_prefixes() {
    for size in 0..=7 {
        for code in 0..5usize.pow(size) {
            let mut sum = 0;
            let ends: Vec<u128> = (0..size)
                .map(|k| {
                    sum += (code / 5usize.pow(k) % 5) as u128;
                    sum
                })
                .collect();
            let table = Guide::new(&ends);
            let bands = Bands::new(&ends);
            assert!(table.bytes() <= (2 * ends.len().max(1) + 7) * size_of::<usize>());
            assert!(bands.bytes() >= size_of::<Bands>());
            let mut uniform = 0u128;
            let mut conditional = 0u128;
            for r in 0..sum {
                let i = ends.iter().position(|&v| v > r).unwrap();
                assert_eq!(table.select(&ends, r), i);
                assert_eq!(bands.select(&ends, r), i);
                uniform += (i - table.lower(r)) as u128;
                conditional += (i - bands.lower(r)) as u128;
                // Every prefix, even one ending partway through a cell.
                assert!(conditional < 2 * (r + 1));
            }
            assert!(sum == 0 || uniform < 2 * sum);
        }
    }
}

#[test]
fn all_word_lengths_and_plateaus() {
    for b in 0..128 {
        let m = 1u128 << b;
        for total in [m - 1, m, m + 1, m | (m - 1)] {
            let mut ends = vec![0; 35];
            ends.extend((0..7).map(|j| (total / 7) * j));
            ends.extend([total / 2, total.saturating_sub(1), total, total]);
            ends.sort_unstable();
            let table = Guide::new(&ends);
            let bands = Bands::new(&ends);
            let tests = ends.iter().copied().chain((0..128).map(|i| 1u128 << i));
            for e in tests {
                for r in [e.saturating_sub(1), e, e.saturating_add(1)] {
                    if r < total {
                        let i = ends.iter().position(|&v| v > r).unwrap();
                        assert_eq!(table.select(&ends, r), i);
                        assert_eq!(bands.select(&ends, r), i);
                    }
                }
            }
        }
    }
}

#[test]
fn an_early_prefix_can_defeat_the_flat_table_when_conditioning_on_a_hit() {
    let n = 4096u128;
    let mut ends: Vec<_> = (1..=n).collect();
    ends.push(u128::MAX);
    let table = Guide::new(&ends);
    let bands = Bands::new(&ends);
    for r in 0..n {
        assert_eq!(table.lower(r), 0);
        assert_eq!(table.select(&ends, r), r as usize);
        assert_eq!(bands.lower(r), r as usize);
    }
}
