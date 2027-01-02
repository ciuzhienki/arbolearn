use super::*;

// A small, reproducible test stream (SplitMix64).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Words(pub(super) u64);

impl RandomBits for Words {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

#[test]
fn index_consumes_only_the_words_needed() {
    let mut tape = [0, 1, u64::MAX, 7].into_iter();
    let mut words = || tape.next().unwrap();
    assert_eq!(index(&mut words, 0), None);
    assert_eq!(index(&mut words, 3), Some(0));
    assert_eq!(index(&mut words, usize::MAX), Some(usize::MAX - 1));
    assert_eq!(index(&mut words, 1), Some(0));
    assert_eq!(tape.next(), None);
}

#[test]
fn wide_ranks_take_high_then_low_and_retry_out_of_range_pairs() {
    let mut tape = [u64::MAX, u64::MAX, 1, 0, 9, 17].into_iter();
    let mut words = || tape.next().unwrap();
    assert_eq!(rank((1 << 64) + 1, &mut words), 1 << 64);
    assert_eq!(rank(u128::MAX, &mut words), (9 << 64) + 17);
    assert_eq!(tape.next(), None);
}
