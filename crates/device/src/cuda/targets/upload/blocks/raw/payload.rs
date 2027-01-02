//! Submit a single contiguous transfer per block. The inputs keep their
//! native element widths. Round up the last count and mask words so every
//! start is eight-byte aligned even for odd block lengths.
use super::*;

const WORD: usize = size_of::<f64>();

#[derive(Clone, Copy)]
struct Span<T> {
    start: usize,
    words: usize,
    len: usize,
    element: std::marker::PhantomData<T>,
}

impl<T: CubeElement + bytemuck::Pod> Span<T> {
    fn reserve(end: &mut usize, len: usize) -> Result<Self, Error> {
        let bytes = len.checked_mul(size_of::<T>()).ok_or(Error::Dimensions)?;
        let words = bytes.div_ceil(WORD);
        let start = *end;
        *end = start.checked_add(words).ok_or(Error::Dimensions)?;
        Ok(Self {
            start,
            words,
            len,
            element: std::marker::PhantomData,
        })
    }

    fn writable<'a>(&self, data: &'a mut [f64]) -> Result<&'a mut [T], Error> {
        let cells = data
            .get_mut(self.start..self.start + self.words)
            .ok_or(Error::Dimensions)?;
        let values: &mut [T] =
            bytemuck::try_cast_slice_mut(cells).map_err(|_| Error::Dimensions)?;
        let (out, padding) = values
            .split_at_mut_checked(self.len)
            .ok_or(Error::Dimensions)?;
        // The pool may have recycled this allocation from another column.
        padding.fill(T::zeroed());
        Ok(out)
    }

    fn bind(&self, data: &Buffer, client: &Client) -> Result<Buffer, Error> {
        if self.len == 0 {
            return Ok(Buffer::owned::<T>(client, Vec::new()));
        }
        // The handle bounds are in bytes. Limit the typed argument to
        // the same number of elements we exposed to the writer above.
        let section = data.section::<f64>(self.start, self.words)?;
        Ok(Buffer {
            handle: section.handle,
            len: self.len,
        })
    }
}

pub(super) struct Block<'a> {
    staging: &'a RootStaging,
    client: &'a Client,
    range: Range<usize>,
}

impl<'a> Block<'a> {
    pub(super) fn new(staging: &'a RootStaging, client: &'a Client, range: Range<usize>) -> Self {
        Self {
            staging,
            client,
            range,
        }
    }

    pub(super) fn send<Q, N, M>(
        &self,
        input: &RootSlices<'_, Q, N, M>,
        paired: bool,
        score: impl Fn(&Q) -> f64,
        count: impl Fn(&N) -> u32,
        mask: impl Fn(&M) -> u8,
    ) -> Result<[Buffer; 4], Error> {
        let n = self.range.len();
        let mut words = 0;
        let q = Span::<f64>::reserve(&mut words, n)?;
        let y = Span::<f64>::reserve(&mut words, if paired { n } else { 0 })?;
        let v = Span::<u32>::reserve(&mut words, if input.visits.is_some() { n } else { 0 })?;
        let m = Span::<u8>::reserve(&mut words, if input.mask.is_some() { n } else { 0 })?;
        if words > isize::MAX as usize / WORD {
            return Err(Error::Dimensions);
        }
        let mut column = Column::<f64>::reserve(words, Some(self.staging));
        let data = column.writable()?;
        let dst = q.writable(data)?;
        let xs = self.slice(input.scores)?;
        if let Some(critic) = input.critic {
            let ys = self.slice(critic)?;
            if paired {
                copy(dst, xs, &score);
                copy(y.writable(data)?, ys, score);
            } else {
                // Visits and uniform exploration need only the payoff.
                // Keep nonfinite selectors for validation under the mask.
                payoffs(dst, xs, ys, score);
            }
        } else {
            copy(dst, xs, score);
        }
        if let Some(ns) = input.visits {
            copy(v.writable(data)?, self.slice(ns)?, count);
        }
        if let Some(flags) = input.mask {
            copy(m.writable(data)?, self.slice(flags)?, mask);
        }
        let buffer = column.send(self.client, self.staging.device());
        Ok([
            q.bind(&buffer, self.client)?,
            y.bind(&buffer, self.client)?,
            v.bind(&buffer, self.client)?,
            m.bind(&buffer, self.client)?,
        ])
    }

    fn slice<'b, T>(&self, column: &'b [T]) -> Result<&'b [T], Error> {
        column.get(self.range.clone()).ok_or(Error::Dimensions)
    }
}

#[inline]
fn copy<S, T>(output: &mut [T], input: &[S], read: impl Fn(&S) -> T) {
    for (slot, x) in output.iter_mut().zip(input) {
        *slot = read(x);
    }
}

fn payoffs<Q>(dst: &mut [f64], xs: &[Q], ys: &[Q], read: impl Fn(&Q) -> f64) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f") {
        // SAFETY: Runtime feature detection guards the specialized
        // loop. It uses the same safe slices and decoders as below.
        return unsafe { wide_payoffs(dst, xs, ys, read) };
    }
    pack_payoffs(dst, xs, ys, read);
}

#[inline(always)]
fn pack_payoffs<Q>(dst: &mut [f64], xs: &[Q], ys: &[Q], read: impl Fn(&Q) -> f64) {
    for ((slot, x), y) in dst.iter_mut().zip(xs).zip(ys) {
        let q = read(x);
        *slot = std::hint::select_unpredictable(q.is_finite(), read(y), q);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn wide_payoffs<Q>(dst: &mut [f64], xs: &[Q], ys: &[Q], read: impl Fn(&Q) -> f64) {
    pack_payoffs(dst, xs, ys, read);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_copy_preserves_slice_boundaries_and_reads_once() -> Result<(), Error> {
        let n = 8207usize;
        let input = (0..n).collect::<Vec<_>>();
        for offset in 0..8 {
            let mut output = vec![-1.; n + 8];
            let reads = std::cell::Cell::new(0);
            let dst = output
                .get_mut(offset..offset + n)
                .ok_or(Error::Dimensions)?;
            copy(dst, &input, |&position| {
                assert_eq!(reads.replace(position + 1), position);
                position as f64
            });
            assert_eq!(reads.get(), n);
            for (i, &x) in output.iter().enumerate() {
                let j = i.wrapping_sub(offset);
                assert_eq!(x, if j < n { j as f64 } else { -1. });
            }
        }
        Ok(())
    }

    #[test]
    fn odd_lengths_hide_and_clear_padding() -> Result<(), Error> {
        let mut n = 0;
        let q = Span::<f64>::reserve(&mut n, 3)?;
        let y = Span::<f64>::reserve(&mut n, 0)?;
        let v = Span::<u32>::reserve(&mut n, 3)?;
        let m = Span::<u8>::reserve(&mut n, 3)?;
        assert_eq!(n, 6);
        let mut data = vec![f64::NAN; n];
        q.writable(&mut data)?.copy_from_slice(&[1., 2., 3.]);
        assert!(y.writable(&mut data)?.is_empty());
        v.writable(&mut data)?.copy_from_slice(&[19, 3, 0]);
        m.writable(&mut data)?.copy_from_slice(&[255, 0, 1]);
        assert_eq!(q.writable(&mut data)?, [1., 2., 3.]);
        assert_eq!(v.writable(&mut data)?, [19, 3, 0]);
        let last = data.pop().ok_or(Error::Dimensions)?;
        assert_eq!(last.to_ne_bytes(), [255, 0, 1, 0, 0, 0, 0, 0]);
        assert_eq!(data.pop().ok_or(Error::Dimensions)?, 0.);
        assert!(m.writable(&mut data).is_err());
        assert!(Span::<f64>::reserve(&mut n, usize::MAX).is_err());
        Ok(())
    }
}
