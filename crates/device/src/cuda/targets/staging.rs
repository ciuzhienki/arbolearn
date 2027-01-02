//! Return completed host transfers to a bounded pool of page-locked storage.

use super::{Buffer, Client, Error, RootUpload};
use cubecl::bytes::{AllocationProperty, Bytes};
use std::{
    collections::VecDeque,
    marker::PhantomData,
    sync::{Arc, Mutex, Weak},
};

type Pool = Mutex<VecDeque<Bytes>>;

/// Optional scratch for repeated uploads of score matrices and traces to a CUDA device.
///
/// Reuse the same instance for multiple calls. The default caches up to three
/// idle buffers (scores, critic and counts). The total idle payload never
/// exceeds `max_bytes`, including when [`Self::with_capacity`] allows more buffers.
/// Dropping the last handle releases the pool. The runtime owns in-flight
/// buffers until it releases them, even after [`RootUpload::upload`] returns.
/// They are never overwritten or counted as idle.
#[derive(Clone)]
pub struct RootStaging {
    device: usize,
    max_bytes: usize,
    capacity: usize,
    pool: Arc<Pool>,
}

impl RootStaging {
    /// A zero byte limit disables reuse. No CUDA allocation occurs until the first upload.
    #[must_use]
    pub fn new(device: usize, max_bytes: usize) -> Self {
        Self::with_capacity(device, max_bytes, 3)
    }

    /// Set both limits for a pool shared across many uploads. Use this
    /// when several chunks can complete before their storage is reused.
    /// A zero limit on either axis disables caching.
    #[must_use]
    pub fn with_capacity(device: usize, max_bytes: usize, capacity: usize) -> Self {
        Self {
            device,
            max_bytes: if capacity == 0 { 0 } else { max_bytes },
            capacity,
            pool: Arc::default(),
        }
    }

    /// The device for which allocations can be reused.
    #[must_use]
    pub fn device(&self) -> usize {
        self.device
    }

    /// Payload bytes currently available for reuse across all clones.
    /// Excludes in-flight transfers and any memory held by the CUDA runtime.
    #[must_use]
    pub fn idle_bytes(&self) -> usize {
        self.pool
            .lock()
            .map_or(0, |buffers| buffers.iter().map(Bytes::len).sum())
    }

    pub(super) fn fits_columns(&self, slots: usize, paired: bool) -> bool {
        let per_slot = size_of::<u32>() + size_of::<f64>() * if paired { 2 } else { 1 };
        slots <= self.max_bytes / per_slot
    }

    /// Capture one masked snapshot. Call [`RootUpload::upload`] to transfer it.
    ///
    /// # Errors
    ///
    /// Same validation and read-once guarantees as [`RootUpload::masked`].
    pub fn masked<Q, M>(
        &self,
        actions: usize,
        scores: &[Q],
        mask: &[M],
        visits: Option<Vec<u32>>,
        read_score: impl Fn(&Q) -> f64,
        read_mask: impl Fn(&M) -> bool,
    ) -> Result<RootUpload, Error> {
        RootUpload::capture(
            actions,
            scores,
            mask,
            visits,
            read_score,
            read_mask,
            Some(self),
        )
    }
}

pub(super) struct Column<T> {
    element: PhantomData<T>,
    data: Storage,
    used: usize,
    staging: Option<RootStaging>,
}

impl<T: bytemuck::Pod + Send + Sync> From<Vec<T>> for Column<T> {
    fn from(scores: Vec<T>) -> Self {
        Self {
            element: PhantomData,
            used: std::mem::size_of_val(scores.as_slice()),
            data: Storage::Fresh(Bytes::from_elems(scores)),
            staging: None,
        }
    }
}

// Attach the return guard when taking a buffer out of the pool. A
// failed speculative pack, validation error or abandoned snapshot must
// return it just like the last view of a successful transfer.
enum Storage {
    Fresh(Bytes),
    Reserved(Transfer),
}

// The runtime may keep a transfer for several queue flushes, even after
// the next upload starts. Return memory when its final view goes away,
// never by taking a reference away from an in-flight copy.
struct Transfer {
    data: Option<Bytes>,
    used: usize,
    pool: Weak<Pool>,
    limit: usize,
    capacity: usize,
}

impl Transfer {
    fn new(cache: &RootStaging, data: Bytes) -> Self {
        Self {
            used: data.len(),
            data: Some(data),
            pool: Arc::downgrade(&cache.pool),
            limit: cache.max_bytes,
            capacity: cache.capacity,
        }
    }

    fn pinned(mut self, used: usize) -> Bytes {
        self.used = used;
        Bytes::from_shared(bytes::Bytes::from_owner(self), AllocationProperty::Pinned)
    }
}

impl AsRef<[u8]> for Transfer {
    fn as_ref(&self) -> &[u8] {
        self.data
            .as_deref()
            .and_then(|data| data.get(..self.used))
            .unwrap_or_default()
    }
}

impl Drop for Transfer {
    fn drop(&mut self) {
        let Some(pool) = self.pool.upgrade() else {
            return;
        };
        let Some(data) = self.data.take() else { return };
        let Some(room) = self.limit.checked_sub(data.len()) else {
            return;
        };
        // Reserve only holds this lock while taking an idle buffer.
        // The caller never submits device work while holding it. Do
        // not discard completed transfers when a producer is reserving
        // another column. Release any evictions outside the lock.
        let mut evicted = Vec::new();
        let Ok(mut free) = pool.lock() else {
            return;
        };
        let mut used = free.iter().map(Bytes::len).sum::<usize>();
        while used > room || free.len() >= self.capacity {
            let Some(old) = free.pop_front() else { break };
            used -= old.len();
            evicted.push(old);
        }
        free.push_back(data);
    }
}

impl<T: bytemuck::Pod + Send + Sync> Column<T> {
    pub(super) fn reserve(len: usize, staging: Option<&RootStaging>) -> Self {
        let size = len * size_of::<T>();
        let staging = staging.filter(|s| size != 0 && size <= s.max_bytes);
        let previous = staging.and_then(|s| {
            let mut free = s.pool.lock().ok()?;
            let i = free.iter().position(|b| b.len() == size)?;
            free.remove(i)
                .map(|data| Storage::Reserved(Transfer::new(s, data)))
        });
        Self {
            element: PhantomData,
            used: size,
            data: previous
                .unwrap_or_else(|| Storage::Fresh(Bytes::from_elems(vec![T::zeroed(); len]))),
            staging: staging.cloned(),
        }
    }

    // Varying episode boundaries change the number of bootstrap values at
    // each upload. Group nearby lengths so they can reuse the same pinned
    // allocation. Only the requested prefix is visible to the GPU.
    pub(super) fn variable(len: usize, staging: Option<&RootStaging>) -> Self {
        let Some(cache) = staging else {
            return Self::reserve(len, None);
        };
        let max = cache.max_bytes / size_of::<T>();
        if len > max || len < 64 {
            return Self::reserve(len, staging);
        }
        // At most 1/16 extra idle space per allocation. Clamp the last
        // bucket so a payload that fits the cache remains reusable.
        let step = (len / 32).next_power_of_two();
        let capacity = len.checked_next_multiple_of(step).unwrap_or(max).min(max);
        let mut column = Self::reserve(capacity, staging);
        column.used = len * size_of::<T>();
        column
    }

    pub(super) fn staging(&self) -> Option<&RootStaging> {
        self.staging.as_ref()
    }

    pub(super) fn writable(&mut self) -> Result<&mut [T], Error> {
        let data = match &mut self.data {
            Storage::Fresh(b) => b,
            Storage::Reserved(t) => t.data.as_mut().ok_or(Error::Dimensions)?,
        };
        let bytes = data.get_mut(..self.used).ok_or(Error::Dimensions)?;
        bytemuck::try_cast_slice_mut(bytes).map_err(|_| Error::Dimensions)
    }

    pub(super) fn values(&self) -> Result<&[T], Error> {
        let data = match &self.data {
            Storage::Fresh(b) => b,
            Storage::Reserved(t) => t.data.as_ref().ok_or(Error::Dimensions)?,
        };
        let bytes = data.get(..self.used).ok_or(Error::Dimensions)?;
        bytemuck::try_cast_slice(bytes).map_err(|_| Error::Dimensions)
    }

    fn transfer(self, client: &Client, device: usize) -> Bytes {
        let used = self.used;
        let cache = self.staging.filter(|s| s.device == device);
        let mut data = match self.data {
            Storage::Reserved(t) if cache.is_some() => return t.pinned(used),
            // The allocation belongs to another CUDA context. Copy the
            // visible prefix before returning it to its original pool.
            Storage::Reserved(mut t) => {
                t.used = used;
                return Bytes::from_bytes_vec(t.as_ref().to_vec());
            }
            Storage::Fresh(data) => data,
        };
        if let Some(cache) = cache {
            client.staging(std::iter::once(&mut data), false);
            if matches!(data.property(), AllocationProperty::Pinned) {
                return Transfer::new(&cache, data).pinned(used);
            }
        }
        // A backend can decline to pin. A variable column on such a
        // backend must also send exactly the requested bytes.
        if data.len() == used {
            data
        } else {
            Bytes::from_bytes_vec(data.get(..used).unwrap_or_default().to_vec())
        }
    }

    pub(super) fn send(self, client: &Client, device: usize) -> Buffer {
        let data = self.transfer(client, device);
        Buffer {
            len: data.len() / size_of::<T>(),
            handle: client.create(data),
        }
    }

    pub(super) fn write(
        self,
        client: &Client,
        device: usize,
        dst: &Buffer,
        offset: usize,
    ) -> Result<(), Error> {
        let part = dst.section::<T>(offset, self.used / size_of::<T>())?;
        client.write(&part.handle, self.transfer(client, device));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arbolearn::root::Rule;
    use cubecl::bytes::AllocationProperty;

    #[test]
    fn an_outstanding_transfer_cannot_observe_later_writes() {
        let cache = RootStaging::new(0, 1024);
        let held = Bytes::from_shared(
            bytes::Bytes::from_owner(Transfer {
                data: Some(Bytes::from_elems(vec![2_f64, 3.])),
                used: 16,
                pool: Arc::downgrade(&cache.pool),
                limit: cache.max_bytes,
                capacity: cache.capacity,
            }),
            AllocationProperty::Native,
        );
        let mut next = Column::<f64>::reserve(2, Some(&cache));
        next.writable().unwrap().fill(7.);
        assert_eq!(bytemuck::try_cast_slice::<_, f64>(&held).unwrap(), [2., 3.]);
        assert_eq!(next.values().unwrap(), [7., 7.]);
        assert!(cache.pool.lock().unwrap().is_empty());
        drop(held);
        assert_eq!(cache.idle_bytes(), 16);
        let again = Column::<f64>::reserve(2, Some(&cache));
        assert_eq!(cache.idle_bytes(), 0);
        assert_eq!(again.values().unwrap(), [2., 3.]);
    }

    #[test]
    fn variable_transfers_reuse_capacity_but_expose_only_the_current_payload() {
        let cache = RootStaging::new(0, 1024 * 8);
        let mut long = Column::<f64>::variable(1019, Some(&cache));
        long.writable().unwrap().fill(7.);
        assert_eq!(long.values().unwrap().len(), 1019);
        let transfer = Transfer {
            data: Some(match long.data {
                Storage::Fresh(bytes) => bytes,
                Storage::Reserved(_) => panic!("the pool was empty"),
            }),
            used: long.used,
            pool: Arc::downgrade(&cache.pool),
            limit: cache.max_bytes,
            capacity: cache.capacity,
        };
        assert_eq!(transfer.as_ref().len(), 1019 * 8);
        drop(transfer);
        assert_eq!(cache.idle_bytes(), 1024 * 8);

        let mut short = Column::<f64>::variable(1001, Some(&cache));
        assert_eq!(cache.idle_bytes(), 0);
        assert_eq!(short.values().unwrap(), [7.; 1001]);
        assert_eq!(short.writable().unwrap().len(), 1001);
        let extra = Column::<f64>::variable(1025, Some(&cache));
        assert!(extra.staging().is_none());
        assert_eq!(extra.values().unwrap().len(), 1025);
    }

    #[test]
    fn abandoned_packs_return_the_full_reservation_exactly_once() {
        let cache = RootStaging::new(0, 8192);
        // An ordinary allocation stands in for runtime-owned pinned
        // memory. No actual upload is needed to exercise cancellation.
        drop(Transfer::new(&cache, Bytes::from_elems(vec![0_f64; 1024])));
        for len in [1001, 1019, 1024] {
            let mut block = Column::<f64>::variable(len, Some(&cache));
            assert_eq!(cache.idle_bytes(), 0);
            block.writable().unwrap().fill(1.);
            drop(block);
            assert_eq!(cache.idle_bytes(), 8192);
        }
        // A failed speculative pack on a cold pool must never add
        // pageable storage or evict a previously pinned column.
        drop(Column::<u16>::reserve(1024, Some(&cache)));
        assert_eq!(cache.idle_bytes(), 8192);
    }

    #[test]
    fn recycling_is_bounded_by_both_bytes_and_column_count() {
        let pool = RootStaging::new(0, 32);
        let transfer = |n| Transfer {
            data: Some(Bytes::from_elems(vec![0u32; n])),
            used: n * 4,
            pool: Arc::downgrade(&pool.pool),
            limit: pool.max_bytes,
            capacity: pool.capacity,
        };
        for size in [1, 1, 1, 1, 2, 4, 8, 3, 1] {
            drop(transfer(size));
            let free = pool.pool.lock().unwrap();
            assert!(free.len() <= 3);
            assert!(free.iter().map(Bytes::len).sum::<usize>() <= 32);
            assert_eq!(free.back().unwrap().len(), size * 4);
        }
        assert_eq!(pool.idle_bytes(), 16);
        let last = transfer(2);
        let weak = last.pool.clone();
        drop(pool);
        assert!(weak.upgrade().is_none());
        drop(last);
    }

    #[test]
    fn secondary_columns_replace_the_previous_snapshot_and_visit_check() {
        let cache = RootStaging::new(0, 512);
        let mask = [false, true, true, true];
        let capture = || {
            cache
                .masked(2, &[1, 2, 3, 4], &mask, None, |&x| x as f64, |&v| v)
                .unwrap()
        };
        assert_eq!(
            capture().with_visits_from(&[2; 3], |&x| x).err(),
            Some(Error::Dimensions)
        );
        assert_eq!(
            capture().with_critic_from(&[0.; 3], |&x| x).err(),
            Some(Error::Dimensions)
        );
        assert_eq!(
            capture()
                .with_critic_from(&[0., 1., f64::NAN, 2.], |&x| x)
                .err(),
            Some(Error::Numerical { row: 1 })
        );
        let bad = capture().with_visits_from(&[7, 0, 1, 0], |&x| x).unwrap();
        assert_eq!(bad.support.missing_visits, Some(0));
        let valid = bad
            .with_visits_from(&[0, 1, 2, 1], |&x| x)
            .unwrap()
            .with_critic_from(&[f64::NAN, 1., 2., 3.], |&x| x)
            .unwrap();
        assert_eq!(valid.support.missing_visits, None);
        assert_eq!(valid.visits.unwrap().values().unwrap(), &[0, 1, 2, 1]);
        assert_eq!(
            valid.critic.unwrap().values().unwrap(),
            &[f64::NEG_INFINITY, 1., 2., 3.]
        );
    }

    #[test]
    fn masked_uploads_honor_storage_limits_snapshot_lifetime_and_errors() {
        for limit in [0, 2 * 1024 * 1024] {
            let staging = RootStaging::new(0, limit);
            let mask = (0..(512 * 256))
                .map(|i| if i % 256 == 0 { 0u8 } else { 127 })
                .collect::<Vec<_>>();
            let mut values = vec![1.; mask.len()];
            let capture = |v: &[f64]| staging.masked(256, v, &mask, None, |x| *x, |&x| x != 0);
            let mut batches = Vec::new();
            for i in 1..=4 {
                values.fill(i as f64);
                values[0] = f64::NAN;
                let mut batch = capture(&values).unwrap().upload(0);
                assert_eq!(batch.values(Rule::Argmax).unwrap(), vec![i as f64; 512]);
                batches.push(batch);
            }
            if limit == 0 {
                assert!(staging.pool.lock().unwrap().is_empty());
            }
            values[257] = f64::INFINITY;
            assert_eq!(capture(&values).err(), Some(Error::Numerical { row: 1 }));
            values.fill(-1.);
            drop(staging);
            for (i, mut batch) in batches.into_iter().enumerate() {
                assert_eq!(
                    batch.values(Rule::Argmax).unwrap(),
                    vec![i as f64 + 1.; 512]
                );
            }
        }
    }
}
