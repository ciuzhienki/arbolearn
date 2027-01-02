//! A private scratch buffer for libraries that would otherwise add
//! allocation nodes to a CUDA graph. A recording uses a single stream.
//! Keep the largest warmup request alive through the last replay.
use burn_cubecl::tensor::CubeTensor;
use cubecl::server::{BufferBinding, Handle};
use cubecl_environment::stream::StreamId;
use std::cell::RefCell;

thread_local! {
    // Outer option: inside the exclusive recording call, including warmup.
    // Inner option: at least one library requested scratch.
    static CURRENT: RefCell<Option<Option<Handle>>> = const { RefCell::new(None) };
}

pub(super) struct Scope<'a>(&'a mut Option<Handle>);

pub(super) fn enter(keep: &mut Option<Handle>) -> Result<Scope<'_>, crate::Error> {
    CURRENT.with_borrow_mut(|slot| {
        if slot.is_some() {
            return Err(crate::Error::Cuda("nested graph workspace"));
        }
        *slot = Some(None);
        Ok(Scope(keep))
    })
}

impl Drop for Scope<'_> {
    fn drop(&mut self) {
        *self.0 = CURRENT.take().flatten();
    }
}

pub(crate) fn request(output: &CubeTensor, bytes: usize) -> Option<BufferBinding> {
    CURRENT.with_borrow_mut(|slot| {
        let held = slot.as_mut()?;
        if held
            .as_ref()
            .is_none_or(|x| x.size_in_used() < bytes as u64)
        {
            *held = Some(output.client.empty(bytes));
        }
        let handle = held.as_ref()?;
        (handle.service == output.handle.service && handle.stream == StreamId::current())
            .then(|| handle.clone().binding())
    })
}

#[cfg(all(test, not(feature = "cpu")))]
#[test]
fn growth_uses_the_visible_extent_and_the_next_window_starts_empty() -> Result<(), crate::Error> {
    use crate::_cube::Import;
    use burn::{backend::Cuda, tensor::Tensor};
    if !crate::cuda_tests_enabled() {
        return Ok(());
    }
    let d = crate::Device::cuda(0);
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    let y = Tensor::<1>::zeros([1], &d)
        .try_into_primitive::<Cuda>()
        .map_err(|_| crate::Error::Dimensions)?;
    let raw = Cuda::eager(y).ok_or(crate::Error::Dimensions)?;
    let mut keep = None;
    {
        let _guard = enter(&mut keep)?;
        let reserve = |size| request(&raw, size).ok_or(crate::Error::Dimensions);
        assert!(reserve(767)?.size_in_used() >= 767);
        let larger = reserve(1023)?;
        assert!(larger.size_in_used() >= 1023);
        assert_eq!(larger.memory.id(), reserve(767)?.memory.id());
    }
    assert!(keep.is_some());
    assert!(request(&raw, 512).is_none());
    Ok(())
}
