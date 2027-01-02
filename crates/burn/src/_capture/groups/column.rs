//! Store resident fields in aligned columns. A private recording can alias
//! the individual steps while refreshing the entire column between groups.
use crate::Error;
use burn::tensor::{Float, Tensor, kind::Basic};
use burn_cubecl::tensor::CubeTensor;

pub fn floats(x: &Tensor<1>) -> Result<CubeTensor, Error> {
    crate::_cube::raw(&x.clone().inner()).ok_or(Error::Dimensions)
}

pub struct Column<K: Basic = Float> {
    data: Tensor<1, K>,
    pub dims: [usize; 2],
    stride: usize,
    raw: fn(&Tensor<1, K>) -> Result<CubeTensor, Error>,
}

pub fn layout(dims: [usize; 2], width: usize, alignment: usize) -> Result<(usize, usize), Error> {
    if width == 0 || !alignment.is_power_of_two() {
        return Err(Error::Dimensions);
    }
    let len = dims[0].checked_mul(dims[1]).ok_or(Error::Dimensions)?;
    let stride = len
        .checked_next_multiple_of(alignment)
        .ok_or(Error::Dimensions)?;
    let total = (width - 1)
        .checked_mul(stride)
        .and_then(|x| x.checked_add(len))
        .ok_or(Error::Dimensions)?;
    if len == 0 || total > u32::MAX as usize / 4 {
        return Err(Error::Dimensions);
    }
    Ok((stride, total))
}

impl<K: Basic> Column<K> {
    pub fn pack(
        fields: Vec<Tensor<2, K>>,
        alignment: usize,
        raw: fn(&Tensor<1, K>) -> Result<CubeTensor, Error>,
    ) -> Result<Self, Error> {
        let first = fields.first().ok_or(Error::EmptyBatch)?;
        let dims = first.dims();
        let (stride, total) = layout(dims, fields.len(), alignment)?;
        let len = dims[0] * dims[1];
        // Do not pad after the last batch. The prefix and suffix removed
        // by narrow must both be exact multiples of the alignment.
        let mut data = Tensor::<1, K>::zeros([total], (&first.device(), first.dtype()));
        for (i, field) in fields.into_iter().enumerate() {
            if field.dims() != dims {
                return Err(Error::Dimensions);
            }
            let start = i * stride;
            let range = start..start + len;
            data = data.slice_assign([range], field.reshape([len]));
            // A later write to this allocation must not hide a failed copy.
            let view = raw(&data)?;
            view.client
                .check([&view.handle])
                .map_err(|_| Error::Cuda("writing a resident replay column"))?;
        }
        Ok(Self {
            data,
            dims,
            stride,
            raw,
        })
    }

    pub fn empty(&self) -> Self {
        Self {
            data: self.data.empty_like(),
            ..*self
        }
    }

    pub fn tensor(&self) -> Result<CubeTensor, Error> {
        (self.raw)(&self.data)
    }

    pub fn get(&self, index: usize) -> Result<Tensor<2, K>, Error> {
        let len = self.dims[0] * self.dims[1];
        let start = index.checked_mul(self.stride).ok_or(Error::Dimensions)?;
        if start > self.data.dims()[0] - len {
            return Err(Error::Dimensions);
        }
        Ok(self.data.clone().narrow(0, start, len).reshape(self.dims))
    }
}
