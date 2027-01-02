//! One ordered queue. The host keeps only the level offsets for scheduling.
use super::{
    image::{Buffers, Image, Shape},
    kernel,
};
use arbolearn_device::cuda::CudaMatrix;
use cubecl::prelude::*;

pub struct Resident<F> {
    index: CudaMatrix<u32>,
    data: CudaMatrix<F>,
    out: CudaMatrix<F>,
    picks: CudaMatrix<u32>,
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

impl<F: Float + CubeElement> Resident<F> {
    pub fn upload(image: Image<F>, work: Buffers<F>) -> Result<Self> {
        Ok(Self {
            index: CudaMatrix::from_rows(1, image.index, 0)?,
            data: CudaMatrix::from_rows(1, image.data, 0)?,
            out: CudaMatrix::from_rows(1, work.out, 0)?,
            picks: CudaMatrix::from_rows(1, work.picks, 0)?,
        })
    }

    pub fn solve(&mut self, d: &Shape, joint: bool) -> Result<()> {
        let client = self.out.client();
        d.visits(joint, |start, width, base, passes| {
            // SAFETY: All four allocations use the same CUDA client. They never alias.
            // The outputs have one writer per slot. A child belongs to a completed level.
            unsafe {
                kernel::level::launch::<F>(
                    client,
                    CubeCount::Static((width * passes).div_ceil(4) as u32, 1, 1),
                    CubeDim::new(client, 128),
                    start,
                    width,
                    base,
                    passes,
                    d.s,
                    d.a,
                    d.e,
                    self.index.arg(),
                    self.data.arg(),
                    self.out.arg(),
                    self.picks.arg(),
                );
            }
        });
        self.out.wait_pair(&self.data)?;
        self.picks.wait_pair(&self.index)?;
        Ok(())
    }

    pub fn read(&self) -> Result<Buffers<F>> {
        Ok(Buffers {
            out: self.out.read()?,
            picks: self.picks.read()?,
        })
    }
}
