//! Three products with the same packed head. Interpret the row-major matrices as their column-major transposes for cuBLAS.

use super::*;
use cudarc::cublas::{
    Gemm, GemmConfig,
    sys::cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T},
};

pub(super) struct Heads {
    output: Data,
    pub moments: Moments,
    m: i32,
    k: i32,
    n: i32,
}

impl Heads {
    pub fn new(model: &CudaResidual, p: &Plan, tied: bool) -> Result<Self, Error> {
        let c = model.config;
        Ok(Self {
            output: allocate(&model.stream, p.out_len)?,
            moments: Moments::new(&model.stream, model.weights.head.len(), tied)?,
            m: (c.actions + c.values) as i32,
            k: (p.len / p.n) as i32,
            n: p.n as i32,
        })
    }

    pub fn backward(
        &mut self,
        model: &CudaResidual,
        features: &Data,
        grad: &mut Data,
        d: &mut Inputs,
        kernels: &Kernels,
    ) -> Result<(), Error> {
        let (m, k, n) = (self.m, self.k, self.n);
        let forward = GemmConfig {
            transa: CUBLAS_OP_N,
            transb: CUBLAS_OP_N,
            m,
            n,
            k,
            alpha: 1.,
            lda: m,
            ldb: k,
            beta: 0.,
            ldc: m,
        };
        let dw = GemmConfig {
            transb: CUBLAS_OP_T,
            n: k,
            k: n,
            ..forward
        };
        let dx = GemmConfig {
            transa: CUBLAS_OP_T,
            m: k,
            k: m,
            ldb: m,
            ldc: k,
            ..forward
        };
        // SAFETY: The checked plan has m logits and values, k hidden features per board, and n boards. The m*k weights multiply k*n hidden values into a disjoint m*n output.
        unsafe {
            model
                .blas
                .gemm(forward, &model.weights.head, features, &mut self.output)
        }
        .map_err(|_| Error::Cuda("prediction heads"))?;
        kernels.objective(&model.stream, d, &mut self.output)?;
        // SAFETY: The m*n output now holds its derivative. Its product with the transposed hidden grid writes m*k gradients. The transposed m*k weights multiply that same derivative into k*n gradients. Both destinations own independent, correctly sized buffers.
        unsafe {
            model
                .blas
                .gemm(dw, &self.output, features, &mut self.moments.grad)
                .and_then(|()| model.blas.gemm(dx, &model.weights.head, &self.output, grad))
        }
        .map_err(|_| Error::Cuda("prediction head gradients"))
    }
}
