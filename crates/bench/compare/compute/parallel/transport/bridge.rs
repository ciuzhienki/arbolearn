//! Host uploads into the exact eager and captured batches used by resident search.
use super::{INPUT, OUTPUT, Plan, Request, Result, Trace};
use arbolearn_burn::{CudaResidual, CudaResidualBatch};
use cubecl::{
    bytes::Bytes,
    cuda::CudaRuntime,
    device_handle::DeviceHandle,
    prelude::BufferArg,
    server::{CopyDescriptor, Server as _},
};
use cubecl_environment::stream::StreamId;
use cubecl_runtime::runtime::Runtime;

type Backend = <CudaRuntime as Runtime>::Server;

// Store in Plan beside the captured batch. No cached raw handles.
pub(super) struct HostUpload {
    service: DeviceHandle<Backend>,
    n: usize,
    input_address: u64,
}

impl HostUpload {
    pub(super) fn warm(batch: &mut CudaResidualBatch<'_>, n: usize) -> Result<Self> {
        let x = batch.observations()?;
        if n == 0 || x.shape() != (n, INPUT) {
            return Err("incorrect host graph shape".into());
        }
        let id = x.client().service_id();
        let service = DeviceHandle::<Backend>::new(id.device);
        if service.service_id() != id {
            return Err("wrong graph service".into());
        }
        let transfer = Self {
            service,
            n,
            input_address: x.device_ptr(),
        };
        transfer.predict(batch, vec![0.; n * INPUT])?;
        Ok(transfer)
    }

    fn predict(&self, batch: &mut CudaResidualBatch<'_>, input: Vec<f32>) -> Result<Vec<f32>> {
        if input.len() != self.n * INPUT || !input.iter().all(|x| x.is_finite()) {
            return Err("invalid host input".into());
        }
        let grid = batch.observations()?;
        if grid.shape() != (self.n, INPUT)
            || grid.device_ptr() != self.input_address
            || grid.client().service_id() != self.service.service_id()
        {
            return Err("changed graph or grid".into());
        }
        // SAFETY: The exclusive batch borrow and serial requests exclude other writers. The grid owns this f32 allocation. The checked full write uses its CubeCL service and creating stream. The private model stream waits for it.
        let arg = unsafe { grid.arg() };
        if arg.len() != input.len() {
            return Err("unexpected binding length".into());
        }
        let BufferArg::Handle { handle } = arg else {
            return Err("aliased graph input".into());
        };
        let binding = handle.handle;
        let id = StreamId::current();
        let data = Bytes::from_elems(input);
        if binding.service != self.service.service_id()
            || binding.stream != id
            || binding.size_in_used() != u64::try_from(data.len())?
        {
            return Err("invalid graph upload destination".into());
        }
        // Like CubeCL 0.11.4 Client::write, transfer the data and binding to the service with its ordinary error tracking.
        let dst = CopyDescriptor::new(binding, [data.len()].into(), [1].into(), 1);
        self.service.submit(move |s| s.write(vec![(dst, data)], id));
        let scores = batch.run()?;
        if scores.shape() != (self.n, OUTPUT)
            || scores.client().service_id() != self.service.service_id()
        {
            return Err("unexpected graph response".into());
        }
        let values = scores.read()?;
        if values.len() != self.n * OUTPUT || !values.iter().all(|v| v.is_finite()) {
            return Err("invalid graph scores".into());
        }
        Ok(values)
    }
}

pub(super) fn on_host(mode: &str) -> bool {
    matches!(mode, "host" | "bridge" | "replay")
}

pub(super) fn trace(mut req: Request<'_>) -> Result<Trace> {
    if on_host(req.mode) {
        req.mode = "host";
    }
    Trace::new(req)
}

// Each CPU branch takes ownership of the same freshly encoded Vec.
// CubeCL retains that allocation until the asynchronous copy completes.
pub(super) fn predict(
    mode: &str,
    net: &CudaResidual,
    plan: &mut Plan<'_>,
    x: Vec<f32>,
) -> Result<Vec<f32>> {
    match mode {
        "host" => Ok(net.predict(&x)?),
        "bridge" => plan.bridge.predict(&mut plan.eager, x),
        "replay" => plan.replay.predict(&mut plan.graph, x),
        _ => Err("unexpected host route".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Othello, position, request};
    use arbolearn_burn::ResidualConfig;
    use cubecl::prelude::*;

    #[test]
    fn host_modes_allocate_the_same_cpu_trace() -> Result<()> {
        for mode in ["host", "bridge", "replay"] {
            let line = format!("r {mode} 32 0 32 true");
            let req = request(&line)?;
            assert!(matches!(trace(req)?, Trace::Host { n: 32, .. }));
            assert_eq!(req.mode, mode);
        }
        for mode in ["eager", "capture", "queue"] {
            assert!(!on_host(mode));
        }
        Ok(())
    }

    #[test]
    fn board_screen_accepts_only_the_registered_decisions() -> Result<()> {
        fn line(b: Othello) -> String {
            format!("{} {} {} {}", b.own, b.opp, b.to_move, b.passes)
        }
        let mut seen = [false; 3];
        let mut b = Othello::new();
        for _ in 0..120 {
            if b.is_over() {
                break;
            }
            let empty = (b.own | b.opp).count_zeros();
            let mut legal = Vec::new();
            b.legal_moves(&mut legal);
            if let Some(i) = [4, 8, 14].iter().position(|&x| x == empty)
                && legal.len() >= 2
                && b.passes == 0
            {
                assert_eq!(position(&line(b))?, b);
                assert!(position(&line(Othello { passes: 1, ..b })).is_err());
                assert!(position(&line(Othello { to_move: 2, ..b })).is_err());
                assert!(
                    position(&line(Othello {
                        own: b.own | b.opp,
                        ..b
                    }))
                    .is_err()
                );
                seen[i] = true;
            } else {
                assert!(position(&line(b)).is_err());
            }
            b.play(*legal.first().ok_or("missing legal move")?);
        }
        assert_eq!(seen, [true; 3]);
        Ok(())
    }

    #[cube(launch)]
    fn pattern(seed: u32, target: &mut [f32]) {
        let i = ABSOLUTE_POS;
        if i < target.len() {
            target[i] = ((i as u32 + seed) % 17u32) as f32 * 0.0625f32;
        }
    }

    fn check_grid(batch: &mut CudaResidualBatch<'_>, host: &HostUpload, n: usize) -> Result<()> {
        let len = n * INPUT;
        let zeros = host.predict(batch, vec![0.; len])?;
        assert!(host.predict(batch, vec![0.; len - 1]).is_err());
        assert!(host.predict(batch, vec![f32::NAN; len]).is_err());
        for seed in [2u32, 11, 2] {
            let x = batch.observations()?;
            // SAFETY: Each element has one writer on the grid's client. The read completes before launch and run fences it.
            unsafe {
                pattern::launch(
                    x.client(),
                    CubeCount::Static(len.div_ceil(128) as u32, 1, 1),
                    CubeDim::new(x.client(), 128),
                    seed,
                    x.arg(),
                );
            }
            let expected = batch.run()?.read()?;
            assert_ne!(expected, zeros);
            // Erase the previous input so a skipped write cannot match it.
            assert_eq!(host.predict(batch, vec![0.; len])?, zeros);
            let input = (0..len)
                .map(|i| ((i as u32 + seed) % 17) as f32 * 0.0625)
                .collect();
            let got = host.predict(batch, input)?;
            assert_eq!(got.len(), expected.len());
            assert!(
                got.iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and cuDNN and must run outside timing"]
    fn same_graph_after_device_and_host_writes() -> Result<()> {
        let cfg = ResidualConfig {
            image: [8, 8, 2],
            width: 64,
            blocks: 2,
            actions: OUTPUT - 1,
            values: 1,
        };
        let w = (0..cfg.parameters()?)
            .map(|i| (((19 * i + i / 13) % 61) as f32 - 30.) / 1024.)
            .collect::<Vec<_>>();
        let net = CudaResidual::from_weights_winograd(cfg, &w, 0)?;
        let mut plans = Vec::new();
        for n in [1, 32] {
            plans.push(crate::prepare(&net, n)?.0);
        }
        for i in [1, 0, 1] {
            let p = &mut plans[i];
            assert!(
                p.bridge
                    .predict(&mut p.graph, vec![0.; p.n * INPUT])
                    .is_err()
            );
            assert!(
                p.replay
                    .predict(&mut p.eager, vec![0.; p.n * INPUT])
                    .is_err()
            );
            check_grid(&mut p.eager, &p.bridge, p.n)?;
            check_grid(&mut p.graph, &p.replay, p.n)?;
        }
        Ok(())
    }
}
