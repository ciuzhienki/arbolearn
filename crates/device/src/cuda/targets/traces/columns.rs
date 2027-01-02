//! Pack dense action traces into the same reusable storage as root uploads.

mod masks;
#[cfg(test)]
mod tests;
mod transport;

use crate::{
    Error, TraceColumns, VTraceColumns,
    cuda::{
        Buffer, Client, CudaTraceBatch, fence,
        returns::{can_split, cuts_in_quarters},
        targets::staging::{Column, RootStaging},
    },
};

/// A validated snapshot that no longer borrows the caller's columns.
/// [`RootStaging::traces`] and [`RootStaging::state_traces`] keep it
/// entirely on the host. [`RootStaging::stage_traces`] can stream
/// complete planes to CUDA while decoding the rest.
pub struct TraceUpload {
    device: usize,
    lanes: usize,
    len: usize,
    input: Payload,
}

enum Payload {
    Dense(Column<f64>),
    Masks(Column<f64>),
    Narrow(transport::Packet<f32>),
    Short(transport::Packet<u16>),
    Submitted {
        client: Client,
        inputs: Buffer,
        split: bool,
    },
}

impl RootStaging {
    /// Snapshot state corrections into reusable transfer storage. For
    /// state returns supply `None` and select both factors at scan time.
    /// For advantages supply `Some(gamma)` and scan with a unit gamma.
    /// Keep the decoded inputs fixed for the duration of this call.
    ///
    /// # Errors
    ///
    /// Same checks as [`VTraceColumns::prepare_with`] or
    /// [`VTraceColumns::advantage_edges_with`].
    pub fn state_traces<N, F>(
        &self,
        columns: &VTraceColumns<'_, N, F>,
        centered: Option<f64>,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> Result<TraceUpload, Error> {
        if centered.is_none()
            && columns.target.is_none()
            && columns.rewards.len() >= 131072
            && let Some(block) = columns.transfer_masks(
                &number,
                &flag,
                |size| Column::reserve(size, Some(self)),
                Column::writable,
            )?
        {
            return Ok(TraceUpload {
                device: self.device(),
                lanes: columns.lanes,
                len: columns.rewards.len(),
                input: Payload::Masks(block),
            });
        }
        let input = columns.transfer_with(
            centered,
            number,
            flag,
            |n| Column::reserve(n, Some(self)),
            Column::writable,
        )?;
        Ok(TraceUpload {
            device: self.device(),
            lanes: columns.lanes,
            len: columns.rewards.len(),
            input: Payload::Dense(input),
        })
    }

    /// Freeze Tree Backup or Retrace columns directly into a transfer buffer.
    /// Keep all decoded values fixed during this call. Device work starts with
    /// [`TraceUpload::upload`], after the original columns may be released.
    ///
    /// # Errors
    ///
    /// Same checks as [`TraceColumns::prepare_with`].
    pub fn traces<N>(
        &self,
        columns: TraceColumns<'_, N>,
        number: impl Fn(&N) -> f64 + Copy,
    ) -> Result<TraceUpload, Error> {
        let lanes = columns.lanes;
        let len = columns.rewards.len();
        let (input, _) = columns.pack(
            number,
            len,
            |n| Column::reserve(n, Some(self)),
            Column::writable,
        )?;
        Ok(TraceUpload {
            device: self.device(),
            lanes,
            len,
            input: Payload::Dense(input),
        })
    }
}

impl RootStaging {
    /// Stream a checked state batch to CUDA. Decode the next block while
    /// CUDA copies the preceding one. Keep inputs and decoders stable
    /// during this call. See [`Self::state_traces`] for separate staging
    /// and for advantages with a fixed discount.
    ///
    /// # Errors
    ///
    /// Same checks as [`VTraceColumns::prepare_with`]. A submission failure
    /// is reported before exposing the batch.
    pub fn upload_state_traces<N, F>(
        &self,
        columns: &VTraceColumns<'_, N, F>,
        number: impl Fn(&N) -> f64 + Copy,
        flag: impl Fn(&F) -> bool + Copy,
    ) -> Result<CudaTraceBatch, Error> {
        if columns.rewards.len() < 65536 {
            return self.state_traces(columns, None, number, flag)?.upload();
        }
        // At least two chunks are needed to overlap decoding with
        // submission. Avoid the extra fence for a single block.
        if columns.rewards.len() < 131072 {
            self.stream_state(columns, number, flag, 65536, false)
        } else {
            self.stream_state(columns, number, flag, 32768, true)
        }
    }

    fn stream_state<N, F>(
        &self,
        columns: &VTraceColumns<'_, N, F>,
        number: impl Fn(&N) -> f64 + Copy,
        flag: impl Fn(&F) -> bool + Copy,
        block: usize,
        overlap: bool,
    ) -> Result<CudaTraceBatch, Error> {
        let n = columns.rewards.len();
        let lanes = columns.lanes;
        let device = self.device();
        let dense = || {
            let input = columns.dense_with(
                None,
                number,
                flag,
                |len| Column::reserve(len, Some(self)),
                Column::writable,
            )?;
            TraceUpload {
                device,
                lanes,
                len: n,
                input: Payload::Dense(input),
            }
            .upload()
        };
        let Some(same) = columns.shared_state(number, flag)? else {
            return dense();
        };
        let client = cubecl::Device::Cuda(cubecl::cuda::CudaDevice { index: device }).client();
        let inputs = Buffer::allocate::<f64>(&client, n * 3);
        let mut pending: Option<fence::Flush> = None;
        for start in (0..n).step_by(block) {
            let count = (n - start).min(block);
            let mut planes: [_; 3] = std::array::from_fn(|_| Column::reserve(count, Some(self)));
            let [r, d, v] = &mut planes;
            let encoded = columns.suffix(start).fill_compact(
                [r.writable()?, d.writable()?, v.writable()?],
                same,
                number,
                flag,
            );
            // Bound the queue to one submission and check it before
            // writing any new planes or retrying the dense layout.
            if let Some(previous) = pending.take() {
                previous.wait()?;
            }
            if !encoded {
                // A late mismatch or invalid input must replay all rows
                // on the checked path before any kernel can consume them.
                drop(planes);
                drop(inputs);
                return dense();
            }
            for (i, plane) in planes.into_iter().enumerate() {
                plane.write(&client, device, &inputs, i * n + start)?;
            }
            if overlap {
                pending = Some(fence::begin_flush(&client));
            } else {
                fence::flush(&client)?;
            }
        }
        let split = cuts_in_quarters(lanes, n, 1, |i| {
            i >= n - lanes
                || columns.cuts.and_then(|s| s.get(i)).is_some_and(flag)
                || columns.discounts.get(i).is_some_and(|x| number(x) == 0.)
                || columns
                    .target
                    .and_then(|s| s.get(i))
                    .is_some_and(|x| number(x) == 0.)
        });
        if let Some(last) = pending {
            last.wait()?;
        }
        Ok(CudaTraceBatch::with_inputs(client, lanes, n, inputs, split))
    }

    /// Start uploading complete planes while decoding the remaining
    /// ones. Use [`Self::traces`] instead to separate the host snapshot
    /// from the device transfer. Keep each decoded input fixed for the
    /// duration of this call.
    ///
    /// # Errors
    ///
    /// Same input checks as [`TraceColumns::prepare_with`]. A device
    /// submission failure is reported before exposing the batch.
    pub fn upload_traces<N>(
        &self,
        columns: TraceColumns<'_, N>,
        number: impl Fn(&N) -> f64 + Copy,
    ) -> Result<CudaTraceBatch, Error> {
        self.stage_traces(columns, number)?.upload()
    }

    /// Release borrowed observations as soon as all inputs are frozen.
    /// Large, full-precision inputs can stream to the device during this
    /// call. Compact snapshots defer the submission and expansion until
    /// [`TraceUpload::upload`]. This lets a producer release its input
    /// lock before waiting for the device runner.
    ///
    /// # Errors
    ///
    /// Same input checks as [`Self::upload_traces`].
    pub fn stage_traces<N>(
        &self,
        columns: TraceColumns<'_, N>,
        number: impl Fn(&N) -> f64 + Copy,
    ) -> Result<TraceUpload, Error> {
        let n = columns.rewards.len();
        if n < 16384 {
            return self.traces(columns, number);
        }
        let planes = columns.plane_count(number)?;
        if let Some(batch) = self.narrow_traces(&columns, planes, number)? {
            return Ok(batch);
        }
        if n < 65536 {
            return self.traces(columns, number);
        }
        self.stream_planes(columns, number, 1, planes)
    }

    #[cfg(test)]
    fn stream<N>(
        &self,
        columns: TraceColumns<'_, N>,
        number: impl Fn(&N) -> f64 + Copy,
        group: usize,
    ) -> Result<CudaTraceBatch, Error> {
        let planes = columns.plane_count(number)?;
        self.stream_planes(columns, number, group, planes)?.upload()
    }

    fn stream_planes<N>(
        &self,
        columns: TraceColumns<'_, N>,
        number: impl Fn(&N) -> f64 + Copy,
        group: usize,
        planes: usize,
    ) -> Result<TraceUpload, Error> {
        let n = columns.rewards.len();
        let lanes = columns.lanes;
        let device = self.device();
        let client = cubecl::Device::Cuda(cubecl::cuda::CudaDevice { index: device }).client();
        let inputs = Buffer::allocate::<f64>(&client, n * planes);
        let mut split = false;
        for start in (0..planes).step_by(group) {
            let count = group.min(planes - start);
            let mut block = Column::reserve(count * n, Some(self));
            for (k, plane) in block.writable()?.chunks_exact_mut(n).enumerate() {
                let index = start + k;
                if !columns.write_plane(index, planes, plane, number)? {
                    // A nonfinite entry can be padding on a closed edge.
                    // Discard all provisional planes before replaying all
                    // rows in chronological order. No kernel saw a prefix.
                    drop(block);
                    drop(inputs);
                    return self.traces(columns, number);
                }
                if !split && (index == 1 || index + 1 == planes) {
                    // Discounts alone may prove that each quarter
                    // contains a cut. A later zero weight can complete
                    // the proof even on lanes with mixed boundaries.
                    split = cuts_in_quarters(lanes, n, 1, |i| {
                        plane.get(i) == Some(&0.)
                            || (index != 1
                                && columns.discounts.get(i).is_some_and(|x| number(x) == 0.))
                    });
                }
            }
            block.write(&client, device, &inputs, start * n)?;
            fence::flush(&client)?;
        }
        Ok(TraceUpload {
            device,
            lanes,
            len: n,
            input: Payload::Submitted {
                client,
                inputs,
                split,
            },
        })
    }
}

impl TraceUpload {
    /// Upload the snapshot and keep the resulting [`CudaTraceBatch`] for
    /// repeated scans. Other uploads can use the host storage once the
    /// runtime has finished reading it.
    ///
    /// # Errors
    ///
    /// Rejects an inconsistent transfer buffer.
    pub fn upload(self) -> Result<CudaTraceBatch, Error> {
        let input = match self.input {
            Payload::Dense(input) => input,
            Payload::Masks(input) => {
                return masks::upload(input, self.device, self.lanes, self.len);
            }
            Payload::Short(packet) => {
                return packet.expand(self.device, self.lanes, self.len, |&x| x & 0x7fff == 0);
            }
            Payload::Narrow(packet) => {
                return packet.expand(self.device, self.lanes, self.len, |&x| x == 0.);
            }
            Payload::Submitted {
                client,
                inputs,
                split,
            } => {
                return Ok(CudaTraceBatch::with_inputs(
                    client, self.lanes, self.len, inputs, split,
                ));
            }
        };
        let client = cubecl::Device::Cuda(cubecl::cuda::CudaDevice { index: self.device }).client();
        let split = can_split(self.lanes, self.len, input.values()?);
        let staged = input.staging().is_some();
        let inputs = input.send(&client, self.device);
        if staged {
            // As for a root upload, retire preceding transfers promptly.
            // Otherwise a run of short scans can keep many pinned host
            // copies alive before the runtime submits another group.
            fence::flush(&client)?;
        }
        Ok(CudaTraceBatch::with_inputs(
            client, self.lanes, self.len, inputs, split,
        ))
    }
}
