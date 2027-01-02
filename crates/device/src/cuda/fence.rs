//! Synchronize device outputs without making a just-woken caller compete
//! with an idle worker. A CUDA event can be ready long before the worker
//! stops polling its queue on a small CPU allocation.
use super::{Client, Error};
use cubecl::{bytes::Bytes, server::Handle};
use cubecl_common::{
    device::{DeviceId, DeviceService, ServerUtilitiesHandle},
    device_handle::DeviceHandle,
};
use std::{
    future::poll_fn,
    sync::{Arc, mpsc},
    task::{Context, Poll, Waker},
};

struct Delivery;

impl DeviceService for Delivery {
    fn init(_: DeviceId) -> Self {
        Self
    }
    fn utilities(&self) -> ServerUtilitiesHandle {
        Arc::new(())
    }
}

// With the channel backend CubeCL routes all downstream services for
// this device through the same runner. Submission preserves the caller's
// stream. This service has no CUDA state of its own. Keep the actual wait
// on the caller so it never blocks other users of the runner.
fn submit<T: Send + 'static>(
    client: &Client,
    enqueue: impl FnOnce(Client) -> T + Send + 'static,
) -> mpsc::Receiver<T> {
    let client = client.clone();
    let queue = DeviceHandle::<Delivery>::new(client.service_id().device);
    // A runner can execute the callback inline. A rendezvous channel
    // would then wait on its own receiver.
    let (send, recv) = mpsc::sync_channel(1);
    queue.submit(move |_| {
        let event = enqueue(client);
        let _ = send.send(event);
        std::thread::yield_now();
    });
    queue.flush_queue();
    recv
}

fn receive<T>(recv: mpsc::Receiver<T>) -> Result<T, Error> {
    recv.recv().map_err(|e| Error::Device(e.to_string()))
}

fn handoff<T: Send + 'static>(
    client: &Client,
    enqueue: impl FnOnce(Client) -> T + Send + 'static,
) -> Result<T, Error> {
    receive(submit(client, enqueue))
}

/// A pending submission, not a GPU completion fence. A producer may
/// encode another host block while the worker submits the previous one.
#[must_use]
pub(super) struct Flush(mpsc::Receiver<Result<(), Error>>);

impl Flush {
    pub(super) fn wait(self) -> Result<(), Error> {
        receive(self.0)?
    }
}

pub(super) fn begin_flush(client: &Client) -> Flush {
    Flush(submit(client, |c| {
        c.flush().map_err(|e| Error::Device(e.to_string()))
    }))
}

/// Flush pending uploads on the caller's stream. Block on the channel
/// while the service submits the work, leaving its CPU available even
/// on a small host. This does not wait for the GPU to finish.
pub(super) fn flush(client: &Client) -> Result<(), Error> {
    begin_flush(client).wait()
}

pub(super) fn wait(
    client: &Client,
    handles: impl AsRef<[Handle]> + Send + 'static,
) -> Result<(), Error> {
    let event = handoff(client, move |c| c.sync_buffers(handles.as_ref()))?;
    cubecl::future::block_on(event).map_err(|e| Error::Device(e.to_string()))
}

/// Submit a download on the same device runner as the kernels. Waiting
/// for the DMA fence there would stall other streams. CubeCL 0.11.4
/// queues the copies in `read_async` and waits on the first poll. The
/// returned future borrows the client, so move both together.
pub(super) fn read(client: &Client, handles: Vec<Handle>) -> Result<Vec<Bytes>, Error> {
    let copy = handoff(client, move |c| {
        let mut task = Box::pin(async move {
            let pending = c.read_async(handles);
            // Pause once between submission and wait. The caller
            // unconditionally resumes this task after the handoff.
            let mut pause = true;
            poll_fn(move |_| {
                if std::mem::take(&mut pause) {
                    Poll::Pending
                } else {
                    Poll::Ready(())
                }
            })
            .await;
            pending.await.map_err(|e| Error::Device(e.to_string()))
        });
        let mut context = Context::from_waker(Waker::noop());
        match task.as_mut().poll(&mut context) {
            Poll::Pending => Ok(task),
            Poll::Ready(_) => Err(Error::Device("missing download handoff".into())),
        }
    })??;
    cubecl::future::block_on(copy)
}
