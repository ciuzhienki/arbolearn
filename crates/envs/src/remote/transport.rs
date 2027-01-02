//! A blocking request has a deadline even if the other endpoint stops consuming the pipe.

use super::{Error, Result, codec};
use std::io::{BufReader, BufWriter, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread;
use std::time::Duration;

enum Endpoint {
    Process(Child),
    Socket(TcpStream),
}

impl Drop for Endpoint {
    fn drop(&mut self) {
        match self {
            Self::Socket(socket) => drop(socket.shutdown(Shutdown::Both)),
            Self::Process(child) => {
                if !matches!(child.try_wait(), Ok(Some(_))) {
                    drop(child.kill());
                    drop(child.wait());
                }
            }
        }
    }
}

pub(super) struct Link {
    endpoint: Endpoint,
    outgoing: Sender<String>,
    incoming: Receiver<Result<String>>,
    timeout: Duration,
}

impl Link {
    pub fn spawn(cmd: &mut Command, timeout: Duration) -> Result<Self> {
        let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
        let input = child.stdout.take();
        let output = child.stdin.take();
        let endpoint = Endpoint::Process(child);
        Self::new(
            input.ok_or(Error::Closed)?,
            output.ok_or(Error::Closed)?,
            endpoint,
            timeout,
        )
    }

    pub fn socket(stream: TcpStream, timeout: Duration) -> Result<Self> {
        stream.set_nodelay(true)?;
        Self::new(
            stream.try_clone()?,
            stream.try_clone()?,
            Endpoint::Socket(stream),
            timeout,
        )
    }

    pub fn pid(&self) -> Option<u32> {
        match &self.endpoint {
            Endpoint::Process(p) => Some(p.id()),
            Endpoint::Socket(_) => None,
        }
    }

    fn new(
        input: impl Read + Send + 'static,
        output: impl Write + Send + 'static,
        endpoint: Endpoint,
        timeout: Duration,
    ) -> Result<Self> {
        if timeout.is_zero() {
            return Err(Error::Timeout);
        }
        let (outgoing, requests) = mpsc::channel::<String>();
        let (replies, incoming) = mpsc::channel();
        // One request in flight. A transport error ends the stream, so stale replies cannot be retried.
        thread::Builder::new()
            .name("env-io".into())
            .spawn(move || {
                let mut read = BufReader::new(input);
                let mut write = BufWriter::new(output);
                let receive = |read: &mut BufReader<_>| codec::read(read)?.ok_or(Error::Closed);
                let mut answer = receive(&mut read);
                loop {
                    let failed = answer.is_err();
                    if replies.send(answer).is_err() || failed {
                        break;
                    }
                    let Ok(request) = requests.recv() else {
                        break;
                    };
                    answer = codec::send(&mut write, &request).and_then(|()| receive(&mut read));
                }
            })?;
        Ok(Self {
            endpoint,
            outgoing,
            incoming,
            timeout,
        })
    }

    pub fn read(&self) -> Result<String> {
        self.incoming
            .recv_timeout(self.timeout)
            .map_err(|e| match e {
                RecvTimeoutError::Timeout => Error::Timeout,
                RecvTimeoutError::Disconnected => Error::Closed,
            })?
    }

    pub fn request(&self, line: String) -> Result<String> {
        self.outgoing.send(line).map_err(|_| Error::Closed)?;
        self.read()
    }
}
