//! Process and TCP environments for [`arbolearn::rl::RunnerPool`].
//!
//! One endpoint serves one lane. Model weights, replay and policy data stay with the caller.
//! The protocol is plaintext. Use only local pipes, trusted private connections, or an authenticated tunnel.
//! The supplied worker binds to loopback. [`Remote::spawn`] takes an explicit command from the caller.

mod codec;
mod server;
mod transport;

use codec::Fields;
pub use server::{serve, serve_tcp};
use transport::Link;

use crate::{Frame, Spec, Task, Value};
use arbolearn::rl::{End, Env, Step};
use arbolearn::rng::Rng;
use std::net::{SocketAddr, TcpStream};
use std::process::Command;
use std::time::Duration;

type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    Task(crate::Error),
    Io(std::io::Error),
    Protocol(&'static str),
    Worker(String),
    Timeout,
    Closed,
}

impl From<crate::Error> for Error {
    fn from(e: crate::Error) -> Self {
        Self::Task(e)
    }
}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<std::fmt::Error> for Error {
    fn from(_: std::fmt::Error) -> Self {
        Self::Protocol("failed to encode fields")
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Task(e) => std::fmt::Display::fmt(e, f),
            Self::Io(e) => std::fmt::Display::fmt(e, f),
            Self::Protocol(e) => write!(f, "invalid worker message ({e})"),
            Self::Worker(e) => write!(f, "environment failed ({e})"),
            Self::Timeout => f.write_str("worker deadline exceeded"),
            Self::Closed => f.write_str("worker disconnected"),
        }
    }
}
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Task(e) => Some(e),
            _ => None,
        }
    }
}

fn check_action(spec: &Spec, legal: Option<&[usize]>, action: &Value) -> Result<()> {
    let choices = legal.ok_or(crate::Error::NeedsReset)?;
    if !spec.action.contains(action) || matches!(action,Value::Index(i) if !choices.contains(i)) {
        return Err(crate::Error::InvalidAction.into());
    }
    Ok(())
}

/// A live subprocess or TCP session. Transport faults discard the connection. A rejected action is never sent. A failed task can be reset. A successful response advances the caller's random stream by exactly the draws consumed by the Rust worker.
pub struct Remote {
    link: Option<Link>,
    spec: Spec,
    sequence: u64,
    legal: Option<Vec<usize>>,
}

impl Remote {
    /// Start a local worker using stdin and stdout. Dropping this session reaps the child process.
    /// The deadline applies separately to the opening message and to each subsequent interaction.
    pub fn spawn(command: &mut Command, timeout: Duration) -> Result<Self> {
        if timeout.is_zero() {
            return Err(Error::Timeout);
        }
        Self::open(Link::spawn(command, timeout)?)
    }
    /// Open a TCP session. Use a trusted endpoint. No requests are retried after a timeout.
    pub fn connect(address: SocketAddr, timeout: Duration) -> Result<Self> {
        if timeout.is_zero() {
            return Err(Error::Timeout);
        }
        Self::from_stream(TcpStream::connect_timeout(&address, timeout)?, timeout)
    }
    pub fn from_stream(stream: TcpStream, timeout: Duration) -> Result<Self> {
        Self::open(Link::socket(stream, timeout)?)
    }
    fn open(link: Link) -> Result<Self> {
        let spec = Fields::new(&link.read()?).spec()?;
        Ok(Self {
            link: Some(link),
            spec,
            sequence: 0,
            legal: None,
        })
    }
    pub fn child_id(&self) -> Option<u32> {
        self.link.as_ref().and_then(Link::pid)
    }
    pub fn is_connected(&self) -> bool {
        self.link.is_some()
    }

    fn exchange(&mut self, rng: &mut Rng, action: Option<&Value>) -> Result<Step<Frame>> {
        let tag = if action.is_some() { "step" } else { "reset" };
        self.sequence = self.sequence.checked_add(1).ok_or(Error::Closed)?;
        let mut msg = format!("{} {tag} {}", self.sequence, codec::words(rng));
        if let Some(action) = action {
            codec::push_value(&mut msg, action)?;
        }
        self.legal = None;
        // Only return the transport to the session after consuming a complete, valid response.
        let link = self.link.take().ok_or(Error::Closed)?;
        let reply = link.request(msg)?;
        let mut fields = Fields::new(&reply);
        let updated = match fields.reply(self.sequence, tag) {
            Ok(next) => next,
            Err(e @ Error::Worker(_)) => {
                self.link = Some(link);
                return Err(e);
            }
            Err(e) => return Err(e),
        };
        let (end, reward, discount) = if action.is_some() {
            let end = match fields.next()? {
                "t" => End::Terminated,
                "x" => End::Truncated,
                "c" => End::Continuing,
                _ => return Err(Error::Protocol("unknown boundary")),
            };
            let reward = fields.field::<f64>()?;
            let discount = fields.field::<f64>()?;
            if !reward.is_finite() || !(0.0..=1.0).contains(&discount) {
                return Err(Error::Protocol("invalid reward or discount"));
            }
            (end, reward, discount)
        } else {
            (End::Continuing, 0.0, 1.0)
        };
        let observation = fields.frame(&self.spec, end == End::Terminated)?;
        if !end.done() {
            self.legal = Some(observation.actions.clone());
        }
        *rng = updated;
        self.link = Some(link);
        Ok(Step {
            observation,
            reward,
            discount,
            end,
        })
    }
}

impl Env for Remote {
    type Observation = Frame;
    type Action = Value;
    type Reward = f64;
    type Error = Error;
    fn reset(&mut self, rng: &mut Rng) -> Result<Frame> {
        Ok(self.exchange(rng, None)?.observation)
    }
    fn step(&mut self, action: &Value, rng: &mut Rng) -> Result<Step<Frame>> {
        check_action(&self.spec, self.legal.as_deref(), action)?;
        self.exchange(rng, Some(action))
    }
}
impl Task for Remote {
    fn spec(&self) -> Spec {
        self.spec.clone()
    }
}
