//! Versioned, bounded line protocol shared by the subprocess and TCP adapters.

use super::{Error, Result};
use crate::{Frame, Space, Spec, Value};
use arbolearn::rng::Rng;
use std::fmt::Write as _;
use std::io::{BufRead, Read, Write};
use std::num::NonZeroUsize;
use std::str::{FromStr, SplitAsciiWhitespace};

const VERSION: &str = "mcts-env/1";
const MAX_BYTES: usize = 1 << 20;
const MAX_ITEMS: usize = 65_536;

pub(super) fn read(reader: &mut impl BufRead) -> Result<Option<String>> {
    let mut line = String::new();
    if reader.take(MAX_BYTES as u64 + 1).read_line(&mut line)? == 0 {
        return Ok(None);
    }
    if line.len() > MAX_BYTES || !line.ends_with('\n') || !line.is_ascii() {
        return Err(Error::Protocol("invalid or oversized line"));
    }
    Ok(Some(line))
}

pub(super) fn send(writer: &mut impl Write, line: &str) -> Result<()> {
    if line.len() >= MAX_BYTES || line.contains(['\n', '\r']) || !line.is_ascii() {
        return Err(Error::Protocol("invalid or oversized output"));
    }
    writer.write_all(line.as_bytes())?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

pub(super) fn describe(spec: &Spec) -> Result<String> {
    if !spec.valid() || !spec.id.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(Error::Protocol("invalid environment specification"));
    }
    let mut line = format!(
        "{VERSION} {} {}",
        spec.id,
        spec.max_steps.map_or(0, NonZeroUsize::get)
    );
    for space in [&spec.observation, &spec.action] {
        match space {
            Space::Discrete(n) => write!(line, " d {n}")?,
            Space::Box(bounds) => {
                if bounds.len() > MAX_ITEMS {
                    return Err(Error::Protocol("vector too wide"));
                }
                write!(line, " b {}", bounds.len())?;
                for [a, b] in bounds {
                    write!(line, " {a:e} {b:e}")?;
                }
            }
        }
    }
    Ok(line)
}

pub(super) fn words(rng: &Rng) -> String {
    let [a, b, c, d] = rng.state();
    format!("{a} {b} {c} {d}")
}

pub(super) fn push_value(line: &mut String, v: &Value) -> Result<()> {
    match v {
        Value::Index(i) => write!(line, " {i}")?,
        Value::Vector(x) => {
            for v in x {
                write!(line, " {v:e}")?;
            }
        }
    }
    Ok(())
}

pub(super) fn push_frame(line: &mut String, v: &Frame, spec: &Spec, terminal: bool) -> Result<()> {
    if v.actions.len() > MAX_ITEMS || !v.valid(spec, terminal) {
        return Err(Error::Protocol("invalid observation or action mask"));
    }
    push_value(line, &v.state)?;
    write!(line, " {}", v.actions.len())?;
    for a in &v.actions {
        write!(line, " {a}")?;
    }
    Ok(())
}

pub(super) struct Fields<'a>(SplitAsciiWhitespace<'a>);

impl<'a> Fields<'a> {
    pub fn new(line: &'a str) -> Self {
        Self(line.split_ascii_whitespace())
    }
    pub fn next(&mut self) -> Result<&'a str> {
        self.0.next().ok_or(Error::Protocol("missing field"))
    }
    pub fn field<T: FromStr>(&mut self) -> Result<T> {
        self.next()?
            .parse()
            .map_err(|_| Error::Protocol("invalid field"))
    }
    pub fn finish(mut self) -> Result<()> {
        if self.0.next().is_some() {
            Err(Error::Protocol("unexpected extra fields"))
        } else {
            Ok(())
        }
    }
    fn count(&mut self) -> Result<usize> {
        let n = self.field()?;
        if n > MAX_ITEMS {
            return Err(Error::Protocol("too many entries"));
        }
        Ok(n)
    }
    fn space(&mut self) -> Result<Space> {
        match self.next()? {
            "d" => Ok(Space::Discrete(self.field()?)),
            "b" => {
                let n = self.count()?;
                let bounds = (0..n)
                    .map(|_| Ok([self.field()?, self.field()?]))
                    .collect::<Result<_>>()?;
                Ok(Space::Box(bounds))
            }
            _ => Err(Error::Protocol("unsupported space")),
        }
    }

    pub fn spec(mut self) -> Result<Spec> {
        if self.next()? != VERSION {
            return Err(Error::Protocol("wrong protocol version"));
        }
        let spec = Spec {
            id: self.next()?.to_owned(),
            max_steps: NonZeroUsize::new(self.field()?),
            observation: self.space()?,
            action: self.space()?,
        };
        self.finish()?;
        if !spec.valid() || !spec.id.bytes().all(|b| b.is_ascii_graphic()) {
            return Err(Error::Protocol("invalid task specification"));
        }
        Ok(spec)
    }

    pub fn rng(&mut self) -> Result<Rng> {
        Rng::from_state([self.field()?, self.field()?, self.field()?, self.field()?])
            .ok_or(Error::Protocol("invalid random stream"))
    }

    pub fn value(&mut self, space: &Space) -> Result<Value> {
        let value = match space {
            Space::Discrete(_) => Value::Index(self.field()?),
            Space::Box(bounds) => Value::Vector(
                (0..bounds.len())
                    .map(|_| self.field())
                    .collect::<Result<_>>()?,
            ),
        };
        if !space.contains(&value) {
            return Err(Error::Protocol("value outside space"));
        }
        Ok(value)
    }

    pub fn frame(mut self, spec: &Spec, terminal: bool) -> Result<Frame> {
        let state = self.value(&spec.observation)?;
        let n = self.count()?;
        let actions = (0..n).map(|_| self.field()).collect::<Result<_>>()?;
        self.finish()?;
        let obs = Frame { state, actions };
        if !obs.valid(spec, terminal) {
            return Err(Error::Protocol("invalid action mask"));
        }
        Ok(obs)
    }

    pub fn reply(&mut self, sequence: u64, tag: &str) -> Result<Rng> {
        if self.field::<u64>()? != sequence {
            return Err(Error::Protocol("response out of order"));
        }
        match self.next()? {
            "err" => Err(Error::Worker(self.0.by_ref().collect::<Vec<_>>().join(" "))),
            status if status == tag => self.rng(),
            _ => Err(Error::Protocol("unexpected reply type")),
        }
    }
}
