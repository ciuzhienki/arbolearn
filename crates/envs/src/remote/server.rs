//! A connection owns one environment. It never executes code or selects a task from incoming messages.

use super::codec::{self, Fields};
use super::{Error, Result};
use crate::{Frame, Task, Value};
use arbolearn::rl::End;
use std::fmt::{Display, Write as _};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::net::TcpStream;

fn explain(error: impl Display) -> String {
    error
        .to_string()
        .chars()
        .take(1024)
        .map(|c| if c.is_ascii_graphic() { c } else { ' ' })
        .collect()
}

/// Serve a fixed task over a pair of streams until EOF. Use [`crate::catalog::Erased`] to serve a typed task.
/// Protocol errors close the session. A task error allows a fresh reset on the same connection.
pub fn serve<T>(mut env: T, mut input: impl BufRead, mut output: impl Write) -> Result<()>
where
    T: Task<Observation = Frame, Action = Value>,
    T::Error: Display,
{
    let spec = env.spec();
    codec::send(&mut output, &codec::describe(&spec)?)?;
    let mut sequence = 0u64;
    let mut legal: Option<Vec<usize>> = None;
    while let Some(line) = codec::read(&mut input)? {
        let mut request = Fields::new(&line);
        sequence = sequence.checked_add(1).ok_or(Error::Closed)?;
        if request.field::<u64>()? != sequence {
            return Err(Error::Protocol("request out of order"));
        }
        let op = request.next()?;
        let mut rng = request.rng()?;
        let result = match op {
            "reset" => {
                request.finish()?;
                env.reset(&mut rng).map(|obs| {
                    (
                        format!("{sequence} reset {}", codec::words(&rng)),
                        obs,
                        End::Continuing,
                    )
                })
            }
            "step" => {
                let action = request.value(&spec.action)?;
                request.finish()?;
                super::check_action(&spec, legal.as_deref(), &action)?;
                env.step(&action, &mut rng).map(|row| {
                    let label = match row.end {
                        End::Continuing => "c",
                        End::Truncated => "x",
                        End::Terminated => "t",
                    };
                    let header = format!(
                        "{sequence} step {} {label} {:e} {:e}",
                        codec::words(&rng),
                        row.reward,
                        row.discount
                    );
                    (header, row.observation, row.end)
                })
            }
            _ => return Err(Error::Protocol("unknown operation")),
        };
        let mut response = String::new();
        match result {
            Ok((header, obs, end)) => {
                response = header;
                codec::push_frame(&mut response, &obs, &spec, end == End::Terminated)?;
                legal = (!end.done()).then_some(obs.actions);
            }
            Err(e) => {
                legal = None;
                write!(response, "{sequence} err {}", explain(e))?;
            }
        }
        codec::send(&mut output, &response)?;
    }
    Ok(())
}

/// Serve one established, trusted connection. The caller controls the listener, session limits, and authentication.
pub fn serve_tcp<T>(env: T, socket: TcpStream) -> Result<()>
where
    T: Task<Observation = Frame, Action = Value>,
    T::Error: Display,
{
    socket.set_nodelay(true)?;
    serve(
        env,
        BufReader::new(socket.try_clone()?),
        BufWriter::new(socket),
    )
}
