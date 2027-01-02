//! Serve one fixed native environment on stdio or a loopback socket.
//! Each accepted TCP client receives a new task. Use a tunnel for another host.

use arbolearn_envs::{
    make,
    remote::{serve, serve_tcp},
};
use std::io::Write;
use std::net::{SocketAddr, TcpListener};
use std::time::Duration;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let id = args
        .next()
        .ok_or("usage: worker ID [--listen 127.0.0.1:PORT]")?;
    let initial = make(&id)?;
    match args.next().as_deref() {
        None => serve(initial, std::io::stdin().lock(), std::io::stdout().lock())?,
        Some("--listen") => {
            let addr: SocketAddr = args.next().ok_or("missing bind address")?.parse()?;
            if !addr.ip().is_loopback() || args.next().is_some() {
                return Err("expected only a loopback address".into());
            }
            let listener = TcpListener::bind(addr)?;
            println!("{}", listener.local_addr()?);
            std::io::stdout().flush()?;
            for socket in listener.incoming() {
                let stream = socket?;
                let env = make(&id)?;
                stream.set_read_timeout(Some(Duration::from_secs(300)))?;
                stream.set_write_timeout(Some(Duration::from_secs(30)))?;
                std::thread::Builder::new()
                    .name("worker".into())
                    .spawn(move || {
                        if let Err(e) = serve_tcp(env, stream) {
                            eprintln!("{e}");
                        }
                    })?;
            }
        }
        Some(_) => return Err("unexpected worker arguments".into()),
    }
    Ok(())
}
