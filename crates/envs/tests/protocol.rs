//! Validate the wire contract before connecting a learner to a long-running session.

use arbolearn::rl::{End, Env, Step};
use arbolearn::rng::Rng;
use arbolearn_envs::{
    Frame, Space, Spec, Task, Value, make,
    remote::{self, Error, Remote},
};
use std::error::Error as _;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

const LIMIT: Duration = Duration::from_secs(5);

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        drop(self.0.kill());
        drop(self.0.wait());
    }
}

#[test]
fn listener_serves_fresh_sessions_even_after_a_client_disconnects() {
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_worker"))
            .args(["CartPole-v1", "--listen", "127.0.0.1:0"])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut line = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    let addr = line.trim().parse().unwrap();
    let mut a = Remote::connect(addr, LIMIT).unwrap();
    let mut b = Remote::connect(addr, LIMIT).unwrap();
    let mut ra = Rng::new(53);
    let mut rb = ra.clone();
    let initial = a.reset(&mut ra).unwrap();
    assert_eq!(initial, b.reset(&mut rb).unwrap());
    drop(a);
    let step = b.step(&Value::Index(1), &mut rb).unwrap();
    assert_ne!(step.observation, initial);
    let mut c = Remote::connect(addr, LIMIT).unwrap();
    assert_eq!(initial, c.reset(&mut Rng::new(53)).unwrap());
    assert_eq!(ra, rb);
}

#[test]
fn invalid_handshakes_and_deadlines_are_rejected() {
    for bad in [
        "mcts-env/0 id 0 d 3 d 4",
        "mcts-env/1 id 0 v 4 d 2",
        "mcts-env/1 id 0 d 0 d 1",
        "mcts-env/1 id 0 b 1 2 1 d 3",
        "mcts-env/1 id 0 b 65537",
        "mcts-env/1 id 0 b 2 0 -inf 0 1 d 1",
        "mcts-env/1 id 0 b 1 NaN 1 d 1",
        "mcts-env/1 id 0 d 2 d 3 extra",
        "mcts-env/1 id invalid",
        "mcts-env/1 id 0 b 1 0",
        "mcts-env/1 环境 0 d 2 d 3",
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let mut server = listener.accept().unwrap().0;
        writeln!(server, "{bad}").unwrap();
        assert!(
            matches!(Remote::from_stream(client, LIMIT), Err(Error::Protocol(_))),
            "{bad}"
        );
    }
    assert!(matches!(
        Remote::spawn(&mut Command::new("missing-env-worker"), Duration::ZERO),
        Err(Error::Timeout)
    ));
    assert!(matches!(
        Remote::connect("127.0.0.1:1".parse().unwrap(), Duration::ZERO),
        Err(Error::Timeout)
    ));
    let error = Remote::spawn(
        &mut Command::new("invalid/path/to/arbolearn-test-worker"),
        LIMIT,
    )
    .err()
    .unwrap();
    assert!(matches!(error, Error::Io(_)));
    assert!(error.source().is_some());
    assert!(!error.to_string().is_empty());
}

#[derive(Default)]
struct Session(bool);

impl Task for Session {
    fn spec(&self) -> Spec {
        Spec {
            id: "local".into(),
            action: Space::Box(vec![[-1.0, 1.0]]),
            observation: Space::Discrete(3),
            max_steps: None,
        }
    }
}

impl Env for Session {
    type Observation = Frame;
    type Action = Value;
    type Reward = f64;
    type Error = &'static str;

    fn reset(&mut self, _: &mut Rng) -> Result<Frame, Self::Error> {
        if !std::mem::replace(&mut self.0, true) {
            return Err("retry\nthis\rrequest");
        }
        Ok(Frame {
            state: Value::Index(0),
            actions: vec![],
        })
    }

    fn step(&mut self, _: &Value, _: &mut Rng) -> Result<Step<Frame>, Self::Error> {
        Ok(Step {
            end: End::Truncated,
            reward: 2.0,
            discount: 0.5,
            observation: Frame {
                state: Value::Index(2),
                actions: vec![],
            },
        })
    }
}

#[test]
fn worker_errors_need_a_reset_and_truncation_preserves_the_final_frame() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        remote::serve_tcp(Session::default(), listener.accept().unwrap().0).unwrap()
    });
    let mut client = Remote::connect(addr, LIMIT).unwrap();
    let mut rng = Rng::new(7);
    let error = client.reset(&mut rng).unwrap_err();
    assert_eq!(error.to_string(), "environment failed (retry this request)");
    assert!(error.source().is_none());
    let action = Value::Vector(vec![0.5]);
    let error = client.step(&action, &mut rng).unwrap_err();
    assert!(error.source().is_some());
    assert!(error.to_string().contains("reset"));
    client.reset(&mut rng).unwrap();
    let end = client.step(&action, &mut rng).unwrap();
    assert_eq!(end.observation.state, Value::Index(2));
    assert_eq!(end.end, End::Truncated);
    assert_eq!(end.continuation(), 0.5);
    assert!(client.step(&action, &mut rng).is_err());
    drop(client);
    server.join().unwrap();
}

#[test]
fn invalid_requests_are_rejected_before_the_next_step() {
    for line in [
        "2 reset 1 2 3 4\n",
        "1 unknown 1 2 3 4\n",
        "1 reset 0 0 0 0\n",
        "1 reset 1 2 3 4 extra\n",
        "1 reset 1 2 3 4\n2 step 1 2 3 4 4\n",
        "1 step 1 2 3 4 1\n",
        "1 reset 1 2 3 4",
    ] {
        let mut got = Vec::new();
        let err =
            remote::serve(make("CliffWalking-v1").unwrap(), line.as_bytes(), &mut got).unwrap_err();
        assert!(!err.to_string().is_empty());
        assert!(!String::from_utf8(got).unwrap().contains(" step "));
    }
}
