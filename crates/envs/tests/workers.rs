//! Exercise actual OS processes and sockets. All network traffic stays on loopback.

#![cfg(test)]

use arbolearn::rl::{
    BatchInput, BatchPolicy, Decision, Discrete, End, Env, RunnerPool, collect_batch,
};
use arbolearn::rng::Rng;
use arbolearn_envs::{
    Error, Frame, IDS, Task, Value, make,
    remote::{self, Remote},
};
use std::collections::HashSet;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::process::Command;
use std::time::Duration;

const TIMEOUT: Duration = Duration::from_secs(10);

fn worker(id: &str) -> Remote {
    Remote::spawn(Command::new(env!("CARGO_BIN_EXE_worker")).arg(id), TIMEOUT).unwrap()
}

struct Random;

impl BatchPolicy<Frame> for Random {
    type Action = Value;
    type Info = usize;
    type Error = ();
    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<Frame>],
    ) -> Result<Vec<Decision<Value, usize>>, ()> {
        Ok(inputs
            .iter_mut()
            .map(|i| {
                let info = i.lane();
                let (obs, rng) = i.parts();
                let action = if obs.actions.is_empty() {
                    Value::Vector(vec![(rng.open01() * 2.0 - 1.0) as f32])
                } else {
                    Value::Index(obs.actions[rng.index(obs.actions.len()).unwrap()])
                };
                Decision { action, info }
            })
            .collect())
    }
}

#[test]
fn real_processes_and_local_runners_produce_identical_trajectories() {
    let mut ids = HashSet::new();
    let mut native = Vec::new();
    let mut tasks = Vec::new();
    for (index, &id) in IDS.iter().enumerate() {
        let task = make(id).unwrap();
        let client = worker(id);
        assert_eq!(task.spec(), client.spec());
        assert!(ids.insert(client.child_id().unwrap()));
        tasks.push(client.runner(index as u64));
        native.push(task.runner(index as u64));
    }
    let mut pool = RunnerPool::new(tasks).unwrap();
    let (mut actual, mut expected) = (Vec::new(), Vec::new());
    for horizon in [1, 233, 83] {
        pool.collect(&mut Random, horizon, &mut actual).unwrap();
        collect_batch(&mut native, &mut Random, horizon, &mut expected).unwrap();
        assert_eq!(actual, expected);
    }
    for (worker, local) in pool.into_runners().into_iter().zip(native) {
        assert_eq!(worker.unwrap().state(), local.state());
    }
}

fn loopback(f: impl FnOnce(TcpStream) + Send + 'static) -> (Remote, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || f(listener.accept().unwrap().0));
    (Remote::connect(address, TIMEOUT).unwrap(), handle)
}

#[test]
fn tcp_rejection_takes_no_action_and_the_first_terminal_closes_the_episode() {
    let (client, handle) =
        loopback(|socket| remote::serve_tcp(make("CliffWalking-v1").unwrap(), socket).unwrap());
    assert!(client.child_id().is_none());
    let mut task = client.typed::<Discrete<usize, usize>, usize>().unwrap();
    let mut rng = Rng::new(713);
    assert!(matches!(
        task.step(&0, &mut rng),
        Err(remote::Error::Task(Error::NeedsReset))
    ));
    assert_eq!(task.reset(&mut rng).unwrap().state, 36);
    assert!(matches!(
        task.step(&4, &mut rng),
        Err(remote::Error::Task(Error::InvalidAction))
    ));
    assert_eq!(task.step(&0, &mut rng).unwrap().observation.state, 24);
    for _ in 0..11 {
        task.step(&1, &mut rng).unwrap();
    }
    let end = task.step(&2, &mut rng).unwrap();
    assert_eq!(end.end, End::Terminated);
    assert!(end.observation.actions.is_empty());
    assert!(task.step(&2, &mut rng).is_err());
    assert_eq!(task.reset(&mut rng).unwrap().state, 36);
    drop(task);
    handle.join().unwrap();
}

fn reply(socket: &mut TcpStream, message: &str) {
    let mut line = String::new();
    BufReader::new(socket.try_clone().unwrap())
        .read_line(&mut line)
        .unwrap();
    assert!(!line.is_empty());
    writeln!(socket, "{message}").unwrap();
}

#[test]
fn invalid_responses_do_not_advance_rng_or_allow_reusing_a_stale_session() {
    for response in [
        "2 reset 1 2 3 4 1 1 0",
        "1 reset 0 0 0 0 1 1 0",
        "1 reset 1 2 3 4 5 1 0",
        "1 reset 1 2 3 4 1 2 0 0",
        "1 reset 1 2 3 4 1 2 0 2",
        "1 reset 1 2 3 4 1 1 0 extra",
        "1 reset 1 2 3 4 1 9999999",
        "1 step 1 2 3 4",
        "1 reset 1 2 3",
    ] {
        let (mut client, handle) = loopback(move |mut s| {
            writeln!(s, "mcts-env/1 tiny 10 d 3 d 2").unwrap();
            reply(&mut s, response);
        });
        let mut rng = Rng::new(9);
        assert!(matches!(
            client.reset(&mut rng),
            Err(remote::Error::Protocol(_))
        ));
        assert_eq!(rng, Rng::new(9));
        assert!(!client.is_connected());
        assert!(matches!(client.reset(&mut rng), Err(remote::Error::Closed)));
        handle.join().unwrap();
    }
}

#[test]
fn application_error_can_reset_and_invalid_rewards_close_the_connection() {
    let (mut client, handle) = loopback(|mut s| {
        writeln!(s, "mcts-env/1 tiny 3 d 4 d 2").unwrap();
        reply(&mut s, "1 err try again");
        reply(&mut s, "2 reset 1 2 3 4 1 1 1");
        reply(&mut s, "3 step 4 3 2 1 c NaN 1 2 1 0");
    });
    let mut rng = Rng::new(7);
    assert!(
        matches!(client.reset(&mut rng),Err(remote::Error::Worker(message)) if message=="try again")
    );
    assert_eq!(client.reset(&mut rng).unwrap().actions, vec![1]);
    assert!(matches!(
        client.step(&Value::Index(0), &mut rng),
        Err(remote::Error::Task(Error::InvalidAction))
    ));
    assert!(matches!(
        client.step(&Value::Index(1), &mut rng),
        Err(remote::Error::Protocol(_))
    ));
    assert_eq!(rng.state(), [1, 2, 3, 4]);
    assert!(!client.is_connected());
    handle.join().unwrap();
}

#[test]
fn timeout_interrupts_a_partial_handshake() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (mut socket, _) = listener.accept().unwrap();
    socket.write_all(b"mcts-env/1 partial").unwrap();
    assert!(matches!(
        Remote::from_stream(stream, Duration::from_millis(80)),
        Err(remote::Error::Timeout)
    ));
}

#[test]
fn command_line_listener_isolates_sessions_and_accepts_replacements() {
    struct Server(std::process::Child);
    impl Drop for Server {
        fn drop(&mut self) {
            drop(self.0.kill());
            drop(self.0.wait());
        }
    }
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_worker"))
            .args(["CartPole-v1", "--listen", "127.0.0.1:0"])
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut address = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut address)
        .unwrap();
    let address = address.trim().parse().unwrap();
    let open = |seed| Remote::connect(address, TIMEOUT).unwrap().runner(seed);
    let local = |seed| make("CartPole-v1").unwrap().runner(seed);
    let mut expected = vec![local(41), local(73), local(91)];
    let mut pool = RunnerPool::new([open(41), open(73), open(91)]).unwrap();
    let (mut actual_rows, mut local_rows) = (Vec::new(), Vec::new());
    for (round, horizon) in [7, 67, 123].into_iter().enumerate() {
        if round == 1 {
            pool.replace(1, open(113)).unwrap();
            expected[1] = local(113);
        }
        pool.collect(&mut Random, horizon, &mut actual_rows)
            .unwrap();
        collect_batch(&mut expected, &mut Random, horizon, &mut local_rows).unwrap();
        assert_eq!(actual_rows, local_rows);
    }
    for (remote, local) in pool.into_runners().into_iter().zip(expected) {
        assert_eq!(remote.unwrap().state(), local.state());
    }
}
