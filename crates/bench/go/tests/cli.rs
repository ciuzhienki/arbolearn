//! System tests for the Go engine and the paired match runner.

use std::io::{self, Write};
use std::process::{Command, Stdio};

const GTP: &str = env!("CARGO_BIN_EXE_gtp");
const ABTEST: &str = env!("CARGO_BIN_EXE_abtest");

fn session(args: &[&str], input: &str) -> io::Result<String> {
    let mut child = Command::new(GTP)
        .args(["--seed", "7", "--visits", "8"])
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| io::Error::other("no stdin"))?;
    stdin.write_all(input.as_bytes())?;
    drop(stdin);
    let output = child.wait_with_output()?;
    assert!(output.status.success(), "{output:?}");
    String::from_utf8(output.stdout).map_err(io::Error::other)
}

#[test]
fn gtp_preserves_ids_and_recovers_from_bad_commands() -> io::Result<()> {
    let commands = [
        ("# start", ""),
        ("1 protocol_version # comment", "=1 2\n\n"),
        ("name", "= arbolearn\n\n"),
        ("version", concat!("= ", env!("CARGO_PKG_VERSION"), "\n\n")),
        ("known_command play", "= true\n\n"),
        ("known_command jump", "= false\n\n"),
        ("2 jump", "?2 unknown command\n\n"),
        ("boardsize 3", "=\n\n"),
        ("boardsize 1", "? unacceptable size\n\n"),
        ("komi 0.5", "=\n\n"),
        ("komi bad", "? syntax error\n\n"),
        ("komi NaN", "? syntax error\n\n"),
        ("komi inf", "? syntax error\n\n"),
        ("play b D1", "? syntax error\n\n"),
        ("play Black b2", "=\n\n"),
        ("3 play white B2", "?3 illegal move\n\n"),
        ("genmove red", "? syntax error\n\n"),
        ("final_score", "= B+8.5\n\n"),
        ("komi 6.5", "=\n\n"),
        ("play w B2", "? illegal move\n\n"),
        ("final_score", "= B+2.5\n\n"),
        ("clear_board", "=\n\n"),
        ("final_score", "= W+6.5\n\n"),
        ("boardsize 4", "=\n\n"),
        ("final_score", "= W+6.5\n\n"),
        ("komi 0", "=\n\n"),
        ("final_score", "= 0\n\n"),
        ("4 quit", "=4\n\n"),
        ("name", ""),
    ];
    let input: String = commands
        .iter()
        .map(|(line, _)| format!("{line}\n"))
        .collect();
    let expected: String = commands.iter().map(|(_, reply)| *reply).collect();
    assert_eq!(session(&[], &input)?, expected);
    Ok(())
}

#[test]
fn requesting_the_same_color_after_one_pass_keeps_play_open() -> io::Result<()> {
    // On an empty board the random player always chooses a stone.
    let reply = session(
        &["--random"],
        "boardsize 3\nplay b pass\ngenmove b\nfinal_score\nplay w pass\nplay b pass\ngenmove b\ngenmove w\n",
    )?;
    assert!(
        reply.ends_with("= B+1.5\n\n=\n\n=\n\n= pass\n\n= pass\n\n"),
        "{reply}"
    );
    Ok(())
}

#[test]
fn gtp_plays_its_generated_move_and_stops_after_two_passes() -> io::Result<()> {
    for args in [
        &["--random"][..],
        &["--keyless", "--extend", "4", "--jitter"],
    ] {
        let reply = session(
            args,
            "boardsize 3\ngenmove white\nfinal_score\nplay b pass\nplay w pass\ngenmove b\n",
        )?;
        let moves: Vec<_> = reply.split("\n\n").collect();
        let ["=", vertex, "= W+16.5", "=", "=", "= pass", ""] = moves.as_slice() else {
            return Err(io::Error::other(format!("{args:?}: {reply}")));
        };
        assert!(matches!(
            vertex.as_bytes(),
            [b'=', b' ', b'A'..=b'C', b'1'..=b'3']
        ));
    }
    Ok(())
}

#[test]
fn paired_games_report_the_first_setting_and_black_separately() -> io::Result<()> {
    for comparison in ["keys", "random", "extend", "same"] {
        let output = Command::new(ABTEST)
            .args([
                "--pairs",
                "1",
                "--visits",
                "2",
                "--pairs-out",
                "--compare",
                comparison,
            ])
            .output()?;
        assert!(output.status.success(), "{output:?}");
        let text = String::from_utf8_lossy(&output.stdout);
        let (pair, summary) = text
            .split_once('\n')
            .ok_or_else(|| io::Error::other("missing summary"))?;
        // Half-point komi rules out a draw. The second game scores White for the first setting.
        let (first, black) = match pair {
            "pair 0 0" => (0, 50),
            "pair 0 1" => (50, 0),
            "pair 1 0" => (50, 100),
            "pair 1 1" => (100, 50),
            _ => return Err(io::Error::other(format!("invalid pair: {pair}"))),
        };
        assert!(summary.starts_with(&format!("2 games at 2 visits, comparison {comparison}.")));
        assert_eq!(summary.contains("A/A control"), comparison == "same");
        assert!(summary.contains(&format!("first setting wins {first}.0 %")));
        assert!(summary.contains("no interval from identical pair scores"));
        assert!(summary.ends_with(&format!("Black wins {black}.0 %.\n")));
    }
    Ok(())
}

#[test]
fn identical_configurations_are_labeled_before_and_after_the_match() -> io::Result<()> {
    for args in [
        &["--compare", "root", "--candidates", "0", "--visits", "1"][..],
        &["--compare", "root", "--tracking", "--visits", "1"],
        &["--compare", "extend", "--visits", "0"],
    ] {
        let output = Command::new(ABTEST)
            .args(["--pairs", "1"])
            .args(args)
            .output()?;
        assert!(output.status.success(), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stderr).contains("identical settings"));
        assert!(String::from_utf8_lossy(&output.stdout).contains("A/A control"));
    }
    Ok(())
}

#[test]
fn invalid_options_fail_before_play() -> io::Result<()> {
    for (program, args, reason) in [
        (GTP, ["--uct", "--puct"], "choose either"),
        (GTP, ["--visits", "--random"], "--visits"),
        (GTP, ["--playouts", "0"], "--playouts"),
        (GTP, ["--sample-plies", "many"], "--sample-plies"),
        (GTP, ["--extend", "4294967296"], "--extend"),
        (GTP, ["--c-visit", "NaN"], "--c-visit"),
        // Finite by itself, but the Gumbel scale overflows on a reused tree.
        (GTP, ["--c-scale", "1e300"], "--c-scale"),
        (ABTEST, ["--pairs", "0"], "at least one pair"),
        (ABTEST, ["--compare", "other"], "unknown comparison"),
        (ABTEST, ["--fpu", "1"], "require --puct"),
    ] {
        let output = Command::new(program).args(args).output()?;
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains(reason));
        assert!(output.stdout.is_empty());
    }
    Ok(())
}

#[test]
fn invalid_match_options_do_not_print_pair_results() -> io::Result<()> {
    for args in [
        ["--compare", "--pairs-out"],
        ["--seed", "3.14"],
        ["--opening", "243"],
        ["--packet", "0"],
        ["--candidates", "-1"],
        ["--uct", "--misspelled"],
    ] {
        let output = Command::new(ABTEST)
            .args(["--pairs", "1", "--visits", "0"])
            .args(args)
            .output()?;
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(output.stdout.is_empty());
    }
    Ok(())
}
