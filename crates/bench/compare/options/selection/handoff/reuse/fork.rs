//! Execute each distinct command once while several policies share the exact same simulator prefix.

use std::ops::ControlFlow;

/// Caller owns the choice state of each policy. Equal commands from the same snapshot must produce the same next snapshot, including any random streams. A clone must be independent. After a split, paths never rejoin. On error discard the whole panel.
pub(super) fn play<'a, S: Clone, P, A: Eq, E, R>(
    start: S,
    players: &'a mut [P],
    mut choose: impl FnMut(&S, &mut P) -> Result<A, E>,
    mut advance: impl FnMut(&mut S, A) -> Result<ControlFlow<R>, E>,
    mut finish: impl FnMut(&mut P, &R),
) -> Result<(), E> {
    let mut open = Vec::new();
    let mut next = Some((start, players.iter_mut().collect::<Vec<_>>()));
    let mut alternatives = Vec::<(A, Vec<&'a mut P>)>::new();
    while let Some((mut cursor, mut members)) = next {
        let Some(first) = members.pop() else { break };
        loop {
            let action = choose(&cursor, first)?;
            let mut kept = 0;
            while let Some(player) = members.get_mut(kept) {
                let command = choose(&cursor, player)?;
                if action == command {
                    kept += 1;
                    continue;
                }
                let other = members.swap_remove(kept);
                if let Some((_, peers)) = alternatives.iter_mut().find(|(a, _)| *a == command) {
                    peers.push(other);
                } else {
                    alternatives.push((command, vec![other]));
                }
            }
            // Keep this path in place. Only siblings need a snapshot
            // and only a nonterminal sibling goes on the stack.
            for (other, peers) in alternatives.drain(..) {
                let mut sibling = cursor.clone();
                match advance(&mut sibling, other)? {
                    ControlFlow::Continue(()) => open.push((sibling, peers)),
                    ControlFlow::Break(result) => {
                        for peer in peers {
                            finish(peer, &result);
                        }
                    }
                }
            }
            if let ControlFlow::Break(result) = advance(&mut cursor, action)? {
                for peer in members {
                    finish(peer, &result);
                }
                finish(first, &result);
                break;
            }
        }
        next = open.pop();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn identical_suffixes_do_not_merge_after_a_disagreement() -> Result<(), &'static str> {
        struct Path<'a>(usize, usize, &'a Cell<usize>);
        impl Clone for Path<'_> {
            fn clone(&self) -> Self {
                self.2.set(self.2.get() + 1);
                Self(self.0, self.1, self.2)
            }
        }
        let mut players =
            [[1, 0, 2], [1, 1, 2], [1, 2, 2], [1, 1, 2]].map(|row| (row.into_iter(), None));
        let copies = Cell::new(0);
        let mut steps = 0;
        play(
            Path(0, 0, &copies),
            &mut players,
            |_, p| p.0.next().ok_or("short policy"),
            |path, a| {
                path.0 += 1;
                path.1 = path.1 * 10 + a;
                steps += 1;
                Ok(if path.0 == 3 {
                    ControlFlow::Break(path.1)
                } else {
                    ControlFlow::Continue(())
                })
            },
            |p, &output| assert!(p.1.replace(output).is_none()),
        )?;
        assert_eq!(players.map(|p| p.1), [102, 112, 122, 112].map(Some));
        assert_eq!((steps, copies.get()), (7, 2));
        Ok(())
    }

    #[test]
    fn a_failed_child_does_not_inherit_another_result() {
        let mut players = [0, 1];
        let result = play(
            (),
            &mut players,
            |_, p| Ok(*p),
            |_, action| {
                if action == 1 {
                    Err("transition")
                } else {
                    Ok(ControlFlow::Break(()))
                }
            },
            |_, _| {},
        );
        assert_eq!(result, Err("transition"));
    }
}
