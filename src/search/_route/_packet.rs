//! Continuations for packet routing. A frame waits for just one child at a time.
//! A path entry identifies the edge for backup. A frame also remembers its siblings and spill.

use super::{Environment, Interior, Kind, NONE, Request, RootPolicy, Search, Source, Spill, Step};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Allocation {
    #[default]
    Decision,
    Chance,
    Halving,
    Refine(u32),
}

/// The result of stepping an edge, before charging its parent for the visits that landed.
pub(super) enum Branch {
    Done(u32),
    Enter(u32, u32),
    Request(crate::search::Token),
}

#[derive(Debug, Default)]
struct Frame {
    node: u32,
    /// Number of saved positions up to this frame, zero only for the borrowed root.
    states: usize,
    allocation: Allocation,
    blocked: Vec<u32>,
    illegal: Vec<u32>,
    units: Vec<(u32, u32)>,
    cursor: usize,
    /// Count offered to the child we are waiting for.
    offered: u32,
    remaining: u32,
    unused: u32,
    held: u32,
    held_before: u32,
    blocked_before: usize,
}

/// A packet reuses all three allocation buffers at each depth. The states live separately so moving a frame can never move a large board.
#[derive(Debug)]
pub(in crate::search) struct Packet<G> {
    frames: Vec<Frame>,
    states: Vec<G>,
    depth: usize,
}

#[cfg(test)]
impl<G> Packet<G> {
    pub(in crate::search) fn idle(&self) -> bool {
        self.depth == 0 && self.states.is_empty()
    }
}

impl<G> Default for Packet<G> {
    fn default() -> Self {
        Self {
            frames: Vec::new(),
            states: Vec::new(),
            depth: 0,
        }
    }
}

impl<G: Environment> Search<G> {
    /// Place up to the requested visits in depth-first order. Finishing a frame resumes the parent with exactly the visits its child left unplaced.
    pub(super) fn route(
        &mut self,
        node: u32,
        j: u32,
        state: Option<G>,
        stack: &mut Vec<(u32, u32)>,
        requests: &mut Vec<Request<G>>,
    ) -> u32 {
        let mut packet = self.buffers.packet.take().unwrap_or_default();
        if let Some(state) = state {
            packet.states.push(state);
        }
        let mut returned = self.enter(node, j, stack, requests, &mut packet);
        while let Some(level) = packet.depth.checked_sub(1) {
            let Some(frame) = packet.frames.get_mut(level) else {
                break;
            };
            if let Some(left) = returned {
                packet.states.truncate(frame.states);
                self.finish_edge(frame, stack, left);
            }
            returned = match self.next_branch(frame, stack, requests, &mut packet.states) {
                Some((child, visits)) => self.enter(child, visits, stack, requests, &mut packet),
                None => {
                    packet.depth = level;
                    Some(frame.unused + frame.held)
                }
            };
        }
        debug_assert_eq!(packet.depth, 0);
        packet.states.clear();
        self.buffers.packet = Some(packet);
        returned.unwrap_or(j)
    }

    /// Return an immediate result or push a new frame with its first allocation.
    fn enter(
        &mut self,
        node: u32,
        j: u32,
        stack: &[(u32, u32)],
        requests: &mut Vec<Request<G>>,
        packet: &mut Packet<G>,
    ) -> Option<u32> {
        // Step just refreshed the root. Other nodes may have tighter children through another parent since their last backup.
        let at_root = stack.is_empty();
        debug_assert_eq!(at_root, packet.states.is_empty());
        if !at_root && self.store.distinct_bounds() {
            self.refresh_bounds(node);
        }
        let Some(info) = self.store.node(node) else {
            return Some(j);
        };
        match info.kind {
            Kind::Terminal => {
                self.queue_terminal(stack, j, node);
                return Some(0);
            }
            Kind::Awaiting if info.pending != NONE => return Some(j),
            Kind::Awaiting => {
                // A request was cancelled; this visit asks again.
                let token = self.open_path(stack, node);
                let state = packet
                    .states
                    .pop()
                    .unwrap_or_else(|| self.root_state.clone());
                requests.push(Request { token, state });
                if self.config.spill == Spill::Root {
                    self.hold_on(node, stack, j - 1);
                }
                return Some(j - 1);
            }
            Kind::Decision | Kind::Chance => {}
        }
        // An exact node below the root absorbs every visit, as a terminal does.
        if !stack.is_empty() && self.store.exact(node) {
            self.queue(stack, j, Source::Child);
            return Some(0);
        }
        if !info.visited {
            if let Some(n) = self.store.node_mut(node) {
                n.visited = true;
            }
            // The node now counts this visit, before the result reaches the incoming edge, so the edge has absorbed it.
            if let Some(&at) = stack.last() {
                let first = self.buffers.absorbed.claim(at, 1, 1);
                debug_assert_eq!(first, 1);
            }
            self.queue(stack, 1, Source::Cached(node));
            return Some(j.saturating_sub(1));
        }
        let full_support = !at_root || self.root_support_len() == info.len as usize;
        let chance = info.kind == Kind::Chance;
        let scheduled = at_root && !chance && matches!(self.spec.root, RootPolicy::Halving { .. });
        let mut halving = scheduled;
        let refine = at_root && !chance && self.store.distinct_bounds() && self.refine_move();
        let mut keeper = None;
        if packet.frames.len() == packet.depth {
            packet.frames.push(Frame::default());
        }
        let Some(frame) = packet.frames.get_mut(packet.depth) else {
            return Some(j);
        };
        packet.depth += 1;
        let blocked = &mut frame.blocked;
        let illegal = &mut frame.illegal;
        blocked.clear();
        illegal.clear();
        if chance {
            // Exact outcomes need no visits; nature does not optimize, so nothing is pruned.
            if self.store.bounded() {
                self.exact_outcomes_into(node, at_root, blocked);
            }
        } else if self.store.distinct_bounds()
            && (refine || cfg!(debug_assertions) || !self.quiet(node, full_support))
        {
            let mut pruning = std::mem::take(&mut self.buffers.pruning);
            self.prune_into(node, at_root, &mut pruning);
            // A tie can leave open rivals in a general-sum game. Only the
            // keeper's payoff matters once we know which move to play.
            // It might not belong to the surviving halving candidates.
            if refine && pruning.settled {
                keeper = Some(pruning.keeper);
            } else if halving && (!pruning.pruned.is_empty() || !pruning.frozen.is_empty()) {
                halving = self.halving_open(&mut pruning);
            }
            if !halving {
                illegal.extend_from_slice(&pruning.pruned);
                blocked.extend_from_slice(&pruning.pruned);
                // Index rules normally count visits to exact actions. After halving runs out of open candidates, only new information can improve the decision, regardless of the interior rule.
                if scheduled || !self.config.interior.uses_index() {
                    blocked.extend_from_slice(&pruning.frozen);
                }
            }
            debug_assert!(
                !self.quiet(node, full_support)
                    || (pruning.pruned.is_empty() && pruning.frozen.is_empty()),
                "a node that the bound epoch marks quiet prunes or freezes an edge"
            );
            if full_support && pruning.pruned.is_empty() && pruning.frozen.is_empty() {
                let epoch = self.store.bound_epoch;
                if let Some(b) = self.store.bound_mut(node) {
                    b.quiet = epoch;
                }
            }
            self.buffers.pruning = pruning;
        }
        let allocation = if let Some(edge) = keeper {
            Allocation::Refine(edge)
        } else if chance {
            Allocation::Chance
        } else if halving {
            Allocation::Halving
        } else {
            Allocation::Decision
        };
        frame.node = node;
        frame.states = packet.states.len();
        frame.allocation = allocation;
        frame.remaining = j;
        frame.held = 0;
        self.allocate_round(frame);
        None
    }

    fn allocate_round(&mut self, frame: &mut Frame) {
        let node = frame.node;
        let at_root = frame.states == 0;
        let k = frame.remaining;
        let blocked = &mut frame.blocked;
        let illegal = &mut frame.illegal;
        let units = &mut frame.units;
        // Proofs, path checks, and spill can append edges in different orders.
        if !blocked.is_empty() {
            blocked.sort_unstable();
            illegal.sort_unstable();
        }
        match frame.allocation {
            Allocation::Refine(edge) => {
                units.clear();
                units.push((edge, k));
            }
            Allocation::Halving => self.allocate_halving(k, units),
            Allocation::Chance => self.allocate_chance(node, at_root, k, blocked, units),
            Allocation::Decision => match self.config.interior {
                Interior::Tracking | Interior::Regularized => {
                    self.allocate_tracker(node, at_root, k, blocked, illegal, units)
                }
                Interior::Puct { .. } | Interior::Uct { .. } => {
                    self.allocate_index(node, at_root, k, blocked, illegal, units)
                }
            },
        }
        frame.cursor = 0;
        frame.unused = k;
        frame.blocked_before = frame.blocked.len();
        frame.held_before = self.held;
    }

    fn next_branch(
        &mut self,
        frame: &mut Frame,
        stack: &mut Vec<(u32, u32)>,
        requests: &mut Vec<Request<G>>,
        states: &mut Vec<G>,
    ) -> Option<(u32, u32)> {
        let node = frame.node;
        let spill = frame.allocation == Allocation::Decision;
        loop {
            while !self.node_limit_hit
                && let Some(&(edge, x)) = frame.units.get(frame.cursor)
            {
                frame.cursor += 1;
                let child = self.child_of(node, edge);
                let Some(action) = self.store.action(node, edge) else {
                    continue;
                };
                let parent = states.last().unwrap_or(&self.root_state);
                let mut s = parent.clone();
                // The path check comes before the edge is touched: an edge illegal on this path returns its visits for spill, and reaches neither catch-up nor its child.
                let terminal = match s.apply(action) {
                    Step::Legal => None,
                    Step::Illegal => {
                        self.path_answer();
                        frame.blocked.push(edge);
                        frame.illegal.push(edge);
                        continue;
                    }
                    Step::Terminal(u) => {
                        self.path_answer();
                        Some(u)
                    }
                };
                if terminal.is_none() && child != NONE && self.awaits_request(child) {
                    if self.config.spill == Spill::Root {
                        stack.push((node, edge));
                        self.hold_on(child, stack, x);
                        stack.pop();
                    }
                    if spill {
                        frame.blocked.push(edge);
                    }
                    continue;
                }
                let Some(i) = self.store.touch(node, edge) else {
                    continue;
                };
                if child == NONE
                    && let Some(payment) = states.last().unwrap_or(&self.root_state).payment(action)
                {
                    self.store.set_reward(i, payment);
                }
                stack.push((node, edge));
                frame.offered = x;
                let branch = if let Some(u) = terminal {
                    self.queue(stack, x, Source::PathTerminal(u));
                    Branch::Done(0)
                } else if child == NONE {
                    self.expand(i, x, &s, stack)
                } else {
                    self.descend(i, child, x, stack)
                };
                let left = match branch {
                    Branch::Request(token) => {
                        requests.push(Request { token, state: s });
                        x - 1
                    }
                    Branch::Done(left) => left,
                    Branch::Enter(child, 1) if stack.len() == 1 && self.can_follow() => {
                        self.route_single(child, s, stack, requests)
                    }
                    Branch::Enter(child, visits) => {
                        states.push(s);
                        return Some((child, visits));
                    }
                };
                self.finish_edge(frame, stack, left);
            }

            // Halving preserves quotas. Nature returns unused visits without spill.
            let grew = frame.blocked.len() > frame.blocked_before;
            let held = self.held - frame.held_before;
            frame.held += held;
            frame.unused -= held;
            let again = grew || (spill && frame.unused < frame.remaining);
            if self.node_limit_hit || frame.unused == 0 || !again {
                return None;
            }
            frame.remaining = frame.unused;
            self.allocate_round(frame);
        }
    }

    fn finish_edge(&mut self, frame: &mut Frame, stack: &mut Vec<(u32, u32)>, left: u32) {
        let (parent, edge) = stack.pop().unwrap_or((NONE, NONE));
        debug_assert_eq!(parent, frame.node);
        let placed = frame.offered - left;
        self.mark_placed(frame.node, edge, placed, frame.states == 0);
        frame.unused -= placed;
        if self.node_limit_hit {
            return;
        }
        if frame.allocation == Allocation::Decision && left > 0 {
            frame.blocked.push(edge);
        }
        // A temporarily blocked candidate must keep its quota. Lateral spill can leave a shared leaf pending on a different root edge.
        if frame.allocation == Allocation::Halving
            && placed == 0
            && self.flight_of(frame.node, edge) == 0
            && (self.config.spill == Spill::Root || !self.has_requests())
        {
            self.saturate(edge);
            frame.blocked.push(edge);
        }
    }
}
