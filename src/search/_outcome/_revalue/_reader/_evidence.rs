//! Convert visited root actions to features in the root actor's coordinates.

use super::{
    Environment, Error, NodeKind, Outcome, Player, RevaluedAction, TreeProfile, TreeRule, Utility,
};

/// Information available to a root scorer at decision time. All estimates here use the root actor's coordinate. No outcome labels are needed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeEvidence<const N: usize> {
    /// Original prior, accounting for any uniform fallback at the root.
    pub prior: f64,
    /// Positive count of completed visits.
    pub visits: u64,
    /// Original search estimate.
    pub estimate: f64,
    /// Values in the supplied interior rule order. Inside a scorer using [relative values](super::TreeSelector::relative_to_best) each entry is the difference from that column's best visited action.
    pub values: [f64; N],
    /// Whether the search recommended this action before scoring it again.
    pub played: bool,
}

impl<A: Copy + Eq, U: Utility, const N: usize> RevaluedAction<A, U, N> {
    /// Extract features from the actor's perspective, as in
    /// [`Outcome::tree_evidence`]. Useful when fitting on exported branches.
    ///
    /// # Errors
    ///
    /// Reject invalid players, empty columns, zero visits, non-finite values and negative priors.
    pub fn evidence(&self, player: Player, played: Option<A>) -> Result<TreeEvidence<N>, Error> {
        if player >= U::PLAYERS {
            return Err(Error::NoDecision);
        }
        if N == 0 {
            return Err(Error::Dimensions);
        }
        if self.visits == 0 {
            return Err(Error::NoVisits);
        }
        if !self.prior.is_finite()
            || !crate::root::finite(self.estimate)
            || !self.values.iter().copied().all(crate::root::finite)
        {
            return Err(Error::NonFinite);
        }
        if self.prior < 0. {
            return Err(Error::InvalidRule);
        }
        Ok(self.project(player, played))
    }

    // Exported rows are checked above. A completed tree already supplies valid actors, counts, priors, and values at the traversal boundary.
    fn project(&self, player: Player, played: Option<A>) -> TreeEvidence<N> {
        TreeEvidence {
            prior: self.prior,
            visits: self.visits,
            estimate: self.estimate.of(player),
            values: self.values.map(|q| q.of(player)),
            played: played == Some(self.action),
        }
    }
}

type Evidence<A, const N: usize> = Vec<(A, TreeEvidence<N>)>;

impl<'a, G: Environment> Outcome<'a, G> {
    /// Collect inputs for fitting a [`super::TreeSelector`]. Join each action to its external teacher label after search. Use the same rules and search budget when deploying the fitted scorer.
    ///
    /// # Errors
    ///
    /// As for [`Self::revalue_many`].
    pub fn tree_evidence<const N: usize>(
        &self,
        rules: [TreeRule; N],
    ) -> Result<Evidence<G::Action, N>, Error> {
        self.tree_evidence_profiles(rules.map(TreeProfile::from))
    }

    /// Collect the same feature columns as [`super::TreeSelector::from_profiles`].
    ///
    /// # Errors
    ///
    /// As for [`Self::revalue_profiles`].
    pub fn tree_evidence_profiles<const N: usize>(
        &self,
        rules: [TreeProfile; N],
    ) -> Result<Evidence<G::Action, N>, Error> {
        let mut rows = Vec::new();
        self.visit_evidence(rules, |action, _, row| rows.push((action, row)))?;
        Ok(rows)
    }

    pub(super) fn visit_evidence<const N: usize>(
        &self,
        rules: [TreeProfile; N],
        mut visit: impl FnMut(G::Action, G::Utility, TreeEvidence<N>),
    ) -> Result<Player, Error> {
        let NodeKind::Decision(player) = self.root_node().kind() else {
            return Err(Error::NoDecision);
        };
        let played = self.played_action();
        self.read_columns(
            rules,
            |_| Ok(None),
            |edge, prior, values| {
                let q = *values.first().ok_or(Error::Dimensions)?;
                let branch = RevaluedAction::from_edge(edge, prior, values)?;
                visit(branch.action, q, branch.project(player, played));
                Ok(())
            },
        )?;
        Ok(player)
    }
}
