# Test a Variational Formula for a Raw Backup

Freeze this contract before running the examples. Use a finite action list, finite scalar scores Q, a normalized prior p, and a fixed penalty λ > 0. First restrict to positive prior support. Let π maximize `π·Q − λ KL(p || π)` and put `R = π·Q`.

1. Prove or refute `R = max_ν [ν·Q − λ(1 − (Σ √(pᵢνᵢ))²)]` on the same simplex. Identify the score derivative and distinguish it from the policy. Check equality, curvature, and the error of holding a supporting plane fixed.
2. Allow zero prior actions in the simplex separately. Analyze below, at, and above contact with a missing action. Check limits from positive priors. Compare with removing actions and conditioning the prior.
3. Find the conditions for composing the result on fixed graphs. Try to invalidate it under signed continuation, moving penalties or support, and other policy or value conventions. Check the implementation and primary literature before attributing novelty.

Use standard library tests with rational arithmetic for exact examples. Prefer constructing scores from chosen policies and normalizers to fitting a numerical root. Keep any transcendental comparison separate. A numerical example cannot establish the general theorem. No simulation, learned model, hardware claim, or change of defaults is in scope.
