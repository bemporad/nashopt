""" Generate a random linear-quadratic variational generalized Nash equilibrium problem (LQ-GNEP)
with N players of dimensions (n1,n2,...,nN) and given monotonicity constant mu, in accordance with
Lemma 4.2 in [1].

[1] A. Bemporad, T. Tatarenko, "Learning Parametric Monotone Games," arXiv preprint 2609.02494, 2026.
https://arxiv.org/abs/2609.02494

(C) 2026 A. Bemporad
"""

import numpy as np
from .gnep_lq import GNEP_LQ

def generate_random(
    dim: list[int],
    m: int,
    m_act: int,
    q: int = 0,
    n_box: int = 0,
    n_box_act: int = 0,
    seed: int | None = None,
    mu: float = 0., # desired monotonicity constant, set mu = 0 for merely monotone GNEs
    inactive_slack_min: float = 0.5,
    inactive_slack_max: float = 1.5,
    lambda_min: float = 0.5,
    lambda_max: float = 1.5,
    box_slack_min: float = 0.5,
    box_slack_max: float = 1.5,
    mu_scale: float = 1.0,
    solver: str = "dr_daqp",
    verbose: bool = False
    ):
    """
    Generate a linear-quadratic generalized Nash equilibrium problem.

    There are N = len(dim) agents, agent i having dim[i] variables, so the aggregate
    variable is

        x = col(x_1, ..., x_N) in R^nvar, x_i in R^(dim[i]), nvar = sum(dim).

    Each agent i minimizes

        J_i(x) = 0.5 x^T Q_i x + c_i^T x_i

    w.r.t. x_i given x_-i, where the block of Q_i associated with x_i is symmetric positive
    semidefinite, so that J_i is convex in x_i, and c_i is a linear term.

    The pseudogradient matrix G (Q_i collects the rows of G associated with x_i) has symmetric
    part S = 0.5*(G+G.T) with min eigenvalue mu, built as follows:

    - mu >= 0: S = C'C + (mu - lambda_min(C'C)) I, with C random upper triangular. Every
      diagonal block S_ii is positive semidefinite.
    - mu < 0: the previous construction can make the diagonal blocks S_ii indefinite (for
      scalar players, S_11 = C_11^2 - lambda_min(C'C) + mu is negative in most draws), so
      instead S = mu u u' + t P, where u is the eigenvector of C'C associated with
      lambda_min(C'C), with each block rescaled so that ||u_i||^2 = dim[i]/nvar,
      P = Pi (C'C + I) Pi, Pi = I - u u', and t >= 1 is the smallest scaling (times 1 + 1e-6)
      such that every block S_ii = mu u_i u_i' + t P_ii is positive semidefinite, i.e.,
      t >= -mu u_i' P_ii^{-1} u_i. As P_ii >= I - u_i u_i', t <= max(1, -mu max_i dim[i]/(nvar-dim[i]))
      up to the factor 1 + 1e-6. The eigenvalues of S are mu (eigenvector u) and values >= t > 0.
      Requires N >= 2, as a single player with mu < 0 would have a nonconvex cost.

    The shared constraints are

        A x <= b,
        E x  = h.

    The function constructs a known variational GNE x_star with exactly m_act active inequality constraints.

    Parameters
    ----------
    dim : list of int
        Number of decision variables per agent, dim[i] for agent i. N = len(dim).
    m : int
        Number of shared inequality constraints.
    m_act : int
        Number of active inequalities at the constructed variational GNE.
    q : int, default 0
        Number of shared equality constraints.
    n_box : int
        Number of decision variables (out of nvar) that get finite box constraints.
        The remaining nvar - n_box variables are left unbounded.
    n_box_act : int
        Number of box constraints active at x_star, out of n_box (each active either
        at its lower or upper bound, chosen at random).
    seed : int or None
        Random seed.
    mu : float
        Min eigenvalue of 0.5*(G+G.T), i.e., the monotonicity constant. If mu < 0, the game is
        not monotone, but each J_i is still convex in x_i (see above).
    inactive_slack_min, inactive_slack_max : float
        Range for strictly positive slacks of inactive inequalities.
    lambda_min, lambda_max : float
        Range for strictly positive multipliers of active inequality constraints and
        active box constraints.
    box_slack_min, box_slack_max : float
        Range for strictly positive slacks of the inactive side of box constraints
        (both sides, for variables with inactive box constraints).
    mu_scale : float
        Scale for equality multipliers.
    verbose : bool
        If True, print the monotonicity check (min eigenvalue of 0.5*(G+G.T) and min eigenvalue of Q_i) for every agent, via np.linalg.eigvalsh). Off by default, since it is only a
        diagnostic and the eigenvalue computations add cost for large nvar.

    Returns
    -------
    data : dict
        Dictionary containing the generated LQ-GNEP data.
    """

    N = len(dim)
    if N <= 0:
        raise ValueError("dim must be nonempty.")
    if any(ni <= 0 for ni in dim):
        raise ValueError("all entries of dim must be positive.")
    if m < 0:
        raise ValueError("m must be nonnegative.")
    if q < 0:
        raise ValueError("q must be nonnegative.")
    if not (0 <= m_act <= m):
        raise ValueError("m_act must satisfy 0 <= m_act <= m.")
    if mu < 0 and N < 2:
        raise ValueError("mu < 0 requires at least two players (player convexity).")

    nvar = sum(dim)
    if not (0 <= n_box <= nvar):
        raise ValueError("n_box must satisfy 0 <= n_box <= nvar.")
    if not (0 <= n_box_act <= n_box):
        raise ValueError("n_box_act must satisfy 0 <= n_box_act <= n_box.")

    offsets = np.concatenate(([0], np.cumsum(dim)))
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------
    # 1. Choose a target variational equilibrium.
    # ------------------------------------------------------------
    x_star = rng.standard_normal(nvar)

    # ------------------------------------------------------------
    # 2. Generate quadratic cost matrices Q_i.
    #
    # mu >= 0: G = C'C + D - D' + (mu-lambda_min(C'C))*I
    # mu < 0:  G = mu*u*u' + t*P + D - D', see the docstring
    # ------------------------------------------------------------
    
    C = rng.standard_normal((nvar, nvar))
    mask_C = np.triu(np.ones((nvar, nvar), dtype=bool))
    C = np.where(mask_C, C, 0.0) # Make block upper triangular
    CtC = C.T @ C
    
    block_id = np.repeat(np.arange(N), dim)
    block_mask_D = block_id[:, None] < block_id[None, :]
    D = rng.standard_normal((nvar, nvar))
    D = np.where(block_mask_D, D, 0.0) # Make block strictly lower triangular
        
    if mu >= 0:
        eig_min = np.linalg.eigvalsh(CtC).min()
        G = CtC + D - D.T + (mu - eig_min) * np.eye(nvar) # Pseudogradient matrix
    else:
        # Non-monotone case: keep min eig(S) = mu and every diagonal block S_ii PSD
        u = np.linalg.eigh(CtC)[1][:, 0]
        for i in range(N):
            si, ei = offsets[i], offsets[i + 1]
            nu = np.linalg.norm(u[si:ei])
            if nu > 0.0:
                u[si:ei] *= np.sqrt(dim[i] / nvar) / nu
            else:
                u[si:ei] = np.sqrt(1.0 / nvar)
        Pi = np.eye(nvar) - np.outer(u, u)
        P = Pi @ (CtC + np.eye(nvar)) @ Pi
        P = 0.5 * (P + P.T)
        t = 1.0
        for i in range(N):
            si, ei = offsets[i], offsets[i + 1]
            ui = u[si:ei]
            t = max(t, -mu * float(ui @ np.linalg.solve(P[si:ei, si:ei], ui)))
        t *= 1.0 + 1e-6
        S = mu * np.outer(u, u) + t * P
        G = S + D - D.T # Pseudogradient matrix
    
    Q_agents = []
    for i in range(N):
        Qi = np.zeros((nvar, nvar))
        si, ei = offsets[i], offsets[i + 1]
        Qi[si:ei, si:ei] = G[si:ei, si:ei]
        Qi[si:ei, :si]   = 2.0 * G[si:ei, :si]
        Qi[si:ei, ei:]   = 2.0 * G[si:ei, ei:]
        Q_agents.append(Qi)

    if verbose:
        eig_min_shifted = np.linalg.eigvalsh(0.5 * (G + G.T)).min()
        print(f"Monotonicity check: min eigenvalue of 0.5*(G+G.T) = {eig_min_shifted:.4e}")
        eig_min_Q = [np.linalg.eigvalsh(Q_agents[i][offsets[i]:offsets[i + 1], offsets[i]:offsets[i + 1]]).min() for i in range(N)]
        print(f"Monotonicity check: min eigenvalue of Q_i = {[f'{l:.4e}' for l in eig_min_Q]}")

    # ------------------------------------------------------------
    # 5. Generate inequality constraints A x <= b.
    # ------------------------------------------------------------
    A = rng.standard_normal((m, nvar))

    active = np.arange(m_act)
    inactive = np.arange(m_act, m)

    b = A @ x_star

    if m_act < m:
        slacks = rng.uniform(
            inactive_slack_min,
            inactive_slack_max,
            size=m - m_act,
        )
        b[inactive] += slacks
    else:
        slacks = np.zeros(0)

    # ------------------------------------------------------------
    # 6. Generate equality constraints E x = h.
    # ------------------------------------------------------------
    if q > 0:
        E = rng.standard_normal((q, nvar))
        h = E @ x_star
        mu_star = mu_scale * rng.standard_normal(q)
    else:
        E = np.zeros((0, nvar))
        h = np.zeros(0)
        mu_star = np.zeros(0)

    # ------------------------------------------------------------
    # 7. Choose inequality multipliers.
    #
    # Active constraints get strictly positive multipliers.
    # Inactive constraints get zero multipliers.
    # ------------------------------------------------------------
    lambda_star = np.zeros(m)

    if m_act > 0:
        lambda_star[active] = rng.uniform(lambda_min, lambda_max, size=m_act)

    # ------------------------------------------------------------
    # 7b. Generate box constraints lb <= x <= ub, with n_box_act active at x_star.
    # ------------------------------------------------------------
    lb = -np.inf * np.ones(nvar)
    ub = np.inf * np.ones(nvar)
    lam_lb = np.zeros(nvar)
    lam_ub = np.zeros(nvar)

    box_idx = rng.choice(nvar, size=n_box, replace=False)
    box_act_idx = rng.choice(box_idx, size=n_box_act, replace=False) if n_box > 0 else np.zeros(0, dtype=int)
    box_inact_idx = np.setdiff1d(box_idx, box_act_idx)

    for j in box_act_idx:
        j = int(j)
        if rng.uniform() < 0.5:
            # active lower bound
            lb[j] = x_star[j]
            ub[j] = x_star[j] + rng.uniform(box_slack_min, box_slack_max)
            lam_lb[j] = rng.uniform(lambda_min, lambda_max)
        else:
            # active upper bound
            ub[j] = x_star[j]
            lb[j] = x_star[j] - rng.uniform(box_slack_min, box_slack_max)
            lam_ub[j] = rng.uniform(lambda_min, lambda_max)

    for j in box_inact_idx:
        j = int(j)
        lb[j] = x_star[j] - rng.uniform(box_slack_min, box_slack_max)
        ub[j] = x_star[j] + rng.uniform(box_slack_min, box_slack_max)

    # ------------------------------------------------------------
    # 8. Choose linear cost terms c so that stationarity holds:
    #
    #     G x_star + c + A.T lambda_star + E.T mu_star - lam_lb + lam_ub = 0.
    #
    # Therefore:
    #
    #     c = -G x_star - A.T lambda_star - E.T mu_star + lam_lb - lam_ub.
    # ------------------------------------------------------------
    c = -G @ x_star - A.T @ lambda_star - E.T @ mu_star + lam_lb - lam_ub

    # Split c into agent-wise linear terms c_i.
    c_agents = []
    for i in range(N):
        si, ei = offsets[i], offsets[i + 1]
        ci = np.random.standard_normal(nvar)
        ci[si:ei] = c[si:ei]
        c_agents.append(ci)

    gnep_lq_prob = GNEP_LQ(list(dim), Q_agents, c_agents, lb=lb, ub=ub, A=A, b=b, Aeq=E, beq=h, variational=True, solver=solver)

    # ------------------------------------------------------------
    # 9. Diagnostics.
    # ------------------------------------------------------------
    ineq_residual = A @ x_star - b
    eq_residual = E @ x_star - h
    box_lb_residual = lb[np.isfinite(lb)] - x_star[np.isfinite(lb)]
    box_ub_residual = x_star[np.isfinite(ub)] - ub[np.isfinite(ub)]
    stationarity = G @ x_star + c + A.T @ lambda_star + E.T @ mu_star - lam_lb + lam_ub

    detected_active = np.where(np.abs(ineq_residual) <= 1e-8)[0]

    data = {
        # Dimensions
        "N": N,
        "dims": dim,
        "nvar": nvar,
        "m": m,
        "m_act": m_act,
        "q": q,
        "n_box": n_box,
        "n_box_act": n_box_act,

        # Pseudogradient matrix
        "G": G,

        # Constructed vGNE
        "x_star": x_star,
        "lambda_star": lambda_star,
        "mu_star": mu_star,
        "lb": lb,
        "ub": ub,
        "lam_lb": lam_lb,
        "lam_ub": lam_ub,

        # Active-set information
        "active": active,
        "inactive": inactive,
        "inactive_slacks": slacks,
        "box_active_idx": box_act_idx,
        "box_inactive_idx": box_inact_idx,

        # Diagnostics
        "ineq_residual": ineq_residual,
        "eq_residual": eq_residual,
        "box_lb_residual": box_lb_residual,
        "box_ub_residual": box_ub_residual,
        "stationarity_residual": stationarity,
        "stationarity_residual_norm": np.linalg.norm(stationarity),
        "eq_residual_norm": np.linalg.norm(eq_residual),
        "detected_active": detected_active,
    }

    return gnep_lq_prob, data