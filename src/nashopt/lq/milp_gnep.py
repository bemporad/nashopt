# NashOpt: A Python package for computing Generalized Nash Equilibria (GNE) in noncooperative games.
#
# Mixed-integer linear/quadratic programming (MILP/MIQP) solution method for
# linear-quadratic GNEPs and associated game-design problems.
#
# (C) 2025-2026 Alberto Bemporad


import numpy as np
import time
from types import SimpleNamespace
from .._common.optional_deps import get_gurobi, get_highspy, get_pyscipopt
from .scip_solver import solve_scip

FORMULATIONS = ["bigM", "alpha"]
# Default early-stopping target of the "alpha" formulation:
# alpha_target = min(1, max(ALPHA_TARGET_MIN, ALPHA_TARGET_RATIO * alpha_tol)), which is 1e-2 for
# the default alpha_tol = 1e-6 and always exceeds alpha_tol (since alpha_tol < 1)
ALPHA_TARGET_MIN = 1.e-2
ALPHA_TARGET_RATIO = 10.


def default_alpha_target(alpha_tol):
    return min(1., max(ALPHA_TARGET_MIN, ALPHA_TARGET_RATIO * alpha_tol))


def check_formulation(formulation):
    """Validate the MILP formulation name (case insensitive) and return its canonical form."""
    for f in FORMULATIONS:
        if str(formulation).lower() == f.lower():
            return f
    raise ValueError(f"formulation must be one of {', '.join(FORMULATIONS)}")


def check_use_sos1(solver, use_sos1=False, formulation="bigM"):
    """Return True if the complementarity conditions are imposed by SOS1 constraints, or False if they
    are modeled by binary variables, according to the given formulation."""
    if use_sos1 and solver == "highs":
        raise ValueError("HiGHS does not support SOS1 constraints: set use_sos1=False, or solver='gurobi' or 'scip'")
    if use_sos1 and check_formulation(formulation) == "alpha":
        raise ValueError("The 'alpha' formulation does not use SOS1 constraints: set use_sos1=False, or formulation='bigM'")
    return bool(use_sos1)


class LQ_GNEP_MILP():
    def __init__(self, dim, Q, c, F, lb, ub, pmin, pmax, A, b, S, Aeq, beq, Seq, D_pwa=None, E_pwa=None, h_pwa=None, Q_J=None, c_J=None, M=1e4, variational=False, has_params=False, solver="highs", formulation="bigM", use_sos1=False):
        """Build the mixed-integer program encoding the KKT conditions of a (multiparametric)
        linear-quadratic GNEP, plus an optional game-design objective.

        With use_sos1=True ("gurobi" and "scip" only), the complementarity conditions are imposed
        by special ordered sets of type 1 (SOS1), i.e., sets of variables of which at most one is nonzero:

            min_{x,p,lam,mu,s,eps} sum(eps[k])  (if D_pwa,E_pwa,h_pwa provided)
                                   + 0.5 *[x;p]^T Q_J [x;p] + c_J^T [x;p]  (if Q_J provided)
            s.t.
                eps[k] >= D_pwa[k](i,:) x + E_pwa[k](i,:) p + h_pwa[k](i), i=1,...,nk
                Q_ii x_i + c_i + F_i p + Q_{i(-i)} x(-i) + A_i^T lam_i + Aeq_i^T mu_i = 0
                A x + s = b + S p
                Aeq x = beq + Seq p
                lam(i,j) >= 0, s(j) >= 0
                {lam(i,j), s(j)} is a SOS1
                lb <= x <= ub
                pmin <= p <= pmax

        This formulation requires neither a big-M constant nor binary variables. Binary variables delta(j)
        are only added when multiple solutions are searched for, see solve(), by also requiring that
        {delta(j), s(j)} and {1-delta(j), lam(i,j)} are SOS1.

        With use_sos1=False (default), the complementarity conditions are modeled by binary variables,
        according to the given formulation.

        With formulation="bigM" (default), the complementarity conditions are modeled via big-M
        constraints:

            min_{x,p,lam,mu,delta,eps} sum(eps[k])  (if D_pwa,E_pwa,h_pwa provided)
                                       + 0.5 *[x;p]^T Q_J [x;p] + c_J^T [x;p]  (if Q_J provided)
            s.t.
                eps[k] >= D_pwa[k](i,:) x + E_pwa[k](i,:) p + h_pwa[k](i), i=1,...,nk
                Q_ii x_i + c_i + F_i p + Q_{i(-i)} x(-i) + A_i^T lam_i + Aeq_i^T mu_i = 0
                A x <= b + S p
                Aeq x = beq + Seq p
                b + S p - A x <= M (1-delta)
                0 <= lam(i,j) <= M * delta(j)
                delta(j) binary
                lb <= x <= ub
                pmin <= p <= pmax

        With formulation="alpha", the big-M-free MILP of (Pardalos and Rosen, 1988) is used. For the
        LCP w = Mz + q, w >= 0, z >= 0, w'z = 0, Pardalos and Rosen proposed the MILP

            max_{alpha,y,zeta} alpha
            s.t. 0 <= M y + alpha q <= 1 - zeta
                 0 <= y <= zeta, zeta binary, 0 <= alpha <= 1

        whose solution gives z = y*/alpha* if alpha* > 0, while alpha* = 0 proves that the LCP has no
        solution. Here the formulation is extended to the mixed LCP given by the KKT conditions of the
        GNEP, by scaling all KKT variables by alpha, X = alpha x, L = alpha lam, U = alpha mu:

            max_{X,L,U,delta,alpha} alpha
            s.t.
                Q_ii X_i + alpha c_i + Q_{i(-i)} X(-i) + A_i^T L_i + Aeq_i^T U_i = 0
                0 <= alpha b - A X <= 1 - delta
                0 <= L(i,j) <= delta(j)
                Aeq X = alpha beq
                delta(j) binary, 0 <= alpha <= 1

        where X and U are free (finite bounds on x are part of A X <= alpha b). The constraints are
        those of the big-M formulation with M = 1 and the constant terms c, b, beq multiplied by alpha.
        The MILP is always feasible (alpha = 0, X = 0, L = 0, U = 0, any delta) and alpha is maximized
        (possibly stopping early, see alpha_target below), without imposing any positive lower bound
        on alpha. Any feasible point with
        alpha > 0 gives a GNE x = X/alpha, lam = L/alpha, mu = U/alpha, with delta(j) = 1 iff the j-th
        constraint is active. Conversely, any GNE is feasible for the MILP after scaling it by
        alpha = min(1, 1/max(lam(i,j), b(j) - A(j,:) x)) > 0, so that alpha* > 0 if and only if the
        GNEP has a solution, with no a-priori bound on multipliers and slacks as in the big-M
        formulation. Moreover, alpha* = 1/max(1, largest lam(i,j), largest inequality slack), so the
        GNE returned minimizes max(1, largest lam(i,j), largest inequality slack) among all GNEs, and
        hence the amplification of numerical errors in x = X/alpha.

        Numerically, the GNEP is declared to have no (further) solution if alpha* <= alpha_tol
        (solver option, default 1e-6). Since alpha = 0 is always feasible, this is a proof only if the
        solver closed the optimality gap: if a large mip_gap is specified, a warning is printed when
        the dual bound on alpha* exceeds alpha_tol. This formulation is only available for pure
        (non-parametric) GNEPs without game-design objective.

        By default, the MIP solver is stopped as soon as a feasible point with alpha >= alpha_target
        is found, without proving optimality (solver option alpha_target in (alpha_tol, 1], default
        min(1, max(1e-2, 10*alpha_tol)), i.e., 1e-2 for the default alpha_tol = 1e-6; implemented
        via HiGHS objective_target and Gurobi BestObjStop). This is a stopping
        criterion, not a constraint: if no GNE with alpha >= alpha_target exists, alpha is still
        maximized to optimality. The GNE returned after an early stop satisfies
        max(lam(i,j), inequality slack) <= 1/alpha <= 1/alpha_target, as in the big-M formulation
        with M = 1/alpha_target, but is in general a different GNE than the one that maximizes alpha.
        Note, however, that the larger alpha, the smaller the bound 1/alpha on the Lagrange
        multipliers and slacks at the solution, and the smaller the amplification of numerical
        errors in x = X/alpha: the GNE with the smallest multipliers and slacks is obtained by
        maximizing alpha to optimality, i.e., by setting alpha_target = None, at the price of a
        longer solution time. The default target is always at least an order of magnitude larger
        than alpha_tol, the threshold below which alpha is considered zero.

        In both formulations, delta(j) = 1 means that the j-th inequality constraint is active.
        Finite variable bounds are embedded into the inequality constraints (A, b, S) as the last
        nbox rows, so that they get their own Lagrange multipliers.

        This class is normally instantiated by GNEP_LQ, which validates and preprocesses the data:
        Q[i] and Q_J are symmetrized, D_pwa, E_pwa, h_pwa are lists, a fixed parameter (pmin = pmax)
        is already absorbed into c, h_pwa, b, beq (with has_params=False), and lb, ub are arrays
        whose infinite entries use the infinity value of the selected solver.

        Parameters
        ----------
        dim : list of int
            Number of variables of each agent.
        Q, c, F : lists of np.ndarray
            Cost function data of each agent (F is ignored if has_params is False).
        lb, ub : (nx,) np.ndarray
            Variable bounds.
        pmin, pmax : (npar,) np.ndarray or None
            Parameter bounds. If has_params is False, pmin is returned as the fixed parameter p.
        A, b, S : np.ndarray or None
            Shared inequality constraints A x <= b + S p.
        Aeq, beq, Seq : np.ndarray or None
            Shared equality constraints Aeq x = beq + Seq p.
        D_pwa, E_pwa, h_pwa : lists of np.ndarray or None
            Convex PWA game-design objective.
        Q_J, c_J : np.ndarray or None
            Convex quadratic game-design objective (Gurobi and SCIP only).
        M : float
            Big-M constant for the complementarity conditions (not used with SOS1 constraints and by the
            "alpha" formulation). If M = Inf, formulation is forced to "alpha", unless use_sos1=True.
        variational : bool
            If True, impose equal multipliers across agents for each shared constraint.
        has_params : bool
            If True, p is a decision variable in [pmin, pmax].
        solver : str
            "highs", "gurobi", or "scip".
        formulation : str
            "bigM" (default) or "alpha" (forced if M = Inf), only used if use_sos1=False.
        use_sos1 : bool
            If True, impose the complementarity conditions by SOS1 constraints ("gurobi" and "scip" only).
            Default: False.

        (C) 2025-2026 Alberto Bemporad
        """

        nx = sum(dim)  # total number of variables
        N = len(dim)  # number of agents
        npar = pmin.size if has_params else 0
        has_ineq_constraints = (A is not None) and (A.size > 0)
        has_eq_constraints = (Aeq is not None)
        has_pwa_objective = (D_pwa is not None)
        has_quad_objective = (Q_J is not None)
        nJ = len(D_pwa) if has_pwa_objective else 0
        ncon = A.shape[0] if has_ineq_constraints else 0
        nconeq = Aeq.shape[0] if has_eq_constraints else 0

        formulation = check_formulation(formulation)
        use_sos1 = check_use_sos1(solver, use_sos1, formulation)
        if use_sos1:
            formulation = "SOS1"
        elif np.isinf(M):
            formulation = "alpha"  # no finite big-M constant: use the big-M-free formulation
        is_alpha = (formulation == "alpha")
        if is_alpha and (has_params or has_pwa_objective or has_quad_objective):
            raise ValueError("The 'alpha' formulation is only available for pure GNEPs, without free parameters and without game-design objective")
        # In the alpha formulation, the complementarity bounds are 1 instead of M, and the
        # constant terms c, b, beq are multiplied by the scaling variable alpha.
        Mbig = 1.0 if is_alpha else M

        if solver in ("highs", "scip"):
            # SCIP solves the model built by HiGHS, plus the SOS1 constraints and the quadratic objective
            highspy = get_highspy()
            if highspy is None:
                raise ValueError("HiGHS solver not installed.")
            if solver == "scip" and get_pyscipopt() is None:
                raise ValueError("SCIP solver not installed.")
            if solver == "highs" and has_quad_objective:
                raise ValueError("HiGHS solver does not support quadratic objective functions, use solver='gurobi' or 'scip'")
            inf = highspy.kHighsInf
        elif solver == "gurobi":
            gp = get_gurobi()
            if gp is None:
                raise ValueError("Gurobi solver not installed.")
            inf = gp.GRB.INFINITY
        else:
            raise ValueError("solver must be 'highs', 'gurobi', or 'scip'")

        if any(ub < inf) or any(lb > -inf):
            # Embed variable bounds into inequality constraints
            AA = []
            bb = []
            SS = []
            for i in range(nx):
                ei = np.zeros(nx)
                ei[i] = 1.0
                if ub[i] < inf:
                    AA.append(ei.reshape(1, -1))
                    bb.append(ub[i])
                    if has_params:
                        SS.append(np.zeros((1, npar)))
                if lb[i] > -inf:
                    AA.append(-ei.reshape(1, -1))
                    bb.append(-lb[i])
                    if has_params:
                        SS.append(np.zeros((1, npar)))
            if has_ineq_constraints:
                A = np.vstack((A, np.vstack(AA)))
                b = np.hstack((b, np.hstack(bb)))
                if has_params:
                    S = np.vstack((S, np.vstack(SS)))
            else:
                A = np.vstack(AA)
                b = np.hstack(bb)
                has_ineq_constraints = True
                if has_params:
                    S = np.vstack(SS)
            ncon = A.shape[0]
            nbox = len(AA)  # the last nbox constraints are box constraints
        else:
            nbox = 0  # no box constraints added

        cum_dim_x = np.cumsum([0]+dim[:-1])  # cumulative sum of dim

        if has_ineq_constraints:
            # Determine where each agent's vars appear in the inequality constraints
            # G[i,j] = 1 if constraint i depends on agent j's variables
            G = np.zeros((ncon, N), dtype=bool)
            for i in range(N):
                G[:, i] = np.any(
                    A[:, cum_dim_x[i]:cum_dim_x[i]+dim[i]] != 0, axis=1)
            # number of constraints involving each agent, for each agent
            dim_lam = np.sum(G, axis=0)
            # cumulative sum of dim_lam
            cum_dim_lam = np.cumsum([0]+list(dim_lam[:-1]))
            nlam = np.sum(dim_lam)  # total number of lam and delta variables
            if variational:
                # Need to find mapping between constraint index and lam index, as constraints where an agent is not involved will have no lam variable associated, so that agent will not be considered in equalling dual vars across agents for variational GNEs.
                lam_map = np.zeros((ncon, N), dtype=int)
                counter = np.zeros(N, dtype=int)
                for j in range(ncon):
                    for i in range(N):
                        if G[j, i]:  # agent i involved in constraint j
                            lam_map[j, i] = counter[i]
                            counter[i] += 1
        else:
            nlam = 0
            G = None
            dim_lam = None

        if has_eq_constraints:
            # Determine where each agent's vars appear in the equality constraints
            # G[i,j] = 1 if constraint i depends on agent j's variables
            Geq = np.zeros((nconeq, N), dtype=bool)
            for i in range(N):
                Geq[:, i] = np.any(
                    Aeq[:, cum_dim_x[i]:cum_dim_x[i]+dim[i]] != 0, axis=1)
            # number of constraints involving each agent, for each agent
            dim_mu = np.sum(Geq, axis=0)
            # cumulative sum of dim_mu
            cum_dim_mu = np.cumsum([0]+list(dim_mu[:-1]))
            # total number of y and lam and delta variables
            nmu = np.sum(dim_mu)

            if variational:
                # Need to find mapping between constraint index and mu index
                mu_map = np.zeros((nconeq, N), dtype=int)
                counter = np.zeros(N, dtype=int)
                for j in range(nconeq):
                    for i in range(N):
                        if Geq[j, i]:  # agent i involved in constraint j
                            mu_map[j, i] = counter[i]
                            counter[i] += 1
        else:
            nmu = 0
            dim_mu = None
            Geq = None

        # Variable index ranges in the *single* Highs column space (j=agent index)
        # [ x (0..nx-1) | p (nx..nx+npar-1) | y | lam | delta ]
        def idx_x(j, i): return cum_dim_x[j] + i

        sos1 = []  # pairs (multiplier, slack), of which at most one is nonzero

        if solver in ('highs', 'scip'):
            if has_params:
                def idx_p(t): return nx + t
            else:
                idx_p = None

            if has_ineq_constraints:
                def idx_lam(j, k): return nx + npar + cum_dim_lam[j] + k
                # with SOS1 constraints, the slack variables take the place of the binary variables
                def idx_delta(k): return nx + npar + nlam + k
            else:
                idx_lam = None
                idx_delta = None

            if has_eq_constraints:
                def idx_mu(j, k): return nx + npar + (nlam + ncon) * \
                    has_ineq_constraints + cum_dim_mu[j] + k
            else:
                idx_mu = None

            if has_pwa_objective:
                def idx_eps(j): return nx + npar + (nlam + ncon) * \
                    has_ineq_constraints + nmu*has_eq_constraints + j
            else:
                idx_eps = None

            # scaling variable alpha of the alpha formulation, last column
            idx_alpha = nx + npar + (nlam + ncon) * has_ineq_constraints + \
                nmu*has_eq_constraints + nJ if is_alpha else None

            self.idx_lam = idx_lam
            self.idx_mu = idx_mu
            self.idx_delta = idx_delta
            self.idx_eps = idx_eps
            self.idx_alpha = idx_alpha

            mip = highspy.Highs()
            if solver == "scip":
                mip.setOptionValue("log_to_console", False)  # HiGHS only stores the model

            # ------------------------------------------------------------------
            # 1. Add variables with bounds
            # ------------------------------------------------------------------
            # All costs default to 0 => min 0 (feasibility problem).

            # x: bounded by lb, ub (free in the alpha formulation, since X = alpha x
            # and the finite bounds are embedded in A X <= alpha b)
            for i in range(nx):
                if is_alpha:
                    mip.addVar(-inf, inf)
                else:
                    mip.addVar(lb[i], ub[i])

            if has_params:
                # p: free (or set bounds as needed)
                for t in range(npar):
                    mip.addVar(pmin[t], pmax[t])

            if has_ineq_constraints:
                # lam: lam >=0
                for j in range(N):
                    for k in range(dim_lam[j]):
                        mip.addVar(0.0, inf)

                if use_sos1:
                    # slack variables: s >= 0
                    for k in range(ncon):
                        mip.addVar(0.0, inf)
                else:
                    # delta: binary => bounds [0,1] + integrality = integer
                    for k in range(ncon):
                        mip.addVar(0.0, 1.0)

                    # Mark delta columns as integer
                    # (Binary is simply integer with bounds [0,1])
                    for k in range(ncon):
                        col = idx_delta(k)
                        mip.changeColIntegrality(col, highspy.HighsVarType.kInteger)

            if has_eq_constraints:
                # mu: free
                for j in range(N):
                    for k in range(dim_mu[j]):
                        mip.addVar(-inf, inf)

            if has_pwa_objective:
                for k in range(nJ):
                    # eps variable for PWA objective, unconstrained
                    mip.addVar(-inf, inf)

            if is_alpha:
                # alpha in [0,1], objective: max alpha = min -alpha
                mip.addVar(0.0, 1.0)
                mip.changeColCost(idx_alpha, -1.0)

            # ------------------------------------------------------------------
            # 2. Add constraints
            # ------------------------------------------------------------------
            # (a) Qi x + Fi p + Ai^T lam_i + Q(i,-i) x(-i) = - ci
            for j in range(N):

                if has_ineq_constraints:
                    Gj = G[:, j]  # constraints involving agent j
                    nGj = np.sum(Gj)
                if has_eq_constraints:
                    Geqj = Geq[:, j]  # equality constraints involving agent j
                    nGeqj = np.sum(Geqj)

                for i in range(dim[j]):
                    indices = []
                    values = []

                    # Qx part: Q[j,:]@x = Q[j,i]@x(i) + Q[j,(-i)]@x(-i)
                    row_Q = Q[j][idx_x(j, i), :]
                    for k in range(nx):
                        if row_Q[k] != 0.0:
                            indices.append(k)
                            values.append(row_Q[k])

                    if has_params:
                        # Fp part: sum_t F[j,t] * p_t
                        row_F = F[j][idx_x(j, i), :]
                        for t in range(npar):
                            if row_F[t] != 0.0:
                                indices.append(idx_p(t))
                                values.append(row_F[t])

                    if has_ineq_constraints:
                        # A^T lam part: sum_k A[k,j] * lam_k
                        # A is (nA, nx), so column j is A[:, j]
                        col_Aj = A[Gj, idx_x(j, i)]
                        for k in range(nGj):
                            if col_Aj[k] != 0.0:
                                indices.append(idx_lam(j, k))
                                values.append(col_Aj[k])

                    if has_eq_constraints:
                        # Aeq^T mu part: sum_k Aeq[k,j] * mu_k
                        # Aeq is (nAeq, nx), so column j is Aeq[:, j]
                        col_Aeqj = Aeq[Geqj, idx_x(j, i)]
                        for k in range(nGeqj):
                            if col_Aeqj[k] != 0.0:
                                indices.append(idx_mu(j, k))
                                values.append(col_Aeqj[k])

                    # Equality: lower = upper = -c_j (bigM), or + c_j alpha = 0 (alpha formulation)
                    rhs = -float(c[j][idx_x(j, i)])
                    if is_alpha:
                        if rhs != 0.0:
                            indices.append(idx_alpha)
                            values.append(-rhs)
                        rhs = 0.0
                    num_nz = len(indices)
                    if num_nz == 0:
                        # still add the row with empty pattern
                        mip.addRow(rhs, rhs, 0, [], [])
                    else:
                        mip.addRow(rhs, rhs, num_nz,
                                    np.array(indices, dtype=np.int64),
                                    np.array(values, dtype=np.double))

            if has_ineq_constraints and use_sos1:
                # (b),(c) at most one of lam(i,j), s(j) is nonzero
                for j in range(N):
                    for ind_lam, k in enumerate(np.flatnonzero(G[:, j])):
                        sos1.append((int(idx_lam(j, ind_lam)), int(idx_delta(k))))

            elif has_ineq_constraints:
                # (b) 0 <= lam(i,j) <= M * delta(j)
                for j in range(N):
                    ind_lam = 0
                    for k in range(ncon):
                        if G[k, j]:  # agent j involved in constraint k or vGNE
                            indices = np.array(
                                [idx_lam(j, ind_lam), idx_delta(k)], dtype=np.int64)
                            values = np.array([1.0, -Mbig], dtype=np.double)
                            lower = -inf
                            upper = 0.
                            mip.addRow(lower, upper, len(
                                indices), indices, values)
                            ind_lam += 1

                # (c) b + S p - A x <= M (1-delta)  (bigM)
                #     alpha b - A X <= 1 - delta    (alpha formulation)
                for i in range(ncon):
                    indices = [idx_delta(i)]
                    values = [Mbig]
                    if is_alpha:
                        upper = 1.0
                        if b[i] != 0.0:
                            indices.append(idx_alpha)
                            values.append(float(b[i]))
                    else:
                        upper = float(M - b[i])
                    for k in range(nx):
                        if A[i, k] != 0.0:
                            indices.append(k)
                            values.append(-A[i, k])
                    if has_params:
                        for t in range(npar):
                            if S[i, t] != 0.0:
                                indices.append(idx_p(t))
                                values.append(S[i, t])
                    indices = np.array(indices, dtype=np.int64)
                    values = np.array(values, dtype=np.double)
                    mip.addRow(-inf, upper, len(indices), indices, values)

            if has_ineq_constraints:
                # (d) A x <= b + S p, or A x + s = b + S p with SOS1 constraints
                for i in range(ncon):
                    indices = []
                    values = []

                    # Ai x part
                    row_Ai = A[i, :]
                    for k in range(nx):
                        if row_Ai[k] != 0.0:
                            indices.append(k)
                            values.append(row_Ai[k])

                    if has_params:
                        # Si p part
                        row_Si = S[i, :]
                        for t in range(npar):
                            if row_Si[t] != 0.0:
                                indices.append(idx_p(t))
                                values.append(-row_Si[t])

                    rhs = float(b[i])
                    if is_alpha:
                        # A X - alpha b <= 0
                        if rhs != 0.0:
                            indices.append(idx_alpha)
                            values.append(-rhs)
                        rhs = 0.0
                    if use_sos1:
                        indices.append(idx_delta(i))
                        values.append(1.0)
                    num_nz = len(indices)
                    mip.addRow(rhs if use_sos1 else -inf, rhs, num_nz,
                                np.array(indices, dtype=np.int64),
                                np.array(values, dtype=np.double))

            if has_eq_constraints:
                # (d2) Aeq x - Seq p = beq
                for i in range(nconeq):
                    indices = []
                    values = []

                    # Aeqi x part
                    row_Aeqi = Aeq[i, :]
                    for k in range(nx):
                        if row_Aeqi[k] != 0.0:
                            indices.append(k)
                            values.append(row_Aeqi[k])

                    if has_params:
                        # Seqi p part
                        row_Seqi = Seq[i, :]
                        for t in range(npar):
                            if row_Seqi[t] != 0.0:
                                indices.append(idx_p(t))
                                values.append(-row_Seqi[t])

                    rhs = float(beq[i])
                    if is_alpha:
                        # Aeq X - alpha beq = 0
                        if rhs != 0.0:
                            indices.append(idx_alpha)
                            values.append(-rhs)
                        rhs = 0.0
                    num_nz = len(indices)
                    mip.addRow(rhs, rhs, num_nz,
                                np.array(indices, dtype=np.int64),
                                np.array(values, dtype=np.double))
            if variational:
                if has_ineq_constraints:
                    # exclude box constraints, they have their own multipliers. Shared constraints are first, indexed 0, ..., ncon-nbox-1
                    for j in range(ncon-nbox):
                        # indices of agents involved in constraint j
                        ii = np.argwhere(G[j, :])
                        if len(ii) < 2:
                            continue  # no multipliers to equate (at most one agent involved)
                        i1 = int(ii[0].item())  # first agent involved
                        for k in range(1, len(ii)):  # loop not executed if only one agent involved
                            i2 = int(ii[k].item())  # other agent involved
                            indices = [idx_lam(i1, lam_map[j, i1]),
                                    idx_lam(i2, lam_map[j, i2])]
                            num_nz = 2
                            values = [1.0, -1.0]
                            mip.addRow(0.0, 0.0, num_nz, np.array(indices, dtype=np.int64),
                                        np.array(values, dtype=np.double))

                if has_eq_constraints:
                    for j in range(nconeq):
                        # indices of agents involved in constraint j
                        ii = np.argwhere(Geq[j, :])
                        if len(ii) < 2:
                            continue  # no multipliers to equate (at most one agent involved)
                        i1 = int(ii[0].item())  # first agent involved
                        for k in range(1, len(ii)):  # loop not executed if only one agent involved
                            i2 = int(ii[k].item())  # other agent involved
                            indices = [idx_mu(i1, mu_map[j, i1]),
                                    idx_mu(i2, mu_map[j, i2])]
                            num_nz = 2
                            values = [1.0, -1.0]
                            mip.addRow(0.0, 0.0, num_nz, np.array(indices, dtype=np.int64),
                                        np.array(values, dtype=np.double))

            if has_pwa_objective:
                # (e) eps[k] >= D_pwa[k](i,:) x + E_pwa[k](i,:) p + h_pwa[k](i), i=1..nk
                for k in range(nJ):
                    for i in range(D_pwa[k].shape[0]):
                        indices = []
                        values = []

                        # D x part
                        row_Di = D_pwa[k][i, :]
                        for t in range(nx):
                            if row_Di[t] != 0.0:
                                indices.append(t)
                                values.append(row_Di[t])

                        # E p part
                        if has_params:
                            row_Ei = E_pwa[k][i, :]
                            for t in range(npar):
                                if row_Ei[t] != 0.0:
                                    indices.append(idx_p(t))
                                    values.append(row_Ei[t])

                        # eps part
                        indices.append(idx_eps(k))
                        values.append(-1.0)

                        rhs = float(-h_pwa[k][i])
                        num_nz = len(indices)
                        mip.addRow(-inf, rhs, num_nz,
                                    np.array(indices, dtype=np.int64),
                                    np.array(values, dtype=np.double))

                    # Define objective function: min eps
                    mip.changeColCost(idx_eps(k), 1.0)

            if has_quad_objective:
                # SCIP only: linear term here, the quadratic term is added by solve_scip
                for i in range(nx + npar):
                    mip.changeColCost(i, float(c_J[i]))

            self.model = mip

        else:  # solver == "gurobi"

            m = gp.Model("GNEP_LQ_MIP")
            self.model = m

            # x variables (free in the alpha formulation, since X = alpha x and the
            # finite bounds are embedded in A X <= alpha b)
            if is_alpha:
                x = m.addVars(range(nx), lb=-inf, ub=inf, vtype=gp.GRB.CONTINUOUS, name="x")
            else:
                x = m.addVars(range(nx), lb=lb.tolist(), ub=ub.tolist(), vtype=gp.GRB.CONTINUOUS, name="x")
            self.x = x
            p = m.addVars(range(npar), lb=pmin.tolist(), ub=pmax.tolist(), vtype=gp.GRB.CONTINUOUS, name="p") if has_params else None
            self.p = p

            if has_ineq_constraints:
                # lam: lam >=0
                lam = []
                for j in range(N):
                    lam_j = m.addVars(range(dim_lam[j]), lb=0.0, ub=inf, vtype=gp.GRB.CONTINUOUS, name=f"lam_{j}")
                    lam.append(lam_j)
                if use_sos1:
                    # slack variables: s >= 0. No binary variables
                    slack = m.addVars(range(ncon), lb=0.0, ub=inf, vtype=gp.GRB.CONTINUOUS, name="slack")
                    self.slack = slack
                    delta = None
                else:
                    # delta: binary
                    delta = m.addVars(range(ncon), vtype=gp.GRB.BINARY, name="delta")
                self.lam = lam
                self.delta = delta
            else:
                lam = None
                delta = None

            if has_eq_constraints:
                # mu: free
                mu = []
                for j in range(N):
                    mu_j = m.addVars(range(dim_mu[j]), lb=-inf, ub=inf, vtype=gp.GRB.CONTINUOUS, name=f"mu_{j}")
                    mu.append(mu_j)
                self.mu = mu
            else:
                mu = None

            if has_pwa_objective:
                eps = m.addVars(range(nJ), lb=-inf, ub=inf, vtype=gp.GRB.CONTINUOUS, name="eps")
                self.eps = eps

            if is_alpha:
                # scaling variable of the alpha formulation, multiplying all constant terms c, b, beq
                alpha = m.addVar(lb=0.0, ub=1.0, vtype=gp.GRB.CONTINUOUS, name="alpha")
                self.alpha = alpha
                cs = alpha
            else:
                cs = 1.0

            # ------------------------------------------------------------------
            # 2. Add constraints
            # ------------------------------------------------------------------
            # (a) Qi x + Fi p + Ai^T lam_i + Q(i,-i) x(-i) = - ci
            for j in range(N):
                if has_ineq_constraints:
                    Gj = G[:, j]  # constraints involving agent j
                    nGj = np.sum(Gj)
                if has_eq_constraints:
                    Geqj = Geq[:, j]  # equality constraints involving agent j
                    nGeqj = np.sum(Geqj)

                KKT1 = []
                for i in range(dim[j]):
                    # Qx part: Q[j,:]@x = Q[j,i]@x(i) + Q[j,(-i)]@x(-i)
                    row_Q = Q[j][cum_dim_x[j] + i, :]
                    KKT1_i = gp.quicksum(row_Q[t]*x[t] for t in range(nx)) + c[j][cum_dim_x[j] + i] * cs

                    if has_params:
                        # Fp part: sum_t F[j,t] * p_t
                        row_F = F[j][idx_x(j, i), :]
                        KKT1_i += gp.quicksum(row_F[t]*p[t] for t in range(npar))

                    if has_ineq_constraints:
                        # A^T lam part: sum_k A[k,j] * lam_k
                        # A is (nA, nx), so column j is A[:, j]
                        col_Aj = A[Gj, idx_x(j, i)]
                        KKT1_i += gp.quicksum(col_Aj[k]*lam[j][k] for k in range(nGj))

                    if has_eq_constraints:
                        # Aeq^T mu part: sum_k Aeq[k,j] * mu_k
                        # Aeq is (nAeq, nx), so column j is Aeq[:, j]
                        col_Aeqj = Aeq[Geqj, idx_x(j, i)]
                        KKT1_i += gp.quicksum(col_Aeqj[k]*mu[j][k] for k in range(nGeqj))

                    KKT1.append(KKT1_i)

                m.addConstrs((KKT1[i] == 0. for i in range(dim[j])), name=f"KKT1_agent_{j}")

            if has_ineq_constraints and use_sos1:
                # (b),(c) at most one of lam(i,j), s(j) is nonzero
                for j in range(N):
                    for ind_lam, k in enumerate(np.flatnonzero(G[:, j])):
                        sos1.append((lam[j][ind_lam], slack[k]))
                        m.addSOS(gp.GRB.SOS_TYPE1, sos1[-1])

                # (d) A x + s = b + S p
                for i in range(ncon):
                    m.addConstr(gp.quicksum(A[i,k]*x[k] for k in range(nx)) + slack[i] == b[i] + gp.quicksum(S[i,t]*p[t] for t in range(npar) if has_params), name=f"shared_ineq_constr_{i}")

            elif has_ineq_constraints:
                # (b) 0 <= lam(i,j) <= M * delta(j)
                for j in range(N):
                    ind_lam = 0
                    for k in range(ncon):
                        if G[k, j]:  # agent j involved in constraint k or vGNE
                            m.addConstr(lam[j][ind_lam] <= Mbig * delta[k], name=f"big-M-lam_{j}_constr_{k}")
                            ind_lam += 1

                # (c) b + S p - A x <= M (1-delta)  (bigM)
                #     alpha b - A X <= 1 - delta    (alpha formulation)
                for i in range(ncon):
                    m.addConstr(b[i] * cs + gp.quicksum(S[i,t]*p[t] for t in range(npar) if has_params) - gp.quicksum(A[i,k]*x[k] for k in range(nx)) <= Mbig * (1. - delta[i]), name=f"big-M-slack_constr_{i}")

                # (d) A x <= b + S p
                for i in range(ncon):
                    m.addConstr(gp.quicksum(A[i,k]*x[k] for k in range(nx)) <= b[i] * cs + gp.quicksum(S[i,t]*p[t] for t in range(npar) if has_params), name=f"shared_ineq_constr_{i}")

            if has_eq_constraints:
                # (d2) Aeq x - Seq p = beq
                for i in range(nconeq):
                    m.addConstr(gp.quicksum(Aeq[i,k]*x[k] for k in range(nx)) - gp.quicksum(Seq[i,t]*p[t] for t in range(npar) if has_params) == beq[i] * cs, name=f"shared_eq_constr_{i}")

            if variational:
                if has_ineq_constraints:
                    # exclude box constraints, they have their own multipliers. Shared constraints are first, indexed 0, ..., ncon-nbox-1
                    for j in range(ncon-nbox):
                        # indices of agents involved in constraint j
                        ii = np.argwhere(G[j, :])
                        if len(ii) < 2:
                            continue  # no multipliers to equate (at most one agent involved)
                        i1 = int(ii[0].item())  # first agent involved
                        for k in range(1, len(ii)):  # loop not executed if only one agent involved
                            i2 = int(ii[k].item())  # other agent involved
                            m.addConstr(lam[i1][lam_map[j, i1]] == lam[i2][lam_map[j, i2]], name=f"variational_ineq_constr_{j}")
                if has_eq_constraints:
                    for j in range(nconeq):
                        # indices of agents involved in constraint j
                        ii = np.argwhere(Geq[j, :])
                        if len(ii) < 2:
                            continue  # no multipliers to equate (at most one agent involved)
                        i1 = int(ii[0].item())  # first agent involved
                        for k in range(1, len(ii)):  # loop not executed if only one agent involved
                            i2 = int(ii[k].item())  # other agent involved
                            m.addConstr(mu[i1][mu_map[j, i1]] == mu[i2][mu_map[j, i2]], name=f"variational_eq_constr_{j}")

            if has_pwa_objective:
                # (e) eps[k] >= D[k](i,:) x + E[k](i,:) p + h[k](i), i=1..nk
                for k in range(nJ):
                    for i in range(D_pwa[k].shape[0]):
                        m.addConstr(eps[k] >= gp.quicksum(D_pwa[k][i,t]*x[t] for t in range(nx)) + gp.quicksum(E_pwa[k][i,t]*p[t] for t in range(npar) if has_params) + h_pwa[k][i], name=f"pwa_obj_constr_{k}_{i}")

                J_PWA = gp.quicksum(eps[k] for k in range(nJ)) # Define objective function term: min sum(eps)
            else:
                J_PWA = 0.0

            if has_quad_objective:
                J_Q = 0.5 * gp.quicksum(Q_J[i, j] * (x[i] if i < nx else p[i - nx]) * (x[j] if j < nx else p[j - nx]) for i in range(nx + npar) for j in range(nx + npar)) + gp.quicksum(c_J[i] * (x[i] if i < nx else p[i - nx]) for i in range(nx + npar))
            else:
                J_Q = 0.0

            if is_alpha:
                m.setObjective(alpha, gp.GRB.MAXIMIZE)
            else:
                m.setObjective(J_PWA + J_Q, gp.GRB.MINIMIZE)

        self.solver = solver
        self.formulation = formulation
        self.use_sos1 = use_sos1
        self.sos1 = sos1
        self.has_binaries = has_ineq_constraints and not use_sos1
        self.Q_J = Q_J
        self.nx = nx
        self.npar = npar
        self.N = N
        self.nJ = nJ
        self.has_params = has_params
        self.has_ineq_constraints = has_ineq_constraints
        self.has_eq_constraints = has_eq_constraints
        self.has_pwa_objective = has_pwa_objective
        self.pmin = pmin
        self.A = A  # including embedded box constraints
        self.b = b
        self.S = S
        self.ncon = ncon
        self.nconeq = nconeq
        self.nbox = nbox
        self.G = G
        self.Geq = Geq
        self.dim_lam = dim_lam
        self.dim_mu = dim_mu

    def _add_binaries(self):
        """Add the binary variables delta(j) to the formulation based on SOS1 constraints, where delta(j) = 1
        means that the j-th inequality constraint is active: {delta(j), s(j)} and {1-delta(j), lam(i,j)}, for all
        agents i involved in the constraint, are SOS1. They are only needed to enumerate the solutions."""

        ncon = self.ncon
        # pairs (agent, constraint), in the same order as the pairs (multiplier, slack) in self.sos1
        rows = [k for j in range(self.N) for k in np.flatnonzero(self.G[:, j])]
        lam = [pair[0] for pair in self.sos1]

        if self.solver == 'gurobi':
            gp = get_gurobi()
            m = self.model
            delta = m.addVars(range(ncon), vtype=gp.GRB.BINARY, name="delta")
            inactive = m.addVars(range(ncon), lb=0.0, ub=1.0, vtype=gp.GRB.CONTINUOUS, name="inactive")
            m.addConstrs((delta[k] + inactive[k] == 1. for k in range(ncon)), name="active_or_inactive")
            for k in range(ncon):
                m.addSOS(gp.GRB.SOS_TYPE1, [delta[k], self.slack[k]])
            for lam_k, k in zip(lam, rows):
                m.addSOS(gp.GRB.SOS_TYPE1, [inactive[k], lam_k])
            self.delta = delta
        else:
            highspy = get_highspy()
            slack = [int(self.idx_delta(k)) for k in range(ncon)]
            first = self.model.getNumCol()
            for k in range(2*ncon):
                self.model.addVar(0.0, 1.0)
            for k in range(ncon):
                self.model.changeColIntegrality(first + k, highspy.HighsVarType.kInteger)
                self.model.addRow(1.0, 1.0, 2, np.array([first + k, first + ncon + k], dtype=np.int64), np.ones(2))
            self.sos1 = self.sos1 + [(first + k, slack[k]) for k in range(ncon)] + \
                [(first + ncon + k, lam_k) for lam_k, k in zip(lam, rows)]
            self.idx_delta = lambda k: first + k
        self.has_binaries = True

    def solve(self, max_solutions=1, verbose=0, solver_options=None):
        """Solve the MILP/MIQP. When max_solutions > 1, the problem is solved repeatedly, adding a
        "no-good" cut after each solution found to exclude its combination of active constraints.

        Parameters
        ----------
        max_solutions : int
            Maximum number of solutions to look for (1 by default).
        verbose : int
            Verbosity level: 0 = None, 1 = minimal, 2 = detailed.
        solver_options : dict or None
            Supported keys:
                time_limit : Time limit in seconds
                mip_gap : Relative MIP gap tolerance
                int_feas_tol : 'gurobi' and 'scip' only: integer feasibility tolerance. In SCIP, it is the
                    tolerance numerics/feastol, that also applies to the constraints (default: 1e-7). In
                    Gurobi, it is IntFeasTol (default: 1e-9, the smallest value allowed). With the default
                    IntFeasTol = 1e-5 of Gurobi, a value delta(j) = 1e-5 would be accepted as zero, allowing
                    a spurious multiplier lam(i,j) <= M*delta(j) on an inactive constraint.
                alpha_tol : "alpha" formulation only: the GNEP is declared to have no (further)
                    solution if alpha* <= alpha_tol (default: 1e-6). No lower bound is imposed on alpha.
                alpha_target : "alpha" formulation only: stop the MIP solver as soon as a feasible
                    point with alpha >= alpha_target is found, without proving optimality (default:
                    min(1, max(1e-2, 10*alpha_tol)), i.e., 1e-2 for the default alpha_tol). Must
                    satisfy alpha_tol < alpha_target <= 1. Set alpha_target = None to maximize alpha
                    to optimality, which gives the GNE with the smallest multipliers and slacks,
                    since max(lam(i,j), inequality slack) <= 1/alpha.

        Returns
        -------
        solutions : list of SimpleNamespace
            List (possibly empty) of solutions, each with fields x, p, lam, delta, mu, eps,
            alpha, status_str, G, Geq, elapsed_time (see GNEP_LQ.solve). The field alpha is the
            scaling alpha in (alpha_tol, 1] of the "alpha" formulation (None otherwise): the
            optimal alpha* if alpha_target is None, otherwise alpha* or any alpha >= alpha_target.
            With SOS1 constraints, delta(j) = 1 if the j-th inequality constraint is active at x, unless
            the binary variables have been added to search for multiple solutions.

        (C) 2025-2026 Alberto Bemporad
        """

        nx = self.nx
        npar = self.npar
        ncon = self.ncon
        nconeq = self.nconeq
        nbox = self.nbox
        N = self.N
        A = self.A
        G = self.G
        Geq = self.Geq
        dim_lam = self.dim_lam
        dim_mu = self.dim_mu
        pmin = self.pmin
        is_alpha = (self.formulation == "alpha")

        if not self.has_ineq_constraints:
            max_solutions = 1  # no binary variables to enumerate
        if max_solutions > 1 and not self.has_binaries:
            self._add_binaries()

        if solver_options is None:
            solver_options = {}
        if is_alpha:
            alpha_tol = solver_options.get("alpha_tol", 1e-6)
            if not 0. <= alpha_tol < 1.:
                raise ValueError("alpha_tol must be in [0,1)")
        alpha_target = solver_options.get("alpha_target", None)
        if alpha_target is not None:
            if not is_alpha:
                raise ValueError("alpha_target is only available for formulation='alpha'")
            alpha_target = float(alpha_target)
            if not alpha_tol < alpha_target <= 1.:
                raise ValueError("alpha_target must be in (alpha_tol,1]")
        elif is_alpha and "alpha_target" not in solver_options:
            alpha_target = default_alpha_target(alpha_tol)  # default early stopping, > alpha_tol

        if verbose >= 1:
            print("Solving MIP problem ...")

        if self.solver == 'highs':
            highspy = get_highspy()
            idx_lam = self.idx_lam
            idx_mu = self.idx_mu
            idx_delta = self.idx_delta
            idx_eps = self.idx_eps
            inf = highspy.kHighsInf
            if verbose < 2:
                self.model.setOptionValue("log_to_console", False)

            if "time_limit" in solver_options:
                self.model.setOptionValue("time_limit", solver_options["time_limit"])
            if "mip_gap" in solver_options:
                self.model.setOptionValue("mip_rel_gap", solver_options["mip_gap"])
            if is_alpha:
                # early stop when alpha >= alpha_target, i.e., -alpha <= -alpha_target (min -alpha);
                # always set, since the model is reused across calls (-inf = disabled)
                self.model.setOptionValue("objective_target",
                                          -alpha_target if alpha_target is not None else -inf)

        elif self.solver == 'scip':
            idx_lam = self.idx_lam
            idx_mu = self.idx_mu
            idx_delta = self.idx_delta
            idx_eps = self.idx_eps
            inf = get_highspy().kHighsInf

        else:
            gp = get_gurobi()
            self.model.setParam('OutputFlag', verbose >=2)

            if "time_limit" in solver_options:
                self.model.setParam('TimeLimit', solver_options["time_limit"])
            if "mip_gap" in solver_options:
                self.model.setParam('MIPGap', solver_options["mip_gap"])
            self.model.setParam('IntFeasTol', solver_options.get("int_feas_tol", 1e-9))
            if self.use_sos1:
                self.model.setParam('FeasibilityTol', 1e-9)  # the default 1e-6 may give inaccurate multipliers
            if is_alpha:
                # early stop when alpha >= alpha_target (max alpha); always set, since the model
                # is reused across calls (+inf = disabled for a maximization problem)
                self.model.setParam('BestObjStop',
                                    alpha_target if alpha_target is not None else gp.GRB.INFINITY)

        x = None
        p = None
        lam = None
        delta = None
        mu = None
        eps = None
        alpha = None

        go = True
        solutions = []  # store found solutions
        found = 0
        while go and (found < max_solutions):

            t0 = time.perf_counter()

            if self.solver == 'highs':
                status = self.model.run()
                model_status = self.model.getModelStatus()
                status_str = self.model.modelStatusToString(model_status)

                target_reached = (alpha_target is not None and
                                  model_status == highspy.HighsModelStatus.kObjectiveTarget)
                if (status != highspy.HighsStatus.kOk) or not (
                        model_status == highspy.HighsModelStatus.kOptimal or target_reached) or \
                        not self.model.getSolution().value_valid:
                    if verbose >= 1:
                        print(f"HiGHS solver status: {status_str}")
                    go = False
            elif self.solver == 'scip':
                sol_scip = solve_scip(self.model.getLp(), self.sos1, self.Q_J,
                                      time_limit=solver_options.get("time_limit", None),
                                      mip_gap=solver_options.get("mip_gap", None),
                                      feas_tol=solver_options.get("int_feas_tol", 1e-7),
                                      objective_target=-alpha_target if alpha_target is not None else None,
                                      verbose=verbose >= 2)
                status_str = sol_scip.status_str
                go = sol_scip.x is not None
                if not go and verbose >= 1:
                    print(f"SCIP solver status: {status_str}")
            else:
                self.model.optimize()
                target_reached = (alpha_target is not None and
                                  self.model.status == gp.GRB.USER_OBJ_LIMIT)
                go = (self.model.status == gp.GRB.OPTIMAL or target_reached) and self.model.SolCount > 0
                if not go:
                    status_str = 'not solved'
                elif target_reached:
                    status_str = 'objective target reached'
                else:
                    status_str = 'optimal solution found'

            t0 = time.perf_counter() - t0

            if go:
                if self.solver == 'highs':
                    sol = self.model.getSolution()
                    x_full = np.array(sol.col_value, dtype=float)
                elif self.solver == 'scip':
                    x_full = sol_scip.x
                else:
                    x_full = np.array(list(self.model.getAttr('X', self.x).values()))

                if is_alpha:
                    if self.solver != 'gurobi':
                        alpha = float(x_full[self.idx_alpha])
                    else:
                        alpha = float(self.alpha.X)
                    if alpha <= alpha_tol:
                        # alpha* = 0: no (further) solution exists. Since alpha = 0 (with X = 0, L = 0,
                        # U = 0) is always feasible, this is a proof only if the solver closed the gap:
                        # check the dual bound on alpha* (it may not be closed, e.g., if a large mip_gap
                        # is specified).
                        if self.has_ineq_constraints:
                            if self.solver == 'highs':
                                alpha_bound = -float(self.model.getInfo().mip_dual_bound)
                            elif self.solver == 'scip':
                                alpha_bound = -float(sol_scip.dual_bound)
                            else:
                                alpha_bound = float(self.model.ObjBound)
                        else:
                            alpha_bound = alpha  # LP solved to optimality
                        if alpha_bound > alpha_tol:
                            status_str = f"no solution found, but alpha* = 0 not proven (alpha* <= {alpha_bound:.3e})"
                            print(f"\033[1;31mWarning\033[0m: alpha formulation: {status_str}. Reduce mip_gap to obtain a conclusive answer.")
                        else:
                            status_str = f"no solution (alpha* = {alpha:.3e})"
                            if verbose >= 1:
                                print(f"alpha formulation: {status_str}")
                        go = False
                        continue

                found += 1

                if verbose == 1 and max_solutions > 1:
                    print(".", end="")
                    if found % 50 == 0 and found > 0:
                        print("")

                # Extract slices
                x = x_full[0:nx].reshape(-1)
                if is_alpha:
                    x = x / alpha  # x = X/alpha
                if self.has_params:
                    if self.solver != 'gurobi':
                        p = x_full[nx:nx+npar].reshape(-1)
                    else:
                        p = np.array(list(self.model.getAttr('X', self.p).values()))
                else:
                    p = pmin  # fixed p (or None)

                if self.has_ineq_constraints:
                    if self.has_binaries:
                        if self.solver != 'gurobi':
                            delta = x_full[idx_delta(0):idx_delta(ncon)].reshape(-1)
                        else:
                            delta = np.array(list(self.model.getAttr('X', self.delta).values()))
                        # Round delta to {0,1} just in case
                        delta = 0 + (delta > 0.5)

                    lam = []
                    lam_max = np.zeros(ncon)  # largest multiplier of each constraint
                    for j in range(N):
                        lam_j = np.zeros(ncon)
                        if self.solver != 'gurobi':
                            lam_j[G[:, j]] = x_full[idx_lam(
                                j, 0):idx_lam(j, dim_lam[j])]
                        else:
                            lam_j[G[:, j]] = np.array(list(self.model.getAttr('X', self.lam[j]).values()))
                        lam_max = np.maximum(lam_max, lam_j)
                        lam_g = lam_j[:ncon - nbox]  # exclude box constraints
                        # add only multipliers for box constraints involving agent j
                        # Start with finite lower bounds
                        for k in range(ncon - nbox, ncon):
                            if G[k, j] and sum(A[k, :]) < -0.5:
                                lam_g = np.hstack((lam_g, lam_j[k]))
                        for k in range(ncon - nbox, ncon):
                            if G[k, j] and sum(A[k, :]) > 0.5:
                                lam_g = np.hstack((lam_g, lam_j[k]))
                        if is_alpha:
                            lam_g = lam_g / alpha  # lam = L/alpha
                        lam.append(lam_g.reshape(-1))

                    if not self.has_binaries:
                        # SOS1 constraints: a constraint is active if it has zero slack
                        slack = self.b - A @ x + (self.S @ p if self.has_params else 0.)
                        delta = 0 + (slack <= np.maximum(lam_max, 1.e-6))

                if self.has_eq_constraints:
                    mu = []
                    for j in range(N):
                        mu_j = np.zeros(nconeq)
                        if self.solver != 'gurobi':
                            mu_j[Geq[:, j]] = x_full[idx_mu(
                                j, 0):idx_mu(j, dim_mu[j])]
                        else:
                            mu_j[Geq[:, j]] = np.array(list(self.model.getAttr('X', self.mu[j]).values()))
                        if is_alpha:
                            mu_j = mu_j / alpha  # mu = U/alpha
                        mu.append(mu_j.reshape(-1))

                if self.has_pwa_objective:
                    if self.solver != 'gurobi':
                        eps = np.array(x_full[idx_eps(0):idx_eps(self.nJ)]).reshape(-1)
                    else:
                        eps = np.array(list(self.model.getAttr('X', self.eps).values()))

                solutions.append(SimpleNamespace(x=x, p=p, lam=lam, delta=delta, mu=mu,
                                eps=eps, alpha=alpha, status_str=status_str, G=G, Geq=Geq, elapsed_time=t0))

                if found < max_solutions:
                    # Append no-good constraint to exclude this delta in future iterations
                    # sum_{i: delta_k(i)=1} delta(i) - sum_{i: delta_k(i)=0} delta(i) <= -1 + sum(delta_k(i))
                    if self.solver != 'gurobi':
                        indices = np.array([idx_delta(k)
                                        for k in range(ncon)], dtype=np.int64)
                        values = np.ones(ncon, dtype=np.double)
                        values[delta < 0.5] = -1.0
                        lower = -inf
                        upper = np.sum(delta) - 1.
                        self.model.addRow(lower, upper, len(
                            indices), indices, values)
                    else:
                        self.model.addConstr(
                            gp.quicksum(self.delta[k] if delta[k] > 0.5 else -self.delta[k] for k in range(ncon)) <= - 1. + np.sum(delta),
                            name=f"no_good_cut_{found}")

        if verbose == 1:
            print(f" done. {found} combinations found")

        return solutions
