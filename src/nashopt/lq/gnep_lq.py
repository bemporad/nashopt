# NashOpt: A Python package for computing Generalized Nash Equilibria (GNE) in noncooperative games.
#
# Linear-Quadratic GNEPs.
#
# (C) 2025-2026 Alberto Bemporad


import numpy as np
import time
from types import SimpleNamespace
from functools import partial
import daqp
from ctypes import c_double, c_int
from .._common.optional_deps import get_gurobi, get_highspy
from .prox_admm_gne import solve as solve_prox_admm
from .lq_gnep_lemke import solve as solve_lemke
from .log_ipm_gnep import solve as solve_log_ipm
from .lemke_dual import solve as solve_lemke_dual
from .qp_gnep import qp_gnep
from .extragrad_lq import extragradient_gnep
from .operator_extrapolation import operator_extrapolation_gnep
from .gpaq import gpaq
from .._common.report import check_equilibrium_common
from .._common.optional_deps import add_box_constraints

class GNEP_LQ():
    def __init__(self, dim, Q, c, F=None, lb=None, ub=None, pmin=None, pmax=None, A=None, b=None, S=None, Aeq=None, beq=None, Seq=None, D_pwa=None, E_pwa=None, h_pwa=None, Q_J=None, c_J=None, M=1e4, variational=False, solver="highs"):
        """Given a (multiparametric) generalized Nash equilibrium problem with N agents,
        convex quadratic objectives, and linear constraints, solve the following game-design problem

            min_{x*,p} f(x*,p)

            s.t.      x* is a generalized Nash equilibrium of the parametric GNEP:    

                    min_{x_i} 0.5 x^T Qi x + (c_i+ F_i p)^T x
                    s.t.      A x <= b + S p
                              Aeq x = beq + Seq p
                              lb <= x <= ub

        where f is either the sum of convex piecewise affine (PWA) functions

                    f(x,p) = sum_{k=1..nk} max_{i=1..nk} { D_pwa[k](i,:) x + E_pwa[k](i,:) p + h_pwa[k](i) }
        
        or the convex quadratic function
        
                    f(x,p) = 0.5 [x p]^T Q_J [x;p] + c_J^T [x;p]

        or the sum of both. Here, x = [x_1; x_2; ...; x_N] is the stacked vector of all agents' variables,
        p is a vector of parameters (possibly empty), and Qi, c_i, F_i are the cost function data for agent i.
        
        NOTE: each agent's cost matrix Qi is symmetrized to (Qi + Qi^T)/2 before solving the problem.
        The game-design cost matrix Q_J is also symmetrized to (Q_J + Q_J^T)/2 before solving the problem.

        Special cases of the general problem are:
        1) If p is empty and f(x,p)=0, we simply look for a generalized Nash equilibrium of the linear
        quadratic game:
        
                    x_i* \in  argmin_{x_i} 0.5 x^T Qi x + (c_i+ F_i p)^T x
                    s.t.      A x <= b + S p
                              Aeq x = beq + Seq p
                              lb <= x <= ub
                                
        2) If p is not empty and f(x,p)=||x-xdes||_inf or f(x,p)=||x-xdes||_1, we solve the game design problem of finding the parameter vector p such that the resulting general Nash equilibrium x* is as close as possible to the desired equilibrium point xdes.

        If max_solutions > 1, multiple solutions are searched for (if they exist, up to max_solutions), each corresponding to a different combination of active constraints at the equilibrium.

        To search for a variational GNE with no parameter, or parameter p=pmin=pmax, set the flag variational=True. In this case, the KKT conditions require equal Lagrange multipliers for all agents for each shared constraint.

        Parameters
        ----------
        dim : list of int
            List with number of variables for each agent.
        Q : list of (nx, nx) np.ndarray
            Q matrices for each agent. Each Q[i] is symmetrized to (Q[i] + Q[i].T)/2 before solving the problem.
        c : list of (nx,) np.ndarray
            c vectors for each agent.
        F : list of (nx, np) np.ndarray or None
            F matrices for each agent.
        lb : (nx,) np.ndarray or None
            Range lower bounds on x (unbounded if None or -inf).
        ub : (nx,) np.ndarray or None
            Range upper bounds on x (unbounded if None or +inf).
        pmin : (npar,) np.ndarray or None
            Range lower bounds on p.
        pmax : (npar,) np.ndarray or None
            Range upper bounds on p.
        A : (nA, nx) np.ndarray or None
            Shared inequality constraint matrix.
        b : (nA,) np.ndarray or None
            Shared inequality constraint RHS vector.
        S : (nA, npar) np.ndarray or None
            Shared inequality constraint parameter matrix.
        Aeq : (nAeq, nx) np.ndarray or None
            Shared equality constraint matrix.
        beq : (nAeq,) np.ndarray or None
            Shared equality constraint RHS vector.
        Seq : (nAeq, npar) np.ndarray or None
            Shared equality constraint parameter matrix.        
        D_pwa : (list of) (nf,nx) np.ndarray(s) or None
            Matrix defining the convex PWA objective function for designing the game. If None, no objective function is used, and only an equilibrium point is searched for.
        E_pwa : (list of) (nf, npar) np.ndarray(s) or None
            Parameter matrix defining the convex PWA objective function for designing the game. 
        h_pwa : (list of) (nf,) np.ndarray(s) or None
            Vector defining the convex PWA objective function for designing the game. 
        Q_J : (nx+npar, nx+npar) np.ndarray or None
            Hessian matrix defining the convex quadratic objective function for designing the game. If None, no quadratic objective function is used. Symmetrized to (Q_j+ Q_j.T)/2 before solving the problem.
        c_J : (nx+npar,) np.ndarray or None
            Linear term of the convex quadratic objective function for designing the game.
        M   : float
            Big-M constant for complementary slackness condition. This must be an upper bound
            on the Lagrange multipliers lam(i,j) and on the slack variables y(j).
        variational : bool
            If True, search for a variational GNE.
        solver : str
            Solver used to solve the GNE:
            - "highs" (default) mixed-integer programming solver
            - "gurobi" mixed-integer programming solver
            - "qp_gnep" quadratic programming solver for variational non-parametric GNEPs (Bemporad, Tatarenko, 2026, arXiv 2608.07336)
            - "extragradient" Korpelevich's Extragradient method for variational non-parametric GNEPs (Korpelevich, 1976),
               using DAQP for evaluating projections (Bemporad, Tatarenko, 2026, arXiv 2608.07336)
            - "op_extrap" Kotsalis-Lan-Li Operator Extrapolation method for strongly-monotone variational non-parametric GNEPs
               (Kotsalis, Lan, Li, 2022/2023), using DAQP for evaluating projections
            - "prox_admm" proximal ADMM algorithm (Borgens and Kanzow, 2021), only for variational non-parametric GNEPs
            - "lemke" Lemke's method for LCPs, only for variational non-parametric GNEPs with lower-bounded variables.
            - "lemke_dual" Lemke's method applied on the dual reformulation of the KKT conditions of the game, only for variational non-parametric GNEPs. 
            - "log_ipm" logarithmic barrier interior point method, only for variational non-parametric GNEPs
            - "dr_daqp" Douglas-Rachford operator splitting with an active-set acceleration strategy (Arnstrom, Benenati, Belgioioso, 2026). See https://darnstrom.github.io/daqp/start/advanced/avi.
            Only for strongly-monotone variational non-parametric GNEPs.
            - "gpaq" parametric active-set method gPAQ (Bemporad, Tatarenko, 2026), only for monotone
               variational non-parametric GNEPs (see nashopt.lq.gpaq).

        (C) 2025-2026 Alberto Bemporad
        """
        
        nx = sum(dim)  # total number of variables
        N = len(dim)  # number of agents
        if not len(Q) == N:
            raise ValueError("Length of Q must be equal to number of agents")
        if not len(c) == N:
            raise ValueError("Length of c must be equal to number of agents")
        if F is not None and not len(F) == N:
            raise ValueError("Length of F must be equal to number of agents")

        # Make local copies of input data to avoid modifying user data
        Q = [Qi.copy() for Qi in Q]
        for i in range(N):
            if not Q[i].shape == (nx, nx):
                raise ValueError(f"Q[{i}] must be of shape ({nx},{nx})")
            Q[i] = 0.5 * (Q[i] + Q[i].T)  # symmetrize Q_i
            if not c[i].shape == (nx,):
                raise ValueError(f"c[{i}] must be of shape ({nx},)")

        has_pwa_objective = (D_pwa is not None)
        if has_pwa_objective:
            if E_pwa is None or h_pwa is None:
                raise ValueError("E_pwa and h_pwa must be provided if D_pwa is provided")
            if not isinstance(D_pwa, list):
                D_pwa = [D_pwa]
            if not isinstance(E_pwa, list):
                E_pwa = [E_pwa]
            if not isinstance(h_pwa, list):
                h_pwa = [h_pwa]
            if not (len(D_pwa) == len(E_pwa) == len(h_pwa)):
                raise ValueError("D, E, and h must be lists of the same length")

            nJ = len(D_pwa)
            for k in range(nJ):
                nk = D_pwa[k].shape[0]
                if not D_pwa[k].shape == (nk, nx):
                    raise ValueError(f"D[{k}] must be of shape ({nk},{nx})")
                if not h_pwa[k].shape == (nk,):
                    raise ValueError(f"h[{k}] must be of shape ({nk},)")

        if pmin is not None:
            pmin = np.asarray(pmin).reshape(-1)
        if pmax is not None:
            pmax = np.asarray(pmax).reshape(-1)
        has_params = (pmin is not None) and (pmax is not None) and (
            pmin.size > 0) and (pmax.size > 0)
        single_p = None
        if has_params:
            is_single_p = np.all(pmin == pmax)
            if is_single_p:
                single_p = pmin  # fixed parameter value
        else:
            is_single_p = False
                
        if has_params:
            npar = F[0].shape[1]
            for i in range(N):
                if not F[i].shape == (nx, npar):
                    raise ValueError(f"F[{i}] must be of shape ({nx},{npar})")
            if has_pwa_objective:
                for k in range(nJ):
                    nk = D_pwa[k].shape[0]
                    if not E_pwa[k].shape == (nk, npar):
                        raise ValueError(f"E_pwa[{k}] must be of shape ({nk},{npar})")
            if not pmin.size == npar:
                raise ValueError(f"pmin must have {npar} elements")
            if not pmax.size == npar:
                raise ValueError(f"pmax must have {npar} elements")
            if is_single_p:
                c = [ci.copy() for ci in c]
                for i in range(N):
                    c[i] = c[i] + F[i] @ single_p  # absorb fixed p into c
                if has_pwa_objective:
                    h_pwa = [hi.copy() for hi in h_pwa]
                    for k in range(nJ):
                        h_pwa[k] = h_pwa[k] + E_pwa[k] @ single_p  # absorb fixed p into h
        else:
            npar = 0

        has_quad_objective = (Q_J is not None) or (c_J is not None)
        if has_quad_objective:
            if Q_J is None:
                raise ValueError("No quadratic term specified for game objective, use J(x,p) = c_J @ [x;p] = D_pwa@x + E_pwa@p for linear objectives")
            if solver == "highs":
                raise ValueError("HiGHS solver does not support quadratic objective functions, use solver='gurobi'")
            if c_J is None:
                    c_J = np.zeros((nx + npar))
            if not Q_J.shape == (nx + npar, nx + npar):
                raise ValueError(f"Q_J must be of shape ({nx+npar},{nx+npar})")
            Q_J = 0.5 * (Q_J + Q_J.T)  # symmetrize Q_J
            if not c_J.shape == (nx + npar,):
                raise ValueError(f"c_J must be of shape ({nx+npar},)")

        has_ineq_constraints = (A is not None) and (A.size > 0)
        if has_ineq_constraints:
            if b is None:
                raise ValueError("b must be provided if A is provided")
            if has_params:
                if S is None:
                    S = np.zeros((A.shape[0], npar))
            ncon = A.shape[0]
            if not A.shape[1] == nx:
                raise ValueError(f"A must have {nx} columns")
            if not b.size == ncon:
                raise ValueError(f"b must have {ncon} elements")
            if has_params:
                if not S.shape == (ncon, npar):
                    raise ValueError(f"S must be of shape ({ncon},{npar})")
                if is_single_p:
                    b = b + S @ single_p  # absorb fixed p into b
        else:
            ncon = 0
            nlam = 0  # no lam, delta, y variables

        has_eq_constraints = (Aeq is not None)

        if has_eq_constraints:
            if beq is None:
                raise ValueError("beq must be provided if Aeq is provided")

            if has_params:
                if Seq is None:
                    raise ValueError(
                        "Seq must be provided if Aeq is provided and pmin/pmax are provided")

            nconeq = Aeq.shape[0]
            if not Aeq.shape[1] == nx:
                raise ValueError(f"Aeq must have {nx} columns")
            if not beq.size == nconeq:
                raise ValueError(f"beq must have {nconeq} elements")

            if has_params:
                if not Seq.shape == (nconeq, npar):
                    raise ValueError(f"Seq must be of shape ({nconeq},{npar})")
                if is_single_p:
                    beq = beq + Seq @ single_p  # absorb fixed p into beq
        else:
            nconeq = 0
            nmu = 0  # no Lagrange multipliers mu

        if variational:
            if not (has_ineq_constraints or has_eq_constraints):
                print(
                    "\033[1;31mVariational GNE requested but no shared constraints are defined.\033[0m")
                variational = False

        if has_params and is_single_p:
            has_params = False  # no parameters anymore
            npar = 0

        mip_solvers = ["highs", "gurobi"]
        vgne_solvers = ["qp_gnep", "extragradient", "op_extrap", "prox_admm", "lemke", "lemke_dual", "log_ipm", 'dr_daqp', 'gpaq']
        solvers = mip_solvers + vgne_solvers

        solver = solver.lower()
        if solver not in solvers:
            raise ValueError(f"solver must be one of {', '.join(solvers)}")
        
        if solver == 'gurobi':
            gp = get_gurobi()
            if gp is None:
                print(
                    "\033[1;33mWarning: Gurobi not installed, switching to HiGHS solver.\033[0m")
                solver = "highs"
            is_mip = True
        
        if solver in vgne_solvers:
            if not variational:
                raise ValueError(f"Solution method '{solver}' can only solve variational GNEPs")
            if has_params:
                raise ValueError(f"Solution method '{solver}' can only solve non-parametric GNEPs")
            if has_pwa_objective or has_quad_objective:
                raise ValueError(f"Solution method '{solver}' can only solve GNEPs without game-design objective function")
            if len(dim)<2:
                raise ValueError(f"Solution method '{solver}' can only solve GNEPs with at least 2 agents")
            is_mip = False

        if solver == "highs":
            highspy = get_highspy()
            if highspy is None:
                raise ValueError("HiGHS solver not installed.")
            inf = highspy.kHighsInf
            is_mip = True
        elif solver == "gurobi":
            inf = gp.GRB.INFINITY
        else:
            inf = np.inf
        
        self.solver = solver
        self.is_mip = is_mip

        # Deal with variable bounds
        if lb is None:
            lb = -inf * np.ones(nx)
        if ub is None:
            ub = inf * np.ones(nx)
        if not lb.size == nx:
            raise ValueError(f"lb must have {nx} elements")
        if not ub.size == nx:
            raise ValueError(f"ub must have {nx} elements")
        if not np.all(ub >= lb):
            raise ValueError("Inconsistent variable bounds: some ub < lb")
        if is_mip and (any(ub < inf) or any(lb > -inf)):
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

        if has_ineq_constraints and is_mip:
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

        if has_eq_constraints and is_mip:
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
            
        if solver == 'highs':
            if has_params:
                def idx_p(t): return nx + t
            else:
                idx_p = None

            if has_ineq_constraints:
                def idx_lam(j, k): return nx + npar + cum_dim_lam[j] + k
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
                
            self.idx_lam = idx_lam
            self.idx_mu = idx_mu
            self.idx_delta = idx_delta
            self.idx_eps = idx_eps

            mip = highspy.Highs()
            self.kHighsInf = highspy.kHighsInf

            # ------------------------------------------------------------------
            # 1. Add variables with bounds
            # ------------------------------------------------------------------
            # All costs default to 0 => min 0 (feasibility problem).

            # x: free (or set bounds as needed)
            for i in range(nx):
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

                    # Equality: lower = upper = -c_j
                    rhs = -float(c[j][idx_x(j, i)])
                    num_nz = len(indices)
                    if num_nz == 0:
                        # still add the row with empty pattern
                        mip.addRow(rhs, rhs, 0, [], [])
                    else:
                        mip.addRow(rhs, rhs, num_nz,
                                    np.array(indices, dtype=np.int64),
                                    np.array(values, dtype=np.double))

            if has_ineq_constraints:
                # (b) 0 <= lam(i,j) <= M * delta(j)
                for j in range(N):
                    ind_lam = 0
                    for k in range(ncon):
                        if G[k, j]:  # agent j involved in constraint k or vGNE
                            indices = np.array(
                                [idx_lam(j, ind_lam), idx_delta(k)], dtype=np.int64)
                            values = np.array([1.0, -M], dtype=np.double)
                            lower = -inf
                            upper = 0.
                            mip.addRow(lower, upper, len(
                                indices), indices, values)
                            ind_lam += 1

                # (c) b + S p - A x <= M (1-delta)
                for i in range(ncon):
                    indices = [idx_delta(i)]
                    values = [M]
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

                # (d) A x <= b + S p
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
                    num_nz = len(indices)
                    mip.addRow(-inf, rhs, num_nz,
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
                    
        elif solver == "gurobi":

            m = gp.Model("GNEP_LQ_MIP")
            mip = SimpleNamespace()
            mip.model = m
            
            # x variables
            x = m.addVars(range(nx), lb=lb.tolist(), ub=ub.tolist(), vtype=gp.GRB.CONTINUOUS, name="x")
            mip.x = x
            p = m.addVars(range(npar), lb=pmin.tolist(), ub=pmax.tolist(), vtype=gp.GRB.CONTINUOUS, name="p") if has_params else None
            mip.p = p

            if has_ineq_constraints:
                # lam: lam >=0
                lam = []
                for j in range(N):
                    lam_j = m.addVars(range(dim_lam[j]), lb=0.0, ub=inf, vtype=gp.GRB.CONTINUOUS, name=f"lam_{j}")
                    lam.append(lam_j)
                # delta: binary
                delta = m.addVars(range(ncon), vtype=gp.GRB.BINARY, name="delta")
                mip.lam = lam
                mip.delta = delta
            else:
                lam = None
                delta = None
            
            if has_eq_constraints:
                # mu: free
                mu = []
                for j in range(N):
                    mu_j = m.addVars(range(dim_mu[j]), lb=-inf, ub=inf, vtype=gp.GRB.CONTINUOUS, name=f"mu_{j}")
                    mu.append(mu_j)
                mip.mu = mu
            else:
                mu = None
            
            if has_pwa_objective:
                eps = m.addVars(range(nJ), lb=-inf, ub=inf, vtype=gp.GRB.CONTINUOUS, name="eps") 
                mip.eps = eps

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
                    KKT1_i = gp.quicksum(row_Q[t]*x[t] for t in range(nx)) + c[j][cum_dim_x[j] + i]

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

            if has_ineq_constraints:
                # (b) 0 <= lam(i,j) <= M * delta(j)
                for j in range(N):
                    ind_lam = 0
                    for k in range(ncon):
                        if G[k, j]:  # agent j involved in constraint k or vGNE
                            m.addConstr(lam[j][ind_lam] <= M * delta[k], name=f"big-M-lam_{j}_constr_{k}")
                            ind_lam += 1

                # (c) b + S p - A x <= M (1-delta)
                for i in range(ncon):
                    m.addConstr(b[i] + gp.quicksum(S[i,t]*p[t] for t in range(npar) if has_params) - gp.quicksum(A[i,k]*x[k] for k in range(nx)) <= M * (1. - delta[i]), name=f"big-M-slack_constr_{i}")

                # (d) A x <= b + S p
                for i in range(ncon):
                    m.addConstr(gp.quicksum(A[i,k]*x[k] for k in range(nx)) <= b[i] + gp.quicksum(S[i,t]*p[t] for t in range(npar) if has_params), name=f"shared_ineq_constr_{i}")

            if has_eq_constraints:
                # (d2) Aeq x - Seq p = beq
                for i in range(nconeq):
                    m.addConstr(gp.quicksum(Aeq[i,k]*x[k] for k in range(nx)) - gp.quicksum(Seq[i,t]*p[t] for t in range(npar) if has_params) == beq[i], name=f"shared_eq_constr_{i}")
                    
            if variational:
                if has_ineq_constraints:
                    # exclude box constraints, they have their own multipliers. Shared constraints are first, indexed 0, ..., ncon-nbox-1
                    for j in range(ncon-nbox):
                        # indices of agents involved in constraint j
                        ii = np.argwhere(G[j, :])
                        i1 = int(ii[0].item())  # first agent involved
                        for k in range(1, len(ii)):  # loop not executed if only one agent involved
                            i2 = int(ii[k].item())  # other agent involved
                            m.addConstr(lam[i1][lam_map[j, i1]] == lam[i2][lam_map[j, i2]], name=f"variational_ineq_constr_{j}")
                if has_eq_constraints:
                    for j in range(nconeq):
                        # indices of agents involved in constraint j
                        ii = np.argwhere(Geq[j, :])
                        i1 = int(ii[0].item())  # first agent involved
                        for k in range(1, len(ii)):  # loop not executed if only one agent involved
                            i2 = int(ii[k].item())  # other agent involved
                            m.addConstr(mu[i1][mu_map[j, i1]] == mu[i2][mu_map[j, i2]], name=f"variational_eq_constr_{j}")

            if has_pwa_objective:
                # (e) eps[k] >= D[k](i,:) x + E[k](i,:) p + h[k](i), i=1..nk
                for k in range(nJ):
                    for i in range(D_pwa[k].shape[0]):
                        m.addConstr(eps[k] >= gp.quicksum(D_pwa[k][i,t]*x[t] for t in range(nx)) + gp.quicksum(E_pwa[k][i,t]*p[t] for t in range(npar) if has_params) + h_pwa[k][i], name=f"pwa_obj_constr_{k}_{i}")
                        row_Di = D_pwa[k][i, :]
                        if has_params:
                            row_Ei = E_pwa[k][i, :]

                J_PWA = gp.quicksum(eps[k] for k in range(nJ)) # Define objective function term: min sum(eps)
            else:
                J_PWA = 0.0
            
            if has_quad_objective:
                J_Q = 0.5 * gp.quicksum(Q_J[i, j] * (x[i] if i < nx else p[i - nx]) * (x[j] if j < nx else p[j - nx]) for i in range(nx + npar) for j in range(nx + npar)) + gp.quicksum(c_J[i] * (x[i] if i < nx else p[i - nx]) for i in range(nx + npar))
            else:
                J_Q = 0.0
                
            m.setObjective(J_PWA + J_Q, gp.GRB.MINIMIZE)
            
        elif solver in vgne_solvers:
            mip = SimpleNamespace() # store problem data in the object for use in the ADMM algorithm. It's called mip for consistency with the other solvers, even if no MILP model is created.  
            mip.Q = Q
            mip.c = c
            mip.F = F
            mip.b = b
            mip.Aeq = Aeq
            mip.beq = beq
            
            if solver == "lemke" and np.isinf(lb).any():
                print("\033[1;31mWarning\033[0m: Lemke's algorithm requires finite lower bounds on variables. Setting any -inf bounds to -1.e4.")
                lb[np.isinf(lb)] = -1.e4
                            
        self.mip = mip
        self.dim = dim
        self.has_params = has_params
        self.is_single_p = is_single_p
        self.single_p = single_p
        self.has_ineq_constraints = has_ineq_constraints
        self.has_eq_constraints = has_eq_constraints
        self.has_pwa_objective = has_pwa_objective
        self.nx = nx
        self.npar = npar
        self.ncon = ncon
        self.nconeq = nconeq
        self.N = N
        self.G = G
        self.A = A
        self.Geq = Geq
        self.dim_lam = dim_lam
        self.dim_mu = dim_mu
        self.M = M
        self.lb = lb
        self.ub = ub
        self.nbox = nbox
        self.pmin = pmin
        self.pmax = pmax
        if has_pwa_objective:
            self.nJ = nJ
        else:
            self.nJ = 0

        self.Q = Q
        self.c = c
        self.F = F
        self.b = b
        self.S = S
        self.Aeq = Aeq
        self.beq = beq
        self.Seq = Seq

        self.nvar = nx
        self.i2 = np.cumsum(dim)  # x_i = x(i1[i]:i2[i])
        self.i1 = np.hstack((0, self.i2[:-1]))
        not_i = [list(range(dim[0], self.nvar))]
        for i in range(1, self.N):
            not_i.append(list(range(self.i2[i-1])) + list(range(self.i2[i], self.nvar)))
        self.not_i = not_i # x_{-1} = x(not_i[i])


    def solve(self, max_solutions=1, verbose=0, solver_options=None):
        """Solve a linear quadratic generalized GNE problem and associated game-design problem via mixed-integer linear programming (MILP) or mixed-integer quadratic programming (MIQP):

            min_{x,p,y,lam,delta,eps} sum(eps[k])  (if D,E,h provided)
                                      + 0.5 *[x;p]^T Q_J [x;p] + c_J^T [x;p]  (if Q_J,c_J provided)
            s.t.
                eps[k] >= D_pwa[k](i,:) x + E_pwa[k](i,:) p + h_pwa[k](i), i=1,...,nk  
                Q_ii x_i + c_i + F_i p + Q_{i(-i)} x(-i) + A_i^T lam_i + Aeq_i^T mu_i = 0 
                                                (individual 1st KKT condition)
                A x <= b + S  p                  (shared inequality constraints)
                Aeq x = beq + Seq p              (shared equality constraints)
                lam(i,j) >= 0                    (individual Lagrange multipliers)
                b + S p - A x <= M (1-delta)     (delta(j) = 1 -> constraint j is active)
                0 <= lam(i,j) <= M * delta(j)    (delta(j) = 0 -> lam(i,j) = 0 for all agents i)
                delta(j) binary
                lb <= x <= ub                    (variable bounds, possibly infinite)
                pmin <= p <= pmax            

        If D_pwa, E_pwa, h_pwa, Q_J, and c_J are None, the objective function is omitted, and only an equilibrium point is searched for. If pmin = pmax (or pmin,pmax are None), the problem reduces to finding a solution to a standard (non-parametric) GNEP-QP (or, in case infinitely many exist, the one
        minimizing f(x,p)). The MILP solver specified during object construction is used to solve the problem.

        When multiple solutions are searched for (max_solutions > 1), the MIP is solved multiple times, adding a "no-good" cut after each solution found to exclude it from the feasible set.
        
        MILP is used when no quadratic objective function is specified, otherwise MIQP is used (only Gurobi supported). 
        
        Alternatively, if the solver specified is "prox_admm", "lemke", "lemke_dual", "log_ipm", "dr_daqp", or "gpaq", the corresponding algorithm is used to solve the variational GNEP without parameters (or with a fixed parameter) and without PWA or quadratic objective function. 

        Parameters
        ----------
        max_solutions : int
            Maximum number of solutions to look for (1 by default).
        verbose : int
            Verbosity level: 0 = None, 1 = minimal, 2 = detailed.
        solver_options : dict
            Dictionary of solver-specific options to set before solving (not required by MIP solvers).
            
            For 'highs' and 'gurobi' solvers, the following options are supported:
                time_limit : Time limit in seconds
                mip_gap : Relative MIP gap tolerance
                
            For 'qp_gnep' solver, the following options are supported (see qp_gnep.py for details):
                proximal : Use proximal regularization
                solver : Solver to use
                rho : Proximal regularization parameter (only used when proximal=True)
                tol : stopping tolerance. Stop when (lambda^k)'(A x^k - b) < tol (only used when proximal=True)
                maxiter : Maximum number of proximal iterations 
                hessian_reg : Hessian regularization (only used when proximal=False)
                reduced : Use reduced formulation by eliminating variables x_i and dual vars of eq. constraints 
                anderson : Use Anderson acceleration (only used when proximal=True)
                guler : Use Guler's acceleration (only used when proximal=True)
                
            For 'extragradient' solver, the following options are supported (see extragrad_lq.py for details):
                tol : stopping tolerance (meaning depends on `stopping`)
                maxiter : Maximum number of extragradient iterations
                alpha: Step size for the extragradient iterations (default 0.99/spectral_norm(G))
                x0: Initial guess for the extragradient iterations (projected to X if infeasible)
                stopping : 'step' (default, cheap step-difference test), 'residual' (natural-map
                    residual, free for extragradient since it reuses the method's own half-step),
                    or 'gap' (LP-based merit function; not recommended when X is unbounded)
                check_every : evaluate the 'residual'/'gap' check every this many iterations (default 1)
                get_lambda: If True, return the Lagrange multipliers for the shared inequality constraints

            For 'op_extrap' solver, the following options are supported (see operator_extrapolation.py for details):
                x0: Initial guess for the operator-extrapolation iterations (projected to X if infeasible)
                L, mu : Lipschitz constant / monotonicity modulus of the pseudogradient; if None (default),
                    computed exactly from the game data
                safety : safety factor in (0,1] applied to the theoretical step size (default 1.0)
                tol : stopping tolerance (meaning depends on `stopping`)
                maxiter : Maximum number of operator-extrapolation iterations (default 1000)
                stopping : 'step' (default, cheap step-difference test), 'residual' (natural-map
                    residual, a genuine optimality measure), or 'gap' (LP-based merit function)
                check_every : evaluate the 'residual'/'gap' check every this many iterations (default 1)
                check_monotonicity : if True (default), raise an error when the game is not
                    (numerically) strongly monotone rather than iterating on a formula that assumes it
                active_set_finish: If True (default), once the DAQP active-constraint pattern stabilizes,
                    attempt an exact finish by solving the reduced KKT system directly ("DR-DAQP" idea),
                    typically terminating in far fewer iterations than pure operator extrapolation
                get_lambda: If True, return the Lagrange multipliers for the shared inequality constraints

            For 'prox_admm' solver, the following options are supported (see prox_admm_gne.py for details):
                maxiter : Maximum number of ADMM iterations
                rho : augmented Lagrangian parameter
                tol : stopping tolerance
                gamma : proximal operator parameter
                x0 : Initial guess for the ADMM iterations

            For 'log_ipm' solver, the following options are supported (see log_ipm_gnep.py for details):
                eps : barrier-parameter convergence threshold  (mu <= eps)
                tau : Newton-step norm threshold for inner termination
                eta1 : max Newton steps per outer iteration (centering)
                eta2 : max Newton steps in the final refinement pass
                gamma : diagonal regularisation for the Newton system
                beta  : step-size damping  (alpha = 1/max(1, (1/(2*beta))||Delta_v||^2_inf))
                max_outer: hard cap on outer iterations
            
            For 'lemke' solver:
                max_iter : maximum number of iterations
                tol : tolerance for convergence of Lemke's algorithm
            
            For 'lemke_dual' solver:
                max_iter : maximum number of iterations 
                tol : tolerance for convergence of Lemke's algorithm applied to the dual LCP.
            
            For 'dr_daqp' solver, see https://darnstrom.github.io/daqp/parameters/.

            For 'gpaq' solver, the following options are supported (see gpaq.py for details):
                tol : tolerance of the active-set tracker and of the proximal-point stopping test
                max_intervals : maximum number of active-set changes per homotopy solve
                rho : proximal-point regularization (None = automatic, 0 = strongly monotone game)
                max_prox_iters : maximum number of proximal-point iterations
                check_monotonicity : check strong monotonicity to select rho automatically
                d_min, d_max, v_min, v_max : homotopy ramp ranges
                refact_interval : number of pivots between full refactorizations
                x0, W0 : warm-start point and active set

        Returns
        -------
        sol : SimpleNamespace (or list of SimpleNamespace, if multiple solutions are searched for)
            Each entry has the following fields:
                x = generalized Nash equilibrium
                p = parameter vector (if any)
                lam = list of Lagrange multipliers for each agent (if any) in the order:
                    - shared inequality constraints
                    - finite lower bounds for agent i
                    - finite upper bounds for agent i
                delta = binary variables for shared inequalities (if any)
                mu = list of Lagrange multipliers for equalities for each agent (if any)
                eps = optimal value of the objective function (if xdes is provided)
                G = boolean matrix indicating which constraints involve which agents (if any inequalities)
                Geq = boolean matrix indicating which equalities involve which agents (if any equalities)
                status_str = HiGHS MIP model status (or other solver status) as string
                elapsed_time = time taken to solve the MILP (in seconds)

        (C) 2025-2026 Alberto Bemporad
        """

        nx = self.nx
        npar = self.npar
        ncon = self.ncon
        nconeq = self.nconeq
        nbox = self.nbox
        N = self.N
        A = self.A
        if self.is_mip:
            G = self.G
            Geq = self.Geq
            dim_lam = self.dim_lam
            dim_mu = self.dim_mu

        pmin = self.pmin

        if not self.has_ineq_constraints and max_solutions > 1:
            print(
                "\033[1;31mCannot search for multiple solutions if no inequality constraints are present.\033[0m")
            max_solutions = 1
        if max_solutions > 1 and self.solver == 'prox_admm':
            print(
                "\033[1;31mProximal ADMM solver does not support multiple solution search.\033[0m")
            max_solutions = 1

        if self.is_mip:
            if verbose >= 1:
                print("Solving MIP problem ...")

            if solver_options is None:
                solver_options = {}

            if self.solver == 'highs':
                highspy = get_highspy()
                idx_lam = self.idx_lam
                idx_mu = self.idx_mu
                idx_delta = self.idx_delta
                idx_eps = self.idx_eps
                inf = highspy.kHighsInf
                if verbose < 2:
                    self.mip.setOptionValue("log_to_console", False)
                    
                if "time_limit" in solver_options:
                    self.mip.setOptionValue("time_limit", solver_options["time_limit"])
                if "mip_gap" in solver_options:
                    self.mip.setOptionValue("mip_rel_gap", solver_options["mip_gap"])

            else:
                gp = get_gurobi()
                self.mip.model.setParam('OutputFlag', verbose >=2)
                
                if "time_limit" in solver_options:
                    self.mip.model.setParam('TimeLimit', solver_options["time_limit"])
                if "mip_gap" in solver_options:
                    self.mip.model.setParam('MIPGap', solver_options["mip_gap"])

            x = None
            p = None
            lam = None
            delta = None
            mu = None
            eps = None

            go = True
            solutions = []  # store found solutions
            found = 0
            while go and (found < max_solutions):

                t0 = time.perf_counter()
                
                if self.solver == 'highs':
                    status = self.mip.run()
                    model_status = self.mip.getModelStatus()
                    status_str = self.mip.modelStatusToString(model_status)

                    if (status != highspy.HighsStatus.kOk) or (model_status != highspy.HighsModelStatus.kOptimal):
                        if verbose >= 1:
                            print(f"HiGHS solver status: {status_str}")
                        go = False
                else:
                    self.mip.model.optimize()
                    go = (self.mip.model.status == gp.GRB.OPTIMAL)
                    status_str = 'optimal solution found' if go else 'not solved'
                    
                t0 = time.perf_counter() - t0

                if go:
                    found += 1
                    if self.solver == 'highs':
                        sol = self.mip.getSolution()
                        x_full = np.array(sol.col_value, dtype=float)
                    else:
                        x_full = np.array(list(self.mip.model.getAttr('X', self.mip.x).values()))

                    if verbose == 1 and max_solutions > 1:
                        print(".", end="")
                        if found % 50 == 0 and found > 0:
                            print("")

                    # Extract slices
                    x = x_full[0:nx].reshape(-1)
                    if self.has_params:
                        if self.solver == 'highs':
                            p = x_full[nx:nx+npar].reshape(-1)
                        else:
                            p = np.array(list(self.mip.model.getAttr('X', self.mip.p).values()))
                    else:
                        p = pmin  # fixed p (or None)

                    if self.has_ineq_constraints:
                        if self.solver == 'highs':
                            delta = x_full[idx_delta(0):idx_delta(ncon)].reshape(-1)
                        else:
                            delta = np.array(list(self.mip.model.getAttr('X', self.mip.delta).values()))
                        # Round delta to {0,1} just in case
                        delta = 0 + (delta > 0.5)
                        
                        lam = []
                        for j in range(N):
                            lam_j = np.zeros(ncon)
                            if self.solver == 'highs':
                                lam_j[G[:, j]] = x_full[idx_lam(
                                    j, 0):idx_lam(j, dim_lam[j])]
                            else:
                                lam_j[G[:, j]] = np.array(list(self.mip.model.getAttr('X', self.mip.lam[j]).values()))
                            lam_g = lam_j[:ncon - nbox]  # exclude box constraints
                            # add only multipliers for box constraints involving agent j
                            # Start with finite lower bounds
                            for k in range(ncon - nbox, ncon):
                                if G[k, j] and sum(A[k, :]) < -0.5:
                                    lam_g = np.hstack((lam_g, lam_j[k]))
                            for k in range(ncon - nbox, ncon):
                                if G[k, j] and sum(A[k, :]) > 0.5:
                                    lam_g = np.hstack((lam_g, lam_j[k]))
                            lam.append(lam_g.reshape(-1))

                    if self.has_eq_constraints:
                        mu = []
                        for j in range(N):
                            mu_j = np.zeros(nconeq)
                            if self.solver == 'highs':
                                mu_j[Geq[:, j]] = x_full[idx_mu(
                                    j, 0):idx_mu(j, dim_mu[j])]
                            else:
                                mu_j[Geq[:, j]] = np.array(list(self.mip.model.getAttr('X', self.mip.mu[j]).values()))
                            mu.append(mu_j.reshape(-1))

                    if self.has_pwa_objective:
                        if self.solver == 'highs':
                            eps = np.array(x_full[idx_eps(0):idx_eps(self.nJ)]).reshape(-1)
                        else:
                            eps = np.array(list(self.mip.model.getAttr('X', self.mip.eps).values()))

                    solutions.append(SimpleNamespace(x=x, p=p, lam=lam, delta=delta, mu=mu,
                                    eps=eps, status_str=status_str, G=G, Geq=Geq, elapsed_time=t0))

                    if found < max_solutions:
                        # Append no-good constraint to exclude this delta in future iterations
                        # sum_{i: delta_k(i)=1} delta(i) - sum_{i: delta_k(i)=0} delta(i) <= -1 + sum(delta_k(i))
                        if self.solver == 'highs':
                            indices = np.array([idx_delta(k)
                                            for k in range(ncon)], dtype=np.int64)
                            values = np.ones(ncon, dtype=np.double)
                            values[delta < 0.5] = -1.0
                            lower = -inf
                            upper = np.sum(delta) - 1.
                            self.mip.addRow(lower, upper, len(
                                indices), indices, values)
                        else:
                            self.mip.model.addConstr(
                                gp.quicksum(self.mip.delta[k] if delta[k] > 0.5 else -self.mip.delta[k] for k in range(ncon)) <= - 1. + np.sum(delta),
                                name=f"no_good_cut_{found}")

            if verbose == 1:
                print(f" done. {found} combinations found")
        
        else:
            if verbose >= 1:
                print(f"Solving via '{self.solver}' method ...")
            
            if solver_options is None:
                solver_options = {}
            
            if self.solver == 'qp_gnep':
                t_qp = time.perf_counter()            
                sol = qp_gnep(self.dim, self.mip.Q, self.mip.c, self.A, self.mip.b, lb=self.lb, ub=self.ub, Aeq=self.mip.Aeq, beq=self.mip.beq, verbose=verbose, **solver_options)
                t_qp = time.perf_counter() - t_qp
                sol.elapsed_time = t_qp
                
            elif self.solver == 'extragradient':
                t_extragrad = time.perf_counter()            
                sol = extragradient_gnep(self.dim, self.mip.Q, self.mip.c, self.A, self.mip.b, lb=self.lb, ub=self.ub, Aeq=self.mip.Aeq, beq=self.mip.beq, verbose=verbose, **solver_options)
                t_extragrad = time.perf_counter() - t_extragrad
                sol.elapsed_time = t_extragrad

            elif self.solver == 'op_extrap':
                t_op_extrap = time.perf_counter()
                sol = operator_extrapolation_gnep(self.dim, self.mip.Q, self.mip.c, self.A, self.mip.b, lb=self.lb, ub=self.ub, Aeq=self.mip.Aeq, beq=self.mip.beq, verbose=verbose, **solver_options)
                t_op_extrap = time.perf_counter() - t_op_extrap
                sol.elapsed_time = t_op_extrap

            elif self.solver == 'prox_admm':
                t_admm = time.perf_counter()
                # Check if solver_options has the required options for the ADMM algorithm, and set defaults if not provided.
                if "x0" not in solver_options:
                    x0 = None
                else:
                    x0 = solver_options["x0"]
                if "maxiter" not in solver_options:
                    maxiter = 1000
                else:
                    maxiter = solver_options["maxiter"]
                if "tol" not in solver_options:
                    tol = 1e-6
                else:
                    tol = solver_options["tol"]
                if "rho" not in solver_options:
                    rho = 1.0
                else:
                    rho = solver_options["rho"]
                if "gamma" not in solver_options:
                    gamma = 1.0
                else:
                    gamma = solver_options["gamma"]
            
                sol = solve_prox_admm(self.dim, self.mip.Q, self.mip.c, self.A, self.mip.b, C=self.mip.Aeq, d=self.mip.beq, lb=self.lb, ub=self.ub, x0=x0, rho=rho, gamma=gamma, maxiter=maxiter, tol=tol, verbose=verbose)
                t_admm = time.perf_counter() - t_admm
                sol.elapsed_time = t_admm
                
            elif self.solver == 'lemke':
                t_lemke = time.perf_counter()
                Qi, p, S = self.transform_cost(self.mip.Q, self.mip.c)
                # The method assumes A x + b >= 0 and lb>=-inf
                A_lemke = -self.A if self.A is not None else np.zeros((0, self.nx))
                b_lemke = self.mip.b if self.mip.b is not None else np.zeros(0)
                sol = solve_lemke(Qi, S, p, A_lemke, b_lemke, self.lb, self.ub, Aeq=self.mip.Aeq, beq=self.mip.beq, **solver_options)
                t_lemke = time.perf_counter() - t_lemke
                sol.elapsed_time = t_lemke
            
            elif self.solver == 'lemke_dual':
                t_lemke_dual = time.perf_counter()
                sol = solve_lemke_dual(self.mip.Q, self.mip.c, self.dim, self.A, self.mip.b, self.lb, self.ub, self.mip.Aeq, self.mip.beq, **solver_options)  
                t_lemke_dual = time.perf_counter() - t_lemke_dual
                sol.elapsed_time = t_lemke_dual

            elif self.solver == 'log_ipm':
                t_log_ipm = time.perf_counter()
                Qi, p, S = self.transform_cost(self.mip.Q, self.mip.c)
                # The method assumes A x + b >= 0
                sol = solve_log_ipm(self.N, self.dim, Qi, S, p, -self.A, self.mip.b, self.mip.Aeq, self.mip.beq, self.lb, self.ub, **solver_options)
                t_log_ipm = time.perf_counter() - t_log_ipm
                sol.elapsed_time = t_log_ipm
            
            elif self.solver == 'dr_daqp':
                t_daqp = time.perf_counter()
                G = np.asarray(self.pseudogradient_matrix(), dtype=c_double)
                r = np.zeros(self.nvar, dtype=c_double)
                for i in range(N):
                    r[self.i1[i]:self.i2[i]] = self.mip.c[i][self.i1[i]:self.i2[i]]
                    
                AA, bb = add_box_constraints(self.nvar, self.A, self.mip.b, self.lb, self.ub)
                ncon = AA.shape[0]
                
                if ncon>0 and self.has_eq_constraints:
                    AA_daqp = np.vstack((AA, self.Aeq)).astype(c_double)
                    bupper_daqp = np.concatenate((bb, self.mip.beq), dtype=c_double)
                    blower_daqp = np.concatenate((-np.full(ncon, np.inf, dtype=c_double), self.mip.beq), dtype=c_double)
                    sense_daqp = np.concatenate((np.zeros(ncon, dtype=c_int), 5*np.ones(self.nconeq, dtype=c_int)))  # 1 for inequalities, 1+4 for equalities
                elif ncon>0 and not self.has_eq_constraints:
                    AA_daqp = np.asarray(AA, dtype=c_double)
                    bupper_daqp = np.asarray(bb, dtype=c_double)
                    blower_daqp = -np.full(ncon, np.inf, dtype=c_double)
                    sense_daqp = np.zeros(ncon, dtype=c_int)  # 0 for inequalities
                elif ncon==0 and self.has_eq_constraints:
                    AA_daqp = np.asarray(self.mip.Aeq, dtype=c_double)
                    bupper_daqp = np.asarray(self.mip.beq, dtype=c_double)
                    blower_daqp = np.asarray(self.mip.beq, dtype=c_double)
                    sense_daqp = 5*np.ones(self.nconeq, dtype=c_int)  # 1+4 for equalities
                else:                    
                    AA_daqp = np.zeros((0, self.nvar), dtype=c_double)
                    bupper_daqp = np.zeros(0, dtype=c_double)
                    blower_daqp = np.zeros(0, dtype=c_double)
                    sense_daqp = np.zeros(0, dtype=c_int)
                
                x_daqp, _, exitflag, info = daqp.solve(G, r, AA_daqp, bupper_daqp, blower_daqp, sense=sense_daqp, is_avi=True, **solver_options)
                t_daqp = time.perf_counter() - t_daqp
                
                lam = info["lam"]
                num_iters = info["iterations"]                 
                info.pop("lam", None)      
                info.pop("iterations", None)          
                
                sol = SimpleNamespace(
                    x=x_daqp, 
                    lam=lam, 
                    mu=None, 
                    status_str=str(exitflag), 
                    G=self.G, 
                    Geq=self.Geq, 
                    elapsed_time=t_daqp,
                    num_iters=num_iters,
                    info=info)

            elif self.solver == 'gpaq':
                t_gpaq = time.perf_counter()
                opts = dict(solver_options)
                opts.setdefault("verbose", verbose >= 1)
                sol = gpaq(self.dim, self.mip.Q, self.mip.c, A=self.A, b=self.mip.b, Aeq=self.mip.Aeq, beq=self.mip.beq, lb=self.lb, ub=self.ub, **opts)
                t_gpaq = time.perf_counter() - t_gpaq
                sol.elapsed_time = t_gpaq
                sol.mu = sol.nu

            sol.f = [0.5 * sol.x.T @ self.mip.Q[i] @ sol.x + self.mip.c[i].T @ sol.x for i in range(N)]
            sol.p = self.single_p            
            sol.eps = None
            sol.delta = None

            solutions = [sol]
            

        if len(solutions) == 1:
            return solutions[0]
        elif len(solutions) == 0:
            if verbose == 1:
                print(" done. No solution found")
            return None
        else:
            return solutions
        
    def cost_eval(self, i, x, p=None):
        """Evaluate the cost function of agent i at strategy profile x and parameter p (if any).

        Parameters
        ----------
        i : int
            Index of the agent whose cost is evaluated.
        x : array_like
            Strategy profile of all agents (including agent i).
        p : array_like, optional
            Current value of the parameter vector (if any).

        Returns:
        -----------
        f : float
            Cost function value for agent i at strategy profile x and parameter p, fi(x,p).
        """
        
        xmi = x[self.not_i[i]]  # strategies of other agents
        i1 = self.i1[i]
        i2 = self.i2[i]
        
        if self.has_params and p is None:
            raise ValueError("Parameter vector p must be provided to evaluate cost when parameters are present in the problem.")
        if self.is_single_p and p is not None and not np.allclose(p, self.single_p):
            # At construction, the single fixed parameter vector was used to redefine the problem as a standard GNEP without parameters.
            raise ValueError("Parameter vector p cannot be different from the fixed p used at object construction")
                    
        Qi = np.array(self.Q[i][i1:i2,i1:i2])
        ci = self.c[i][i1:i2]+(self.Q[i][i1:i2, :][:, self.not_i[i]]@xmi).reshape(-1)
        if self.has_params and self.F is not None:
            ci += (self.F[i][i1:i2, :]@p).reshape(-1)

        f = 0.5 * x[i1:i2].T @ Qi @ x[i1:i2] + ci.T @ x[i1:i2]        
        return f

    def best_response(self, i, x, p=None,  active_ineq=None, active_lb=None, active_ub=None):
        """Compute the best response of agent i to the strategies x(-i) of the other agents and parameter p (if any) by solving a single-agent QP problem.

        Parameters
        ----------
        i : int
            Index of the agent whose best response is computed.
        x : array_like
            Current strategy profile of all agents (including agent i).
        p : array_like, optional
            Current value of the parameter vector (if any).
        active_ineq : list of int, optional
            Indices of active shared inequality constraints, only used for initial guess
        active_lb : list of int, optional
            Indices of active lower bound constraints for agent i, only used for initial guess
        active_ub : list of int, optional
            Indices of active upper bound constraints for agent i, only used for initial guess

        Returns:
        -----------
        sol : SimpleNamespace
            Solution object with fields:
            x : ndarray
                best response of agent i, within the full vector x.
            f : ndarray
                optimal objective value for agent i at best response, fi(x).
            lam : ndarray
                dual variables associated with the constraints of agent i's optimization problem, ordered as:
                - shared inequality constraints (in the order they are defined in the problem, excluding those not involving agent i)
                - finite lower bounds for agent i
                - finite upper bounds for agent i
            eta : ndarray
                dual variables associated with the equality constraints of agent i's optimization problem, ordered as they are defined in the problem, excluding those not involving agent i
            stats : Statistics about the optimization result.
        """
        
        xmi = x[self.not_i[i]]  # strategies of other agents
        i1 = self.i1[i]
        i2 = self.i2[i]
        
        if self.has_params and p is None:
            raise ValueError("Parameter vector p must be provided to compute best response when parameters are present in the problem.")
        if self.is_single_p and p is not None and not np.allclose(p, self.single_p):
            # At construction, the single fixed parameter vector was used to redefine the problem as a standard GNEP without parameters.
            raise ValueError("Parameter vector p cannot be different from the fixed p used at object construction")
                    
        Qi = np.array(self.Q[i][i1:i2,i1:i2])
        ci = self.c[i][i1:i2]+(self.Q[i][i1:i2, :][:, self.not_i[i]]@xmi).reshape(-1)
        if self.has_params and self.F is not None:
            ci += (self.F[i][i1:i2, :]@p).reshape(-1)

        if self.b is not None:
            b = self.b-(self.A[:,self.not_i[i]]@xmi).reshape(-1)
            if self.has_params and self.S is not None:
                b += (self.S@p).reshape(-1)
        else:
            b = None
                
        if self.beq is not None:
            beq = self.beq-(self.Aeq[:,self.not_i[i]]@xmi).reshape(-1)
            if self.has_params and self.Seq is not None:
                beq += (self.Seq@p).reshape(-1)
        else:
            beq = None
        
        A = self.A[:,i1:i2] if self.A is not None else None
        Aeq = self.Aeq[:,i1:i2] if self.Aeq is not None else None
        
        lb = self.lb[i1:i2] if self.lb is not None else None
        ub = self.ub[i1:i2] if self.ub is not None else None

        ncon = A.shape[0] if A is not None else 0
        nvar = self.dim[i]
        neq = Aeq.shape[0] if Aeq is not None else 0
        
        AA = np.zeros((ncon+neq, nvar))
        bu = np.zeros(ncon+neq)
        bl = np.zeros(ncon+neq)
        
        if ncon>0:
            AA[:ncon, :] = A
            bu[:ncon] = b
            bl[:ncon] = -np.inf*np.ones(ncon)
        if neq>0:
            AA[ncon:ncon+neq, :] = Aeq
            bu[ncon:ncon+neq] = beq
            bl[ncon:ncon+neq] = beq
        if lb is not None or ub is not None:
            AA = np.vstack((AA, np.eye(nvar)))
        if lb is not None:
            bl = np.hstack((bl, lb))
        else:
            bl = np.hstack((bl, -np.inf*np.ones(nvar)))
        if ub is not None:
            bu = np.hstack((bu, ub))
        else:
            bu = np.hstack((bu, np.inf*np.ones(nvar)))
        
        # Initial active set
        sense = np.zeros(AA.shape[0], dtype=np.int32)
        if neq>0:
            sense[ncon:ncon+neq] = 5 # equality constraints are active and immutable
        if active_ineq is not None:
            sense[:ncon][active_ineq] = 1 # active inequality constraints start as active at the upper-bound but are mutable
        if active_lb is not None:
            sense[ncon+neq:][active_lb] = 3 # active lower bounds start as active at the lower-bound but are mutable
        if active_ub is not None:
            sense[ncon+neq:][active_ub] = 1 # active upper bounds start as active at the upper-bound but are mutable

        xi, _, flag, report = daqp.solve(Qi, ci, AA, bu, bl, sense=sense) # Warm-start x0 not supported by daqp, only active set, if provided

        if flag != 1:
            raise ValueError(f"QP solver failed with flag {flag}. See report for details:\n {report}")

        # dual variables
        lam = report["lam"]
        eta = lam[ncon:ncon+neq] if neq>0 else np.array([]) # dual variables for equality constraints (extract before lam is overwritten)
        lam_ub = np.maximum(lam[ncon+neq:], 0.) if self.ub is not None else np.array([])
        lam_lb = np.maximum(-lam[ncon+neq:], 0.) if self.lb is not None else np.array([])
        lam = np.hstack((lam[:ncon], lam_lb, lam_ub)) # dual variables for inequality constraints, lower bounds, and upper bounds

        x_sol = x.copy()
        x_sol[i1:i2] = xi
        fi = 0.5 * x_sol.T @ self.Q[i] @ x_sol + self.c[i].T@x_sol
        if self.has_params and self.F is not None:
            fi += (self.F[i]@p).T @ x_sol

        sol = SimpleNamespace()
        sol.x = x_sol
        sol.f = fi
        sol.lam = lam
        sol.eta = eta
        sol.stats = {"flag": flag, "report": report}
        return sol
    
    def check_equilibrium(self, x, p=None, verbose=True, **kwargs):
        """ Check if x is a GNE by evaluating the best response of each agent at x and comparing it with x, as well as comparing the associated objective values.
        
        Parameters:
        -----------
        x : array-like
            Joint strategy to check for equilibrium.
        p : array-like, optional
            Game parameters to check for equilibrium. Only used for parametric GNEPs.
        verbose : bool, optional
            If True, print the distance between x and the best response for each agent, as well as the difference in objective values.
        kwargs : dict, optional
            Additional keyword arguments to pass to the best response computation, such as rho, maxiter, tol.
            
        Returns:
        -----------
        dx : ndarray
            Difference between the current strategy and the collection of best responses for each agent.
        df : ndarray
            Difference between the current objective values and the optimal objective values for each agent.
        """
        
        self.nvar = self.nx
        self.f = list()
        for i in range(self.N):
            if p is not None:
                if p is not None and self.has_params and self.F is not None:
                    self.f.append(partial(lambda x, p, Qi, ci, Fi: 0.5 * x.T @ Qi @ x + ci.T @ x + (Fi@p).T @ x, Qi=self.Q[i], ci=self.c[i], Fi=self.F[i]))
                else:
                    self.f.append(partial(lambda x, p, Qi, ci: 0.5 * x.T @ Qi @ x + ci.T @ x, Qi=self.Q[i], ci=self.c[i]))
            else:
                self.f.append(partial(lambda x, Qi, ci: 0.5 * x.T @ Qi @ x + ci.T @ x, Qi=self.Q[i], ci=self.c[i]))
        return check_equilibrium_common(self, x, p, verbose, **kwargs)

    def pseudogradient_matrix(self):
        """Get pseudogradient matrix of the game.

        Returns:
        -----------
        M : ndarray
            Pseudogradient matrix of the game.
        """

        M = np.zeros((self.nvar, self.nvar))
        for i in range(self.N):
            i1 = self.i1[i]
            i2 = self.i2[i]
            M[i1:i2, :] = self.Q[i][i1:i2, :]                
        return M
    
    def is_monotone(self, verbose=True, return_min_eig=False):
        """Check if the game is monotone by computing the minimum eigenvalue of the symmetric part of the pseudogradient matrix (i.e., the Jacobian of the pseudogradient mapping).
        
        Parameters:
        -----------
        verbose : bool, optional
            If True, print whether the game is monotone and the minimum eigenvalue of the symmetric part of the pseudogradient matrix.
        return_min_eig : bool, optional
            If True, also return the minimum eigenvalue of the symmetric part of the pseudogradient matrix, in addition to whether the game is monotone.
            
        Returns:
        --------
        monotone : bool
            True if the game is monotone, False otherwise.
        min_eig : float
            Minimum eigenvalue of the symmetric part of the pseudogradient matrix (only returned if return_min_eig is True).
        
        """
        M = self.pseudogradient_matrix()
        M = 0.5*(M + M.T) # symmetrize pseudo-gradient matrix
        eigvals = np.linalg.eigvalsh(M)
        min_eig = np.min(eigvals)
        if verbose:
            if min_eig < -1.0e-12:
                print("\n\033[1;31mWarning\033[0m: pseudo-gradient matrix is not positive semidefinite, game is not monotone.")
            elif min_eig > 1.0e-12:
                print("The pseudo-gradient matrix is positive definite, game is strongly monotone.")
            else:
                print("The pseudo-gradient matrix is positive semidefinite, game is monotone.")
            print(f"Minimum eigenvalue of pseudo-gradient matrix = {min_eig:.4e}\n")        
        is_monotone_flag = min_eig >= -1.0e-12
        if return_min_eig:
            return is_monotone_flag, min_eig
        return is_monotone_flag

    def transform_cost(self, Q, c):
        """Transforms the cost function of a linear-quadratic game into the form required by Lemke's and log-IP solvers, given the original cost matrices Q and c and the index sets ii of the decision variables of each player. The new form consists of the Hessian matrices Qi of each player's cost function, the linear cost vectors pi of each player, and the coupling matrices S that capture the off-diagonal quadratic terms between players. 
        """
        ii = [list(range(self.i1[i], self.i2[i])) for i in range(self.N)]
        Qi = list()
        p=list()
        S=list()
        N = len(ii)
        for i in range(N):
            Qi.append(Q[i][ii[i],:][:,ii[i]])
            p.append(c[i][ii[i]])
            Si = list()
            for j in range(N):
                if j != i:
                    Si.append(Q[i][ii[i],:][:,ii[j]])
                else:
                    Si.append(None)
            S.append(Si)
        return Qi, p, S
    
