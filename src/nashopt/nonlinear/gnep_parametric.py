# NashOpt: A Python package for computing Generalized Nash Equilibria (GNE) in noncooperative games.
#
# Nonlinear Parametric GNEP problem. 
#
# (C) 2025-2026 Alberto Bemporad

import numpy as np
import jax
import jax.numpy as jnp
from jaxopt import ScipyBoundedMinimize
from scipy.optimize import least_squares, lsq_linear
from types import SimpleNamespace
from functools import partial
import time
from .._common.optional_deps import get_gurobi, get_highspy
from .._common.report import eval_residual
from ..lq.gnep_lq import GNEP_LQ
from .gnep_base import GNEP

def _least_squares(fun, z0, jac, lb, ub, **kwargs):
    """ Call SciPy's least_squares after projecting z0 onto [lb, ub] and removing the variables fixed by lb = ub, as least_squares requires a feasible starting point and lb < ub."""
    lb, ub = np.asarray(lb), np.asarray(ub)
    z = np.clip(np.asarray(z0), lb, ub)
    free = lb < ub

    def full(v):
        y = z.copy()
        y[free] = v
        return y

    solution = least_squares(lambda v: np.asarray(fun(full(v))), z[free],
                             jac=lambda v: np.asarray(jac(full(v)))[:, free],
                             bounds=(lb[free], ub[free]), **kwargs)
    solution.x = full(solution.x)
    return solution

def _min_norm_gauss_newton(fun, jac, z0, lb, ub, tol, maxiter, rcond_min=1.e-8, rcond_max=1.e-4):
    """ Solve fun(z) = 0, lb <= z <= ub, by Gauss-Newton steps of minimum norm with backtracking.

    Singular values of the Jacobian smaller than rcond times the largest one are treated as zero. Hence, if the solution
    set is not a singleton, the iterates do not drift along it and converge to a solution close to z0. Far from the
    solution set, the singular values that vanish on it are only approximately zero. Therefore, rcond is set equal to the
    norm of the residual, within [rcond_min, rcond_max], and to rcond_min if no further progress is made.

    Returns the last iterate z, the residual fun(z), and the number of evaluations of fun.
    """
    lb, ub = np.asarray(lb), np.asarray(ub)
    z = np.clip(np.asarray(z0), lb, ub)
    res = np.asarray(fun(z))
    nfev = 1
    while nfev < maxiter:
        norm_res = np.linalg.norm(res)
        dR = np.asarray(jac(z))
        if norm_res == 0. or not (np.isfinite(norm_res) and np.all(np.isfinite(dR))):
            break

        rcond = min(max(norm_res, rcond_min), rcond_max)

        # Gauss-Newton step, excluding the variables that would leave their active bounds
        free = lb < ub
        while True:
            d = np.zeros(len(z))
            d[free] = np.linalg.lstsq(dR[:, free], -res, rcond=rcond)[0]
            blocked = ((z <= lb) & (d < 0.)) | ((z >= ub) & (d > 0.))
            if not np.any(blocked):
                break
            free &= ~blocked

        # Backtracking on the norm of the residual
        t = 1.
        improved = False
        while nfev < maxiter and t > 1.e-10:
            z_new = np.clip(z+t*d, lb, ub)
            res_new = np.asarray(fun(z_new))
            nfev += 1
            if np.linalg.norm(res_new) < (1.-1.e-4*t)*norm_res:
                improved = True
                break
            t *= 0.5
        stop = True
        if improved:
            stop = np.linalg.norm(z_new-z) <= tol*(tol+np.linalg.norm(z))
            z, res = z_new, res_new
        if stop:
            if rcond <= rcond_min:
                break
            rcond_max = rcond_min  # retry without neglecting small singular values
    return z, res, nfev

def _solve_convex_miqp(game, H, g, alpha1, M, solver, z0, mip_gap=1.e-7, max_cuts=300):
    """ Select the GNE x and the parameters p of a linear-quadratic game that minimize a strictly convex function:

        min_{x,p} 0.5 z'Hz + g'z + alpha1*||x||_1,  z = [x;p]
        s.t. x is a GNE of the linear-quadratic game for parameters p

    where game is the dictionary of the input arguments of GNEP_LQ that define the game.

    The problem is a mixed-integer quadratic program (MIQP), solved directly by Gurobi. As HiGHS does not support MIQP,
    in this case the quadratic function is replaced by the maximum of its tangent planes, and a sequence of MILPs is
    solved. A tangent plane is added at the solution of each MILP and at the one of the convex QP obtained by fixing the
    binary variables of the MILP, until the gap between the resulting upper and lower bounds is closed. The first ones
    are the tangent planes at the unconstrained minimizer and at the guess z0 of the solution.

    Returns z, or None if no solution is found.
    """
    nz = len(g)
    nx = sum(game["dim"])
    npar = nz-nx

    # alpha1*||x||_1 = sum of the convex PWA functions max(alpha1*x_j, -alpha1*x_j)
    D, E, h = [], [], []
    if alpha1 > 0.:
        for j in range(nx):
            Dj = np.zeros((2, nx))
            Dj[:, j] = [alpha1, -alpha1]
            D.append(Dj)
            E.append(np.zeros((2, npar)))
            h.append(np.zeros(2))

    if solver == "gurobi":
        pwa = dict(D_pwa=D, E_pwa=E, h_pwa=h) if D else {}
        sol = GNEP_LQ(**game, **pwa, Q_J=H, c_J=g, M=M, solver="gurobi").solve(solver_options={"mip_gap": mip_gap})
        return None if sol is None else (np.hstack((sol.x, sol.p)) if npar > 0 else sol.x)

    highspy = get_highspy()

    def cost(z):
        return 0.5*z@H@z + g@z + alpha1*np.sum(np.abs(z[:nx]))

    def tangent(z):
        # 0.5 y'Hy + g'y >= slope'y + offset, with equality at y = z
        slope = H@z + g
        slope[np.abs(slope) <= 1.e-9] = 0.
        return slope, -0.5*z@H@z

    slopes, offsets = zip(*[tangent(z) for z in (-np.linalg.solve(H, g), z0)])
    D.append(np.array(slopes)[:, :nx])
    E.append(np.array(slopes)[:, nx:])
    h.append(np.array(offsets))
    lq = GNEP_LQ(**game, D_pwa=D, E_pwa=E, h_pwa=h, M=M, solver="highs")
    milp = lq.mip.model
    for option in ("mip_feasibility_tolerance", "primal_feasibility_tolerance"):
        milp.setOptionValue(option, 1.e-9)
    i_eps = int(lq.mip.idx_eps(len(D)-1))  # epigraph variable of the quadratic function
    i_L1 = [int(lq.mip.idx_eps(j)) for j in range(len(D)-1)]

    def qp_fixed_binaries(columns):
        # Minimize the cost for the combination of active constraints given by the binary variables
        lp = milp.getLp()
        binaries = [j for j, v in enumerate(lp.integrality_) if v == highspy.HighsVarType.kInteger]
        lower, upper = np.array(lp.col_lower_), np.array(lp.col_upper_)
        lower[binaries] = upper[binaries] = np.round(columns[binaries])
        linear = np.zeros(lp.num_col_)
        linear[:nz] = g
        linear[i_L1] = 1.
        lp.col_lower_, lp.col_upper_, lp.integrality_, lp.col_cost_ = lower, upper, [], linear
        start, index, value = [0], [], []
        for j in range(lp.num_col_):  # lower triangular part of the Hessian matrix, by columns
            for i in range(j, nz):
                if H[i, j] != 0.:
                    index.append(i)
                    value.append(H[i, j])
            start.append(len(index))
        hessian = highspy.HighsHessian()
        hessian.dim_, hessian.format_ = lp.num_col_, highspy.HessianFormat.kTriangular
        hessian.start_, hessian.index_ = np.array(start, np.int32), np.array(index, np.int32)
        hessian.value_ = np.array(value, float)
        qp = highspy.Highs()
        qp.setOptionValue("output_flag", False)
        qp.setOptionValue("time_limit", 10.)
        qp.passModel(lp)
        qp.passHessian(hessian)
        qp.run()
        if qp.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            return None
        return np.array(qp.getSolution().col_value)[:nz]

    z_best, upper_bound, lower_bound = None, np.inf, -np.inf
    for _ in range(max_cuts):
        if lq.solve(solver_options={"mip_gap": 0.1*mip_gap}) is None:
            break
        lower_bound = max(lower_bound, milp.getInfo().mip_dual_bound)
        columns = np.array(milp.getSolution().col_value)
        candidates = [columns[:nz]]
        z_qp = qp_fixed_binaries(columns)
        if z_qp is not None:
            candidates.append(z_qp)
        for z in candidates:
            if cost(z) < upper_bound:
                z_best, upper_bound = z, cost(z)
        if upper_bound - lower_bound <= mip_gap*(1.+abs(upper_bound)):
            break
        for z in candidates:
            slope, offset = tangent(z)
            nonzero = np.flatnonzero(slope)
            milp.addRow(-highspy.kHighsInf, -offset, len(nonzero)+1, np.hstack((nonzero, i_eps)).astype(np.int32),
                        np.hstack((slope[nonzero], -1.)))
    return z_best

class ParametricGNEP(GNEP):
    def __init__(self, *args, **kwargs):
        """
        Multiparametric Generalized Nash Equilibrium Problem (mpGNEP).

        We consider a multiparametric GNEP with N agents, where agent i solves:

            min_{x_i} f_i(x,p)
            s.t. g(x,p) <= 0          (shared inequality constraints)
                 Aeq x = beq + Seq p  (shared linear equality constraints)
                 h(x,p) = 0           (shared nonlinear equality constraints)
                 lb <= x <= ub        (box constraints on x_i)
                 i= 1,...,N           (N = number of agents)

        where p are the game parameters.

        Parameters:
        -----------
        sizes : list of int
            List containing the number of variables for each agent.
        f : list of callables
            List of objective functions for each agent. Each function f[i](x) takes the full variable vector x as input.    
        g : callable, optional
            Shared inequality constraint function g(x,p) <= 0, common to all agents.
        ng : int, optional
            Number of shared inequality constraints. Required if g is provided.
        lb : array-like, optional
            Lower bounds for the variables. If None, no lower bounds are applied.
        ub : array-like, optional
            Upper bounds for the variables. If None, no upper bounds are applied.
        Aeq : array-like, optional
            Equality constraint matrix. If None, no equality constraints are applied.
        beq : array-like, optional
            Equality constraint vector. If None, no equality constraints are applied.
        h : callable, optional
            Shared inequality constraint function h(x,p) <= 0, common to all agents.
        nh : int, optional
            Number of shared inequality constraints. Required if h is provided.
        variational : bool, optional
            If True, solve for a variational GNE by imposing equal Lagrange multipliers.
        npar: int
            Number of game parameters p. Use npar=0 for games without parameters, for example to select
            the best GNE according to a design objective J(x,p), in which case p is an empty vector.
        Seq : array-like, optional
            Parameter dependence matrix for equality constraints. If None, no parameter dependence is applied on equality constraints.

        (C) 2025 Alberto Bemporad
        """

        Seq = kwargs.pop("Seq", None)
        npar = kwargs.pop("npar", None)
        if npar is None:
            raise ValueError(
                "npar (number of parameters) must be provided for ParametricGNEP.")

        super().__init__(*args, **kwargs, parametric=True, npar=npar)

        if Seq is not None:
            if self.Aeq is None:
                raise ValueError(
                    "If Seq is provided, Aeq must also be provided.")
            if Seq.shape[0] != self.Aeq.shape[0]:
                raise ValueError(
                    "Seq and Aeq must have the same number of rows.")
            if Seq.shape[1] != self.npar:
                raise ValueError(f"Seq must have {self.npar} columns.")
            self.Seq = jnp.asarray(Seq)
        else:
            self.Seq = jnp.zeros(
                (self.Aeq.shape[0], self.npar)) if self.Aeq is not None else None

    def solve(self, J=None, pmin=None, pmax=None, p0=None, x0=None, rho=1e5, alpha1=0., alpha2=0., maxiter=200, tol=1e-10, gne_warm_start=False, refine_gne=False, verbose=True, solver="nlp", miqp_solver="gurobi", M=1e4):
        """
        Design game-parameter vector p for the GNEP by solving:

            min_{x,p} J(x, p)
            s.t. x = x*(p)
                 pmin <= p <= pmax

        where x*(p) is a GNE for parameters p.

        Two solution methods are available, selected by the input argument "solver":

        - "nlp" (default): the KKT residual of the game is penalized in the objective function, and the resulting
          box-constrained nonlinear program is solved by L-BFGS-B. If J is None and alpha1 = 0, or alpha2 > 0, a
          nonlinear least-squares problem is solved instead.

        - "seq_miqp": sequential mixed-integer quadratic programming. At each iteration, the gradients of the agents'
          Lagrangian functions and the shared constraints are linearized at the current (x,p), and J is approximated by a
          convex quadratic function. The best GNE of the resulting linear-quadratic game is computed by MIQP, in which
          the complementarity conditions are modeled by binary variables and big-M constraints. A proximal term keeps
          the solution close to the current (x,p). As the complementarity conditions are not relaxed, each iteration
          can change the combination of active constraints. This is the approach of [1, Section 5], also called sequential
          quadratic programming with complementarity constraints [2]. Differently from [1], the Hessian matrix of J is
          projected onto the cone of positive semidefinite matrices and used in place of the one of the Lagrangian
          function, and the global solution of each subproblem is computed, rather than a stationary point.

        Both methods converge to local solutions in general. To look for a better one, call solve() from different
        initial guesses x0, p0 and keep the best solution found. With "seq_miqp", each f[i] must be convex with respect
        to x_i for the solution to be a GNE, as the KKT conditions are otherwise only necessary.

        [1] S. Scholtes, "Nonconvex structures in nonlinear programming," Operations Research, vol. 52, no. 3,
            pp. 368-383, 2004.
        [2] A. Nurkanovic, "Local convergence results for sequential quadratic programming with complementarity
            constraints," arXiv:2604.18192, 2026.

        Parameters:
        -----------
        J : callable or None
            Design objective function J(x, p) to be minimized. If None, the default objective J(x,p) = 0 is used.
        pmin : array-like or None
            Lower bounds for the parameters p.
        pmax : array-like or None
            Upper bounds for the parameters p.
        p0 : array-like or None
            Initial guess for the parameters p.
        x0 : array-like or None
            Initial guess for the GNE solution x.
        rho : float, optional
            Penalty parameter for KKT violation in best-response. Not used by "seq_miqp".
        alpha1 : float or None, optional
            If provided, add the regularization term alpha1*||x||_1
        alpha2 : float or None, optional
            If provided, add the regularization term alpha2*||x||_2^2
            When alpha2>0 and J is None, a GNE solution is computed nonlinear least squares.
        maxiter : int, optional
            Maximum number of solver iterations and function evaluations. For "seq_miqp", maximum number of MIQPs.
        tol : float, optional
            Optimization tolerance. "seq_miqp" stops when (x,p) changes by less than tol in infinity-norm, or by less
            than 1e-6 without decreasing any further, due to the tolerances of the MIQP solver.
        gne_warm_start : bool, optional
            If True, warm-start the optimization by computing a GNE.
        refine_gne : bool, optional
            If True, try refining the solution to get a GNE after solving the problem for the optimal parameter p found. Mainly useful when J is provided or regularization is used.
            The refinement looks for a GNE close to the solution found, as other GNEs may have a worse value of J.
        verbose : bool, optional
            If True, print optimization statistics.
        solver : str, optional
            Solution method, "nlp" (default) or "seq_miqp" (see above).
        miqp_solver : str, optional
            MIQP solver used by "seq_miqp": "gurobi" (default) or "highs". HiGHS is used if Gurobi is not installed. As
            HiGHS does not support MIQP, each MIQP is solved by a sequence of MILPs and convex QPs, which is slower.
        M : float, optional
            Big-M constant used by "seq_miqp", an upper bound on the multipliers and slacks of the linearized constraints
            g(x,p) <= 0, whose rows are scaled to have unit norm, and lb <= x <= ub.
            
        Returns:
        --------
        sol : SimpleNamespace
            Solution object with fields:
            x : ndarray
                Computed GNE solution at optimal parameters p*.
            p : ndarray
                Computed optimal parameters p*.
            res : ndarray
                KKT residual at the solution (x*(p*), p*).
            lam : list of ndarrays
                List of Lagrange multipliers for each agent at the GNE solution (if constraints are present).
            J : float
                Optimal value of the design objective J at (x*(p*), p*).
            stats : Statistics about the optimization result, with fields:
                solver : solver used ("L-BFGS", "TRF", or "SEQ-MIQP")
                success : True if the solver converged
                status : termination status returned by SciPy's L-BFGS-B or least_squares. For "SEQ-MIQP", 0 = converged,
                    1 = limit maxiter reached, 2 = no solution of an MIQP found, for example because it is infeasible
                max_evals_reached : True if the solver stopped because of the limit maxiter
                kkt_evals : total number of function evaluations. For "SEQ-MIQP", number of linearizations, i.e., of MIQPs
                elapsed_time : CPU time (s)
                refined : True if the solution returned was obtained by refinement (refine_gne=True)
            The fields success, status, and max_evals_reached do not refer to the warm-start and refinement
            steps, whose outcome can be assessed from the KKT residual.
        """
        t0 = time.perf_counter()

        if solver not in ("nlp", "seq_miqp"):
            raise ValueError("solver must be 'nlp' or 'seq_miqp'")
        is_seq_miqp = solver == "seq_miqp"

        is_J = J is not None
        if not is_J:
            def J(x, p): return 0.0

        L1_regularized = alpha1 > 0.
        L2_regularized = alpha2 > 0.

        if p0 is None:
            p0 = jnp.zeros(self.npar)
        if x0 is None:
            x0 = jnp.zeros(self.nvar)
        if self.has_constraints:
            lam0 = 0.1 * jnp.ones(self.nlam_sum)
        else:
            lam0 = jnp.array([])

        z0 = jnp.hstack((x0, lam0, p0)) if not L1_regularized else jnp.hstack(
            (jnp.maximum(x0, 0.), jnp.maximum(-x0, 0.), lam0, p0))

        i_lam = self.nvar*(1+L1_regularized)  # position of lam in z
        i_p = i_lam + self.nlam_sum  # position of p in z
        nvars = i_p + self.npar
        lb = -np.inf*np.ones(nvars)
        ub = np.inf*np.ones(nvars)
        if pmin is not None:
            lb[i_p:] = pmin
        if pmax is not None:
            ub[i_p:] = pmax
        if not L1_regularized:
            lb[:self.nvar] = self.lb
            ub[:self.nvar] = self.ub
        else:
            lb[:self.nvar] = jnp.maximum(self.lb, 0.0)
            ub[:self.nvar] = jnp.maximum(self.ub, 0.0)
            lb[self.nvar:2*self.nvar] = jnp.maximum(-self.ub, 0.0)
            ub[self.nvar:2*self.nvar] = jnp.maximum(-self.lb, 0.0)

        stats = SimpleNamespace()
        stats.kkt_evals = 0

        if gne_warm_start:
            # Compute a GNE for initial guess
            dR_fun = jax.jit(jax.jacobian(self.kkt_residual))
            # The KKT residual is a function of (x, lam, p), also when L1-regularization is used
            lbw = np.concatenate((self.lb, lb[i_lam:]))
            ubw = np.concatenate((self.ub, ub[i_lam:]))
            solution = _least_squares(self.kkt_residual, jnp.hstack((x0, lam0, p0)), dR_fun, lbw, ubw, method="trf",
                                      verbose=0, ftol=tol, xtol=tol, gtol=tol, max_nfev=maxiter)
            z0 = solution.x
            if L1_regularized:
                x0 = z0[:self.nvar]
                z0 = np.hstack((np.maximum(x0, 0.), np.maximum(-x0, 0.), z0[self.nvar:]))
            stats.kkt_evals += solution.nfev

        if is_seq_miqp:
            stats.solver = "SEQ-MIQP"
            z0 = np.asarray(z0)
            x = z0[:self.nvar] if not L1_regularized else z0[:self.nvar]-z0[self.nvar:2*self.nvar]
            z, stats.status, n_miqp = self._solve_seq_miqp(
                J, x, z0[i_p:], lb[i_p:], ub[i_p:], alpha1, alpha2, maxiter, tol, miqp_solver, M, verbose)
            # z = (x, lam, p), also when L1-regularization is used
            i_lam = self.nvar
            i_p = i_lam + self.nlam_sum
            x = z[:self.nvar]
            R = self.kkt_residual(jnp.asarray(z))
            stats.kkt_evals += n_miqp
            stats.success = stats.status == 0
            stats.max_evals_reached = stats.status == 1
            if verbose and stats.status == 2:
                print(
                    "\033[1;33mWarning: no solution of the MIQP found, the linearized game may not have a GNE or the big-M constant may be too small.\033[0m")

        # also include the case of no J and pure L1-regularization, since alpha2 = 0 cannot be handled by least_squares
        elif is_J or (L1_regularized and alpha2 == 0.0):
            stats.solver = "L-BFGS"
            options = {'iprint': -1, 'maxls': 20, 'gtol': tol, 'eps': tol,
                       'ftol': tol, 'maxfun': maxiter, 'maxcor': 10}

            if not L1_regularized:
                @jax.jit
                def obj(z):
                    x = z[:self.nvar]
                    p = z[i_p:]
                    return J(x, p) + 0.5*rho * jnp.sum(self.kkt_residual(z)**2) + alpha2*jnp.sum(x**2)

                solver = ScipyBoundedMinimize(
                    fun=obj, tol=tol, method="L-BFGS-B", maxiter=maxiter, options=options)
                z, state = solver.run(z0, bounds=(lb, ub))
                x = z[:self.nvar]
                R = self.kkt_residual(z)

            else:  # L1-regularized
                @jax.jit
                def obj(z):
                    xp = z[:self.nvar]
                    xm = z[self.nvar:2*self.nvar]
                    p = z[i_p:]
                    zx = jnp.concatenate((xp-xm, z[2*self.nvar:]))
                    return J(xp-xm, p) + 0.5*rho * jnp.sum(self.kkt_residual(zx)**2) + alpha1 * jnp.sum(xp+xm) + alpha2 * (jnp.sum(xp**2+xm**2))

                solver = ScipyBoundedMinimize(
                    fun=obj, tol=tol, method="L-BFGS-B", maxiter=maxiter, options=options)
                z, state = solver.run(z0, bounds=(lb, ub))
                x = z[:self.nvar]-z[self.nvar:2*self.nvar]
                R = self.kkt_residual(jnp.concatenate((x, z[2*self.nvar:])))

            stats.kkt_evals += state.num_fun_eval
            stats.success = bool(state.success)
            stats.status = int(state.status)
            stats.max_evals_reached = stats.status == 1  # L-BFGS-B: limit on iterations or function evaluations

        else:
            # No design objective, just solve for a GNE with possible regularization
            stats.solver = "TRF"
            srho = jnp.sqrt(rho)
            alpha3 = jnp.sqrt(2.*alpha2)

            if not L1_regularized:
                if not L2_regularized:
                    R_obj = jax.jit(self.kkt_residual)
                else:
                    @jax.jit
                    def R_obj(z):
                        return jnp.concatenate((srho*self.kkt_residual(z), alpha3*z[:self.nvar]))
            else:
                # The case (L1_regularized and alpha2==0.0) was already handled above, so here alpha2>0 --> alpha3>0
                alpha4 = alpha1/alpha3

                @jax.jit
                def R_obj(z):
                    zx = jnp.concatenate(
                        (z[:self.nvar]-z[self.nvar:2*self.nvar], z[2*self.nvar:]))
                    res, gx, dgx, dhx = self.kkt_residual_shared(zx)
                    for i in range(self.N):
                        res += self.kkt_residual_i(zx, i, gx, dgx, dhx)
                    for i in range(len(res)):
                        res[i] = srho*res[i]
                    res += [alpha3*z[:self.nvar] + alpha4]
                    res += [alpha3*z[self.nvar:2*self.nvar] + alpha4]
                    return jnp.concatenate(res)

            # Solve the KKT residual minimization via SciPy least_squares
            dR_obj = jax.jit(jax.jacobian(R_obj))
            solution = _least_squares(R_obj, z0, dR_obj, lb, ub, method="trf", verbose=0,
                                      ftol=tol, xtol=tol, gtol=tol, max_nfev=maxiter)
            z = solution.x
            if not L1_regularized:
                x = z[:self.nvar]
                zx = z
            else:
                x = z[:self.nvar]-z[self.nvar:2*self.nvar]
                zx = jnp.concatenate((x, z[2*self.nvar:]))

            R = self.kkt_residual(zx)

            # This actually returns the number of function evaluations, not solver iterations
            stats.kkt_evals += solution.nfev
            stats.success = bool(solution.success)
            stats.status = int(solution.status)
            stats.max_evals_reached = stats.status == 0  # least_squares: limit on function evaluations

        if verbose and stats.max_evals_reached:
            print(
                f"\033[1;33mWarning: {stats.solver} stopped at the maximum number of iterations or function evaluations (maxiter = {maxiter}), the solution may not be optimal.\033[0m")

        x = np.asarray(x)
        R = np.asarray(R)
        p = np.asarray(z[i_p:])

        stats.refined = False
        if refine_gne:
            if not is_J and not L1_regularized and not L2_regularized:
                # No need to refine
                if verbose:
                    print(
                        "\033[1;33mWarning: refine_gne=True has no effect when no design objective and regularization are used. Skipping refinement.\033[0m")
            else:
                def kkt_residual_refine(z, p):
                    zx = jnp.concatenate((z, p))
                    return self.kkt_residual(zx)
                Rx = partial(jax.jit(kkt_residual_refine), p=p)
                dRx = jax.jit(jax.jacobian(Rx))
                lam0 = z[i_lam:i_p]
                z0 = jnp.hstack((x, lam0))
                lbz = jnp.concatenate((self.lb, -np.inf*np.ones(len(lam0))))
                ubz = jnp.concatenate((self.ub,  np.inf*np.ones(len(lam0))))

                def total_cost(x):
                    return float(J(x, p)) + alpha1*np.sum(np.abs(x)) + alpha2*np.sum(x**2)

                # If the point found is already an equilibrium up to the tolerance below, moving to another
                # equilibrium with a worse cost is not accepted
                cost0 = total_cost(x)
                norm_R0 = np.linalg.norm(R)

                def acceptable(z):
                    return norm_R0 > 1.e-6 or total_cost(z[:self.nvar]) <= cost0 + 1.e-4*(1.+abs(cost0))

                z_ref, R_ref, nfev = _min_norm_gauss_newton(
                    Rx, dRx, z0, lbz, ubz, tol, maxiter)
                stats.kkt_evals += nfev
                if np.linalg.norm(R_ref) < norm_R0 and acceptable(z_ref):
                    z, R = np.hstack((z_ref, p)), R_ref
                    stats.refined = True

                if not np.linalg.norm(R) <= max(tol, 1.e-8):
                    # Gauss-Newton steps were not enough, try the trust-region method
                    solution = _least_squares(Rx, z_ref, dRx, lbz, ubz, method="trf", verbose=0,
                                              ftol=tol, xtol=tol, gtol=tol, max_nfev=maxiter)
                    stats.kkt_evals += solution.nfev
                    if np.linalg.norm(solution.fun) < np.linalg.norm(R) and acceptable(solution.x):
                        z, R = np.hstack((solution.x, p)), np.asarray(solution.fun)
                        stats.refined = True

                if stats.refined:
                    x = z[:self.nvar]

        t0 = time.perf_counter() - t0
        J_opt = J(x, p) if is_J else 0.0
        lam = []
        if self.has_constraints:
            # z = (..., lam, p), both before and after refinement
            lam_star = z[len(z)-self.npar-self.nlam_sum:len(z)-self.npar]
            for i in range(self.N):
                lam.append(np.asarray(lam_star[self.ii_lam[i]]))

        stats.elapsed_time = t0

        norm_res = eval_residual(R, verbose, stats.kkt_evals, t0)
        
        sol = SimpleNamespace()
        sol.x = x
        sol.p = p
        sol.lam = lam
        sol.J = J_opt
        sol.res = R
        sol.stats = stats
        sol.norm_residual = norm_res
        return sol

    def _multipliers(self, x, grad, A, slack, Aeq, active_tol=1.e-6):
        """ Least-squares estimate of the Lagrange multipliers at x of all agents, stacked as in the KKT residual, where

            grad  = gradients of the objective functions f_i with respect to x_i, i=1,...,N, stacked
            A     = Jacobian of the shared inequality constraints with respect to x
            slack = slacks of the shared inequality constraints
            Aeq   = Jacobian of the shared equality constraints (first linear, then nonlinear) with respect to x

        The multipliers of the inequality constraints are nonnegative, and zero if the constraint is not active.
        """
        ng = self.ng
        lb, ub = np.asarray(self.lb), np.asarray(self.ub)
        B = np.zeros((self.nvar, self.nlam_sum))
        active = np.zeros(self.nlam_sum, dtype=bool)
        lower = np.zeros(self.nlam_sum)
        for i in range(self.N):
            I = np.arange(self.i1[i], self.i2[i])
            ii = self.ii_lam[i]
            i_lb, i_ub = I[self.lb_idx[i]], I[self.ub_idx[i]]
            k1, k2 = ng+len(i_lb), ng+len(i_lb)+len(i_ub)
            B[np.ix_(I, ii[:ng])] = A[:, I].T
            B[i_lb, ii[ng:k1]] = -1.
            B[i_ub, ii[k1:k2]] = 1.
            B[np.ix_(I, ii[k2:])] = Aeq[:, I].T
            active[ii] = np.hstack((slack <= active_tol, x[i_lb]-lb[i_lb] <= active_tol,
                                    ub[i_ub]-x[i_ub] <= active_tol, np.ones(len(ii)-k2, dtype=bool)))
            lower[ii[k2:]] = -np.inf
        lam = np.zeros(self.nlam_sum)
        if np.any(active):
            lam[active] = lsq_linear(B[:, active], -grad, bounds=(lower[active], np.inf), method="bvls").x
        return lam

    def _solve_seq_miqp(self, J, x, p, pmin, pmax, alpha1, alpha2, maxiter, tol, miqp_solver, M, verbose):
        """ Sequential MIQP method, see solve(). Returns z = (x, lam, p), the termination status, and the number of MIQPs."""

        if miqp_solver not in ("gurobi", "highs"):
            raise ValueError("miqp_solver must be 'gurobi' or 'highs'")
        if miqp_solver == "gurobi" and get_gurobi() is None:
            if verbose:
                print("\033[1;33mWarning: Gurobi not installed, switching to HiGHS solver.\033[0m")
            miqp_solver = "highs"

        nx, N, ng, nh = self.nvar, self.N, self.ng, self.nh
        blocks = [np.arange(self.i1[i], self.i2[i]) for i in range(N)]
        lb, ub = np.asarray(self.lb), np.asarray(self.ub)
        x = np.clip(np.asarray(x, dtype=float), lb, ub)
        p = np.clip(np.asarray(p, dtype=float), pmin, pmax)
        # If all the parameters are fixed, they are not optimization variables
        npar = self.npar if np.any(pmin < pmax) else 0
        nz = nx+npar

        # The functions compiled by JAX are stored, as solve() can be called with the same J from different initial guesses
        if getattr(self, "_seq_miqp_J", None) is not J:
            def lagrangian(x, p, i, lam_g, lam_h):
                L = self.f[i](x, p)
                if ng > 0:
                    L += lam_g[i]@self.g(x, p)
                if nh > 0:
                    L += lam_h[i]@self.h(x, p)
                return L

            def gradients(x, p, lam_g, lam_h):
                return jnp.concatenate([jax.grad(lagrangian)(x, p, i, lam_g, lam_h)[blocks[i]] for i in range(N)])

            def cost(z, alpha2):
                return J(z[:nx], z[nx:]) + alpha2*jnp.sum(z[:nx]**2)

            def constraints(x, p):
                return (self.g(x, p) if ng > 0 else jnp.zeros(0), self.h(x, p) if nh > 0 else jnp.zeros(0))

            self._seq_miqp_funs = [jax.jit(fun) for fun in (
                gradients, jax.jacobian(gradients, argnums=(0, 1)), jax.grad(cost), jax.hessian(cost),
                constraints, jax.jacobian(constraints, argnums=(0, 1)))]
            self._seq_miqp_J = J

        def evaluate(fun, *args):
            return jax.tree_util.tree_map(np.asarray, fun(*map(jnp.asarray, args)))

        gradients, dgradients, dcost, d2cost, constraints, dconstraints = self._seq_miqp_funs
        zeros_g, zeros_h = np.zeros((N, ng)), np.zeros((N, nh))
        Aeq = np.zeros((0, nx)) if self.Aeq is None else np.asarray(self.Aeq)
        beq = np.zeros(0) if self.Aeq is None else np.asarray(self.beq)
        Seq = np.zeros((0, self.npar)) if self.Aeq is None else np.asarray(self.Seq)

        def linearize(x, p):
            # Shared constraints A x <= b + S p, with rows of unit norm r, and E x = e + T p, linearized at (x,p)
            gx, hx = evaluate(constraints, x, p)
            (A, Ap), (H, Hp) = evaluate(dconstraints, x, p)
            r = np.linalg.norm(np.hstack((A, Ap[:, :npar])), axis=1)
            r[r == 0.] = 1.
            if npar > 0:
                b, S = (A@x+Ap@p-gx)/r, -Ap/r[:, None]
                e, T = np.hstack((beq, H@x+Hp@p-hx)), np.vstack((Seq, -Hp))
            else:
                b, S = (A@x-gx)/r, None
                e, T = np.hstack((beq+Seq@p, H@x-hx)), None
            return A/r[:, None], b, S, np.vstack((Aeq, H)), e, T, r

        lam_g, lam_h = zeros_g, zeros_h  # multipliers of the nonlinear constraints, that weigh their curvature
        prox, previous, best, stalled = 0.5, np.inf, np.inf, 0
        status = 1
        n_miqp = 0
        while n_miqp < maxiter:
            # Linear-quadratic game
            grad = evaluate(gradients, x, p, zeros_g, zeros_h)
            Dx, Dp = evaluate(dgradients, x, p, lam_g, lam_h)
            affine = grad-Dx@x-(Dp@p if npar > 0 else 0.)
            Q, c, F = [], [], []
            for I in blocks:
                # Only the rows I of Q_i, c_i, F_i enter the KKT conditions of agent i
                Qi, ci = np.zeros((nx, nx)), np.zeros(nx)
                Qi[I, :] = Dx[I]
                Qi[:, I] = Dx[I].T
                Qi[np.ix_(I, I)] = 0.5*(Dx[np.ix_(I, I)]+Dx[np.ix_(I, I)].T)
                ci[I] = affine[I]
                Q.append(Qi)
                c.append(ci)
                if npar > 0:
                    Fi = np.zeros((nx, npar))
                    Fi[I] = Dp[I]
                    F.append(Fi)
            A, b, S, E, e, T, r = linearize(x, p)
            game = dict(dim=list(self.sizes), Q=Q, c=c, lb=lb.copy(), ub=ub.copy(), variational=self.variational)
            if ng > 0:
                game.update(A=A, b=b, S=S)
            if self.has_eq:
                game.update(Aeq=E, beq=e, Seq=T)
            if npar > 0:
                game.update(F=F, pmin=pmin, pmax=pmax)

            # Convex quadratic approximation of the design objective, scaled, and proximal term
            z = np.hstack((x, p[:npar]))
            d = evaluate(dcost, np.hstack((x, p)), alpha2)[:nz]
            eigenvalues, U = np.linalg.eigh(evaluate(d2cost, np.hstack((x, p)), alpha2)[:nz, :nz])
            H = (U*np.maximum(eigenvalues, 0.))@U.T
            scale = np.trace(H)/nz
            if scale <= 1.e-8*(1.+np.linalg.norm(d)):
                scale = max(np.linalg.norm(d), alpha1)
                scale = scale if scale > 0. else 1.
            z_new = _solve_convex_miqp(game, H/scale+prox*np.eye(nz), (d-H@z)/scale-prox*z, alpha1/scale, M, miqp_solver, z)
            n_miqp += 1
            if z_new is None:
                status = 2
                break

            if self.has_constraints:
                x_new = z_new[:nx]
                shift = Dp@(z_new[nx:]-p) if npar > 0 else 0.
                slack = b-A@x_new+(S@z_new[nx:] if npar > 0 else 0.)
                lam = self._multipliers(x_new, grad+Dx@(x_new-x)+shift, A, slack, E)
                lam_g = np.array([lam[ii[:ng]] for ii in self.ii_lam])/r
                lam_h = np.array([lam[ii[len(ii)-nh:]] for ii in self.ii_lam])

            # Update (x,p). The proximal term is increased when the iterates do not get closer to each other, and
            # full steps are replaced by half steps if there is no convergence after 25 iterations
            step = np.max(np.abs(z_new-z))
            prox = min(2.*prox, 8.) if step > 1.2*previous else max(0.7*prox, 1.e-4)
            previous = step
            z = z + (0.5 if n_miqp > 25 and step > 1.e-4 else 1.)*(z_new-z)
            x = np.clip(z[:nx], lb, ub)
            if npar > 0:
                p = np.clip(z[nx:], pmin, pmax)

            stalled = 0 if step < best else stalled+1
            best = min(best, step)
            if step <= tol or (step <= 1.e-6 and stalled >= 5):
                status = 0
                break

        # Multipliers at the solution
        lam = np.zeros(0)
        if self.has_constraints:
            A, b, S, E, _, _, r = linearize(x, p)
            slack = b-A@x+(S@p if npar > 0 else 0.)
            lam = self._multipliers(x, evaluate(gradients, x, p, zeros_g, zeros_h), A, slack, E)
            r_lam = np.ones(len(lam))
            for ii in self.ii_lam:
                r_lam[ii[:ng]] = r
            if verbose and np.any(lam > 0.5*M):
                print("\033[1;33mWarning: some Lagrange multipliers are close to the big-M constant, consider increasing M.\033[0m")
            lam = lam/r_lam

        return np.hstack((x, lam, p)), status, n_miqp

    def best_response(self, i, x, p, rho=1e5, maxiter=200, tol=1e-8):
        """
        Compute best response for agent i via SciPy's L-BFGS-B:

            min_{x_i} f_i(x_i, x_{-i}, p) + rho * (sum_j max(g_i(x,p), 0)^2 + ||Aeq x - beq -Seq p||^2 + ||h(x,p)||^2)
            s.t. lb_i <= x_i <= ub_i

        Parameters:
        -----------
        i : int
            Index of the agent for which to compute the best response.
        x : array-like
            Current joint strategy of all agents.
        p : array-like
            Current game parameters.
        rho : float, optional
            Penalty parameter for constraint violations.
        maxiter : int, optional
            Maximum number of L-BFGS-B iterations.
        tol : float, optional
            Tolerance used in L-BFGS-B optimization.

        Returns:
        x_i     : best response of agent i
        res     : SciPy optimize result
        """
        
        return super().best_response(i, x, p, rho=rho, maxiter=maxiter, tol=tol)

    def check_equilibrium(self, x, p, verbose=True, **kwargs):
        """ Check if x is a GNE at a given p by evaluating the best response of each agent at x and comparing it with x, as well as comparing the associated objective values.
        
        Parameters:
        -----------
        x : array-like
            Joint strategy to check for equilibrium.
        p : array-like
            Current game parameters.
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

        return super().check_equilibrium(x, p, verbose=verbose, **kwargs)
