# NashOpt: A Python package for computing Generalized Nash Equilibria (GNE) in noncooperative games.
#
# Nonlinear GNEP problem. 
#
# (C) 2025-2026 Alberto Bemporad

import numpy as np
import jax
import jax.numpy as jnp
import time
from jaxopt import ScipyBoundedMinimize
from scipy.optimize import least_squares, root
from types import SimpleNamespace

from .._common.report import eval_residual, check_equilibrium_common

jax.config.update("jax_enable_x64", True)

ZERO_RES_TOL = 1.e-6  # GNEP.solve() makes further attempts if the 2-norm of the KKT residual is larger than this

class GNEP():
    def __init__(self, sizes, f, g=None, ng=None, lb=None, ub=None, Aeq=None, beq=None, h=None, nh=None, variational=False, parametric=False, npar=0):
        """
        Generalized Nash Equilibrium Problem (GNEP) with N agents, where agent i solves:

            min_{x_i} f_i(x)
            s.t. g(x) <= 0          (shared inequality constraints)
                 Aeq x = beq        (shared linear equality constraints)
                 h(x) = 0           (shared nonlinear equality constraints)
                 lb <= x <= ub      (box constraints on x_i)
                 i= 1,...,N         (N = number of agents)

        Parameters:
        -----------
        sizes : list of int
            List containing the number of variables for each agent.
        f : list of callables
            List of objective functions for each agent. Each function f[i](x) takes the full variable vector x as input.    
        g : callable, optional
            Shared inequality constraint function g(x) <= 0, common to all agents.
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
            Shared nonlinear equality constraint function h(x) = 0, common to all agents.
        nh : int, optional
            Number of shared nonlinear equality constraints. Required if h is provided.
        variational : bool, optional
            If True, solve for a variational GNE by imposing equal Lagrange multipliers.
        parametric : bool, optional
            If True, f/g/h take an extra parameter vector p with npar entries. Internal flag set by ParametricGNEP; not meant to be passed directly.
        npar : int, optional
            Number of game parameters p (npar >= 0), only used if parametric=True. If npar=0, p is an empty vector.

        (C) 2025 Alberto Bemporad
        """

        self.sizes = sizes
        self.N = len(sizes)  # number of agents
        self.nvar = sum(sizes)  # number of variables
        self.i2 = np.cumsum(sizes)  # x_i = x(i1[i]:i2[i])
        self.i1 = np.hstack((0, self.i2[:-1]))
        not_i = [list(range(sizes[0], self.nvar))]
        for i in range(1, self.N):
            not_i.append(list(range(self.i2[i-1])) + list(range(self.i2[i], self.nvar)))
        self.not_i = not_i

        if len(f) != self.N:
            raise ValueError(
                f"List of functions f must contain {self.N} elements, you provided {len(f)}.")
        self.f = f
        self.g = g  # shared inequality constraints
        # number of shared inequality constraints, taken into account by all agents
        self.ng = int(ng) if ng is not None else 0
        if self.ng > 0 and g is None:
            raise ValueError("If ng>0, g must be provided.")

        if lb is None:
            lb = -np.inf * np.ones(self.nvar)
        if ub is None:
            ub = np.inf * np.ones(self.nvar)

        # Make bounds JAX arrays
        self.lb = jnp.asarray(lb)
        self.ub = jnp.asarray(ub)

        # Use *integer indices* of bounded variables per agent
        self.lb_idx = []
        self.ub_idx = []
        self.nlb = []
        self.nub = []
        self.is_lower_bounded = []
        self.is_upper_bounded = []
        self.is_bounded = []

        for i in range(self.N):
            sl = slice(self.i1[i], self.i2[i])
            lb_mask = np.isfinite(lb[sl])
            ub_mask = np.isfinite(ub[sl])
            lb_idx_i = np.nonzero(lb_mask)[0]
            ub_idx_i = np.nonzero(ub_mask)[0]
            self.lb_idx.append(lb_idx_i)
            self.ub_idx.append(ub_idx_i)
            self.nlb.append(len(lb_idx_i))
            self.nub.append(len(ub_idx_i))
            self.is_lower_bounded.append(self.nlb[i] > 0)
            self.is_upper_bounded.append(self.nub[i] > 0)
            self.is_bounded.append(
                self.is_lower_bounded[i] or self.is_upper_bounded[i])

        if Aeq is not None:
            if beq is None:
                raise ValueError(
                    "If Aeq is provided, beq must also be provided.")
            if Aeq.shape[1] != self.nvar:
                raise ValueError(f"Aeq must have {self.nvar} columns.")
            if Aeq.shape[0] != beq.shape[0]:
                raise ValueError(
                    "Aeq and beq must have compatible dimensions.")
            self.Aeq = jnp.asarray(Aeq)
            self.beq = jnp.asarray(beq)
            self.neq = Aeq.shape[0]
        else:
            self.Aeq = None
            self.beq = None
            self.neq = 0

        self.h = h  # shared nonlinear equality constraints
        # number of shared nonlinear equality constraints, taken into account by all agents
        self.nh = int(nh) if nh is not None else 0
        if self.nh > 0 and h is None:
            raise ValueError("If nh>0, h must be provided.")

        self.has_eq = self.neq > 0 or self.nh > 0
        self.has_constraints = any(self.is_bounded) or (
            self.ng > 0) or self.has_eq

        if variational:
            if self.ng == 0 and not self.has_eq:
                print(
                    "\033[1;31mVariational GNE requested but no shared constraints are defined.\033[0m")
                variational = False
        self.variational = variational

        n_shared = self.ng + self.neq + self.nh  # number of shared multipliers
        self.nlam = [int(self.nlb[i] + self.nub[i] + n_shared)
                     for i in range(self.N)]  # Number of multipliers per agent

        if not variational:
            self.nlam_sum = sum(self.nlam)  # total number of multipliers
            i2_lam = np.cumsum(self.nlam)
            i1_lam = np.hstack((0, i2_lam[:-1]))
            self.ii_lam = [np.arange(i1_lam[i], i2_lam[i], dtype=int) for i in range(
                self.N)]  # indices of multipliers for each agent
        else:
            # all agents have the same multipliers for shared constraints
            self.ii_lam = []
            j = n_shared
            for i in range(self.N):
                self.ii_lam.append(np.hstack((np.arange(self.ng, dtype=int),  # shared inequality-multipliers
                                              # agent-specific box multipliers
                                              np.arange(
                                                  j, j + self.nlb[i] + self.nub[i], dtype=int),
                                              np.arange(self.ng, self.ng + self.neq + self.nh, dtype=int))))  # shared equality-multipliers
                j += self.nlb[i] + self.nub[i]
            self.nlam_sum = n_shared + \
                sum([self.nlb[i] + self.nub[i] for i in range(self.N)])

        # Gradients of the agents' objectives
        if not parametric:
            self.df = [
                jax.jit(
                    jax.grad(
                        lambda xi, x, i=i: self.f[i](
                            x.at[self.i1[i]:self.i2[i]].set(xi)
                        ),
                        argnums=0,
                    )
                )
                for i in range(self.N)
            ]

            if self.ng > 0:
                self.g = jax.jit(self.g)
                self.dg = jax.jit(jax.jacobian(self.g))

            if self.nh > 0:
                self.h = jax.jit(self.h)
                self.dh = jax.jit(jax.jacobian(self.h))
        else:
            self.df = [
                jax.jit(
                    jax.grad(
                        lambda xi, x, p, i=i: self.f[i](
                            x.at[self.i1[i]:self.i2[i]].set(xi), p
                        ),
                        argnums=0,
                    )
                )
                for i in range(self.N)
            ]

            if self.ng > 0:
                self.g = jax.jit(self.g)
                self.dg = jax.jit(jax.jacobian(self.g, argnums=0))

            if self.nh > 0:
                self.h = jax.jit(self.h)
                self.dh = jax.jit(jax.jacobian(self.h, argnums=0))

        self.parametric = parametric
        if parametric:
            npar = int(npar)
            if npar < 0:
                raise ValueError(
                    "npar (number of parameters) must be a nonnegative integer when parametric=True.")
            self.npar = npar
        else:
            self.npar = 0

    def kkt_residual_shared(self, z):
        # KKT residual function (shared constraints part)
        x = z[:self.nvar]
        isparam = self.parametric
        if isparam:
            p = z[self.nvar+self.nlam_sum:]  # empty if npar=0

        res = []

        ng = self.ng
        if ng > 0:
            if not isparam:
                gx = self.g(x)            # (ng,)
                dgx = self.dg(x)           # (ng, nvar)
            else:
                gx = self.g(x, p)         # (ng,)
                dgx = self.dg(x, p)        # (ng, nvar)
        else:
            gx = None
            dgx = None

        nh = self.nh  # number of nonlinear equalities
        if nh > 0:
            if not isparam:
                hx = self.h(x)            # (nh,)
                dhx = self.dh(x)           # (nh, nvar)
            else:
                hx = self.h(x, p)         # (nh,)
                dhx = self.dh(x, p)        # (nh, nvar)
        else:
            dhx = None

        # primal feasibility for shared constraints
        neq = self.neq  # number of linear equalities
        if ng > 0:
            # res.append(jnp.maximum(gx, 0.0))  # This is redundant, due to the Fischer–Burmeister function used below in kkt_residual_i
            pass
        if neq > 0:
            if not isparam:
                res.append(self.Aeq @ x - self.beq)
            else:
                res.append(self.Aeq @ x - (self.beq + self.Seq @ p))
        if nh > 0:
            res.append(hx)
        return res, gx, dgx, dhx

    def kkt_residual_i(self, z, i, gx, dgx, dhx):
        # KKT residual function for agent i
        x = z[:self.nvar]
        isparam = self.parametric
        if not isparam:
            if self.has_constraints:
                lam = z[self.nvar:]
        else:
            if self.has_constraints:
                lam = z[self.nvar:self.nvar+self.nlam_sum]
            p = z[self.nvar+self.nlam_sum:]  # empty if npar=0

        ng = self.ng
        nh = self.nh
        neq = self.neq  # number of linear equalities
        nh = self.nh  # number of nonlinear equalities

        is_bounded = self.is_bounded
        is_lower_bounded = self.is_lower_bounded
        is_upper_bounded = self.is_upper_bounded

        res = []
        i1 = int(self.i1[i])
        i2 = int(self.i2[i])

        if is_bounded[i]:
            zero = jnp.zeros(self.sizes[i])
        if is_bounded[i] or ng > 0 or neq > 0 or nh > 0:  # we have constraints
            nlam_i = self.nlam[i]
            lam_i = lam[self.ii_lam[i]]

        # 1st KKT condition
        if not isparam:
            res_1st = self.df[i](x[i1:i2], x)
        else:
            res_1st = self.df[i](x[i1:i2], x, p)

        if ng > 0:
            res_1st += dgx[:, i1:i2].T @ lam_i[:ng]
        if is_lower_bounded[i]:
            lb_idx_i = self.lb_idx[i]
            # Add -sum(e_i * lam_lb_i), where e_i is a unit vector
            res_1st -= zero.at[lb_idx_i].set(lam_i[ng:ng + self.nlb[i]])
        if is_upper_bounded[i]:
            ub_idx_i = self.ub_idx[i]
            # Add sum(e_i * lam_ub_i)
            res_1st += zero.at[ub_idx_i].set(lam_i[ng +
                                             self.nlb[i]:ng + self.nlb[i] + self.nub[i]])
        if neq > 0:
            res_1st += self.Aeq[:, i1:i2].T @ lam_i[-neq-nh:][:neq]
        if nh > 0:
            res_1st += dhx[:, i1:i2].T @ lam_i[-nh:]
        res.append(res_1st)

        x_i = x[i1:i2]

        if is_bounded[i] or ng > 0:
            # inequality constraints
            if ng > 0:
                g_parts = [gx]
            else:
                g_parts = []
            if is_lower_bounded[i]:
                g_parts.append(-x_i[lb_idx_i] + self.lb[i1:i2][lb_idx_i])
            if is_upper_bounded[i]:
                g_parts.append(x_i[ub_idx_i] - self.ub[i1:i2][ub_idx_i])
            gix = jnp.concatenate(g_parts)

            # complementary slackness
            # Use Fischer–Burmeister NCP function: min phi(a,b) = sqrt(a^2 + b^2) - (a + b)
            # where here a = lam_i>=0 and b = -gix>=0
            # The derivative of the square root at (0,0) is set to zero (rather than NaN), which gives
            # an element of the generalized Jacobian
            r2 = lam_i[:nlam_i-neq-nh]**2 + gix**2
            r = jnp.where(r2 > 0., jnp.sqrt(jnp.where(r2 > 0., r2, 1.)), 0.)
            res.append(r - lam_i[:nlam_i-neq-nh] + gix)
            # res.append(jnp.minimum(lam_i[:nlam_i-neq-nh], -gix))
            # res.append(lam_i[:nlam_i-neq-nh]*gix)

            # dual feasibility
            # res.append(jnp.minimum(lam_i[:nlam_i-neq-nh], 0.0)) # This is redundant, due to the Fischer–Burmeister function above
        return res

    def kkt_residual(self, z):
        # KKT residual function: append agent-specific parts to shared constraints part

        res, gx, dgx, dhx = self.kkt_residual_shared(z)

        for i in range(self.N):
            res += self.kkt_residual_i(z, i, gx, dgx, dhx)

        return jnp.concatenate(res)

    def solve(self, x0=None, max_nfev=200, tol=1e-12, solver=None, verbose=1, solver_opts=None, n_restarts=0, seed=0):
        """ Solve the GNEP starting from initial guess x0.

        The KKT optimality conditions of all agents (with strict complementarity enforced
        via the Fischer-Burmeister NCP function) are solved as a system of nonlinear
        equations f(z)=0 via scipy.optimize.root (default), or as a nonlinear least-squares
        problem via scipy.optimize.least_squares. Variational GNEs are also supported by
        simply imposing equal Lagrange multipliers.

        The solution found depends on the initial guess, and the solver may stop at a point where the
        KKT residual is not zero, especially if the game is not monotone. If the 2-norm of the KKT residual
        is larger than 1e-6:
            - if solver=None and "hybr" was selected, the problem is solved again by "lm" from the same x0;
            - then, up to n_restarts random initial guesses are tried, until the KKT residual is zero within
              the same tolerance.
        The solution with the smallest KKT residual is returned.

        The KKT residual system is not always exactly square (#equations == #unknowns):
            - Non-variational GNE with shared inequality constraints (g) and no shared
              equality constraints (Aeq, h): exactly square.
            - Variational GNE with shared inequality constraints and more than one agent:
              mildly overdetermined (each agent duplicates the same, mutually consistent,
              complementarity equation).
            - Non-variational GNE with shared equality constraints (Aeq and/or h) and more
              than one agent: underdetermined. Use variational=True, or solver="trf"/"dogbox",
              in this case.
            - Variational GNE with shared equality constraints only (no g): exactly square.

        Parameters:
        -----------
        x0 : array-like or None
            Initial guess for the Nash equilibrium x.
        max_nfev : int, optional
            Maximum number of function evaluations, for each initial guess and solver tried.
        tol : float, optional
            Tolerance used for solver convergence.
        solver : str or None, optional
            Which backend and method to use to find the GNE. If None
            (default), automatically solve the KKT residual system with method "hybr" when the KKT residual system is square (#equations == #unknowns), or "trf" otherwise.
            If "hybr" does not find a zero KKT residual, "lm" is also tried.
                - "hybr": solve the KKT residual system via scipy.optimize.root with the modified   
                  Powell hybrid method. Requires the KKT residual to have exactly as many equations as
                  unknowns (the square case above); raises an error otherwise.
                - "lm": solve the KKT residual system via scipy.optimize.root with the
                  Levenberg-Marquardt method (MINPACK). Tolerates a mildly overdetermined-but-consistent KKT residual, so it also
                  works for variational GNEs with shared inequality constraints across
                  multiple agents.
                - "trf" or "dogbox": solve the KKT residual system falling back to scipy.optimize.least_squares (Trust
                  Region Reflective / dogbox algorithms), which minimizes the sum of squared
                  residuals rather than solving for an exact root. Use one of these, or set
                  variational=True, when the KKT system is underdetermined (e.g. a
                  non-variational GNE with shared equality constraints Aeq/h and more than
                  one agent).
                - "extragrad": use Korpelevich's extragradient method (nashopt.nonlinear.
                  nl_extragrad.extragrad_nlgnep), which targets the variational GNE directly
                  (feasibility is enforced via projections rather than KKT multipliers) and
                  does not require the KKT residual to be square. Use solver_opts to
                  configure it.
                - "golden_ratio": use the adaptive Golden Ratio Algorithm (nashopt.nonlinear.
                  golden_ratio.golden_ratio) on the primal-dual lifting of the variational
                  GNE. Supports shared inequality constraints (g) and box constraints
                  (lb, ub) only (no Aeq/h). Use solver_opts to configure it.
                - "op_extrapolation": use the Operator Extrapolation method (nashopt.
                  nonlinear.op_extrapolation.op_extrapolation) applied directly to the
                  original (non-lifted) variational GNE problem. Supports shared inequality
                  constraints (g) and box constraints (lb, ub) only (no Aeq/h). Use
                  solver_opts to configure it.
                - "gpan": use the globally convergent Newton method gPAN (nashopt.nonlinear.
                  gpan.gpan) for the variational GNE of convex, strongly monotone GNEPs, solving
                  each linearized game via gPAQ. Supports affine shared inequality constraints
                  (g, or A, b passed via solver_opts) and box constraints (lb, ub) only (no
                  Aeq/h). Use solver_opts to configure it.
        verbose : int, optional
            Verbosity level. 0: silent. 1: termination report. 2: live per-iteration
            progress -- only supported for solver in {"trf", "dogbox"}; for solver in
            {"hybr", "lm"}, scipy.optimize.root has no native per-iteration reporting, so
            only the termination report is shown. For solver in {"extragrad", "golden_ratio",
            "op_extrapolation", "gpan"}, per-iteration progress is shown at verbose=2 unless
            overridden by solver_opts['verbose'].
        solver_opts : dict or None, optional
            Only used when solver is one of {"extragrad", "golden_ratio",
            "op_extrapolation", "gpan"}. Dictionary of keyword arguments forwarded to the
            underlying method: extragrad_nlgnep(gnep, ...) (tol, maxiter, alpha, x0,
            verbose, projection_solver, rho), golden_ratio(gnep, ...) (x1, lam1, x0, lam0,
            theta0, theta_bar, max_iter, tol, stopping, verbose), op_extrapolation(gnep,
            ...) (x1, L, mu, safety, max_iter, tol, stopping, check_every, verbose), or
            gpan(gnep, ...) (A, b, x0, tol, max_iter, alpha_G, qp_kwargs, warm_start,
            verbose, ...). If a
            given field is not provided, the underlying method's own default is used (its
            initial-iterate field falls back to this method's x0 argument, and verbose
            falls back to 2 if verbose>1 else 0). See each method's docstring for details.
        n_restarts : int, optional
            Maximum number of random initial guesses tried if the KKT residual is not zero at the solution
            found from x0 (default: 0). Entries of x with finite lower and upper bounds are drawn uniformly
            between them, the others from a normal distribution centered at x0 with standard deviation
            max(1,|x0|), and then clipped to the bounds. If solver=None, "lm" is used, or "trf" if the
            KKT system is underdetermined, otherwise the given solver. Only available for solver in
            {None, "hybr", "lm", "trf", "dogbox"}.
        seed : int, optional
            Seed of the random number generator used to draw the initial guesses (default: 0).

        Returns:
        --------
        sol : SimpleNamespace
            Solution object with fields:
            x : ndarray
                Computed GNE solution (if one is found).
            res : ndarray
                KKT residual at the solution x*
            lam : list of ndarrays
                List of Lagrange multipliers for each agent at the GNE solution (if constrains are present).
                For each agent i, lam_star[i] contains the multipliers in the order:
                    - shared inequality constraints
                    - finite lower bounds for agent i
                    - finite upper bounds for agent i
                    - shared linear equality constraints
                    - shared nonlinear equality constraints
                For solver="extragrad" or "op_extrapolation" (multiplier-free methods),
                lam is an empty list. For solver="golden_ratio", lam is the shared
                inequality multiplier lambda_g* (ndarray, not a per-agent list). For
                solver="gpan", lam is the ndarray of multipliers of the shared inequalities
                stacked with the finite bounds, [g (or A); lb; ub].
            stats : Statistics about the optimization result. For solver in {None, "hybr", "lm", "trf",
                "dogbox"}, stats.solver is the solver that found the solution returned, stats.kkt_evals the
                total number of function evaluations, and stats.n_restarts the number of random initial
                guesses tried.
        """
        t0 = time.perf_counter()

        if solver is not None:
            solver = solver.lower()

        if n_restarts > 0 and solver in ("extragrad", "golden_ratio", "op_extrapolation", "gpan"):
            raise ValueError(f"n_restarts > 0 is not supported by solver='{solver}'")

        if solver == "extragrad":
            from .nl_extragrad import solve_extragrad
            return solve_extragrad(self, x0=x0, solver_opts=solver_opts, verbose=verbose)

        if solver == "golden_ratio":
            from .golden_ratio import solve_golden_ratio
            return solve_golden_ratio(self, x0=x0, solver_opts=solver_opts, verbose=verbose)

        if solver == "op_extrapolation":
            from .op_extrapolation import solve_op_extrapolation
            return solve_op_extrapolation(self, x0=x0, solver_opts=solver_opts, verbose=verbose)

        if solver == "gpan":
            from .gpan import solve_gpan
            return solve_gpan(self, x0=x0, solver_opts=solver_opts, verbose=verbose)

        if x0 is None:
            x0 = jnp.zeros(self.nvar)
        else:
            x0 = jnp.asarray(x0)

        if self.has_constraints:
            lam0 = 0.1 * jnp.ones(self.nlam_sum)
            z0 = jnp.hstack((x0, lam0))
        else:
            z0 = x0

        # Solve the KKT residual system via SciPy root-finding (default) or least_squares
        f = jax.jit(self.kkt_residual)
        df = jax.jit(jax.jacobian(self.kkt_residual))

        # Trigger and time the jax jit-compilation of f and df on the actual problem
        # shapes, before the solver starts calling them.
        t_jit0 = time.perf_counter()
        f(z0).block_until_ready()
        df(z0).block_until_ready()
        jax_jit_time = time.perf_counter() - t_jit0

        is_default_solver = solver is None
        if is_default_solver:
            # Auto-select: root-finding (hybr) if the KKT system is square, least-squares (trf) otherwise
            solver = "hybr" if f(z0).shape[0] == z0.shape[0] else "trf"

        if solver in ("hybr", "lm") and not self.variational and (self.neq > 0 or self.nh > 0) and self.N > 1:
            print("\033[1;31mWarning: this GNEP has shared equality constraints (Aeq and/or h), "
                  "is non-variational, and has more than one agent, so its KKT system is likely "
                  "underdetermined for root-finding (solver='hybr'/'lm'). Consider setting "
                  "variational=True, or use solver='trf' or solver='dogbox' instead.\033[0m")

        def solve_from(z0, solver):
            try:
                if solver in ("hybr", "lm"):
                    if solver == "hybr":
                        options = dict(xtol=tol, maxfev=max_nfev)
                    else:  # "lm"
                        # root(method='lm')'s "maxiter" option is forwarded directly to
                        # scipy.optimize.leastsq's `maxfev` (MINPACK lmdif/lmder) -- despite
                        # the name, it caps function evaluations, same as max_nfev elsewhere.
                        options = dict(ftol=tol, xtol=tol, gtol=tol, maxiter=max_nfev)
                    solution = root(f, z0, jac=df, method=solver, options=options)
                    if verbose > 0:
                        color = "\033[1;32m" if solution.success else "\033[1;31m"
                        print(f"{color}{solution.message}\033[0m")
                    if verbose > 1:
                        print("\033[1;33mNote: verbose=2 live progress reporting is only available "
                              "for solver in {'trf','dogbox'}; showing termination report only.\033[0m")
                else:  # "trf" or "dogbox"
                    solution = least_squares(f, z0, jac=df, method=solver, verbose=verbose,
                                             ftol=tol, xtol=tol, gtol=tol, max_nfev=max_nfev)
            except Exception as e:
                if solver in ("hybr", "lm"):
                    raise RuntimeError(
                        f"Error in root solver (method='{solver}'): {str(e)} "
                        "The KKT system may be non-square for this problem configuration "
                        "(see solve() docstring). Try 'lm' if using 'hybr' (tolerates a mildly "
                        "overdetermined system), or fall back to solver='trf'/'dogbox' if the "
                        "system is underdetermined; consider also variational=True.") from e
                else:
                    raise RuntimeError(
                        f"Error in least_squares solver: {str(e)} If you are using 'lm', try using "
                        "'trf' instead.") from e
            if verbose > 0 and solution.nfev == max_nfev:
                print(
                    "\033[1;33mWarning: maximum number of function evaluations reached.\033[0m")
            return solution

        def norm_of(solution):
            norm_res = np.linalg.norm(solution.fun)
            return norm_res if np.isfinite(norm_res) else np.inf

        solution = solve_from(z0, solver)
        norm_res = norm_of(solution)
        kkt_evals = solution.nfev  # number of function evaluations
        restarts = 0

        if norm_res > ZERO_RES_TOL:
            # Further attempts: "lm" from the same initial guess if "hybr" was auto-selected, then random initial guesses
            try_lm = is_default_solver and solver == "hybr"
            restart_solver = solver
            if is_default_solver:
                restart_solver = "lm" if solution.fun.shape[0] >= z0.shape[0] else "trf"
            rng = np.random.default_rng(seed)
            lb, ub = np.asarray(self.lb), np.asarray(self.ub)
            is_box = np.isfinite(lb) & np.isfinite(ub)
            lb_box, ub_box = np.where(is_box, lb, 0.), np.where(is_box, ub, 0.)

            while norm_res > ZERO_RES_TOL and (try_lm or restarts < n_restarts):
                if try_lm:
                    try_lm = False
                    z0_new, solver_new = z0, "lm"
                    msg = "trying solver 'lm'"
                else:
                    restarts += 1
                    x0_new = np.asarray(x0)+np.maximum(1., np.abs(x0))*rng.standard_normal(self.nvar)
                    x0_new = np.where(is_box, rng.uniform(lb_box, ub_box), np.clip(x0_new, lb, ub))
                    z0_new, solver_new = z0.at[:self.nvar].set(x0_new), restart_solver
                    msg = f"trying random initial guess {restarts}/{n_restarts} with solver '{solver_new}'"
                if verbose > 0:
                    print(f"||KKT residual||_2 = {norm_res:.3e}, {msg}")
                try:
                    solution_new = solve_from(z0_new, solver_new)
                except RuntimeError as e:
                    # for example, the functions of the game are not defined at the initial guess
                    if verbose > 0:
                        print(f"\033[1;33mWarning: {e}\033[0m")
                    continue
                kkt_evals += solution_new.nfev
                if norm_of(solution_new) < norm_res:
                    solution, solver, norm_res = solution_new, solver_new, norm_of(solution_new)

        z_star = solution.x
        res = solution.fun

        x = z_star[:self.nvar]
        lam = []
        if self.has_constraints:
            lam_star = z_star[self.nvar:]
            for i in range(self.N):
                lam.append(np.asarray(lam_star[self.ii_lam[i]]))

        t0 = time.perf_counter() - t0

        norm_res = eval_residual(res, verbose, kkt_evals, t0)
                                        
        stats = SimpleNamespace()
        stats.solver = solver
        stats.kkt_evals = kkt_evals
        stats.elapsed_time = t0
        stats.jax_jit_time = jax_jit_time
        stats.n_restarts = restarts
        
        sol = SimpleNamespace()
        sol.x = np.asarray(x)
        sol.res = np.asarray(res)
        sol.lam = lam
        sol.stats = stats
        sol.norm_residual = norm_res
        return sol

    def best_response(self, i, x, p=None, rho=1e5, maxiter=200, tol=1e-8):
        """
        Compute best response for agent i via SciPy's L-BFGS-B:

            min_{x_i} f_i(x_i, x_{-i}) + rho * (sum_j max(g_i(x), 0)^2 + ||Aeq x - beq||^2 + ||h(x)||^2)
            s.t. lb_i <= x_i <= ub_i
            
        For parametric problems, the agent's objective is f_i(x_i, x_{-i}, p) and the shared constraints are g(x, p), h(x, p), Aeq x = beq + Seq p. The best response is computed at the current joint strategy x and parameters p. 

        Parameters:
        -----------
        i : int
            Index of the agent for which to compute the best response.
        x : array-like
            Current joint strategy of all agents.
        p : array-like, optional
            Current game parameters. Only used for parametric GNEPs.
        rho : float, optional
            Penalty parameter for constraint violations.
        maxiter : int, optional
            Maximum number of L-BFGS-B iterations.
        tol : float, optional
            Tolerance used in L-BFGS-B optimization.

        Returns:
        -----------
        sol : SimpleNamespace
            Solution object with fields:
            x : ndarray
                best response of agent i, within the full vector x.
            f : ndarray
                optimal objective value for agent i at best response, fi(x).
            stats : Statistics about the optimization result.
        """

        i1 = self.i1[i]
        i2 = self.i2[i]
        x = jnp.asarray(x)

        t0 = time.perf_counter()

        if p is None:
            @jax.jit
            def fun(xi):
                # reconstruct full x with x_i replaced
                x_i = x.at[i1:i2].set(xi)
                f = jnp.array(self.f[i](x_i)).reshape(-1)
                if self.ng > 0:
                    f += rho*jnp.sum(jnp.maximum(self.g(x_i), 0.0)**2)
                if self.neq > 0:
                    f += rho*jnp.sum((self.Aeq @ x_i - self.beq)**2)
                if self.nh > 0:
                    f += rho*jnp.sum(self.h(x_i)**2)
                return f[0]
        else:
            @jax.jit
            def fun(xi):
                # reconstruct full x with x_i replaced
                x_i = x.at[i1:i2].set(xi)
                f = jnp.array(self.f[i](x_i, p)).reshape(-1)
                if self.ng > 0:
                    f += rho*jnp.sum(jnp.maximum(self.g(x_i, p), 0.0)**2)
                if self.neq > 0:
                    f += rho*jnp.sum((self.Aeq @ x_i - self.beq - self.Seq @ p)**2)
                if self.nh > 0:
                    f += rho*jnp.sum(self.h(x_i, p)**2)
                return f[0]

        li = self.lb[i1:i2]
        ui = self.ub[i1:i2]

        options = {'iprint': -1, 'maxls': 20, 'gtol': tol, 'eps': tol,
                   'ftol': tol, 'maxfun': maxiter, 'maxcor': 10}

        solver = ScipyBoundedMinimize(
            fun=fun, tol=tol, method="L-BFGS-B", maxiter=maxiter, options=options)
        xi, state = solver.run(x[i1:i2], bounds=(li, ui))
        x_new = np.asarray(x.at[i1:i2].set(xi))
        
        t0 = time.perf_counter() - t0

        stats = SimpleNamespace()
        stats.elapsed_time = t0
        stats.solver = state
        stats.iters = state.iter_num

        sol = SimpleNamespace()
        sol.x = x_new
        sol.f = self.f[i](x_new) if p is None else self.f[i](x_new, p)
        sol.stats = stats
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

        return check_equilibrium_common(self, x, p, verbose, **kwargs)
