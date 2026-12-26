# NashOpt: A Python package for computing Generalized Nash Equilibria (GNE) in noncooperative games.
#
# Nonlinear Parametric GNEP problem. 
#
# (C) 2025-2026 Alberto Bemporad

import numpy as np
import jax
import jax.numpy as jnp
from jaxopt import ScipyBoundedMinimize
from scipy.optimize import least_squares
from types import SimpleNamespace
from functools import partial
import time
from .._common.report import eval_residual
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

    def solve(self, J=None, pmin=None, pmax=None, p0=None, x0=None, rho=1e5, alpha1=0., alpha2=0., maxiter=200, tol=1e-10, gne_warm_start=False, refine_gne=False, verbose=True):
        """
        Design game-parameter vector p for the GNEP by solving:

            min_{x,p} J(x, p)
            s.t. x = x*(p)
                 pmin <= p <= pmax

        where x*(p) is a GNE for parameters p.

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
            Penalty parameter for KKT violation in best-response.
        alpha1 : float or None, optional
            If provided, add the regularization term alpha1*||x||_1
        alpha2 : float or None, optional
            If provided, add the regularization term alpha2*||x||_2^2
            When alpha2>0 and J is None, a GNE solution is computed nonlinear least squares.
        maxiter : int, optional
            Maximum number of solver iterations and function evaluations.
        tol : float, optional
            Optimization tolerance.
        gne_warm_start : bool, optional
            If True, warm-start the optimization by computing a GNE.
        refine_gne : bool, optional
            If True, try refining the solution to get a GNE after solving the problem for the optimal parameter p found. Mainly useful when J is provided or regularization is used.
            The refinement looks for a GNE close to the solution found, as other GNEs may have a worse value of J.
        verbose : bool, optional
            If True, print optimization statistics.
            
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
                solver : solver used ("L-BFGS" or "TRF")
                success : True if the solver converged
                status : termination status returned by SciPy's L-BFGS-B or least_squares
                max_evals_reached : True if the solver stopped because of the limit maxiter
                kkt_evals : total number of function evaluations
                elapsed_time : CPU time (s)
                refined : True if the solution returned was obtained by refinement (refine_gne=True)
            The fields success, status, and max_evals_reached do not refer to the warm-start and refinement
            steps, whose outcome can be assessed from the KKT residual.
        """
        t0 = time.perf_counter()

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

        # also include the case of no J and pure L1-regularization, since alpha2 = 0 cannot be handled by least_squares
        if is_J or (L1_regularized and alpha2 == 0.0):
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
