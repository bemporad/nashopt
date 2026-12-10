"""
gpan: globally convergent Newton method for the variational GNE of
convex, strongly monotone nonlinear GNEPs with shared affine inequality
constraints, using gPAQ (nashopt.lq.gpaq) to solve the linearized games.

Player i solves

    min_{x_i}  f_i(x_i, x_{-i})
    s.t.       A x <= b          (shared by all players; box bounds allowed)

REQUIREMENTS:
  - every agent cost f_i must be twice continuously differentiable and
    CONVEX in its own variables x_i;
  - the pseudogradient F(x) = (grad_{x_1} f_1(x), ..., grad_{x_N} f_N(x))
    must be STRONGLY MONOTONE with modulus mu > 0 on an open convex set
    containing the feasible set S = {x: A x <= b}, i.e.,
    (F(x)-F(y))'(x-y) >= mu*||x-y||^2; this implies sym(JF(x)) >= mu*I, so
    that every linearized game is a strongly monotone LQ game;
  - the merit-function parameter must satisfy 0 < alpha_G < 2*mu.
Under these assumptions, the iterates converge globally to the unique
variational GNE, and quadratically under strict complementarity [1, Thms.
4.1 and 5.1]. Games with shared equality constraints are not supported.

Each outer iteration k linearizes the pseudogradient F at the current
iterate x^k and solves the LQ game with C = JF(x^k), c = F(x^k) - C x^k
via gPAQ, warm-started from x^k and the active set of the previous
linearized game, to get the Newton point z^k and direction d^k = z^k - x^k.
The step is accepted at full length if f(x^k + d^k) <= gamma*f(x^k),
otherwise backtracked with an Armijo line search on the regularized gap
(merit) function

    f(x) = -F(x)'(H(x)-x) - (alpha_G/2)*||H(x)-x||^2,

where H(x) is the Euclidean projection of x - F(x)/alpha_G onto S, computed
with DAQP warm-started from the previous projection's active set. The
method stops when f(x^k) <= tol. As practical safeguards, x0 is first
projected onto S, and the numbers of outer iterations and of backtracking
steps are capped.

F and its Jacobian JF are obtained from gnep.f/gnep.df via JAX autodiff,
jax.jit-compiled and cached per gnep instance. An optional data-parametric
calling convention (cost_fns, data, shape_key) lets a sweep over many
random instances of the same problem shape reuse a single compiled F, JF.
The one-time JIT compile time is excluded from the returned elapsed_time
and reported separately as compile_time.

[1] K. Taji, M. Fukushima, T. Ibaraki, "A globally convergent Newton method
    for solving strongly monotone variational inequalities," Mathematical
    Programming, 58:369-383, 1993.
[2] A. Bemporad, T. Tatarenko, "A Parametric Active-Set Algorithm for Solving
    Monotone Generalized Nash Equilibrium Problems," 2026.

(C) 2026 A. Bemporad
"""

import time
import weakref
from types import SimpleNamespace

import numpy as np
import jax
import jax.numpy as jnp
import jax.monitoring as jax_monitoring
import daqp

from ..lq.gpaq import gpaq

jax.config.update("jax_enable_x64", True)

# JAX tracing + XLA compile time, accumulated via jax.monitoring, so that
# gpan() can report its elapsed time net of one-time JIT compilation.
_JIT_COMPILE_EVENTS = frozenset({
    "/jax/core/compile/jaxpr_trace_duration",
    "/jax/core/compile/backend_compile_duration",
})
_jit_compile_accum = [0.0]


def _on_jax_event_duration(event, duration_secs, **kwargs):
    if event in _JIT_COMPILE_EVENTS:
        _jit_compile_accum[0] += duration_secs


jax_monitoring.register_event_duration_secs_listener(_on_jax_event_duration)

_DERIV_CACHE = weakref.WeakKeyDictionary()  # compiled (F, JF) per gnep instance
_DERIV_CACHE_PARAMETRIC = {}  # compiled (F, JF) per shape_key (cost_fns/data/shape_key)


def _get_pseudogradient_and_jacobian(gnep):
    """JIT-compiled pseudogradient F(x)[i1[i]:i2[i]] = grad_{x_i} f_i(x) and
    its (generally nonsymmetric) Jacobian JF(x), cached per gnep instance.
    Since gnep.f/gnep.df close over the instance's data, the compiled
    functions cannot be shared across instances; see
    _get_pseudogradient_and_jacobian_parametric for that case."""
    cached = _DERIV_CACHE.get(gnep)
    if cached is not None:
        return cached
    i1, i2, N = gnep.i1, gnep.i2, gnep.N

    @jax.jit
    def F(x):
        return jnp.concatenate([gnep.df[i](x[i1[i]:i2[i]], x) for i in range(N)])

    JF = jax.jit(jax.jacobian(F))
    cached = SimpleNamespace(F=F, JF=JF)
    _DERIV_CACHE[gnep] = cached
    return cached


def _get_pseudogradient_and_jacobian_parametric(shape_key, cost_fns, i1, i2, N):
    """JIT-compiled F(x, data) and JF(x, data) built from cost_fns, cached per
    shape_key. Since data is a traced argument, the compiled functions are
    shared by all instances with the same shape_key."""
    cached = _DERIV_CACHE_PARAMETRIC.get(shape_key)
    if cached is not None:
        return cached

    @jax.jit
    def F(x, data):
        return jnp.concatenate([
            jax.grad(cost_fns[i], argnums=0)(x, data)[i1[i]:i2[i]] for i in range(N)
        ])

    JF = jax.jit(jax.jacobian(F, argnums=0))
    cached = SimpleNamespace(F=F, JF=JF)
    _DERIV_CACHE_PARAMETRIC[shape_key] = cached
    return cached


def _extract_Ab(gnep, A, b):
    """Shared inequalities A x <= b, taken from gnep.g (which must be affine)
    if gnep.ng > 0 and from the arguments A, b otherwise, with the finite
    bounds gnep.lb, gnep.ub appended as extra rows."""
    nvar = gnep.nvar
    if gnep.neq > 0 or gnep.nh > 0:
        raise NotImplementedError(
            "gpan only supports GNEPs whose admissible domain S is defined "
            "by shared LINEAR inequality constraints (and box bounds); this "
            "GNEP has shared equality constraints (Aeq and/or h), which are "
            "not supported here."
        )
    if (A is not None or b is not None) and gnep.ng > 0:
        raise ValueError("A, b cannot be given explicitly when gnep already has a shared inequality g.")

    if gnep.ng > 0:
        z_ref = jnp.zeros(nvar)
        A_g = np.asarray(gnep.dg(z_ref), dtype=np.float64)
        b_g = -np.asarray(gnep.g(z_ref), dtype=np.float64)
    elif A is not None or b is not None:
        A_g = np.asarray(A, dtype=np.float64)
        b_g = np.asarray(b, dtype=np.float64)
    else:
        A_g = np.zeros((0, nvar))
        b_g = np.zeros(0)

    lb = np.asarray(gnep.lb, dtype=np.float64)
    ub = np.asarray(gnep.ub, dtype=np.float64)
    rows_A, rows_b = [A_g], [b_g]

    lb_idx = np.nonzero(np.isfinite(lb))[0]
    if lb_idx.size > 0:
        A_lb = np.zeros((lb_idx.size, nvar))
        A_lb[np.arange(lb_idx.size), lb_idx] = -1.0
        rows_A.append(A_lb)
        rows_b.append(-lb[lb_idx])

    ub_idx = np.nonzero(np.isfinite(ub))[0]
    if ub_idx.size > 0:
        A_ub = np.zeros((ub_idx.size, nvar))
        A_ub[np.arange(ub_idx.size), ub_idx] = 1.0
        rows_A.append(A_ub)
        rows_b.append(ub[ub_idx])

    return np.vstack(rows_A), np.concatenate(rows_b)


def _active_set(res, m):
    """Active set at the solution returned by gpaq, used to warm-start the
    next linearized game."""
    if m == 0 or res.active_mask.shape[0] == 0:
        return []
    return np.nonzero(res.active_mask[-1])[0].tolist()


def _project(v, A, b, I_nvar, x0, W0):
    """Euclidean projection H = argmin_y ||y - v||_2 s.t. A y <= b, computed
    with DAQP warm-started from the primal guess x0 and the active set W0.
    Returns (H, W, n_iters), where W is the active set at H and n_iters the
    number of DAQP iterations."""
    m = A.shape[0]
    sense = np.zeros(m, dtype=np.int32)
    if W0:
        sense[np.asarray(W0, dtype=np.intp)] = 1
    blower = -np.inf * np.ones(m)
    y, _, exitflag, info = daqp.solve(
        I_nvar, -v, A, b, blower, sense,
        primal_start=x0, primal_tol=1e-12, dual_tol=1e-12,
    )
    if exitflag != 1:
        raise RuntimeError(
            f"_project: DAQP failed to solve the projection subproblem "
            f"(exitflag={exitflag}); check that S = {{A x <= b}} is "
            "nonempty."
        )
    W = np.nonzero(info["lam"] != 0.0)[0].tolist()
    return y, W, info["iterations"]


def _merit(x, Fx, alpha_G, A, b, I_nvar, proj_x0, proj_W0):
    """Merit function f(x), H(x) - x, H(x), the active set at H(x), and the
    number of DAQP iterations of the projection."""
    v = x - Fx / alpha_G
    Hx, W, n_iters = _project(v, A, b, I_nvar, proj_x0, proj_W0)
    d = Hx - x
    f_val = float(-Fx @ d - 0.5 * alpha_G * (d @ d))
    return f_val, d, Hx, W, n_iters


def gpan(gnep, A=None, b=None, x0=None, tol=1e-6, max_iter=100,
             beta=0.5, gamma=0.5, sigma=0.01, alpha_G=0.01,
             ls_max_iter=50, qp_kwargs=None, warm_start=True, verbose=False,
             cost_fns=None, data=None, shape_key=None):
    """
    Solve a convex, strongly monotone nonlinear GNEP for its variational GNE
    via the globally convergent Newton method of Taji-Fukushima-Ibaraki
    (1993), using gPAQ to solve the linearized LQ games.

    Requires every agent cost f_i to be convex in x_i and the pseudogradient
    F to be strongly monotone with modulus mu > 0 (see the module docstring);
    alpha_G must satisfy 0 < alpha_G < 2*mu.

    Parameters
    ----------
    gnep : nashopt.nonlinear.gnep_base.GNEP
        Nonlinear GNEP whose agents' objectives f[i] (and shared constraint
        g, if any) are JAX functions. Must have no equality constraints
        (gnep.neq == 0 and gnep.nh == 0); S is defined by gnep's shared
        inequality g (gnep.ng > 0) XOR the explicit A, b below, together
        with any finite box bounds gnep.lb/gnep.ub. The shared inequality g
        is linearized once at x = 0, i.e., replaced by g(0) + dg(0) x <= 0,
        and S is the resulting polyhedron: linear inequalities are therefore
        represented exactly, while nonlinear ones are only approximated by
        their linearization at the origin (no error is raised), so the
        returned x may violate g(x) <= 0. Always used for nvar, N, i1/i2,
        and constraint extraction, even when cost_fns is given.
    cost_fns, data, shape_key : optional
        Alternative to gnep.f/gnep.df for computing F and JF, which lets many
        instances of the same problem shape share one JIT-compiled F, JF.
        cost_fns : list of N callables cost_fns[i](x, data) -> scalar,
            agent i's cost as a function of the full joint x and `data`.
        data : jax pytree of this instance's numeric values, passed as a
            traced argument (never baked into cost_fns' closures).
        shape_key : hashable value identifying the problem's shape (e.g.
            (N, n)); instances sharing a shape_key share the compiled F, JF.
        Must be given together, or none at all (default: use gnep.f/gnep.df).
    A, b : ndarray, optional
        Shared inequality A x <= b defining (part of) S. Must be left None
        when gnep.ng > 0 (extracted instead from gnep.g/gnep.dg, which should
        be affine); default: no shared inequality beyond box bounds, if any.
    x0 : ndarray (nvar,), optional
        Initial guess, projected onto S before the first iteration.
        Default: zeros(nvar).
    tol : float
        Convergence tolerance on the merit function, f(x^k) <= tol.
    max_iter : int
        Maximum number of outer Newton iterations.
    beta, gamma, sigma : float
        Armijo line-search parameters in (0,1): beta is the step-shrink
        factor per backtrack, gamma the full-step acceptance threshold,
        sigma the sufficient-decrease factor.
    alpha_G : float
        Regularization parameter alpha of the merit (gap) function. Global
        convergence requires 0 < alpha_G < 2*mu, where mu is the
        strong-monotonicity modulus of F.
    ls_max_iter : int
        Maximum backtracking steps per outer iteration (safety cap).
    qp_kwargs : dict, optional
        Extra keyword arguments passed to nashopt.lq.gpaq.gpaq when solving
        the linearized games (e.g., tol, max_intervals, refact_interval); x0
        and W0 are managed internally. Default: tol=1e-10, max_intervals=2000,
        check_monotonicity=True.
    warm_start : bool
        If True (default), warm-start each linearized game from x^k and the
        active set of the previous linearized game (the first one is
        cold-started), and each projection from the previous one. If False,
        all internal solves are cold-started.
    verbose : bool
        Print one line per outer iteration and a final summary.

    Returns
    -------
    sol : SimpleNamespace with fields
        x : ndarray (nvar,), variational GNE (last iterate if not converged).
        lam : ndarray (m,), multipliers of the shared inequalities from the
            last linearized game (exact at convergence).
        f : float, merit function value f(x) at the returned x.
        iters : int, number of outer iterations performed.
        total_lq_iters : int, total number of gPAQ active-set iterations
            over all linearized games.
        total_proj_iters : int, total number of DAQP iterations over all
            projections onto S.
        converged : bool
        status_str : str -- "converged", "max_iterations_reached",
            "line_search_failed", or "lvip_<gpaq status>" if solving a
            linearized game failed (e.g., "lvip_infeasible" if S is empty).
        elapsed_time : float, wall-clock time (s), excluding JIT compilation.
        compile_time : float, JIT compilation time (s) spent in this call
            (zero once F, JF are compiled for this gnep or shape_key).
        history : dict with "f" (merit value, one per outer iteration),
            "step_norm" (||d^k||_inf, one per outer iteration), and "alpha"
            (accepted step size, one per outer iteration where a Newton
            step was taken).
    """
    if not (0.0 < beta < 1.0 and 0.0 < gamma < 1.0 and 0.0 < sigma < 1.0):
        raise ValueError("beta, gamma, sigma must be in (0, 1).")
    if alpha_G <= 0.0:
        raise ValueError("alpha_G must be > 0.")
    n_parametric_args = sum(v is not None for v in (cost_fns, data, shape_key))
    if n_parametric_args not in (0, 3):
        raise ValueError("cost_fns, data, shape_key must be given together, or none at all.")

    nvar, N = gnep.nvar, gnep.N
    dim = [int(s) for s in gnep.sizes]
    A_used, b_used = _extract_Ab(gnep, A, b)
    m = A_used.shape[0]
    I_nvar = np.eye(nvar)

    if cost_fns is not None:
        deriv = _get_pseudogradient_and_jacobian_parametric(shape_key, cost_fns, gnep.i1, gnep.i2, N)
        F_fun = lambda x: deriv.F(x, data)
        JF_fun = lambda x: deriv.JF(x, data)
    else:
        deriv = _get_pseudogradient_and_jacobian(gnep)
        F_fun, JF_fun = deriv.F, deriv.JF

    lvip_opts = dict(tol=1e-10, max_intervals=2000, check_monotonicity=True, verbose=False)
    if qp_kwargs:
        lvip_opts.update(qp_kwargs)
    lvip_opts.pop("x0", None)
    lvip_opts.pop("W0", None)

    x = np.zeros(nvar) if x0 is None else np.asarray(x0, dtype=np.float64).reshape(nvar)

    proj_x0, proj_W0 = None, None
    x, proj_W0, n_iters = _project(x, A_used, b_used, I_nvar, proj_x0, proj_W0)
    proj_x0 = x
    total_lq_iters = 0
    total_proj_iters = n_iters

    lvip_W0 = None
    history = {"f": [], "step_norm": [], "alpha": []}
    lam_final = np.zeros(m)

    compile_accum_start = _jit_compile_accum[0]
    t_start = time.perf_counter()
    status_str = "max_iterations_reached"
    converged = False
    f_x = float("nan")
    k = 0
    for k in range(1, max_iter + 1):
        Fx = np.asarray(F_fun(jnp.asarray(x)))
        f_x, dHx, Hx, W_proj, n_iters = _merit(x, Fx, alpha_G, A_used, b_used, I_nvar, proj_x0, proj_W0)
        total_proj_iters += n_iters
        if not warm_start:
            proj_x0, proj_W0 = None, None
        else:
            proj_x0, proj_W0 = Hx, W_proj
        history["f"].append(f_x)

        if verbose:
            print(f"  gpan iter {k - 1}: f(x) = {f_x:.6e}")

        if f_x <= tol:
            converged = True
            status_str = "converged"
            k -= 1
            break

        Cx = np.asarray(JF_fun(jnp.asarray(x)))
        c_vec = Fx - Cx @ x
        # grad f(x) = F(x) - (JF(x)' - alpha_G I)(H(x) - x) [TFI93, Prop. 3.2]
        grad_f = Fx - Cx.T @ dHx + alpha_G * dHx

        res = gpaq(dim, [Cx] * N, [c_vec] * N, A=A_used, b=b_used,
                        x0=(x if (warm_start and lvip_W0 is not None) else None),
                        W0=(lvip_W0 if warm_start else None), **lvip_opts)
        total_lq_iters += res.num_iters
        if res.status_str != "variational_gne":
            status_str = f"lvip_{res.status_str}"
            break
        z = res.x
        lvip_W0 = _active_set(res, m)
        lam_final = res.lam

        d = z - x
        step_norm = float(np.linalg.norm(d, np.inf))
        history["step_norm"].append(step_norm)

        # full-step test; its trial point is also the first Armijo candidate
        x_try = x + d
        Fx_try = np.asarray(F_fun(jnp.asarray(x_try)))
        f_try, _, Hx_try, W_try, n_iters = _merit(x_try, Fx_try, alpha_G, A_used, b_used, I_nvar, proj_x0, proj_W0)
        total_proj_iters += n_iters

        if f_try <= gamma * f_x:
            alpha_k = 1.0
            accepted = True
        else:
            directional_deriv = grad_f @ d
            accepted = False
            m_ls = 0
            alpha_k = beta ** (ls_max_iter - 1)
            while m_ls < ls_max_iter:
                if f_x - f_try >= -sigma * (beta ** m_ls) * directional_deriv:
                    alpha_k = beta ** m_ls
                    accepted = True
                    break
                m_ls += 1
                alpha_try = beta ** m_ls
                x_try = x + alpha_try * d
                Fx_try = np.asarray(F_fun(jnp.asarray(x_try)))
                f_try, _, Hx_try, W_try, n_iters = _merit(x_try, Fx_try, alpha_G, A_used, b_used, I_nvar, proj_x0, proj_W0)
                total_proj_iters += n_iters

        history["alpha"].append(alpha_k)
        if not warm_start:
            proj_x0, proj_W0 = None, None
        else:
            proj_x0, proj_W0 = Hx_try, W_try
        x = x_try

        if not accepted:
            status_str = "line_search_failed"
            break
    else:
        k = max_iter

    compile_time = _jit_compile_accum[0] - compile_accum_start
    # parallel XLA compilation can make compile_time exceed wall-clock time
    elapsed_time = max(0.0, (time.perf_counter() - t_start) - compile_time)

    if verbose:
        color = "\033[1;32m" if converged else "\033[1;31m"
        print(f"{color}gpan {status_str} after {k} iteration(s): "
              f"f(x) = {f_x:.4e}, time = {elapsed_time:.3f} s "
              f"(+ {compile_time:.3f} s jit compile).\033[0m")

    return SimpleNamespace(
        x=x,
        lam=np.asarray(lam_final),
        f=f_x,
        iters=k,
        total_lq_iters=total_lq_iters,
        total_proj_iters=total_proj_iters,
        converged=converged,
        status_str=status_str,
        elapsed_time=elapsed_time,
        compile_time=compile_time,
        history=history,
    )


def solve_gpan(gnep, x0=None, solver_opts=None, verbose=1):
    """
    Solve the variational GNE of a convex, strongly monotone nonlinear GNEP
    via gpan (above), returning a solution object with the same layout as
    GNEP.solve().

    Parameters:
    -----------
    gnep : GNEP
        Nonlinear GNEP object (nashopt.nonlinear.gnep_base.GNEP) with affine
        shared inequality constraints (g, ng) and/or box constraints (lb,
        ub), and no shared equality constraints.
    x0 : array-like or None
        Initial guess for the Nash equilibrium x. Used only if solver_opts
        does not itself provide 'x0'.
    solver_opts : dict or None
        Keyword arguments forwarded to gpan(gnep, ...): A, b, x0, tol,
        max_iter, beta, gamma, sigma, alpha_G, ls_max_iter, qp_kwargs,
        warm_start, verbose, cost_fns, data, shape_key. See gpan's docstring
        for details. If None, gpan's own defaults are used.
    verbose : int, optional
        Verbosity level. 0: silent. >0: termination report. Used only if
        solver_opts does not itself specify 'verbose' (in which case that
        value is passed through to gpan for per-iteration reporting).

    Returns:
    --------
    sol : SimpleNamespace
        Solution object with fields:
        x : ndarray
            Computed GNE solution.
        res : ndarray
            1-element array holding the final merit function value f(x).
        lam : ndarray
            Multipliers of the shared inequalities, stacked as [g (or A);
            finite lower bounds; finite upper bounds].
        stats : Statistics about the optimization result.
    """

    if gnep.ng > 0 and not gnep.variational:
        print("\033[1;33mWarning: solver='gpan' targets the variational GNE, but "
              "the GNEP was not constructed with variational=True.\033[0m")

    opts = dict(solver_opts) if solver_opts is not None else {}
    opts.setdefault("x0", x0)
    opts.setdefault("verbose", verbose > 1)

    result = gpan(gnep, **opts)
    converged = result.converged

    if verbose > 0:
        color = "\033[1;32m" if converged else "\033[1;31m"
        print(f"{color}gPAN {result.status_str} after {result.iters} iterations: "
              f"f(x) = {result.f:.3e}, time = {result.elapsed_time:.3f} seconds "
              f"(+ {result.compile_time:.3f} s jit compile).\033[0m")

    stats = SimpleNamespace()
    stats.solver = "gpan"
    stats.kkt_evals = result.iters
    stats.elapsed_time = result.elapsed_time
    stats.jax_jit_time = result.compile_time
    stats.status_str = result.status_str
    stats.info = {"converged": converged, "total_lq_iters": result.total_lq_iters,
                  "total_proj_iters": result.total_proj_iters, "history": result.history}

    sol = SimpleNamespace()
    sol.x = np.asarray(result.x)
    sol.res = np.atleast_1d(np.asarray(result.f))
    sol.lam = np.asarray(result.lam)
    sol.stats = stats
    sol.norm_residual = abs(float(result.f))
    return sol
