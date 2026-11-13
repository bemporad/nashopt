"""
gPAQ: parametric active-set method for the variational GNE of monotone
linear-quadratic (LQ) games.

Player i solves

    min_{x_i}  (1/2) x' Q_i x + c_i' x
    s.t.       A x <= b,   Aeq x = beq,   lb <= x <= ub       (shared by all i)

and the variational GNE is characterized by the joint KKT conditions

    C x + c + A' lam + Aeq' nu = 0,   A x <= b,   Aeq x = beq,
    lam >= 0,   lam' (A x - b) = 0,

where C[si:ei, :] = Q[i][si:ei, :] and c[si:ei] = c_i[si:ei] are the stacked
pseudogradient data.

gPAQ extends Best's parametric active-set homotopy (as used in qpOASES) from
convex QPs to LQ games, whose pseudogradient matrix C is in general NOT
symmetric. Both classes of monotone LQ games are supported:

  - strongly monotone games (sym(C) = (C+C')/2 > 0): the variational GNE is
    computed exactly by a single homotopy pass, in a finite number of
    active-set changes;
  - merely monotone games (sym(C) >= 0): gPAQ is used as the inner solver
    of a proximal-point outer loop, solving at each iteration the strongly
    monotone game with matrix C + rho*I and linear term c - rho*x_k,
    warm-started from the previous iterate and active set. The outer loop
    stops when rho*||x_{k+1} - x_k||_2 < tol, i.e., when the stationarity
    residual of the original game is below tol.

Equality constraints are kept in the bordered matrix [C E'; E 0], factored
once, so that the active-set (Schur-complement) updates only involve the
inequality constraints.

The solver runs entirely in compiled C (gnep_pqp.c), loaded via ctypes. The
C library is built as the extension nashopt.lq._gpaq_lib when nashopt is
installed; if that extension is not available (e.g., when running nashopt
from its source tree), the bundled C sources are compiled on first use with
the system C compiler and cached (see _load_library()).

[1] A. Bemporad, T. Tatarenko, "A Parametric Active-Set Algorithm for Solving
    Monotone Generalized Nash Equilibrium Problems," 2026.

(C) 2026 A. Bemporad
"""

import ctypes
import glob
import hashlib
import importlib.machinery
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from types import SimpleNamespace

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.join(_THIS_DIR, "_gpaq")
_C_SOURCES = ["gnep_pqp.c"]
_C_HEADERS = ["gnep_pqp.h"]

_lib = None  # loaded lazily by _get_lib()


class _GnepPqpResult(ctypes.Structure):
    # Field order/types MUST match gnep_pqp_result_t in _gpaq/gnep_pqp.h
    # exactly (ctypes computes offsets from declaration order).
    _fields_ = [
        ("t_lo", ctypes.POINTER(ctypes.c_double)),
        ("t_hi", ctypes.POINTER(ctypes.c_double)),
        ("active_mask", ctypes.POINTER(ctypes.c_int)),
        ("x0", ctypes.POINTER(ctypes.c_double)),
        ("x1", ctypes.POINTER(ctypes.c_double)),
        ("u0", ctypes.POINTER(ctypes.c_double)),
        ("u1", ctypes.POINTER(ctypes.c_double)),
        ("nu0", ctypes.POINTER(ctypes.c_double)),
        ("nu1", ctypes.POINTER(ctypes.c_double)),
        ("n_intervals", ctypes.c_int),        # intervals in the LAST inner solve only
        ("total_intervals", ctypes.c_int),    # SUMMED over all proximal iterations
        ("termination", ctypes.c_int),
        ("t_final", ctypes.c_double),
        ("kkt_residual", ctypes.c_double),    # of the ORIGINAL (non-regularized) problem
        ("mu", ctypes.c_double),              # lambda_min(sym(C)), or NaN
        ("rho", ctypes.c_double),
        ("prox_iters", ctypes.c_int),
        ("elapsed_time", ctypes.c_double),
    ]


_c_double_p = ctypes.POINTER(ctypes.c_double)
_c_int_p = ctypes.POINTER(ctypes.c_int)

TERM_VARIATIONAL_GNE = 0
TERM_INFEASIBLE = 1
TERM_TIE_DETECTED = 2
TERM_NUMERICAL_DEGENERACY = 3
TERM_MAX_INTERVALS = 4
TERM_PROX_MAX_ITERS = 5

_TERM_STR = {
    TERM_VARIATIONAL_GNE: "variational_gne",
    TERM_INFEASIBLE: "infeasible",
    TERM_TIE_DETECTED: "tie_detected",
    TERM_NUMERICAL_DEGENERACY: "numerical_degeneracy",
    TERM_MAX_INTERVALS: "max_intervals_reached",
    TERM_PROX_MAX_ITERS: "prox_max_iters_reached",
}


# --- loading the compiled C library ------------------------------------------

def _find_extension():
    """Path of the extension nashopt.lq._gpaq_lib built at install time, or
    None if it is not present next to this file."""
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        path = os.path.join(_THIS_DIR, "_gpaq_lib" + suffix)
        if os.path.isfile(path):
            return path
    hits = glob.glob(os.path.join(_THIS_DIR, "_gpaq_lib*.so")) + \
        glob.glob(os.path.join(_THIS_DIR, "_gpaq_lib*.pyd"))
    return hits[0] if hits else None


def _cache_dir():
    base = os.environ.get("NASHOPT_CACHE_DIR")
    if not base:
        if sys.platform == "darwin":
            base = os.path.join(os.path.expanduser("~"), "Library", "Caches", "nashopt")
        elif sys.platform == "win32":
            base = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "nashopt", "Cache")
        else:
            base = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache")),
                                "nashopt")
    return base


def _compile_fallback():
    """Compile the bundled C sources into a shared library in the user cache
    directory (keyed by a hash of the sources, so edits trigger a rebuild)
    and return its path."""
    srcs = [os.path.join(_SRC_DIR, f) for f in _C_SOURCES]
    hdrs = [os.path.join(_SRC_DIR, f) for f in _C_HEADERS]
    for f in srcs + hdrs:
        if not os.path.isfile(f):
            raise OSError(f"nashopt.lq.gpaq: C source file {f} not found.")
    h = hashlib.sha256()
    for f in srcs + hdrs:
        with open(f, "rb") as fh:
            h.update(fh.read())
    ext = ".dylib" if sys.platform == "darwin" else (".dll" if sys.platform == "win32" else ".so")
    out_dir = _cache_dir()
    out = os.path.join(out_dir, f"libgpaq_{h.hexdigest()[:16]}{ext}")
    if os.path.isfile(out):
        return out
    if sys.platform == "win32":
        raise OSError(
            "nashopt.lq.gpaq: the compiled extension nashopt.lq._gpaq_lib is missing and "
            "automatic compilation is not supported on Windows; reinstall nashopt with a "
            "working C compiler."
        )
    cc = os.environ.get("CC") or (sysconfig.get_config_var("CC") or "cc").split()[0]
    if shutil.which(cc) is None:
        cc = "cc"
    shared = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared"]
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=ext, dir=out_dir)
    os.close(fd)
    cmd = [cc, "-O2", "-std=c99", "-fPIC", *shared, "-I", _SRC_DIR, "-o", tmp, *srcs, "-lm"]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        if os.path.exists(tmp):
            os.remove(tmp)
        msg = getattr(exc, "stderr", "") or str(exc)
        raise OSError(
            "nashopt.lq.gpaq: the compiled extension nashopt.lq._gpaq_lib is missing and "
            f"compiling the bundled C sources failed.\nCommand: {' '.join(cmd)}\n{msg}"
        ) from exc
    os.replace(tmp, out)  # atomic: concurrent first uses cannot see a partial file
    return out


def _load_library():
    path = os.environ.get("NASHOPT_GPAQ_LIB") or _find_extension() or _compile_fallback()
    lib = ctypes.CDLL(path)
    lib.gnep_pqp_solve.argtypes = [
        ctypes.c_int, _c_double_p, _c_double_p,          # nvar, C, c
        ctypes.c_int, _c_double_p, _c_double_p,          # m, A, b
        ctypes.c_int, _c_double_p, _c_double_p,          # nq, E, e
        ctypes.c_double, ctypes.c_int, ctypes.c_int,      # tol, max_intervals, max_prox_iters
        ctypes.c_double, ctypes.c_int,                    # rho, check_monotonicity
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,  # d_min, d_max, v_min, v_max
        ctypes.c_int,                                     # refact_interval
        _c_double_p, _c_int_p, ctypes.c_int,              # x0, W0, nW0
        ctypes.POINTER(_GnepPqpResult),
    ]
    lib.gnep_pqp_solve.restype = ctypes.c_int
    return lib


def _get_lib():
    global _lib
    if _lib is None:
        _lib = _load_library()
    return _lib


# --- helpers -------------------------------------------------------------------

def _as_c_ptr(arr):
    """c_double pointer into a contiguous float64 array (the caller must keep
    the array alive for the duration of the C call)."""
    return arr.ctypes.data_as(_c_double_p)


def build_pseudogradient(dim, Q, c):
    """Stacked pseudogradient data (C, c) of the LQ game: C[si:ei, :] =
    Q[i][si:ei, :] and c[si:ei] = c_i[si:ei] for player i, so that F(x) =
    C x + c."""
    nvar = sum(dim)
    C_mat = np.zeros((nvar, nvar))
    c_vec = np.zeros(nvar)
    offset = 0
    for i, ni in enumerate(dim):
        si, ei = offset, offset + ni
        C_mat[si:ei, :] = np.asarray(Q[i])[si:ei, :]
        c_vec[si:ei] = np.asarray(c[i])[si:ei]
        offset += ni
    return (np.ascontiguousarray(C_mat, dtype=np.float64),
            np.ascontiguousarray(c_vec, dtype=np.float64))


def _stack_inequalities(nvar, A, b, lb, ub):
    """Stack A x <= b, x >= lb, x <= ub (finite bounds only) into a single
    A_all x <= b_all. Returns (A_all, b_all, m_A, lb_idx, ub_idx)."""
    rows_A, rows_b = [], []
    m_A = 0
    if A is not None:
        A = np.atleast_2d(np.asarray(A, dtype=np.float64))
        m_A = A.shape[0]
        if m_A > 0:
            if b is None:
                raise ValueError("gpaq: b must be given together with A.")
            rows_A.append(A)
            rows_b.append(np.asarray(b, dtype=np.float64).reshape(m_A))
    lb_idx = np.zeros(0, dtype=int)
    ub_idx = np.zeros(0, dtype=int)
    if lb is not None:
        lb = np.broadcast_to(np.asarray(lb, dtype=np.float64), (nvar,))
        lb_idx = np.nonzero(np.isfinite(lb))[0]
        if lb_idx.size > 0:
            A_lb = np.zeros((lb_idx.size, nvar))
            A_lb[np.arange(lb_idx.size), lb_idx] = -1.0
            rows_A.append(A_lb)
            rows_b.append(-lb[lb_idx])
    if ub is not None:
        ub = np.broadcast_to(np.asarray(ub, dtype=np.float64), (nvar,))
        ub_idx = np.nonzero(np.isfinite(ub))[0]
        if ub_idx.size > 0:
            A_ub = np.zeros((ub_idx.size, nvar))
            A_ub[np.arange(ub_idx.size), ub_idx] = 1.0
            rows_A.append(A_ub)
            rows_b.append(ub[ub_idx])
    if rows_A:
        A_all = np.ascontiguousarray(np.vstack(rows_A), dtype=np.float64)
        b_all = np.ascontiguousarray(np.concatenate(rows_b), dtype=np.float64)
    else:
        A_all = np.zeros((0, nvar))
        b_all = np.zeros(0)
    return A_all, b_all, m_A, lb_idx, ub_idx


# --- solver --------------------------------------------------------------------

def gpaq(dim, Q, c, A=None, b=None, Aeq=None, beq=None, lb=None, ub=None,
         tol=1e-8, max_intervals=1000, rho=None, max_prox_iters=200,
         check_monotonicity=True, d_min=0.1, d_max=1.0, v_min=1e-3, v_max=1e-2,
         refact_interval=50, x0=None, W0=None, verbose=False):
    """
    Variational GNE of a monotone LQ game via the parametric active-set
    method gPAQ (strongly monotone games: single homotopy pass; merely
    monotone games: proximal-point outer loop with gPAQ as inner solver).

    Parameters
    ----------
    dim : list of int
        Decision-variable count per player; nvar = sum(dim).
    Q : list of ndarray (nvar x nvar)
        Quadratic cost matrices; only the row block Q[i][si:ei, :] of player
        i enters the pseudogradient matrix C. Only sym(C) = (C+C')/2 >= 0
        (monotonicity) is required.
    c : list of ndarray (nvar,)
        Linear cost vectors; only the block c[i][si:ei] enters.
    A, b : ndarray (m x nvar), (m,), optional
        Shared inequality constraints A x <= b.
    Aeq, beq : ndarray (q x nvar), (q,), optional
        Shared equality constraints Aeq x = beq (Aeq must have full row
        rank; beq defaults to zeros).
    lb, ub : ndarray (nvar,) or float, optional
        Variable bounds lb <= x <= ub (infinite entries are ignored). They
        are appended as extra rows below A.
    tol : float
        Tolerance of the inner active-set tracker and of the outer
        proximal-point stopping test rho*||x_{k+1} - x_k||_2 < tol.
    max_intervals : int
        Maximum number of active-set changes (homotopy intervals) per inner
        homotopy solve.
    rho : float, optional
        Proximal-point regularization (C + rho*I). If None (default), rho is
        chosen automatically when check_monotonicity=True: 0 (single
        homotopy pass) if C is numerically strongly monotone, a positive
        default (1e-2) otherwise. rho = 0 forces a single pass (C must then
        be strongly monotone); rho > 0 forces the proximal-point loop.
    max_prox_iters : int
        Maximum number of outer proximal-point iterations.
    check_monotonicity : bool
        If True and rho is None, compute mu = lambda_min(sym(C)) (reported
        in info["mu"]) to choose rho. If False and rho is None, C is assumed
        to be strongly monotone (rho = 0).
    d_min, d_max : float
        Range (0 < d_min < d_max) of the linear ramp d used in the homotopy
        to generically avoid ties.
    v_min, v_max : float
        Range of the multiplier perturbation ramp used when warm starting.
    refact_interval : int
        Number of pivots between full refactorizations of the Schur
        complement (0 disables periodic refactorization).
    x0 : ndarray (nvar,), optional
        Warm-start point. Default: cold start from x = 0, lam = 0, empty
        active set.
    W0 : list of int, optional
        Warm-start active set (row indices of the stacked inequalities [A;
        bounds]), used only when x0 is given; its rows must be linearly
        independent. If None, the constraints active at x0 are used.
    verbose : bool
        Print a one-line summary.

    Returns
    -------
    sol : SimpleNamespace with fields
        x : ndarray (nvar,), variational GNE.
        lam : ndarray (m,), multipliers of A x <= b.
        nu : ndarray (q,), multipliers of Aeq x = beq.
        lam_lb, lam_ub : ndarray (nvar,), multipliers of the bounds (zero
            for infinite bounds).
        status_str : "variational_gne" (success), "infeasible",
            "tie_detected", "numerical_degeneracy", "max_intervals_reached",
            or "prox_max_iters_reached".
        termination : integer code of status_str.
        num_iters : total number of active-set iterations (homotopy
            intervals), summed over all proximal-point iterations.
        elapsed_time : solve time (s) measured inside the C solver.
        info : dict with "kkt_residual" (of the original problem), "mu"
            (lambda_min(sym(C)), NaN if not computed), "rho" (value used),
            and "prox_iters" (number of proximal-point iterations).
        t_final, t_lo, t_hi, active_mask, x0, x1, u0, u1, nu0, nu1 :
            breakpoint data of the LAST inner homotopy solve, with x(t) =
            x0[j] + t*x1[j] (likewise for the multipliers) on interval j;
            u0, u1, active_mask refer to the stacked inequalities [A; bounds].
        x_at(t), lam_at(t), nu_at(t) : evaluate the last homotopy's path.
    """
    lib = _get_lib()

    dim = [int(d) for d in dim]
    nvar = sum(dim)
    C_mat, c_vec = build_pseudogradient(dim, Q, c)
    _A, _b, m_A, lb_idx, ub_idx = _stack_inequalities(nvar, A, b, lb, ub)
    m = _A.shape[0]

    q = 0 if Aeq is None else np.atleast_2d(Aeq).shape[0]
    if q > 0:
        _E = np.ascontiguousarray(np.atleast_2d(Aeq), dtype=np.float64)
        _e = np.ascontiguousarray(np.zeros(q) if beq is None else np.asarray(beq, dtype=np.float64).reshape(q))
    else:
        _E = np.zeros((0, nvar))
        _e = np.zeros(0)

    if x0 is not None:
        _x0 = np.ascontiguousarray(x0, dtype=np.float64)
        if _x0.shape != (nvar,):
            raise ValueError(f"gpaq: x0 must have shape ({nvar},), got {_x0.shape}")
    else:
        _x0 = None
    if _x0 is not None and W0 is not None:
        _W0 = np.ascontiguousarray(W0, dtype=np.int32)
        nW0_c = int(_W0.shape[0])
    else:
        _W0 = None
        nW0_c = 0

    result = _GnepPqpResult()
    buf_active = np.zeros(max_intervals * max(m, 1), dtype=np.int32)
    buf_t_lo = np.zeros(max_intervals, dtype=np.float64)
    buf_t_hi = np.zeros(max_intervals, dtype=np.float64)
    buf_x0 = np.zeros(max_intervals * nvar, dtype=np.float64)
    buf_x1 = np.zeros(max_intervals * nvar, dtype=np.float64)
    buf_u0 = np.zeros(max_intervals * max(m, 1), dtype=np.float64)
    buf_u1 = np.zeros(max_intervals * max(m, 1), dtype=np.float64)
    buf_nu0 = np.zeros(max_intervals * max(q, 1), dtype=np.float64)
    buf_nu1 = np.zeros(max_intervals * max(q, 1), dtype=np.float64)

    result.t_lo = _as_c_ptr(buf_t_lo)
    result.t_hi = _as_c_ptr(buf_t_hi)
    result.active_mask = buf_active.ctypes.data_as(_c_int_p)
    result.x0 = _as_c_ptr(buf_x0)
    result.x1 = _as_c_ptr(buf_x1)
    result.u0 = _as_c_ptr(buf_u0)
    result.u1 = _as_c_ptr(buf_u1)
    result.nu0 = _as_c_ptr(buf_nu0)
    result.nu1 = _as_c_ptr(buf_nu1)

    rho_c = -1.0 if rho is None else float(rho)

    rc = lib.gnep_pqp_solve(
        nvar, _as_c_ptr(C_mat), _as_c_ptr(c_vec),
        m, _as_c_ptr(_A), _as_c_ptr(_b),
        q, _as_c_ptr(_E), _as_c_ptr(_e),
        float(tol), int(max_intervals), int(max_prox_iters),
        rho_c, int(bool(check_monotonicity)),
        float(d_min), float(d_max), float(v_min), float(v_max),
        int(refact_interval),
        _as_c_ptr(_x0) if _x0 is not None else None,
        _W0.ctypes.data_as(_c_int_p) if _W0 is not None else None,
        nW0_c,
        ctypes.byref(result),
    )
    if rc == -2:
        raise ValueError(
            "gpaq: the constraints active at x0 are linearly dependent; pass W0 "
            "explicitly as a linearly independent subset of them, or use a different x0."
        )
    if rc != 0:
        raise RuntimeError(
            f"gpaq: invalid input (rc={rc}); check that nvar > 0 and max_intervals > 0."
        )

    n = result.n_intervals
    t_lo = buf_t_lo[:n].copy()
    t_hi = buf_t_hi[:n].copy()
    active_mask = buf_active[: n * m].reshape(n, m).astype(bool) if m > 0 else np.zeros((n, 0), dtype=bool)
    x0_path = buf_x0[: n * nvar].reshape(n, nvar).copy()
    x1_path = buf_x1[: n * nvar].reshape(n, nvar).copy()
    u0 = buf_u0[: n * m].reshape(n, m).copy() if m > 0 else np.zeros((n, 0))
    u1 = buf_u1[: n * m].reshape(n, m).copy() if m > 0 else np.zeros((n, 0))
    nu0 = buf_nu0[: n * q].reshape(n, q).copy() if q > 0 else np.zeros((n, 0))
    nu1 = buf_nu1[: n * q].reshape(n, q).copy() if q > 0 else np.zeros((n, 0))

    def _locate(t):
        if n == 0:
            raise ValueError("gpaq: no homotopy intervals were tracked.")
        j = int(np.searchsorted(t_hi, t, side="left"))
        j = min(max(j, 0), n - 1)
        if not (t_lo[j] - 1e-9 <= t <= t_hi[j] + 1e-9):
            raise ValueError(f"gpaq: t={t} is outside the tracked range [{t_lo[0]}, {t_hi[-1]}].")
        return j

    def x_at(t):
        j = _locate(t)
        return x0_path[j] + t * x1_path[j]

    def lam_at(t):
        j = _locate(t)
        return u0[j] + t * u1[j]

    def nu_at(t):
        j = _locate(t)
        return nu0[j] + t * nu1[j]

    x_final = x_at(result.t_final) if n > 0 else np.zeros(nvar)
    lam_all = lam_at(result.t_final) if n > 0 else np.zeros(m)
    nu_final = nu_at(result.t_final) if n > 0 else np.zeros(q)

    lam_lb = np.zeros(nvar)
    lam_ub = np.zeros(nvar)
    lam_lb[lb_idx] = lam_all[m_A:m_A + lb_idx.size]
    lam_ub[ub_idx] = lam_all[m_A + lb_idx.size:]

    status_str = _TERM_STR.get(result.termination, "unknown")
    if verbose:
        print(f"gpaq: {status_str}, {result.prox_iters} proximal iteration(s), "
              f"{result.total_intervals} active-set iteration(s), rho={result.rho:.3e}, "
              f"KKT residual={result.kkt_residual:.3e}, time={1000 * result.elapsed_time:.3f} ms")

    return SimpleNamespace(
        x=x_final,
        lam=lam_all[:m_A].copy(),
        nu=nu_final,
        lam_lb=lam_lb,
        lam_ub=lam_ub,
        termination=result.termination,
        status_str=status_str,
        t_final=result.t_final,
        num_iters=result.total_intervals,
        elapsed_time=result.elapsed_time,
        info={
            "kkt_residual": float(result.kkt_residual),
            "mu": float(result.mu),
            "rho": float(result.rho),
            "prox_iters": int(result.prox_iters),
        },
        t_lo=t_lo, t_hi=t_hi,
        active_mask=active_mask,
        x0=x0_path, x1=x1_path, u0=u0, u1=u1, nu0=nu0, nu1=nu1,
        x_at=x_at,
        lam_at=lam_at,
        nu_at=nu_at,
    )
