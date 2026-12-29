# NashOpt: A Python package for computing Generalized Nash Equilibria (GNE) in noncooperative games.
#
# Solution by SCIP of mixed-integer programs defined by a HiGHS mixed-integer linear model, by SOS1
# constraints, and by the Hessian matrix of a quadratic cost.
#
# (C) 2025-2026 Alberto Bemporad


import numpy as np
import daqp
from types import SimpleNamespace
from scipy.sparse import csc_matrix, csr_matrix
from .._common.optional_deps import get_highspy, get_pyscipopt


def solve_scip(lp, sos1=(), H=None, time_limit=None, mip_gap=None, feas_tol=1.e-7, objective_target=None, verbose=False):
    """Solve the mixed-integer program

        min_v  c'v + 0.5 z'Hz   s.t. the constraints of the mixed-integer linear program lp
                                     at most one of v[i], v[j] is nonzero, for all (i,j) in sos1

    by SCIP, where z are the first variables of v.

    As SCIP only supports linear objective functions, the quadratic term is replaced by a variable
    t >= 0.5 ||R z||^2, with R'R = H. As all constraints are only satisfied within a tolerance, the
    solution is refined by solving by DAQP the LP or convex QP obtained by fixing the integer variables
    and, for each pair in sos1, one of the two variables at zero.

    Parameters
    ----------
    lp : highspy.HighsLp
        Mixed-integer linear program defining the linear cost c and the constraints.
    sos1 : list of tuples
        Pairs of indices of variables that form a special ordered set of type 1 (SOS1).
    H : np.ndarray or None
        Symmetric positive semidefinite Hessian matrix.
    time_limit : float or None
        Time limit in seconds.
    mip_gap : float or None
        Relative gap tolerance.
    feas_tol : float
        Feasibility tolerance of SCIP, also used for integrality. If SCIP fails due to numerical errors,
        the problem is solved again with a tolerance ten times larger, up to 1e-6.
    objective_target : float or None
        Stop as soon as a solution with cost <= objective_target is found.
    verbose : bool
        If True, print the output of SCIP.

    Returns
    -------
    sol : SimpleNamespace
        Solution with fields: x (None if the problem was not solved), status_str (status returned
        by SCIP), dual_bound (lower bound on the optimal cost).

    (C) 2025-2026 Alberto Bemporad
    """
    highspy = get_highspy()
    pyscipopt = get_pyscipopt()
    if pyscipopt is None:
        raise ValueError("SCIP solver not installed.")

    ncol, nrow = lp.num_col_, lp.num_row_
    c = np.array(lp.col_cost_)
    lower, upper = np.array(lp.col_lower_), np.array(lp.col_upper_)
    row_lower, row_upper = np.array(lp.row_lower_), np.array(lp.row_upper_)
    integer = np.zeros(ncol, dtype=bool)
    for j, var_type in enumerate(lp.integrality_):
        integer[j] = (var_type == highspy.HighsVarType.kInteger)
    A = lp.a_matrix_
    data = (np.array(A.value_), np.array(A.index_), np.array(A.start_))
    if A.format_ == highspy.MatrixFormat.kColwise:
        A = csc_matrix(data, shape=(nrow, ncol)).tocsr()
    else:
        A = csr_matrix(data, shape=(nrow, ncol))

    m = pyscipopt.Model()
    m.hideOutput(not verbose)
    m.setParam("numerics/feastol", feas_tol)
    # No cutting planes: as the multipliers have no upper bound, they may cause numerical errors in the LP solver
    m.setParam("separating/maxrounds", 0)
    m.setParam("separating/maxroundsroot", 0)
    if time_limit is not None:
        m.setParam("limits/time", time_limit)
    if mip_gap is not None:
        m.setParam("limits/gap", mip_gap)
    if objective_target is not None:
        m.setParam("limits/primal", objective_target)

    def bound(value):
        return float(value) if np.isfinite(value) else None

    def linear(index, value):
        return pyscipopt.quicksum(float(a)*v[j] for j, a in zip(index, value) if a != 0.)

    v = [m.addVar(vtype="I" if integer[j] else "C", lb=bound(lower[j]), ub=bound(upper[j])) for j in range(ncol)]
    for i in range(nrow):
        k = slice(A.indptr[i], A.indptr[i+1])
        if not np.any(A.data[k]):
            # row without variables: infeasible if zero is not within its bounds
            if row_lower[i] > feas_tol or row_upper[i] < -feas_tol:
                return SimpleNamespace(x=None, status_str="infeasible", dual_bound=np.inf)
            continue
        row = linear(A.indices[k], A.data[k])
        if row_lower[i] == row_upper[i]:
            m.addCons(row == float(row_lower[i]))
        else:
            if np.isfinite(row_lower[i]):
                m.addCons(row >= float(row_lower[i]))
            if np.isfinite(row_upper[i]):
                m.addCons(row <= float(row_upper[i]))
    for pair in sos1:
        m.addConsSOS1([v[j] for j in pair])

    objective = linear(range(ncol), c)
    if H is not None:
        eigenvalues, U = np.linalg.eigh(H)
        if eigenvalues[0] < -1.e-8*max(1., np.max(np.abs(eigenvalues))):
            raise ValueError("The quadratic objective function must be convex to be minimized by SCIP")
        keep = eigenvalues > 1.e-12*max(eigenvalues[-1], 0.)
        if np.any(keep):
            R = np.sqrt(eigenvalues[keep])[:, None]*U[:, keep].T
            t = m.addVar(lb=0.)
            y = [m.addVar(lb=None) for _ in range(len(R))]
            for yi, Ri in zip(y, R):
                m.addCons(yi == linear(range(len(H)), Ri))
            m.addCons(0.5*pyscipopt.quicksum(yi*yi for yi in y) <= t)
            objective = objective+t
    m.setObjective(objective, "minimize")
    try:
        m.optimize()
    except Exception:  # raised by PySCIPOpt, for example if the LP solver fails
        if feas_tol > 5.e-7:
            raise
        return solve_scip(lp, sos1, H, time_limit, mip_gap, 10.*feas_tol, objective_target, verbose)

    status_str = m.getStatus()
    sol = SimpleNamespace(x=None, status_str=status_str, dual_bound=m.getDualbound())
    if status_str not in ("optimal", "gaplimit", "primallimit") or m.getNSols() == 0:
        return sol
    sol.x = np.array([m.getVal(vj) for vj in v])

    # Refinement by DAQP, which computes the correction dx of the solution after eliminating the fixed variables
    lower[integer] = upper[integer] = np.round(sol.x[integer])
    for i, j in sos1:
        k = i if abs(sol.x[i]) <= abs(sol.x[j]) else j
        lower[k] = upper[k] = 0.
    free = lower < upper
    P = np.zeros((ncol, ncol))
    if H is not None:
        P[:len(H), :len(H)] = H

    def cost(x):
        return c@x+0.5*x@P@x

    x = np.where(free, sol.x, lower)
    if np.any(free):
        Ax = A@x
        A = A[:, free].toarray()
        rows = np.any(A != 0., axis=1)
        b_lower = np.hstack(((lower-x)[free], (row_lower-Ax)[rows]))
        b_upper = np.hstack(((upper-x)[free], (row_upper-Ax)[rows]))
        sense = np.where(b_lower == b_upper, 5, 0).astype(np.int32)  # 5 = equality constraint
        dx, _, exitflag, _ = daqp.solve(P[np.ix_(free, free)], (c+P@x)[free], A[rows], b_upper, b_lower, sense,
                                        primal_tol=1.e-9, eps_prox=1.e-3, eta_prox=1.e-9)
        if exitflag != 1:
            return sol
        x[free] += dx
        x = np.clip(x, lower, upper)
    # The refined solution is discarded if its cost is higher
    if cost(x) <= cost(sol.x)+1.e-7*(1.+abs(cost(sol.x))):
        sol.x = x
    return sol
