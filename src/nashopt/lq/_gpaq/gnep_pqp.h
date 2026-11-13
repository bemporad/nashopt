/*
 * gnep_pqp.h
 *
 * gPAQ: parametric active-set method for the variational GNE of a monotone
 * (not necessarily strongly monotone) LQ-GNEP with pseudogradient
 * F(x) = C x + c, shared inequality constraints A x <= b, and optional
 * shared equality constraints E x = e, as described in
 *
 *   A. Bemporad, T. Tatarenko, "A Parametric Active-Set Algorithm for
 *   Solving Monotone Generalized Nash Equilibrium Problems," 2026.
 *
 * - Strongly monotone C (sym(C) = (C+C')/2 > 0): a single homotopy pass
 *   from the trivial start x = 0, lambda = 0, empty active set computes the
 *   exact variational GNE in a finite number of active-set changes.
 * - Merely monotone C (sym(C) >= 0): proximal-point outer loop; iteration k
 *   solves the strongly monotone problem with matrix C + rho*I and linear
 *   term c - rho*x_k by the homotopy, warm-started from x_k and its active
 *   set, until rho*||x_{k+1} - x_k||_2 < tol.
 *
 * Ties among breakpoints are avoided by a linear ramp d (as in qpOASES);
 * equality constraints are kept in the bordered matrix [C E'; E 0], which
 * is factored once.
 *
 * All matrices are row-major (C convention), as numpy's default.
 *
 * (C) 2026 A. Bemporad
 */

#ifndef GNEP_PQP_H
#define GNEP_PQP_H

#ifdef __cplusplus
extern "C" {
#endif

enum {
    /* Success: x, lam, nu (evaluated at t = 1 on the last tracked
     * interval) form a variational GNE of the original problem. */
    GNEP_PQP_TERM_VARIATIONAL_GNE      = 0,

    /* Infeasibility certificate found: {x : A x <= b} is empty. */
    GNEP_PQP_TERM_INFEASIBLE           = 1,

    /* Two breakpoints tied within tolerance even after rescaling the
     * tie-breaking ramp GNEP_PQP_MAX_TIE_RETRIES times. */
    GNEP_PQP_TERM_TIE_DETECTED         = 2,

    /* A matrix that is nonsingular in theory was numerically singular
     * (roundoff or invalid data, e.g., a rank-deficient warm-start set). */
    GNEP_PQP_TERM_NUMERICAL_DEGENERACY = 3,

    /* max_intervals reached in a homotopy pass. */
    GNEP_PQP_TERM_MAX_INTERVALS        = 4,

    /* Proximal-point loop did not converge within max_prox_iters. */
    GNEP_PQP_TERM_PROX_MAX_ITERS       = 5
};

typedef struct {
    /* Caller-allocated buffers with room for max_intervals entries. Only the
     * first n_intervals entries are filled, and they describe the LAST
     * homotopy pass: on interval j, t in [t_lo[j], t_hi[j]]. */
    double *t_lo;          /* [max_intervals] */
    double *t_hi;          /* [max_intervals] */
    int    *active_mask;   /* [max_intervals * m] row-major:
                               active_mask[j*m+i] != 0 iff row i is in J_j */
    double *x0;            /* [max_intervals * nvar]: x_j(t) = x0[j]+t*x1[j] */
    double *x1;            /* [max_intervals * nvar] */
    double *u0;            /* [max_intervals * m]: u_j(t) = u0[j]+t*u1[j],
                               zero off J_j */
    double *u1;            /* [max_intervals * m] */
    double *nu0;           /* [max_intervals * nq]: nu_j(t) = nu0[j]+t*nu1[j];
                               unused when nq == 0 */
    double *nu1;           /* [max_intervals * nq] */

    int n_intervals;        /* intervals of the last homotopy pass */
    int total_intervals;    /* intervals summed over all proximal iterations */
    int termination;         /* one of the GNEP_PQP_TERM_* values above */
    double t_final;          /* t at which the last homotopy pass stopped */
    double kkt_residual;     /* KKT residual of the original problem at the
                                 returned (x, lam, nu); meaningful only when
                                 termination == GNEP_PQP_TERM_VARIATIONAL_GNE */
    double mu;               /* lambda_min(sym(C)), NaN if not computed */
    double rho;               /* proximal-point parameter used */
    int prox_iters;           /* number of proximal-point iterations */
    double elapsed_time;     /* solve time (s) */
} gnep_pqp_result_t;

/*
 * Computes the variational GNE of the monotone LQ-GNEP.
 *
 * nvar   : number of decision variables
 * C, c   : nvar x nvar matrix and nvar vector, F(x) = C x + c; only
 *          sym(C) >= 0 is required
 * m      : number of shared inequalities
 * A, b   : m x nvar, m      shared constraints A x <= b
 * nq     : number of shared equalities (0 if none)
 * E, e   : nq x nvar, nq    shared constraints E x = e; E must have full row
 *          rank (unused when nq = 0)
 * tol    : tolerance of the homotopy's sign and rank tests and of the
 *          proximal-point stopping test rho*||x_{k+1} - x_k||_2 < tol
 *          (<= 0: default 1e-8)
 * max_intervals : size of the path buffers in *result, i.e., maximum
 *          number of intervals per homotopy pass
 * max_prox_iters : maximum number of proximal-point iterations
 *          (<= 0: default 200; irrelevant when rho = 0)
 * rho    : proximal-point parameter. If negative ("unset"), rho = 0 when
 *          check_monotonicity is nonzero and mu = lambda_min(sym(C)) > 1e-8,
 *          rho = 1e-2 when mu <= 1e-8, and rho = 0 (C assumed strongly
 *          monotone) when check_monotonicity is zero. If nonnegative, that
 *          value is used (rho = 0: single homotopy pass).
 * check_monotonicity : nonzero to compute mu (cyclic Jacobi method, several
 *          O(nvar^3) sweeps) when rho is unset; otherwise mu is NaN. If C is
 *          only merely monotone but assumed strongly monotone, check
 *          result->termination and result->kkt_residual.
 * d_min, d_max : range 0 < d_min < d_max of the tie-breaking ramp d
 *          (<= 0: defaults 0.1, 1.0)
 * v_min, v_max : range of the positive multiplier perturbation applied to
 *          the warm-start active set (<= 0: defaults 1e-3, 1e-2)
 * refact_interval : number of pivots between full refactorizations of the
 *          Schur complement (0: never; negative: default 50)
 * x0     : warm-start point (size nvar), or NULL for the cold start x = 0,
 *          lambda = 0, empty active set. When given, the first homotopy
 *          pass starts from the problem with linear term -(C+rho*I) x0 and
 *          right-hand side A x0, which x0 solves with zero multipliers, so
 *          x0 need not be feasible or optimal for the target problem.
 * W0, nW0 : warm-start active set (row indices of A), used only when x0 is
 *          given. If W0 is NULL, the constraints active at x0 (within tol)
 *          are used and their rows must be linearly independent (otherwise
 *          -2 is returned). A given W0 is used as is; linearly dependent
 *          rows lead to GNEP_PQP_TERM_NUMERICAL_DEGENERACY.
 *
 * Returns 0 when *result has been filled (see result->termination), -1 for
 * invalid input (nvar <= 0, m < 0, nq < 0, max_intervals <= 0) or failed
 * allocation, and -2 for a linearly dependent automatically computed W0;
 * in the latter two cases *result is not modified.
 */
int gnep_pqp_solve(
    int nvar, const double *C, const double *c,
    int m, const double *A, const double *b,
    int nq, const double *E, const double *e,
    double tol, int max_intervals, int max_prox_iters,
    double rho, int check_monotonicity,
    double d_min, double d_max, double v_min, double v_max,
    int refact_interval,
    const double *x0, const int *W0, int nW0,
    gnep_pqp_result_t *result
);

#ifdef __cplusplus
}
#endif

#endif /* GNEP_PQP_H */
