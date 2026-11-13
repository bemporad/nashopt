/*
 * gnep_pqp.c
 *
 * gPAQ solver; see gnep_pqp.h for the API. The file has two layers:
 *
 *   - gnep_pqp_track_ (static): one homotopy pass along c(t) = c0 + t*c1,
 *     b(t) = b0 + t*b1, e(t) = e0 + t*e1, t in [0, 1], starting from the
 *     active set J0. The cold start is c0 = 0, c1 = c, b0 = d, b1 = b - d,
 *     e0 = 0, e1 = e, J0 = empty. Linear systems with the KKT matrix
 *     H(A_J) = [Ccore A_J'; A_J 0] are solved via the Schur complement
 *     S_J = A_J Ccore^{-1} A_J', whose LU factors are updated when a row
 *     enters or leaves the active set J.
 *
 *   - gnep_pqp_solve (public): chooses rho, factors Ccore = C + rho*I
 *     (bordered with E when nq > 0) once, and runs the proximal-point loop.
 *     Iteration k calls gnep_pqp_track_ with target linear term
 *     c - rho*x_k, warm-started from the previous solution and active set
 *     W: c0 = c_bar - A_W' v_W, c1 = c - rho*x_k - c_bar + A_W' v_W,
 *     b0 = b_bar + d, b1 = b - b_bar - d, where c_bar, b_bar are the data
 *     solved at the previous iteration (c_bar = 0, b_bar = 0 for the cold
 *     start; c_bar = -(C+rho*I) x0, b_bar = A x0 for a user warm start
 *     x0). mu = lambda_min(sym(C)) is computed, if requested, by the cyclic
 *     Jacobi method, so no external linear-algebra library is needed.
 *
 * (C) 2026 A. Bemporad
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <time.h>

#include "gnep_pqp.h"

/* Default number of pivots between full refactorizations of S_J, which
 * clear the roundoff accumulated by the incremental updates. */
#define GNEP_PQP_REANCHOR_EVERY_DEFAULT 50

/* Defaults for the choice of rho and for the tie-breaking and warm-start
 * ramps. */
#define GNEP_PQP_MU_TOL      1e-8
#define GNEP_PQP_RHO_DEFAULT 1e-2
#define GNEP_PQP_D_MIN_DEFAULT 0.1
#define GNEP_PQP_D_MAX_DEFAULT 1.0
#define GNEP_PQP_V_MIN_DEFAULT 1e-3
#define GNEP_PQP_V_MAX_DEFAULT 1e-2

/* The ramp d avoids ties only generically: on a tie, the homotopy is
 * restarted with the ramp rescaled, up to GNEP_PQP_MAX_TIE_RETRIES times. */
#define GNEP_PQP_MAX_TIE_RETRIES 6
#define GNEP_PQP_TIE_RETRY_GROWTH 0.6180339887498949 /* golden-ratio conjugate */

/* ------------------------------------------------------------------ */
/* Small linear-algebra helpers (row-major, matching numpy's default).  */
/* ------------------------------------------------------------------ */

static double *xmalloc(size_t n)
{
    double *p = (double *)malloc((n > 0 ? n : 1) * sizeof(double));
    if (p == NULL) {
        fprintf(stderr, "gnep_pqp: out of memory\n");
        exit(1);
    }
    return p;
}

static int *imalloc(size_t n)
{
    int *p = (int *)malloc((n > 0 ? n : 1) * sizeof(int));
    if (p == NULL) {
        fprintf(stderr, "gnep_pqp: out of memory\n");
        exit(1);
    }
    return p;
}

static void matvec(const double *A, int ar, int ac, const double *x, double *y)
{
    int i, j;
    for (i = 0; i < ar; i++) {
        double s = 0.0;
        for (j = 0; j < ac; j++) s += A[i * ac + j] * x[j];
        y[i] = s;
    }
}

/* y (ac,) = A' @ x, A being ar x ac row-major. */
static void matvec_T(const double *A, int ar, int ac, const double *x, double *y)
{
    int i, j;
    for (j = 0; j < ac; j++) y[j] = 0.0;
    for (i = 0; i < ar; i++)
        for (j = 0; j < ac; j++)
            y[j] += A[i * ac + j] * x[i];
}

/* In-place LU factorization with row pivoting of the n x n leading block
 * of A, stored with row stride "stride" (stride > n for the fixed-size S_J
 * buffers below). */
static int lu_factor_strict(double *A, int n, int stride, int *piv, double sing_tol)
{
    int k, i, j, p;
    for (k = 0; k < n; k++) {
        p = k;
        double best = fabs(A[k * stride + k]);
        for (i = k + 1; i < n; i++) {
            double v = fabs(A[i * stride + k]);
            if (v > best) { best = v; p = i; }
        }
        piv[k] = p;
        if (p != k) {
            for (j = 0; j < n; j++) {
                double tmp = A[k * stride + j];
                A[k * stride + j] = A[p * stride + j];
                A[p * stride + j] = tmp;
            }
        }
        double pivval = A[k * stride + k];
        if (fabs(pivval) < sing_tol) return -1;
        for (i = k + 1; i < n; i++) {
            double f = A[i * stride + k] / pivval;
            A[i * stride + k] = f;
            for (j = k + 1; j < n; j++) A[i * stride + j] -= f * A[k * stride + j];
        }
    }
    return 0;
}

static void lu_solve_vec(const double *LU, int n, int stride, const int *piv, double *b)
{
    int i, j;
    for (i = 0; i < n; i++) {
        int p = piv[i];
        if (p != i) { double t = b[i]; b[i] = b[p]; b[p] = t; }
    }
    for (i = 0; i < n; i++) {
        double s = b[i];
        for (j = 0; j < i; j++) s -= LU[i * stride + j] * b[j];
        b[i] = s;
    }
    for (i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (j = i + 1; j < n; j++) s -= LU[i * stride + j] * b[j];
        b[i] = s / LU[i * stride + i];
    }
}

/* ------------------------------------------------------------------ */
/* Eigenvalues of the real symmetric n x n row-major matrix a (which is */
/* destroyed) by the cyclic Jacobi method, used to compute              */
/* mu = lambda_min(sym(C)). Returns 0 (eigenvalues in d, in no          */
/* particular order) or -1 if not converged within max_sweeps.          */
/* ------------------------------------------------------------------ */

static int jacobi_eigenvalues(double *a, int n, double *d, int max_sweeps)
{
    int p, q, i, sweep;
    if (n == 1) { d[0] = a[0]; return 0; }

    double *b = xmalloc(n);
    double *z = xmalloc(n);
    for (p = 0; p < n; p++) { d[p] = a[p * n + p]; b[p] = d[p]; z[p] = 0.0; }

    for (sweep = 0; sweep < max_sweeps; sweep++) {
        double sm = 0.0;
        for (p = 0; p < n - 1; p++)
            for (q = p + 1; q < n; q++) sm += fabs(a[p * n + q]);
        if (sm == 0.0) { free(b); free(z); return 0; }

        double thresh = (sweep < 3) ? (0.2 * sm / ((double)n * (double)n)) : 0.0;

        for (p = 0; p < n - 1; p++) {
            for (q = p + 1; q < n; q++) {
                double apq = a[p * n + q];
                double g = 100.0 * fabs(apq);
                if (sweep > 3 && fabs(d[p]) + g == fabs(d[p]) && fabs(d[q]) + g == fabs(d[q])) {
                    a[p * n + q] = 0.0;
                    continue;
                }
                if (fabs(apq) <= thresh) continue;

                double h = d[q] - d[p];
                double t;
                if (fabs(h) + g == fabs(h)) {
                    t = apq / h;
                } else {
                    double theta = 0.5 * h / apq;
                    t = 1.0 / (fabs(theta) + sqrt(1.0 + theta * theta));
                    if (theta < 0.0) t = -t;
                }
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                double tau = s / (1.0 + c);
                h = t * apq;
                z[p] -= h; z[q] += h;
                d[p] -= h; d[q] += h;
                a[p * n + q] = 0.0;

                for (i = 0; i < p; i++) {
                    double g1 = a[i * n + p], h1 = a[i * n + q];
                    a[i * n + p] = g1 - s * (h1 + g1 * tau);
                    a[i * n + q] = h1 + s * (g1 - h1 * tau);
                }
                for (i = p + 1; i < q; i++) {
                    double g1 = a[p * n + i], h1 = a[i * n + q];
                    a[p * n + i] = g1 - s * (h1 + g1 * tau);
                    a[i * n + q] = h1 + s * (g1 - h1 * tau);
                }
                for (i = q + 1; i < n; i++) {
                    double g1 = a[p * n + i], h1 = a[q * n + i];
                    a[p * n + i] = g1 - s * (h1 + g1 * tau);
                    a[q * n + i] = h1 + s * (g1 - h1 * tau);
                }
            }
        }
        for (p = 0; p < n; p++) { b[p] += z[p]; d[p] = b[p]; z[p] = 0.0; }
    }
    free(b); free(z);
    return -1;
}

/* mu = lambda_min(sym(C)) for the nvar x nvar row-major matrix C.
 * Returns 0, or -1 if the Jacobi method did not converge. */
static int compute_mu(const double *C, int nvar, double *mu_out)
{
    int i, j;
    double *Cs = xmalloc((size_t)nvar * nvar);
    for (i = 0; i < nvar; i++)
        for (j = 0; j < nvar; j++)
            Cs[i * nvar + j] = 0.5 * (C[i * nvar + j] + C[j * nvar + i]);
    double *eig = xmalloc(nvar);
    int rc = jacobi_eigenvalues(Cs, nvar, eig, 100);
    free(Cs);
    if (rc != 0) { free(eig); return -1; }
    double mu = eig[0];
    for (i = 1; i < nvar; i++) if (eig[i] < mu) mu = eig[i];
    free(eig);
    *mu_out = mu;
    return 0;
}

/* Linear ramp out[i-1] = lo*(n-i)/(n-1) + hi*(i-1)/(n-1), i = 1..n,
 * 0 < lo < hi (as in qpOASES), used for the tie-breaking vector d and for
 * the warm-start multiplier perturbation v_W. */
static void ramp(int n, double lo, double hi, double *out)
{
    int i;
    if (n <= 0) return;
    if (n == 1) { out[0] = hi; return; }
    for (i = 1; i <= n; i++)
        out[i - 1] = lo * (double)(n - i) / (double)(n - 1) + hi * (double)(i - 1) / (double)(n - 1);
}

/* Row rank of the nr x nc row-major matrix M (destroyed) by Gaussian
 * elimination with full pivoting, stopping when the largest remaining entry
 * is at most rel_tol*max(nr,nc) times the largest entry of M. Used to check
 * that an automatically computed warm-start active set has linearly
 * independent rows. */
static int matrix_row_rank(double *M, int nr, int nc, double rel_tol)
{
    int i, j, k, pr, pc, lim, rank = 0;
    double maxabs = 0.0, abs_tol;
    for (i = 0; i < nr * nc; i++) {
        double v = fabs(M[i]);
        if (v > maxabs) maxabs = v;
    }
    if (maxabs == 0.0) return 0;
    abs_tol = rel_tol * maxabs * (double)(nr > nc ? nr : nc);
    lim = nr < nc ? nr : nc;
    for (k = 0; k < lim; k++) {
        double best = 0.0;
        pr = pc = -1;
        for (i = k; i < nr; i++)
            for (j = k; j < nc; j++) {
                double v = fabs(M[i * nc + j]);
                if (v > best) { best = v; pr = i; pc = j; }
            }
        if (best <= abs_tol) break;
        if (pr != k)
            for (j = 0; j < nc; j++) {
                double t = M[k * nc + j]; M[k * nc + j] = M[pr * nc + j]; M[pr * nc + j] = t;
            }
        if (pc != k)
            for (i = 0; i < nr; i++) {
                double t = M[i * nc + k]; M[i * nc + k] = M[i * nc + pc]; M[i * nc + pc] = t;
            }
        for (i = k + 1; i < nr; i++) {
            double f = M[i * nc + k] / M[k * nc + k];
            for (j = k; j < nc; j++) M[i * nc + j] -= f * M[k * nc + j];
        }
        rank++;
    }
    return rank;
}

/* ------------------------------------------------------------------ */
/* Schur-complement solver for H(A_J) = [Ccore A_J'; A_J 0]. Ccore is   */
/* LU-factored once (schur_factor_core); the columns                    */
/* w_i = Ccore^{-1} a_i' are computed when row i is first needed and    */
/* cached (schur_w). S_J = A_J Ccore^{-1} A_J' = A_J W_J and its LU     */
/* factors are extended in O(|J|^2) when a row enters J (schur_add_row) */
/* and refactored in O(|J|^3) when a row leaves J or at periodic        */
/* refactorizations (schur_remove_row, schur_rebuild).                  */
/* ------------------------------------------------------------------ */

typedef struct {
    int nvar_ext;
    int m;
    double *core_lu;     /* nvar_ext x nvar_ext, row-major */
    int *core_piv;        /* nvar_ext */
    double *W_cache;      /* m x nvar_ext, row r = w_r := Ccore^{-1} a_r', valid iff computed[r] */
    int *computed;         /* m, 1 if W_cache row r has been solved for yet, 0 otherwise */
    int *J_list;           /* m, first nJ entries valid (row indices) */
    int *pos_of_row;       /* m */
    double *AJ_buf;        /* m x nvar_ext, row a = a_{J_list[a]} */
    double *WJ_buf;        /* m x nvar_ext, row a = w_{J_list[a]} */
    double *S_buf;         /* m x m (stride m), top-left nJ x nJ valid */
    double *S_lu;          /* m x m (stride m), LU factors of S_buf */
    int *S_piv;             /* m */
    double *xa_scratch;     /* m, reused by schur_solve_given_y */
    double *u_scratch;      /* m, "u" of schur_add_row's bordering LU update */
    double *ell_scratch;    /* m, "ell" of schur_add_row's bordering LU update */
    int nJ;
} pqp_schur_t;

static void schur_init(pqp_schur_t *s, int nvar_ext, int m)
{
    int mm = (m > 0) ? m : 1;
    s->nvar_ext = nvar_ext;
    s->m = m;
    s->core_lu = xmalloc((size_t)nvar_ext * nvar_ext);
    s->core_piv = imalloc(nvar_ext > 0 ? nvar_ext : 1);
    s->W_cache = xmalloc((size_t)mm * nvar_ext);
    s->computed = imalloc(mm);
    s->J_list = imalloc(mm);
    s->pos_of_row = imalloc(mm);
    s->AJ_buf = xmalloc((size_t)mm * nvar_ext);
    s->WJ_buf = xmalloc((size_t)mm * nvar_ext);
    s->S_buf = xmalloc((size_t)mm * mm);
    s->S_lu = xmalloc((size_t)mm * mm);
    s->S_piv = imalloc(mm);
    s->xa_scratch = xmalloc(mm);
    s->u_scratch = xmalloc(mm);
    s->ell_scratch = xmalloc(mm);
    s->nJ = 0;
}

static void schur_free(pqp_schur_t *s)
{
    free(s->core_lu); free(s->core_piv);
    free(s->W_cache); free(s->computed);
    free(s->J_list); free(s->pos_of_row);
    free(s->AJ_buf); free(s->WJ_buf);
    free(s->S_buf); free(s->S_lu); free(s->S_piv);
    free(s->xa_scratch); free(s->u_scratch); free(s->ell_scratch);
}

/* LU-factor Ccore, reset J to empty, and invalidate the cached w_i.
 * Returns 0, or -1 if Ccore is numerically singular. */
static int schur_factor_core(pqp_schur_t *s, const double *Ccore, double sing_tol)
{
    int i, nvar_ext = s->nvar_ext, m = s->m;
    memcpy(s->core_lu, Ccore, (size_t)nvar_ext * nvar_ext * sizeof(double));
    if (lu_factor_strict(s->core_lu, nvar_ext, nvar_ext, s->core_piv, sing_tol) != 0)
        return -1;
    for (i = 0; i < m; i++) { s->pos_of_row[i] = -1; s->computed[i] = 0; }
    s->nJ = 0;
    return 0;
}

/* w_r = Ccore^{-1} a_r' for row r of A_ext, computed on first request and
 * cached. Returns a pointer to the cached row. */
static const double *schur_w(pqp_schur_t *s, const double *A_ext, int r)
{
    int nvar_ext = s->nvar_ext;
    double *w_r = s->W_cache + (size_t)r * nvar_ext;
    if (!s->computed[r]) {
        memcpy(w_r, A_ext + (size_t)r * nvar_ext, (size_t)nvar_ext * sizeof(double));
        lu_solve_vec(s->core_lu, nvar_ext, nvar_ext, s->core_piv, w_r);
        s->computed[r] = 1;
    }
    return w_r;
}

/* In place: y := Ccore^{-1} y, for a general right-hand side h_c stored in
 * y on entry. */
static void schur_core_solve(const pqp_schur_t *s, double *y)
{
    lu_solve_vec(s->core_lu, s->nvar_ext, s->nvar_ext, s->core_piv, y);
}

/* Refactor S_buf's LU from its current top-left nJ x nJ block. Returns 0,
 * or -1 if S_J is numerically singular. */
static int schur_factor_S(pqp_schur_t *s, double sing_tol)
{
    int nJ = s->nJ, m = s->m, i, j;
    if (nJ == 0) return 0;
    for (i = 0; i < nJ; i++)
        for (j = 0; j < nJ; j++)
            s->S_lu[i * m + j] = s->S_buf[i * m + j];
    return lu_factor_strict(s->S_lu, nJ, m, s->S_piv, sing_tol);
}

/* Rebuild A_J, W_J, and the LU factors of S_J from scratch for the active
 * set J (warm-start active set or periodic refactorization). Returns 0, or
 * -1 if H(A_J) is singular. */
static int schur_rebuild(pqp_schur_t *s, const double *A_ext, const int *J, int nJ, double sing_tol)
{
    int nvar_ext = s->nvar_ext, m = s->m, a, b, k, i;
    for (i = 0; i < m; i++) s->pos_of_row[i] = -1;
    for (a = 0; a < nJ; a++) {
        int r = J[a];
        const double *w_r = schur_w(s, A_ext, r);
        s->J_list[a] = r;
        s->pos_of_row[r] = a;
        memcpy(s->AJ_buf + (size_t)a * nvar_ext, A_ext + (size_t)r * nvar_ext,
               (size_t)nvar_ext * sizeof(double));
        memcpy(s->WJ_buf + (size_t)a * nvar_ext, w_r,
               (size_t)nvar_ext * sizeof(double));
    }
    s->nJ = nJ;
    for (a = 0; a < nJ; a++) {
        for (b = 0; b < nJ; b++) {
            double sdot = 0.0;
            for (k = 0; k < nvar_ext; k++)
                sdot += s->AJ_buf[a * nvar_ext + k] * s->WJ_buf[b * nvar_ext + k];
            s->S_buf[a * m + b] = sdot;
        }
    }
    return schur_factor_S(s, sing_tol);
}

/* In place: vec := L^{-1} P vec, with P the row permutation stored in piv
 * (same convention as lu_solve_vec) and L the unit lower-triangular
 * factor. */
static void lu_permute_forward_solve(const double *LU, int n, int stride,
                                      const int *piv, double *vec)
{
    int i, j;
    for (i = 0; i < n; i++) {
        int p = piv[i];
        if (p != i) { double t = vec[i]; vec[i] = vec[p]; vec[p] = t; }
    }
    for (i = 0; i < n; i++) {
        double sdot = vec[i];
        for (j = 0; j < i; j++) sdot -= LU[i * stride + j] * vec[j];
        vec[i] = sdot;
    }
}

/* In place: vec := U^{-T} vec, i.e., forward substitution on U' out = vec
 * with the upper-triangular factor U stored in LU. */
static void solve_U_transpose_inplace(const double *LU, int n, int stride, double *vec)
{
    int i, k;
    for (i = 0; i < n; i++) {
        double sdot = vec[i];
        for (k = 0; k < i; k++) sdot -= LU[k * stride + i] * vec[k];
        vec[i] = sdot / LU[i * stride + i];
    }
}

/* Add row r, linearly independent of the rows of A_J, to the active set.
 * With p = A_J w_r, q' = a_r W_J, and alpha = a_r w_r, the LU factors of
 * S_J are extended in O(nJ^2) by bordering: u = L^{-1} P p (new column of
 * U), ell = U^{-T} q (new row of L), and new pivot delta = alpha - ell'u.
 * Since delta = z' Ccore z, where z = w_r - W_J S_J^{-1} A_J w_r satisfies
 * A_J z = 0 and z != 0, delta > 0, so the existing row pivoting is kept;
 * roundoff is cleared by the periodic refactorizations.
 *
 * Returns 0, or -1 if delta is numerically zero (nothing is modified in
 * that case). */
static int schur_add_row(pqp_schur_t *s, const double *A_ext, int r, double sing_tol)
{
    int nJ = s->nJ, m = s->m, nvar_ext = s->nvar_ext, a, k;
    const double *w_r = schur_w(s, A_ext, r);
    const double *a_r = A_ext + (size_t)r * nvar_ext;

    for (a = 0; a < nJ; a++) {
        double p = 0.0, q = 0.0;
        for (k = 0; k < nvar_ext; k++) {
            p += s->AJ_buf[a * nvar_ext + k] * w_r[k];
            q += a_r[k] * s->WJ_buf[a * nvar_ext + k];
        }
        s->S_buf[a * m + nJ] = p;
        s->S_buf[nJ * m + a] = q;
    }
    double alpha = 0.0;
    for (k = 0; k < nvar_ext; k++) alpha += a_r[k] * w_r[k];
    s->S_buf[nJ * m + nJ] = alpha;

    double *u = s->u_scratch, *ell = s->ell_scratch;
    double delta;
    if (nJ > 0) {
        for (a = 0; a < nJ; a++) u[a] = s->S_buf[a * m + nJ];        /* p, column nJ */
        lu_permute_forward_solve(s->S_lu, nJ, m, s->S_piv, u);        /* u := L^{-1}(P p) */

        for (a = 0; a < nJ; a++) ell[a] = s->S_buf[nJ * m + a];      /* q, row nJ (contiguous) */
        solve_U_transpose_inplace(s->S_lu, nJ, m, ell);               /* ell := U^{-T} q */

        double dot = 0.0;
        for (a = 0; a < nJ; a++) dot += ell[a] * u[a];
        delta = alpha - dot;
    } else {
        delta = alpha;
    }
    if (fabs(delta) < sing_tol) return -1;

    for (a = 0; a < nJ; a++) {
        s->S_lu[a * m + nJ] = u[a];      /* new column of U */
        s->S_lu[nJ * m + a] = ell[a];    /* new row of L (strictly-lower, unit diag implied) */
    }
    s->S_lu[nJ * m + nJ] = delta;
    s->S_piv[nJ] = nJ;                    /* no swap for the entering row/column */

    memcpy(s->AJ_buf + (size_t)nJ * nvar_ext, a_r, (size_t)nvar_ext * sizeof(double));
    memcpy(s->WJ_buf + (size_t)nJ * nvar_ext, w_r, (size_t)nvar_ext * sizeof(double));
    s->J_list[nJ] = r;
    s->pos_of_row[r] = nJ;
    s->nJ = nJ + 1;
    return 0;
}

/* Remove row r from J: move it to the last position of S_J, truncate, and
 * refactor S_J. Returns 0, or -1 on numerical failure. */
static int schur_remove_row(pqp_schur_t *s, int r, double sing_tol)
{
    int nJ = s->nJ, m = s->m, nvar_ext = s->nvar_ext;
    int p = s->pos_of_row[r];
    int last = nJ - 1;
    int i, j;

    if (p != last) {
        for (j = 0; j < nJ; j++) {
            double t = s->S_buf[p * m + j];
            s->S_buf[p * m + j] = s->S_buf[last * m + j];
            s->S_buf[last * m + j] = t;
        }
        for (i = 0; i < nJ; i++) {
            double t = s->S_buf[i * m + p];
            s->S_buf[i * m + p] = s->S_buf[i * m + last];
            s->S_buf[i * m + last] = t;
        }
        for (j = 0; j < nvar_ext; j++) {
            double t;
            t = s->AJ_buf[p * nvar_ext + j];
            s->AJ_buf[p * nvar_ext + j] = s->AJ_buf[last * nvar_ext + j];
            s->AJ_buf[last * nvar_ext + j] = t;
            t = s->WJ_buf[p * nvar_ext + j];
            s->WJ_buf[p * nvar_ext + j] = s->WJ_buf[last * nvar_ext + j];
            s->WJ_buf[last * nvar_ext + j] = t;
        }
        int tmp = s->J_list[p];
        s->J_list[p] = s->J_list[last];
        s->J_list[last] = tmp;
        s->pos_of_row[s->J_list[p]] = p;
        s->pos_of_row[s->J_list[last]] = last;
    }
    s->pos_of_row[r] = -1;
    s->nJ = nJ - 1;
    return schur_factor_S(s, sing_tol);
}

/* Solve H(A_J) [x_c; x_a] = [h_c; h_a] given y = Ccore^{-1} h_c:
 * x_a = S_J^{-1} (A_J y - h_a), x_c = y - W_J x_a, with W_J = Ccore^{-1}
 * A_J'. On return, sol (size nvar_ext + nJ) contains [x_c; x_a]. */
static void schur_solve_given_y(pqp_schur_t *s, const double *y, const double *h_a, double *sol)
{
    int nJ = s->nJ, nvar_ext = s->nvar_ext, m = s->m, a, i;
    if (nJ == 0) {
        memcpy(sol, y, (size_t)nvar_ext * sizeof(double));
        return;
    }
    double *x_a = s->xa_scratch;
    for (a = 0; a < nJ; a++) {
        double sdot = 0.0;
        for (i = 0; i < nvar_ext; i++) sdot += s->AJ_buf[a * nvar_ext + i] * y[i];
        x_a[a] = sdot - h_a[a];
    }
    lu_solve_vec(s->S_lu, nJ, m, s->S_piv, x_a);
    for (i = 0; i < nvar_ext; i++) {
        double sdot = y[i];
        for (a = 0; a < nJ; a++) sdot -= s->WJ_buf[a * nvar_ext + i] * x_a[a];
        sol[i] = sdot;
    }
    memcpy(sol + nvar_ext, x_a, (size_t)nJ * sizeof(double));
}

/* ------------------------------------------------------------------ */
/* Result-buffer bookkeeping.                                           */
/* ------------------------------------------------------------------ */

static void append_interval(gnep_pqp_result_t *result, int nvar, int m, int nq,
                             double t_lo, double t_hi,
                             const int *J, int nJ,
                             const double *x0, const double *x1,
                             const double *u0, const double *u1,
                             const double *nu0, const double *nu1)
{
    int j = result->n_intervals;
    int a;
    result->t_lo[j] = t_lo;
    result->t_hi[j] = t_hi;
    if (m > 0) memset(result->active_mask + (size_t)j * m, 0, (size_t)m * sizeof(int));
    for (a = 0; a < nJ; a++) result->active_mask[(size_t)j * m + J[a]] = 1;
    memcpy(result->x0 + (size_t)j * nvar, x0, (size_t)nvar * sizeof(double));
    memcpy(result->x1 + (size_t)j * nvar, x1, (size_t)nvar * sizeof(double));
    if (m > 0) {
        memcpy(result->u0 + (size_t)j * m, u0, (size_t)m * sizeof(double));
        memcpy(result->u1 + (size_t)j * m, u1, (size_t)m * sizeof(double));
    }
    if (nq > 0) {
        memcpy(result->nu0 + (size_t)j * nq, nu0, (size_t)nq * sizeof(double));
        memcpy(result->nu1 + (size_t)j * nq, nu1, (size_t)nq * sizeof(double));
    }
    result->n_intervals = j + 1;
}

/* ------------------------------------------------------------------ */
/* One homotopy pass along c(t) = c0 + t*c1, b(t) = b0 + t*b1,          */
/* e(t) = e0 + t*e1, from the active set J0 at t = 0 to t = 1. Writes   */
/* the path of this pass into *result (overwriting previous content)   */
/* and sets result->termination and result->t_final; the remaining     */
/* fields are set by gnep_pqp_solve. schur contains the factored Ccore  */
/* (size nvar_ext = nvar + nq), shared with the cached w_i by all       */
/* proximal iterations. A_ext is A padded with nq zero columns; A is    */
/* used in the ratio tests.                                             */
/* ------------------------------------------------------------------ */

static void gnep_pqp_track_(
    int nvar, int nvar_ext, pqp_schur_t *schur,
    const double *c0, const double *c1,
    int m, const double *A, const double *A_ext,
    const double *b0, const double *b1,
    int nq, const double *e0, const double *e1,
    const int *J0, int nJ0,
    double tol, int max_intervals, int refact_interval,
    gnep_pqp_result_t *result)
{
    int i, j, a;
    double sing_tol = 1e-10;

    result->n_intervals = 0;
    result->termination = GNEP_PQP_TERM_VARIATIONAL_GNE;
    result->t_final = 0.0;

    /* y1 = Ccore^{-1}(-c0_ext), y2 = Ccore^{-1}(-c1_ext), where c0_ext,
     * c1_ext extend c0, c1 with the equality data e0, e1 when nq > 0. These
     * right-hand sides do not depend on t or J and are solved once. */
    double *y1 = xmalloc(nvar_ext), *y2 = xmalloc(nvar_ext);
    for (i = 0; i < nvar; i++) { y1[i] = -c0[i]; y2[i] = -c1[i]; }
    for (i = 0; i < nq; i++) { y1[nvar + i] = e0[i]; y2[nvar + i] = e1[i]; }
    schur_core_solve(schur, y1);
    schur_core_solve(schur, y2);

    if (schur_rebuild(schur, A_ext, J0, nJ0, sing_tol) != 0) {
        result->termination = GNEP_PQP_TERM_NUMERICAL_DEGENERACY;
        free(y1); free(y2);
        return;
    }

    double *z1 = xmalloc(nvar_ext), *z2 = xmalloc(nvar_ext);
    double *w1 = xmalloc(m > 0 ? m : 1), *w2 = xmalloc(m > 0 ? m : 1);
    double *h_a1 = xmalloc(m > 0 ? m : 1), *h_a2 = xmalloc(m > 0 ? m : 1);
    double *sol = xmalloc((size_t)nvar_ext + m);

    double t_j = 0.0;
    int pivot_count = 0;

    while (1) {
        if (result->n_intervals >= max_intervals) {
            result->termination = GNEP_PQP_TERM_MAX_INTERVALS;
            result->t_final = t_j;
            break;
        }

        /* --- Step 1: solve on the current interval ------------------ */
        for (a = 0; a < schur->nJ; a++) h_a1[a] = b0[schur->J_list[a]];
        schur_solve_given_y(schur, y1, h_a1, sol);
        memcpy(z1, sol, (size_t)nvar_ext * sizeof(double));
        for (i = 0; i < m; i++) w1[i] = 0.0;
        for (a = 0; a < schur->nJ; a++) w1[schur->J_list[a]] = sol[nvar_ext + a];

        for (a = 0; a < schur->nJ; a++) h_a2[a] = b1[schur->J_list[a]];
        schur_solve_given_y(schur, y2, h_a2, sol);
        memcpy(z2, sol, (size_t)nvar_ext * sizeof(double));
        for (i = 0; i < m; i++) w2[i] = 0.0;
        for (a = 0; a < schur->nJ; a++) w2[schur->J_list[a]] = sol[nvar_ext + a];

        /* hat_t: first inactive row whose constraint becomes active. */
        double hat_t = INFINITY;
        int l_break = -1;
        for (i = 0; i < m; i++) {
            if (schur->pos_of_row[i] != -1) continue;
            double ah1 = 0.0, ah2 = 0.0;
            int rowoff = i * nvar;
            for (j = 0; j < nvar; j++) { ah1 += A[rowoff + j] * z1[j]; ah2 += A[rowoff + j] * z2[j]; }
            double slope = ah2 - b1[i];
            if (slope > tol) {
                double slack_now = (b0[i] - ah1) - t_j * slope;
                double slack_plus = slack_now > 0.0 ? slack_now : 0.0;
                double cand = t_j + slack_plus / slope;
                if (cand < hat_t) { hat_t = cand; l_break = i; }
            }
        }

        /* tilde_t: first active multiplier that vanishes. */
        double tilde_t = INFINITY;
        int k_break = -1;
        for (a = 0; a < schur->nJ; a++) {
            int r = schur->J_list[a];
            if (w2[r] < -tol) {
                double lam_now = w1[r] + t_j * w2[r];
                double lam_plus = lam_now > 0.0 ? lam_now : 0.0;
                double cand = t_j + lam_plus / (-w2[r]);
                if (cand < tilde_t) { tilde_t = cand; k_break = r; }
            }
        }

        double t_next = hat_t < tilde_t ? hat_t : tilde_t;
        if (1.0 < t_next) t_next = 1.0;
        int stop_at_one = (t_next >= 1.0 - 1e-12);

        append_interval(result, nvar, m, nq, t_j, stop_at_one ? 1.0 : t_next,
                         schur->J_list, schur->nJ, z1, z2, w1, w2, z1 + nvar, z2 + nvar);

        if (stop_at_one) {
            result->termination = GNEP_PQP_TERM_VARIATIONAL_GNE;
            result->t_final = 1.0;
            break;
        }

        int tie = (isfinite(hat_t) && isfinite(tilde_t) &&
                   fabs(hat_t - tilde_t) <= tol * (1.0 + fabs(hat_t) + fabs(tilde_t)));
        if (tie) {
            result->termination = GNEP_PQP_TERM_TIE_DETECTED;
            result->t_final = t_next;
            break;
        }

        if (hat_t < tilde_t) {
            /* --- Step 4: candidate new constraint l = l_break --------- */
            /* y = Ccore^{-1} a_l' (cached), h_a = 0 */
            const double *y_l = schur_w(schur, A_ext, l_break);
            for (a = 0; a < schur->nJ; a++) h_a1[a] = 0.0;
            schur_solve_given_y(schur, y_l, h_a1, sol);
            double s_inf = 0.0;
            for (i = 0; i < nvar; i++) { double v = fabs(sol[i]); if (v > s_inf) s_inf = v; }

            if (s_inf > tol) {
                if (schur_add_row(schur, A_ext, l_break, sing_tol) != 0) {
                    result->termination = GNEP_PQP_TERM_NUMERICAL_DEGENERACY;
                    result->t_final = t_next;
                    break;
                }
            } else {
                int all_nonpositive = 1;
                for (a = 0; a < schur->nJ; a++) if (sol[nvar_ext + a] > tol) { all_nonpositive = 0; break; }

                if (all_nonpositive) {
                    result->termination = GNEP_PQP_TERM_INFEASIBLE;
                    result->t_final = t_next;
                    break;
                }

                double lambda_star = INFINITY;
                int k_drop = -1;
                for (a = 0; a < schur->nJ; a++) {
                    double xi_a = sol[nvar_ext + a];
                    if (xi_a > tol) {
                        int r = schur->J_list[a];
                        double u_at_tnext = w1[r] + t_next * w2[r];
                        double cand = u_at_tnext / xi_a;
                        if (cand < lambda_star) { lambda_star = cand; k_drop = r; }
                    }
                }
                if (schur_remove_row(schur, k_drop, sing_tol) != 0 ||
                    schur_add_row(schur, A_ext, l_break, sing_tol) != 0) {
                    result->termination = GNEP_PQP_TERM_NUMERICAL_DEGENERACY;
                    result->t_final = t_next;
                    break;
                }
            }
        } else {
            /* --- Step 5: candidate deleted constraint k = k_break ----- */
            if (schur_remove_row(schur, k_break, sing_tol) != 0) {
                result->termination = GNEP_PQP_TERM_NUMERICAL_DEGENERACY;
                result->t_final = t_next;
                break;
            }
        }

        pivot_count += 1;
        if (refact_interval > 0 && pivot_count % refact_interval == 0 &&
            schur_rebuild(schur, A_ext, schur->J_list, schur->nJ, sing_tol) != 0) {
            result->termination = GNEP_PQP_TERM_NUMERICAL_DEGENERACY;
            result->t_final = t_next;
            break;
        }

        t_j = t_next;
    }

    free(z1); free(z2); free(w1); free(w2);
    free(h_a1); free(h_a2); free(sol);
    free(y1); free(y2);
}

/* ------------------------------------------------------------------ */
/* Proximal-point outer loop (single homotopy pass when rho = 0).       */
/* ------------------------------------------------------------------ */

int gnep_pqp_solve(
    int nvar, const double *C, const double *c,
    int m, const double *A, const double *b,
    int nq, const double *E, const double *e,
    double tol, int max_intervals, int max_prox_iters,
    double rho_in, int check_monotonicity,
    double d_min, double d_max, double v_min, double v_max,
    int refact_interval,
    const double *x0, const int *W0, int nW0,
    gnep_pqp_result_t *result)
{
    int i, k;
    if (nvar <= 0 || m < 0 || nq < 0 || max_intervals <= 0) return -1;
    if (tol <= 0.0) tol = 1e-8;
    if (max_prox_iters <= 0) max_prox_iters = 200;
    if (refact_interval < 0) refact_interval = GNEP_PQP_REANCHOR_EVERY_DEFAULT;
    if (d_min <= 0.0) d_min = GNEP_PQP_D_MIN_DEFAULT;
    if (d_max <= 0.0) d_max = GNEP_PQP_D_MAX_DEFAULT;
    if (v_min <= 0.0) v_min = GNEP_PQP_V_MIN_DEFAULT;
    if (v_max <= 0.0) v_max = GNEP_PQP_V_MAX_DEFAULT;

    /* --- warm-start active set, resolved first so that -2 can be returned
     * with *result untouched --------------------------------------------- */
    int *W_prev = imalloc(m > 0 ? m : 1);
    int nW_prev = 0;
    if (x0 != NULL) {
        if (W0 != NULL) {
            nW_prev = nW0;
            for (i = 0; i < nW_prev; i++) W_prev[i] = W0[i];
        } else {
            /* constraints active at x0 with respect to the target b */
            for (i = 0; i < m; i++) {
                double ai_x0 = 0.0;
                int j, rowoff = i * nvar;
                for (j = 0; j < nvar; j++) ai_x0 += A[rowoff + j] * x0[j];
                if (fabs(ai_x0 - b[i]) <= tol * (1.0 + fabs(b[i])))
                    W_prev[nW_prev++] = i;
            }
            if (nW_prev > 0) {
                double *AW0 = xmalloc((size_t)nW_prev * nvar);
                for (i = 0; i < nW_prev; i++)
                    memcpy(AW0 + (size_t)i * nvar, A + (size_t)W_prev[i] * nvar,
                           (size_t)nvar * sizeof(double));
                int rnk = matrix_row_rank(AW0, nW_prev, nvar, 1e-10);
                free(AW0);
                if (rnk < nW_prev) {
                    /* linearly dependent rows: W0 must be passed explicitly */
                    free(W_prev);
                    return -2;
                }
            }
        }
    }

    struct timespec t_start, t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    /* --- mu / rho -------------------------------------------------- */
    /* mu is needed only when rho is unset (rho_in < 0) */
    double mu;
    if (check_monotonicity && rho_in < 0.0) {
        if (compute_mu(C, nvar, &mu) != 0) {
            /* Jacobi did not converge: mu unknown, proximal loop used below */
            mu = NAN;
        }
    } else {
        mu = NAN;
    }

    double rho;
    if (rho_in < 0.0) {
        if (check_monotonicity) {
            /* mu unknown or <= GNEP_PQP_MU_TOL: proximal-point loop */
            rho = (isfinite(mu) && mu > GNEP_PQP_MU_TOL) ? 0.0 : GNEP_PQP_RHO_DEFAULT;
        } else {
            rho = 0.0;
        }
    } else {
        rho = rho_in;
    }
    int n_prox_iters_max = (rho == 0.0) ? 1 : max_prox_iters;

    /* --- Ccore = C + rho*I (bordered with E when nq > 0) and A_ext ----- */
    /* Ccore does not change across proximal iterations: it is factored once. */
    int nvar_ext = nvar + nq;
    double *Ccore = xmalloc((size_t)nvar_ext * nvar_ext);
    double *A_ext = xmalloc((size_t)(m > 0 ? m : 1) * nvar_ext);
    {
        int ii, jj;
        memset(Ccore, 0, (size_t)nvar_ext * nvar_ext * sizeof(double));
        for (ii = 0; ii < nvar; ii++)
            for (jj = 0; jj < nvar; jj++)
                Ccore[ii * nvar_ext + jj] = C[ii * nvar + jj] + (rho != 0.0 && ii == jj ? rho : 0.0);
        if (nq > 0) {
            for (ii = 0; ii < nvar; ii++)
                for (jj = 0; jj < nq; jj++)
                    Ccore[ii * nvar_ext + nvar + jj] = E[jj * nvar + ii];
            for (ii = 0; ii < nq; ii++)
                for (jj = 0; jj < nvar; jj++)
                    Ccore[(nvar + ii) * nvar_ext + jj] = E[ii * nvar + jj];
        }
        for (ii = 0; ii < m; ii++) {
            for (jj = 0; jj < nvar; jj++) A_ext[ii * nvar_ext + jj] = A[ii * nvar + jj];
            for (jj = 0; jj < nq; jj++) A_ext[ii * nvar_ext + nvar + jj] = 0.0;
        }
    }
    pqp_schur_t schur;
    schur_init(&schur, nvar_ext, m);
    int schur_ok = (schur_factor_core(&schur, Ccore, 1e-10) == 0);
    /* the w_i are computed on first use and cached (schur_w) */

    /* --- persistent warm-start state across proximal iterations ----- */
    /* Data of the first warm start: c_bar = 0, b_bar = 0 for the cold start
     * (x0 == NULL); otherwise c_bar = -(C+rho*I) x0 and b_bar = A x0, which
     * x0 solves with zero multipliers. */
    double *x_prev = xmalloc(nvar);
    double *c_bar_used = xmalloc(nvar);
    double *b_bar_used = xmalloc(m > 0 ? m : 1);
    if (x0 == NULL) {
        for (i = 0; i < nvar; i++) { x_prev[i] = 0.0; c_bar_used[i] = 0.0; }
        for (i = 0; i < m; i++) b_bar_used[i] = 0.0;
    } else {
        for (i = 0; i < nvar; i++) x_prev[i] = x0[i];
        matvec(C, nvar, nvar, x0, c_bar_used);
        for (i = 0; i < nvar; i++) c_bar_used[i] = -(c_bar_used[i] + rho * x0[i]);
        if (m > 0) matvec(A, m, nvar, x0, b_bar_used);
    }

    double *c_target = xmalloc(nvar);
    double *d_vec = xmalloc(m > 0 ? m : 1);
    double *v_W = xmalloc(m > 0 ? m : 1);
    double *AWtv = xmalloc(nvar);
    double *c0 = xmalloc(nvar), *c1 = xmalloc(nvar);
    double *b0 = xmalloc(m > 0 ? m : 1), *b1 = xmalloc(m > 0 ? m : 1);
    double *e0 = xmalloc(nq > 0 ? nq : 1), *e1 = xmalloc(nq > 0 ? nq : 1);
    char *notW_mask = (char *)malloc((size_t)(m > 0 ? m : 1));

    int total_intervals = 0;
    int prox_status = GNEP_PQP_TERM_VARIATIONAL_GNE;

    if (!schur_ok) {
        /* Ccore numerically singular (roundoff or invalid data) */
        prox_status = GNEP_PQP_TERM_NUMERICAL_DEGENERACY;
        result->n_intervals = 0;
        result->termination = GNEP_PQP_TERM_NUMERICAL_DEGENERACY;
        result->t_final = 0.0;
    }
    for (k = 1; schur_ok && k <= n_prox_iters_max; k++) {
        for (i = 0; i < nvar; i++) c_target[i] = c[i] - rho * x_prev[i];

        memset(notW_mask, 1, (size_t)(m > 0 ? m : 1));
        for (i = 0; i < nW_prev; i++) notW_mask[W_prev[i]] = 0;
        int nNotW = m - nW_prev;

        if (nq > 0) matvec(E, nq, nvar, x_prev, e0);
        for (i = 0; i < nq; i++) e1[i] = e[i] - e0[i];

        int attempt;
        for (attempt = 0; attempt < GNEP_PQP_MAX_TIE_RETRIES; attempt++) {
            double scale = 1.0 + GNEP_PQP_TIE_RETRY_GROWTH * attempt;

            /* d on the rows not in W, 0 on W */
            {
                double *tmp = xmalloc(nNotW > 0 ? nNotW : 1);
                ramp(nNotW, d_min * scale, d_max * scale, tmp);
                int a = 0;
                for (i = 0; i < m; i++) d_vec[i] = notW_mask[i] ? tmp[a++] : 0.0;
                free(tmp);
            }
            /* positive multiplier perturbation v_W on W */
            ramp(nW_prev, v_min * scale, v_max * scale, v_W);

            /* AWtv = A_W' @ v_W */
            for (i = 0; i < nvar; i++) AWtv[i] = 0.0;
            for (i = 0; i < nW_prev; i++) {
                int r = W_prev[i];
                for (int jj = 0; jj < nvar; jj++) AWtv[jj] += A[r * nvar + jj] * v_W[i];
            }

            for (i = 0; i < nvar; i++) {
                c0[i] = c_bar_used[i] - AWtv[i];
                c1[i] = c_target[i] - c_bar_used[i] + AWtv[i];
            }
            for (i = 0; i < m; i++) {
                b0[i] = b_bar_used[i] + d_vec[i];
                b1[i] = b[i] - b_bar_used[i] - d_vec[i];
            }

            gnep_pqp_track_(nvar, nvar_ext, &schur, c0, c1, m, A, A_ext, b0, b1, nq, e0, e1,
                                 W_prev, nW_prev, tol, max_intervals, refact_interval, result);
            total_intervals += result->n_intervals;
            if (result->termination != GNEP_PQP_TERM_TIE_DETECTED) break;
        }

        if (result->termination != GNEP_PQP_TERM_VARIATIONAL_GNE) {
            prox_status = result->termination;
            break;
        }

        int n = result->n_intervals;
        int last = n - 1;
        double *x_new = xmalloc(nvar);
        for (i = 0; i < nvar; i++)
            x_new[i] = result->x0[(size_t)last * nvar + i] + result->x1[(size_t)last * nvar + i];

        double step = 0.0;
        if (rho != 0.0) {
            double nrm = 0.0;
            for (i = 0; i < nvar; i++) { double d = x_new[i] - x_prev[i]; nrm += d * d; }
            step = rho * sqrt(nrm);
        }

        for (i = 0; i < nvar; i++) x_prev[i] = x_new[i];
        free(x_new);

        nW_prev = 0;
        for (i = 0; i < m; i++) if (result->active_mask[(size_t)last * m + i]) W_prev[nW_prev++] = i;

        for (i = 0; i < nvar; i++) c_bar_used[i] = c_target[i];
        for (i = 0; i < m; i++) b_bar_used[i] = b[i];

        if (rho == 0.0 || step < tol) { prox_status = GNEP_PQP_TERM_VARIATIONAL_GNE; break; }
        prox_status = GNEP_PQP_TERM_PROX_MAX_ITERS;
    }

    /* --- KKT residual of the original problem ------------------------- */
    double kkt_residual = NAN;
    if (prox_status == GNEP_PQP_TERM_VARIATIONAL_GNE) {
        double *lam_final = xmalloc(m > 0 ? m : 1);
        double *nu_final = xmalloc(nq > 0 ? nq : 1);
        int n = result->n_intervals, last = n - 1;
        for (i = 0; i < m; i++)
            lam_final[i] = result->u0[(size_t)last * m + i] + result->u1[(size_t)last * m + i];
        for (i = 0; i < nq; i++)
            nu_final[i] = result->nu0[(size_t)last * nq + i] + result->nu1[(size_t)last * nq + i];

        double *r_stat = xmalloc(nvar);
        matvec(C, nvar, nvar, x_prev, r_stat);
        for (i = 0; i < nvar; i++) r_stat[i] += c[i];
        if (m > 0) {
            double *AtLam = xmalloc(nvar);
            matvec_T(A, m, nvar, lam_final, AtLam);
            for (i = 0; i < nvar; i++) r_stat[i] += AtLam[i];
            free(AtLam);
        }
        if (nq > 0) {
            double *EtNu = xmalloc(nvar);
            matvec_T(E, nq, nvar, nu_final, EtNu);
            for (i = 0; i < nvar; i++) r_stat[i] += EtNu[i];
            free(EtNu);
        }
        double r_stat_inf = 0.0;
        for (i = 0; i < nvar; i++) { double v = fabs(r_stat[i]); if (v > r_stat_inf) r_stat_inf = v; }
        free(r_stat);

        double r_prim = 0.0, r_dual = 0.0, r_comp = 0.0;
        if (m > 0) {
            double *slack = xmalloc(m);
            matvec(A, m, nvar, x_prev, slack);
            for (i = 0; i < m; i++) {
                slack[i] -= b[i];
                double sp = slack[i] > 0.0 ? slack[i] : 0.0;
                if (sp > r_prim) r_prim = sp;
                double dp = -lam_final[i] > 0.0 ? -lam_final[i] : 0.0;
                if (dp > r_dual) r_dual = dp;
                double cp = fabs(lam_final[i] * slack[i]);
                if (cp > r_comp) r_comp = cp;
            }
            free(slack);
        }
        kkt_residual = r_stat_inf;
        if (r_prim > kkt_residual) kkt_residual = r_prim;
        if (r_dual > kkt_residual) kkt_residual = r_dual;
        if (r_comp > kkt_residual) kkt_residual = r_comp;

        free(lam_final); free(nu_final);
    }

    result->termination = prox_status;
    result->total_intervals = total_intervals;
    result->kkt_residual = kkt_residual;
    result->mu = mu;
    result->rho = rho;
    result->prox_iters = k > n_prox_iters_max ? n_prox_iters_max : k;

    free(x_prev); free(c_bar_used); free(b_bar_used); free(W_prev);
    free(c_target); free(d_vec); free(v_W); free(AWtv);
    free(c0); free(c1); free(b0); free(b1); free(e0); free(e1);
    free(notW_mask);
    schur_free(&schur);
    free(Ccore); free(A_ext);

    clock_gettime(CLOCK_MONOTONIC, &t_end);
    result->elapsed_time = (t_end.tv_sec - t_start.tv_sec) + (t_end.tv_nsec - t_start.tv_nsec) * 1e-9;
    return 0;
}
