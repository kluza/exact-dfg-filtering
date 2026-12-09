package no.uib.cipr.matrix.sparse;

import java.util.Map;
import java.util.TreeMap;
import com.github.fommil.netlib.LAPACK;
import no.uib.cipr.matrix.DenseVectorSub;
import no.uib.cipr.matrix.Matrix;
import no.uib.cipr.matrix.MatrixEntry;
import org.apache.commons.math3.linear.Array2DRowRealMatrix;
import org.apache.commons.math3.linear.EigenDecomposition;
import org.netlib.util.intW;

/**
 * Drop-in replacement for the ArpackGen class bundled with Entropia 1.7 (lib/eigenvalue-0.1.1.jar).  v3.
 *
 * Entropia computes the largest eigenvalue of an automaton's adjacency matrix with ARPACK, started from an
 * unseeded java.util.Random vector; when ARPACK does not converge, the bundled class relaxes the tolerance
 * by x1.5 and retries, so results change from run to run.  This class returns the largest real eigenvalue
 * of a dense eigendecomposition instead.  For a nonnegative matrix that value is the spectral radius rho.
 *
 * Every value is checked against two enclosures of rho that hold for every nonnegative matrix A:
 *   - Perron bounds: max(min row sum, min column sum) <= rho <= min(max row sum, max column sum);
 *   - Collatz-Wielandt bounds: for every positive vector x, min_i (Ax)_i / x_i <= rho <= max_i (Ax)_i / x_i.
 *     x comes from power iteration on A + I (same Perron vector as A, but aperiodic) started from the
 *     vector of ones; x stays positive, and on an irreducible A the enclosure shrinks to rho.
 * The enclosure used is the intersection of both; its width is written to stderr.
 *
 * Order of methods: Apache Commons Math, then LAPACK dgeev (netlib, bundled with Entropia), if Commons Math
 * throws (its Schur iteration fails on about one sparse 0/1 matrix in eight in commons-math3 3.6.1, which
 * Entropia loads first) or returns a value outside the enclosure.  No sentinel is ever returned:
 *   exit code 3: the matrix has more than -Dentropia.dense.maxn rows (default 6000);
 *   exit code 4: no method gives a value inside the enclosure, or a negative entry.
 *
 * History: v1 dense Commons Math; v2 LAPACK fallback and Perron bounds;
 * v3 Collatz-Wielandt certificate, default maxn 6000 as in the Python runner.
 */
public class ArpackGen {
    public enum Ritz { LA, SA, BE, LM, SM, LR, SR, LI, SI }

    static final int DEFAULT_MAXN = 6000;
    static final int CW_MAX_ITERATIONS = 2000;
    static final double CW_REL_WIDTH = 1e-12;

    private final Matrix matrix;

    public ArpackGen(Matrix m) { this.matrix = m; }

    private static double maxOf(double[] v) {
        double best = Double.NEGATIVE_INFINITY;
        for (double x : v) best = Math.max(best, x);
        return best;
    }

    private static double minOf(double[] v) {
        double best = Double.POSITIVE_INFINITY;
        for (double x : v) best = Math.min(best, x);
        return best;
    }

    private static double viaCommonsMath(double[][] a) {
        double[][] copy = new double[a.length][];
        for (int i = 0; i < a.length; i++) copy[i] = a[i].clone();
        return maxOf(new EigenDecomposition(new Array2DRowRealMatrix(copy, false)).getRealEigenvalues());
    }

    private static double viaLapack(double[][] a) {
        int n = a.length;
        double[] A = new double[n * n];
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) A[i + j * n] = a[i][j];
        double[] wr = new double[n], wi = new double[n], dummy = new double[1], work = new double[1];
        intW info = new intW(0);
        LAPACK lp = LAPACK.getInstance();
        lp.dgeev("N", "N", n, A, n, wr, wi, dummy, 1, dummy, 1, work, -1, info);
        work = new double[Math.max(1, (int) work[0])];
        lp.dgeev("N", "N", n, A, n, wr, wi, dummy, 1, dummy, 1, work, work.length, info);
        if (info.val != 0) throw new ArithmeticException("dgeev info=" + info.val);
        return maxOf(wr);
    }

    /**
     * Collatz-Wielandt enclosure {lo, hi, iterations} of the spectral radius of the nonnegative sparse
     * matrix given by (row, col, val), from power iteration on A + I started at the vector of ones.
     */
    static double[] collatzWielandt(int n, int[] row, int[] col, double[] val) {
        double[] x = new double[n], ax = new double[n];
        java.util.Arrays.fill(x, 1.0);
        double lo = 0, hi = Double.POSITIVE_INFINITY;
        int it = 0;
        for (; it <= CW_MAX_ITERATIONS; it++) {
            java.util.Arrays.fill(ax, 0.0);
            for (int k = 0; k < val.length; k++) ax[row[k]] += val[k] * x[col[k]];
            double l = Double.POSITIVE_INFINITY, h = 0;
            for (int i = 0; i < n; i++) {
                double r = ax[i] / x[i];
                l = Math.min(l, r);
                h = Math.max(h, r);
            }
            lo = Math.max(lo, l);           // every iterate gives a valid enclosure: keep the tightest
            hi = Math.min(hi, h);
            if (hi - lo <= CW_REL_WIDTH * Math.max(1.0, hi)) break;
            double norm = 0;                // x <- (A + I) x, scaled to max 1; stays positive
            for (int i = 0; i < n; i++) {
                x[i] = ax[i] + x[i];
                norm = Math.max(norm, x[i]);
            }
            for (int i = 0; i < n; i++) {
                x[i] /= norm;
                if (!(x[i] > 0)) x[i] = Double.MIN_NORMAL;   // underflow guard; x must stay positive
            }
        }
        return new double[] {lo, hi, it};
    }

    private static void fail(String msg) {
        System.err.println("[dense-eig] FAILED " + msg);
        System.err.flush();
        System.exit(4);
    }

    public Map<Double, DenseVectorSub> solve(int nev, Ritz ritz) {
        int n = matrix.numRows();
        int maxn = Integer.getInteger("entropia.dense.maxn", DEFAULT_MAXN);
        if (n > maxn) {
            System.err.println("[dense-eig] n=" + n + " exceeds entropia.dense.maxn=" + maxn + "; aborting");
            System.exit(3);
        }
        long t0 = System.currentTimeMillis();
        double[][] a = new double[n][n];
        for (MatrixEntry e : matrix) a[e.row()][e.column()] += e.get();
        double[] rowSum = new double[n], colSum = new double[n];
        int nnz = 0;
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
            if (a[i][j] < 0) fail("negative matrix entry at n=" + n);
            if (a[i][j] != 0) nnz++;
            rowSum[i] += a[i][j];
            colSum[j] += a[i][j];
        }
        int[] r = new int[nnz], c = new int[nnz];
        double[] v = new double[nnz];
        for (int i = 0, k = 0; i < n; i++) for (int j = 0; j < n; j++) if (a[i][j] != 0) {
            r[k] = i; c[k] = j; v[k] = a[i][j]; k++;
        }
        double perronLo = Math.max(minOf(rowSum), minOf(colSum));
        double perronHi = Math.min(maxOf(rowSum), maxOf(colSum));
        double[] cw = collatzWielandt(n, r, c, v);
        double lo = Math.max(perronLo, cw[0]), hi = Math.min(perronHi, cw[1]);
        double tol = 1e-9 * Math.max(1.0, hi);
        String method = null, problems = "";
        double best = Double.NaN;
        try {
            best = viaCommonsMath(a);
            method = "commons-math";
        } catch (RuntimeException ex) {
            problems += "commons-math: " + ex.getMessage() + "; ";
        }
        if (method == null || best < lo - tol || best > hi + tol) {
            if (method != null) problems += "commons-math value " + best + " outside [" + lo + ", " + hi + "]; ";
            try {
                best = viaLapack(a);
                method = "lapack-dgeev";
            } catch (RuntimeException ex) {
                fail("n=" + n + ": " + problems + "dgeev: " + ex.getMessage());
            }
            if (best < lo - tol || best > hi + tol)
                fail("n=" + n + ": " + problems + "dgeev value " + best + " outside [" + lo + ", " + hi + "]");
        }
        System.err.println("[dense-eig] n=" + n + " lambda=" + best + " method=" + method
                + " perron=[" + perronLo + "," + perronHi + "] cw=[" + cw[0] + "," + cw[1] + "]"
                + " cw_iterations=" + (int) cw[2] + " width=" + (hi - lo)
                + " ms=" + (System.currentTimeMillis() - t0)
                + (problems.isEmpty() ? "" : " note=" + problems));
        Map<Double, DenseVectorSub> out = new TreeMap<>();
        out.put(best, null);   // the caller only reads the first key
        return out;
    }
}
