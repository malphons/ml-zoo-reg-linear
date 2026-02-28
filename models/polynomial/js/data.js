/* ============================================================
   Polynomial Regression — Data & Configuration
   Nonlinear data with pre-computed polynomial fits (degrees 1-10)
   ============================================================ */
(function () {
    'use strict';

    // Seeded PRNG
    var seed = 42;
    function pseudoRandom() {
        seed = (seed * 16807 + 0) % 2147483647;
        return (seed - 1) / 2147483646;
    }

    // Generate nonlinear data: y = 0.5x^2 - 2x + 3 + noise, 25 points
    var points = [];
    for (var i = 0; i < 25; i++) {
        var x = 0.3 + (i / 25) * 7.4;
        var noise = (pseudoRandom() - 0.5) * 4;
        var y = 0.5 * x * x - 2 * x + 3 + noise;
        points.push({ x: Math.round(x * 100) / 100, y: Math.round(y * 100) / 100 });
    }

    var n = points.length;
    var meanY = 0;
    for (var mi = 0; mi < n; mi++) meanY += points[mi].y;
    meanY /= n;

    /* ------------------------------------------------------------------
       Polynomial fitting via Vandermonde matrix + normal equations
       For degree d:
         V = [1, x, x^2, ..., x^d]  (n x (d+1))
         beta = (V^T V)^{-1} V^T y
    ------------------------------------------------------------------ */

    // Matrix utilities
    function matMul(A, B) {
        var rowsA = A.length, colsA = A[0].length, colsB = B[0].length;
        var C = [];
        for (var r = 0; r < rowsA; r++) {
            C[r] = [];
            for (var c = 0; c < colsB; c++) {
                var s = 0;
                for (var k = 0; k < colsA; k++) s += A[r][k] * B[k][c];
                C[r][c] = s;
            }
        }
        return C;
    }

    function matTranspose(A) {
        var rows = A.length, cols = A[0].length;
        var T = [];
        for (var c = 0; c < cols; c++) {
            T[c] = [];
            for (var r = 0; r < rows; r++) T[c][r] = A[r][c];
        }
        return T;
    }

    // Invert a small square matrix using Gauss-Jordan elimination
    function matInvert(M) {
        var dim = M.length;
        var aug = [];
        for (var r = 0; r < dim; r++) {
            aug[r] = [];
            for (var c = 0; c < dim; c++) aug[r][c] = M[r][c];
            for (var c2 = 0; c2 < dim; c2++) aug[r][dim + c2] = (r === c2) ? 1 : 0;
        }
        for (var col = 0; col < dim; col++) {
            // Partial pivot
            var maxVal = Math.abs(aug[col][col]);
            var maxRow = col;
            for (var row = col + 1; row < dim; row++) {
                if (Math.abs(aug[row][col]) > maxVal) {
                    maxVal = Math.abs(aug[row][col]);
                    maxRow = row;
                }
            }
            var tmp = aug[col]; aug[col] = aug[maxRow]; aug[maxRow] = tmp;

            var pivot = aug[col][col];
            if (Math.abs(pivot) < 1e-12) return null; // singular
            for (var c3 = 0; c3 < 2 * dim; c3++) aug[col][c3] /= pivot;
            for (var row2 = 0; row2 < dim; row2++) {
                if (row2 === col) continue;
                var factor = aug[row2][col];
                for (var c4 = 0; c4 < 2 * dim; c4++) aug[row2][c4] -= factor * aug[col][c4];
            }
        }
        var inv = [];
        for (var r2 = 0; r2 < dim; r2++) {
            inv[r2] = [];
            for (var c5 = 0; c5 < dim; c5++) inv[r2][c5] = aug[r2][dim + c5];
        }
        return inv;
    }

    // Build Vandermonde matrix
    function vandermonde(pts, degree) {
        var V = [];
        for (var r = 0; r < pts.length; r++) {
            V[r] = [];
            var xval = pts[r].x;
            var power = 1;
            for (var d = 0; d <= degree; d++) {
                V[r][d] = power;
                power *= xval;
            }
        }
        return V;
    }

    // Fit polynomial of given degree, return coefficients [beta0, beta1, ..., betaD]
    function fitPolynomial(pts, degree) {
        var V = vandermonde(pts, degree);
        var VT = matTranspose(V);
        var VTV = matMul(VT, V);
        var VTVinv = matInvert(VTV);
        if (!VTVinv) return null;

        var yVec = [];
        for (var r = 0; r < pts.length; r++) yVec[r] = [pts[r].y];
        var VTy = matMul(VT, yVec);
        var beta = matMul(VTVinv, VTy);

        var coefs = [];
        for (var c = 0; c < beta.length; c++) coefs.push(beta[c][0]);
        return coefs;
    }

    // Evaluate polynomial at x given coefficients
    function evalPoly(coefs, x) {
        var val = 0;
        var power = 1;
        for (var d = 0; d < coefs.length; d++) {
            val += coefs[d] * power;
            power *= x;
        }
        return val;
    }

    // Pre-compute fits for degrees 1 through 10
    var numCurvePoints = 200;
    var xMin = 0, xMax = 8;
    var fits = {};

    for (var deg = 1; deg <= 10; deg++) {
        var coefs = fitPolynomial(points, deg);
        if (!coefs) continue;

        // Generate smooth curve points
        var curvePoints = [];
        for (var ci = 0; ci <= numCurvePoints; ci++) {
            var cx = xMin + (ci / numCurvePoints) * (xMax - xMin);
            var cy = evalPoly(coefs, cx);
            curvePoints.push({
                x: Math.round(cx * 1000) / 1000,
                y: Math.round(cy * 1000) / 1000
            });
        }

        // Compute stats
        var sse = 0, sst = 0;
        for (var si = 0; si < n; si++) {
            var pred = evalPoly(coefs, points[si].x);
            sse += (points[si].y - pred) * (points[si].y - pred);
            sst += (points[si].y - meanY) * (points[si].y - meanY);
        }
        var r2 = sst > 0 ? 1 - sse / sst : 0;
        var rmse = Math.sqrt(sse / n);

        // Round coefficients for display
        var roundedCoefs = [];
        for (var rc = 0; rc < coefs.length; rc++) {
            roundedCoefs.push(Math.round(coefs[rc] * 10000) / 10000);
        }

        fits[deg] = {
            degree: deg,
            coefficients: roundedCoefs,
            curvePoints: curvePoints,
            rSquared: Math.round(r2 * 10000) / 10000,
            rmse: Math.round(rmse * 1000) / 1000,
            numParams: deg + 1
        };
    }

    // Default to degree 2 (good fit for the quadratic data)
    var defaultDeg = 2;
    var defaultFit = fits[defaultDeg];

    window.MLZoo = window.MLZoo || {};
    window.MLZoo.modelData = {
        config: {
            width: 800,
            height: 380,
            xDomain: [0, 8],
            yDomain: [-2, 30],
            accentColor: '#58a6ff',
            xLabel: 'Feature (x)',
            yLabel: 'Target (y)'
        },
        points: points,
        fits: fits,
        params: {
            degree: defaultDeg,
            coefficients: defaultFit.coefficients
        },
        stats: {
            n: n,
            rmse: defaultFit.rmse,
            rSquared: defaultFit.rSquared,
            trueFunction: 'y = 0.5x^2 - 2x + 3'
        },
        evalPoly: evalPoly,
        predict: function (x) {
            var coefs = this.fits[this.params.degree].coefficients;
            return evalPoly(coefs, x);
        }
    };
})();
