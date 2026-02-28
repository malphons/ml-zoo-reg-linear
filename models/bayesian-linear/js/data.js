/* ============================================================
   Bayesian Linear Regression — Data & Configuration
   Small dataset (10 points) with posterior mean, confidence bands,
   and posterior sample lines.
   ============================================================ */
(function () {
    'use strict';

    // Seeded PRNG
    var seed = 42;
    function pseudoRandom() {
        seed = (seed * 16807 + 0) % 2147483647;
        return (seed - 1) / 2147483646;
    }

    // Box-Muller transform for Gaussian samples
    function randNormal() {
        var u1 = pseudoRandom();
        var u2 = pseudoRandom();
        return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }

    // Generate data: y = 2.1x + 1.3 + noise, ONLY 10 points (small dataset)
    var trueSlope = 2.1;
    var trueIntercept = 1.3;
    var noiseStd = 2.0;
    var points = [];

    for (var i = 0; i < 10; i++) {
        var x = 0.5 + (i / 10) * 9;
        var noise = randNormal() * noiseStd;
        var y = trueSlope * x + trueIntercept + noise;
        points.push({ x: Math.round(x * 100) / 100, y: Math.round(y * 100) / 100 });
    }

    var n = points.length;

    /* ------------------------------------------------------------------
       Bayesian Linear Regression (conjugate Gaussian prior)

       Model:  y = X*beta + eps,  eps ~ N(0, sigma^2 * I)
       Prior:  beta ~ N(mu_0, Sigma_0)

       Posterior:  beta | X, y ~ N(mu_n, Sigma_n)
         Sigma_n = (Sigma_0^{-1} + (1/sigma^2) X^T X)^{-1}
         mu_n    = Sigma_n * (Sigma_0^{-1} mu_0 + (1/sigma^2) X^T y)

       For simplicity in 1D (intercept + slope):
         X = [1, x_i] for each point
         Use a vague prior: mu_0 = [0, 0], Sigma_0 = tau^2 * I (tau=10)
         sigma^2 estimated from OLS residuals
    ------------------------------------------------------------------ */

    // Build design matrix [1, x]
    var X = [];
    var yVec = [];
    for (var j = 0; j < n; j++) {
        X.push([1, points[j].x]);
        yVec.push(points[j].y);
    }

    // X^T X  (2x2 matrix)
    var XTX = [[0, 0], [0, 0]];
    for (var k = 0; k < n; k++) {
        XTX[0][0] += X[k][0] * X[k][0];
        XTX[0][1] += X[k][0] * X[k][1];
        XTX[1][0] += X[k][1] * X[k][0];
        XTX[1][1] += X[k][1] * X[k][1];
    }

    // X^T y  (2x1 vector)
    var XTy = [0, 0];
    for (var k2 = 0; k2 < n; k2++) {
        XTy[0] += X[k2][0] * yVec[k2];
        XTy[1] += X[k2][1] * yVec[k2];
    }

    // OLS estimate for sigma^2
    var detXTX = XTX[0][0] * XTX[1][1] - XTX[0][1] * XTX[1][0];
    var XTXinv = [
        [ XTX[1][1] / detXTX, -XTX[0][1] / detXTX],
        [-XTX[1][0] / detXTX,  XTX[0][0] / detXTX]
    ];
    var betaOLS = [
        XTXinv[0][0] * XTy[0] + XTXinv[0][1] * XTy[1],
        XTXinv[1][0] * XTy[0] + XTXinv[1][1] * XTy[1]
    ];
    var sse = 0;
    for (var k3 = 0; k3 < n; k3++) {
        var pred = betaOLS[0] + betaOLS[1] * points[k3].x;
        sse += (yVec[k3] - pred) * (yVec[k3] - pred);
    }
    var sigma2 = sse / (n - 2);

    // Prior: beta ~ N(mu_0, Sigma_0)
    var tau2 = 100; // vague prior
    var Sigma0inv = [[1 / tau2, 0], [0, 1 / tau2]];
    var mu0 = [0, 0];

    // Posterior covariance: Sigma_n = (Sigma_0^{-1} + (1/sigma^2) X^T X)^{-1}
    var precisionPost = [
        [Sigma0inv[0][0] + XTX[0][0] / sigma2, Sigma0inv[0][1] + XTX[0][1] / sigma2],
        [Sigma0inv[1][0] + XTX[1][0] / sigma2, Sigma0inv[1][1] + XTX[1][1] / sigma2]
    ];
    var detPost = precisionPost[0][0] * precisionPost[1][1] - precisionPost[0][1] * precisionPost[1][0];
    var SigmaPost = [
        [ precisionPost[1][1] / detPost, -precisionPost[0][1] / detPost],
        [-precisionPost[1][0] / detPost,  precisionPost[0][0] / detPost]
    ];

    // Posterior mean: mu_n = Sigma_n * (Sigma_0^{-1} mu_0 + (1/sigma^2) X^T y)
    var rhs = [
        Sigma0inv[0][0] * mu0[0] + Sigma0inv[0][1] * mu0[1] + XTy[0] / sigma2,
        Sigma0inv[1][0] * mu0[0] + Sigma0inv[1][1] * mu0[1] + XTy[1] / sigma2
    ];
    var muPost = [
        SigmaPost[0][0] * rhs[0] + SigmaPost[0][1] * rhs[1],
        SigmaPost[1][0] * rhs[0] + SigmaPost[1][1] * rhs[1]
    ];

    /* ------------------------------------------------------------------
       Predictive distribution:
       For new x*, the predictive distribution is:
         y* | x*, X, y ~ N(phi(x*)^T mu_n, sigma^2 + phi(x*)^T Sigma_n phi(x*))
       where phi(x*) = [1, x*]
    ------------------------------------------------------------------ */

    var numCurvePoints = 200;
    var xMin = 0, xMax = 10;

    // Compute mean line and confidence band
    var meanLine = [];
    var upperBand = [];
    var lowerBand = [];

    for (var ci = 0; ci <= numCurvePoints; ci++) {
        var cx = xMin + (ci / numCurvePoints) * (xMax - xMin);
        var phi = [1, cx];

        // Posterior predictive mean
        var predMean = muPost[0] * phi[0] + muPost[1] * phi[1];

        // Posterior predictive variance
        // var_pred = sigma^2 + phi^T Sigma_n phi
        var phiSigPhi = phi[0] * (SigmaPost[0][0] * phi[0] + SigmaPost[0][1] * phi[1]) +
                        phi[1] * (SigmaPost[1][0] * phi[0] + SigmaPost[1][1] * phi[1]);
        var predVar = sigma2 + phiSigPhi;
        var predStd = Math.sqrt(predVar);

        meanLine.push({ x: Math.round(cx * 100) / 100, y: Math.round(predMean * 100) / 100 });
        upperBand.push({ x: Math.round(cx * 100) / 100, y: Math.round((predMean + 2 * predStd) * 100) / 100 });
        lowerBand.push({ x: Math.round(cx * 100) / 100, y: Math.round((predMean - 2 * predStd) * 100) / 100 });
    }

    /* ------------------------------------------------------------------
       Posterior sample lines:
       Draw samples from the posterior beta ~ N(mu_n, Sigma_n)
       Using Cholesky decomposition of Sigma_n
    ------------------------------------------------------------------ */

    // Cholesky of 2x2 positive definite matrix
    var L00 = Math.sqrt(SigmaPost[0][0]);
    var L10 = SigmaPost[1][0] / L00;
    var L11 = Math.sqrt(SigmaPost[1][1] - L10 * L10);

    var numSamples = 10;
    var posteriorSamples = [];

    for (var si = 0; si < numSamples; si++) {
        var z0 = randNormal();
        var z1 = randNormal();

        var sampleBeta0 = muPost[0] + L00 * z0;
        var sampleBeta1 = muPost[1] + L10 * z0 + L11 * z1;

        var sampleLine = [];
        for (var pi = 0; pi <= numCurvePoints; pi++) {
            var sx = xMin + (pi / numCurvePoints) * (xMax - xMin);
            var sy = sampleBeta0 + sampleBeta1 * sx;
            sampleLine.push({
                x: Math.round(sx * 100) / 100,
                y: Math.round(sy * 100) / 100
            });
        }
        posteriorSamples.push(sampleLine);
    }

    // Stats
    var sst = 0;
    var meanYVal = 0;
    for (var mi = 0; mi < n; mi++) meanYVal += yVec[mi];
    meanYVal /= n;
    var sseFinal = 0;
    for (var fi = 0; fi < n; fi++) {
        var fPred = muPost[0] + muPost[1] * points[fi].x;
        sseFinal += (yVec[fi] - fPred) * (yVec[fi] - fPred);
        sst += (yVec[fi] - meanYVal) * (yVec[fi] - meanYVal);
    }
    var r2 = sst > 0 ? 1 - sseFinal / sst : 0;
    var rmse = Math.sqrt(sseFinal / n);

    window.MLZoo = window.MLZoo || {};
    window.MLZoo.modelData = {
        config: {
            width: 800,
            height: 380,
            xDomain: [0, 10],
            yDomain: [0, 24],
            accentColor: '#58a6ff',
            xLabel: 'Feature (x)',
            yLabel: 'Target (y)'
        },
        points: points,
        params: {
            interceptMean: Math.round(muPost[0] * 1000) / 1000,
            slopeMean: Math.round(muPost[1] * 1000) / 1000,
            interceptStd: Math.round(Math.sqrt(SigmaPost[0][0]) * 1000) / 1000,
            slopeStd: Math.round(Math.sqrt(SigmaPost[1][1]) * 1000) / 1000,
            sigma: Math.round(Math.sqrt(sigma2) * 1000) / 1000
        },
        stats: {
            n: n,
            rmse: Math.round(rmse * 1000) / 1000,
            rSquared: Math.round(r2 * 1000) / 1000,
            trueSlope: trueSlope,
            trueIntercept: trueIntercept
        },
        meanLine: meanLine,
        upperBand: upperBand,
        lowerBand: lowerBand,
        posteriorSamples: posteriorSamples,
        predict: function (x) {
            return this.params.slopeMean * x + this.params.interceptMean;
        }
    };
})();
