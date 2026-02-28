/* ============================================================
   Ridge Regression — Data & Configuration
   ============================================================ */
(function () {
    'use strict';

    // Seeded pseudo-random (same seed=42 as OLS for identical base data)
    var seed = 42;
    function pseudoRandom() {
        seed = (seed * 16807 + 0) % 2147483647;
        return (seed - 1) / 2147483646;
    }

    var trueSlope = 2.1;
    var trueIntercept = 1.3;
    var points = [];

    for (var i = 0; i < 25; i++) {
        var x = 0.5 + (i / 25) * 9;
        var noise = (pseudoRandom() - 0.5) * 4;
        var y = trueSlope * x + trueIntercept + noise;
        points.push({ x: Math.round(x * 100) / 100, y: Math.round(y * 100) / 100 });
    }

    // Precompute sufficient statistics
    var n = points.length;
    var sumX = 0, sumY = 0, sumXY = 0, sumXX = 0;
    for (var j = 0; j < n; j++) {
        sumX  += points[j].x;
        sumY  += points[j].y;
        sumXY += points[j].x * points[j].y;
        sumXX += points[j].x * points[j].x;
    }
    var xbar = sumX / n;
    var ybar = sumY / n;

    // Total sum of squares (for R^2)
    var tss = 0;
    for (var k = 0; k < n; k++) {
        tss += Math.pow(points[k].y - ybar, 2);
    }

    // OLS coefficients (for comparison overlay)
    var olsSlope = (sumXY - n * xbar * ybar) / (sumXX - n * xbar * xbar);
    var olsIntercept = ybar - olsSlope * xbar;

    /* -----------------------------------------------------------
       Ridge coefficient computation (simple 1-D)
       For centred data:  beta_ridge = sum(xi*yi - n*xbar*ybar) / (sum(xi^2) - n*xbar^2 + lambda)
       Intercept is recomputed as: alpha = ybar - beta * xbar
       ----------------------------------------------------------- */
    function computeRidge(lambda) {
        var numerator   = sumXY - n * xbar * ybar;
        var denominator = sumXX - n * xbar * xbar + lambda;
        var slope     = numerator / denominator;
        var intercept = ybar - slope * xbar;

        // Compute SSE and R^2
        var sse = 0;
        for (var m = 0; m < n; m++) {
            var resid = points[m].y - (slope * points[m].x + intercept);
            sse += resid * resid;
        }
        var rmse = Math.sqrt(sse / n);
        var rSquared = 1 - sse / tss;

        return {
            slope:     Math.round(slope * 1000) / 1000,
            intercept: Math.round(intercept * 1000) / 1000,
            rmse:      Math.round(rmse * 1000) / 1000,
            rSquared:  Math.round(rSquared * 1000) / 1000
        };
    }

    // Default lambda
    var defaultLambda = 1.0;
    var ridgeResult = computeRidge(defaultLambda);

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
            slope:     ridgeResult.slope,
            intercept: ridgeResult.intercept,
            lambda:    defaultLambda
        },
        ols: {
            slope:     Math.round(olsSlope * 1000) / 1000,
            intercept: Math.round(olsIntercept * 1000) / 1000
        },
        stats: {
            n:              n,
            rmse:           ridgeResult.rmse,
            rSquared:       ridgeResult.rSquared,
            trueSlope:      trueSlope,
            trueIntercept:  trueIntercept
        },
        computeRidge: computeRidge,
        predict: function (x) {
            return this.params.slope * x + this.params.intercept;
        }
    };
})();
