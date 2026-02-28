/* ============================================================
   Elastic Net — Data & Configuration
   Combines L1 and L2 penalties (interpolation between Ridge and Lasso)
   ============================================================ */
(function () {
    'use strict';

    // Seeded PRNG
    var seed = 42;
    function pseudoRandom() {
        seed = (seed * 16807 + 0) % 2147483647;
        return (seed - 1) / 2147483646;
    }

    // Generate data: y = 2.1x + 1.3 + noise, 25 points
    var trueSlope = 2.1;
    var trueIntercept = 1.3;
    var points = [];

    for (var i = 0; i < 25; i++) {
        var x = 0.5 + (i / 25) * 9;
        var noise = (pseudoRandom() - 0.5) * 4;
        var y = trueSlope * x + trueIntercept + noise;
        points.push({ x: Math.round(x * 100) / 100, y: Math.round(y * 100) / 100 });
    }

    // OLS closed-form (for reference / lambda=0)
    var n = points.length;
    var sumX = 0, sumY = 0, sumXY = 0, sumXX = 0;
    for (var j = 0; j < n; j++) {
        sumX += points[j].x;
        sumY += points[j].y;
        sumXY += points[j].x * points[j].y;
        sumXX += points[j].x * points[j].x;
    }
    var meanX = sumX / n;
    var meanY = sumY / n;

    /* ------------------------------------------------------------------
       Elastic Net 1D closed-form:
       For a single feature, the Elastic Net objective is:
         L(b0, b1) = sum_i (y_i - b0 - b1*x_i)^2 + lambda * (alpha*|b1| + (1-alpha)*b1^2)

       We centre x and y to remove the intercept from regularization:
         x_c = x - mean(x),  y_c = y - mean(y)
       Then solve for b1 using the soft-thresholding operator:
         z = sum(x_c * y_c) / n
         b1 = S(z, lambda*alpha/2) / (sum(x_c^2)/n + lambda*(1-alpha))
       where S(z, gamma) = sign(z)*max(|z| - gamma, 0)

       Intercept: b0 = mean(y) - b1*mean(x)
    ------------------------------------------------------------------ */

    // Pre-compute centred quantities
    var xc = [], yc = [];
    var sumXcYc = 0, sumXc2 = 0;
    for (var k = 0; k < n; k++) {
        xc[k] = points[k].x - meanX;
        yc[k] = points[k].y - meanY;
        sumXcYc += xc[k] * yc[k];
        sumXc2  += xc[k] * xc[k];
    }
    var z = sumXcYc / n;
    var varX = sumXc2 / n;

    // Soft-thresholding
    function softThreshold(val, gamma) {
        if (val > gamma) return val - gamma;
        if (val < -gamma) return val + gamma;
        return 0;
    }

    /**
     * Compute Elastic Net fit for given lambda and alpha.
     * lambda: regularization strength (0 to 100)
     * alpha: L1 ratio (0 = pure Ridge, 1 = pure Lasso)
     * Returns { slope, intercept, rSquared, rmse }
     */
    function computeFit(lambda, alpha) {
        var gamma = lambda * alpha / 2;
        var denom = varX + lambda * (1 - alpha);

        var b1 = 0;
        if (denom > 0) {
            b1 = softThreshold(z, gamma) / denom;
        }
        var b0 = meanY - b1 * meanX;

        // Stats
        var sse = 0, sst = 0;
        for (var m = 0; m < n; m++) {
            var pred = b1 * points[m].x + b0;
            sse += (points[m].y - pred) * (points[m].y - pred);
            sst += (points[m].y - meanY) * (points[m].y - meanY);
        }
        var r2 = sst > 0 ? 1 - sse / sst : 0;

        return {
            slope: Math.round(b1 * 1000) / 1000,
            intercept: Math.round(b0 * 1000) / 1000,
            rSquared: Math.round(r2 * 1000) / 1000,
            rmse: Math.round(Math.sqrt(sse / n) * 1000) / 1000
        };
    }

    // Pre-compute a grid of fits for fast slider response
    var lambdaSteps = [0, 0.5, 1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 75, 100];
    var alphaSteps  = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
    var precomputed = {};
    for (var li = 0; li < lambdaSteps.length; li++) {
        for (var ai = 0; ai < alphaSteps.length; ai++) {
            var key = lambdaSteps[li] + '_' + alphaSteps[ai];
            precomputed[key] = computeFit(lambdaSteps[li], alphaSteps[ai]);
        }
    }

    // Default fit at lambda=1, alpha=0.5
    var defaultFit = computeFit(1, 0.5);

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
            slope: defaultFit.slope,
            intercept: defaultFit.intercept,
            lambda: 1,
            alpha: 0.5
        },
        stats: {
            n: n,
            rmse: defaultFit.rmse,
            rSquared: defaultFit.rSquared,
            trueSlope: trueSlope,
            trueIntercept: trueIntercept
        },
        precomputed: precomputed,
        computeFit: computeFit,
        predict: function (x) {
            return this.params.slope * x + this.params.intercept;
        }
    };
})();
