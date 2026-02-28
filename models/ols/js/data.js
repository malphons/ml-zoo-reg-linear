/* ============================================================
   OLS — Ordinary Least Squares Data & Configuration
   ============================================================ */
(function () {
    'use strict';

    // Generate sample data: y = 2.1x + 1.3 + noise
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

    // OLS closed-form solution
    var n = points.length;
    var sumX = 0, sumY = 0, sumXY = 0, sumXX = 0;
    for (var j = 0; j < n; j++) {
        sumX += points[j].x;
        sumY += points[j].y;
        sumXY += points[j].x * points[j].y;
        sumXX += points[j].x * points[j].x;
    }
    var betaHat = (n * sumXY - sumX * sumY) / (n * sumXX - sumX * sumX);
    var alphaHat = (sumY - betaHat * sumX) / n;

    // Residuals
    var sse = 0;
    for (var k = 0; k < n; k++) {
        var resid = points[k].y - (betaHat * points[k].x + alphaHat);
        sse += resid * resid;
    }
    var rmse = Math.sqrt(sse / n);
    var rSquared = 1 - sse / points.reduce(function (s, p) {
        return s + Math.pow(p.y - sumY / n, 2);
    }, 0);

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
            slope: Math.round(betaHat * 1000) / 1000,
            intercept: Math.round(alphaHat * 1000) / 1000
        },
        stats: {
            n: n,
            rmse: Math.round(rmse * 1000) / 1000,
            rSquared: Math.round(rSquared * 1000) / 1000,
            trueSlope: trueSlope,
            trueIntercept: trueIntercept
        },
        predict: function (x) {
            return this.params.slope * x + this.params.intercept;
        }
    };
})();
