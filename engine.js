/* Prediction engine. Pure functions; identical arithmetic to analysis.py (checked by parity_test.js). */
(function (root) {
  'use strict';
  var DRAFT = { T10: 1, LATE1: 2, EARLY2: 3, LATE2: 4, THIRD: 5, FOURTH: 6, FIFTH: 7, SIXTH: 8, SEVENTH: 9, UD: 10 };
  function sum(a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i]; return s; }

  /* Feature row for contract year k (1-based). sc = scenario object. */
  function features(sc, k) {
    var tot = sum(sc.cap), cap = sc.cap[k - 1], dead = sc.dead[k - 1];
    return {
      age: sc.age, exp: sc.exp, draft_ord: DRAFT[sc.draft],
      av_prior: sc.av_prior, av_lt: sc.av_lt, app_prior: sc.app_prior, app_lt: sc.app_lt,
      gs_prior: sc.gs_prior, gs_lt: sc.gs_lt, new_tm: sc.new_tm, new_hc: sc.new_hc, prior_pct: sc.prior_pct,
      late_sign: Math.log1p(Math.max(0, sc.from_start)),
      yrs: sc.yrs, aav_pct: 100 * tot / sc.yrs / sc.sal_cap,
      bonus_share: sc.bonus / tot, gtd_share: Math.min(1, sc.dead[0] / tot),
      cap_k: 100 * cap / sc.sal_cap, dead_k: 100 * dead / sc.sal_cap,
      dead_ratio_k: Math.min(3, dead / cap),
      k: k, yrs_left: sc.yrs - k, save_k: 100 * (cap - dead) / sc.sal_cap
    };
  }
  function linVector(model, sc, k) {
    var f = features(sc, k), names = model.logit.names, x = new Array(names.length);
    for (var i = 0; i < names.length; i++) {
      var n = names[i];
      if (n === 'intercept') x[i] = 1;
      else if (n.charAt(0) === 'k' && n.length === 2) x[i] = (k === +n.charAt(1)) ? 1 : 0;
      else if (n.indexOf('pos_') === 0) x[i] = (sc.grp === n.slice(4)) ? 1 : 0;
      else x[i] = f[n];
    }
    return x;
  }
  function dot(a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
  function expit(z) { return 1 / (1 + Math.exp(-z)); }
  function hazardLogit(model, sc, k, coef) { return expit(dot(linVector(model, sc, k), coef || model.logit.coef)); }
  function hazardGbm(model, sc, k) {
    var f = features(sc, k), g = model.gbm, x = g.features.map(function (n) {
      return Math.fround(n.indexOf('pos_') === 0 ? (sc.grp === n.slice(4) ? 1 : 0) : f[n]);   // sklearn trees compare float32
    });
    var raw = g.init;
    for (var t = 0; t < g.trees.length; t++) {
      var tr = g.trees[t], node = 0;
      while (tr.l[node] !== -1) node = (x[tr.f[node]] <= tr.t[node]) ? tr.l[node] : tr.r[node];
      raw += g.lr * tr.v[node];
    }
    return expit(raw);
  }
  function quantile(sorted, q) {            // linear interpolation, same as numpy default
    var p = (sorted.length - 1) * q, lo = Math.floor(p), hi = Math.ceil(p);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (p - lo);
  }
  /* Money received if the contract ends before year j is paid: cap hits already charged + dead money in year j. */
  function expectedValue(sc, h) {
    var n = h.length, S = 1, ev = 0, paid = 0;
    for (var j = 0; j < n; j++) { ev += S * h[j] * (paid + sc.dead[j]); S *= 1 - h[j]; paid += sc.cap[j]; }
    return ev + S * paid;
  }
  function lifeHazard(model, yrs, k) {
    for (var i = 0; i < model.life.length; i++) { var r = model.life[i]; if (r.yrs === yrs && r.k === k) return { h: r.events / r.n, n: r.n, events: r.events }; }
    return null;
  }
  /* Full prediction for a scenario (contract years 1..min(yrs, kmax)). */
  function predict(model, sc) {
    var n = Math.min(sc.yrs, model.meta.kmax), out = { years: [], n: n }, hL = [], hG = [], k;
    for (k = 1; k <= n; k++) { hL.push(hazardLogit(model, sc, k)); hG.push(hazardGbm(model, sc, k)); }
    var B = model.logit.boot, bootS = [], bootEV = [], b;
    for (k = 0; k < n; k++) bootS.push([]);
    var X = []; for (k = 1; k <= n; k++) X.push(linVector(model, sc, k));
    for (b = 0; b < B.length; b++) {
      var S = 1, hb = [];
      for (k = 0; k < n; k++) { var h = expit(dot(X[k], B[b])); hb.push(h); S *= 1 - h; bootS[k].push(S); }
      bootEV.push(expectedValue(sc, hb));
    }
    var SL = 1, SG = 1, SB = 1;
    for (k = 0; k < n; k++) {
      SL *= 1 - hL[k]; SG *= 1 - hG[k];
      var lf = lifeHazard(model, sc.yrs, k + 1); if (lf) SB *= 1 - lf.h;
      var srt = bootS[k].slice().sort(function (a, c) { return a - c; });
      out.years.push({ k: k + 1, hLogit: hL[k], hGbm: hG[k], sLogit: SL, sGbm: SG, lo: quantile(srt, 0.05), hi: quantile(srt, 0.95),
        sBase: lf ? SB : null, base: lf, feat: features(sc, k + 1) });
    }
    var evs = bootEV.slice().sort(function (a, c) { return a - c; });
    out.total = sum(sc.cap.slice(0, n));
    out.evLogit = expectedValue(sc, hL); out.evGbm = expectedValue(sc, hG);
    out.evLo = quantile(evs, 0.05); out.evHi = quantile(evs, 0.95);
    return out;
  }
  /* Log-odds contribution of each input to the release hazard in year k, relative to the data average. */
  function drivers(model, sc, k) {
    var x = linVector(model, sc, k), names = model.logit.names, c = model.logit.coef, res = [], pos = 0;
    for (var i = 0; i < names.length; i++) {
      var n = names[i];
      if (model.ranges[n]) res.push({ name: n, value: c[i] * (x[i] - model.ranges[n].mean) });
      else if (n.indexOf('pos_') === 0) pos += c[i] * x[i];
    }
    res.push({ name: 'position', value: pos });
    return res;
  }
  var api = { features: features, hazardLogit: hazardLogit, hazardGbm: hazardGbm, predict: predict, expectedValue: expectedValue, drivers: drivers, lifeHazard: lifeHazard, DRAFT: DRAFT };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Engine = api;
})(typeof self !== 'undefined' ? self : this);
