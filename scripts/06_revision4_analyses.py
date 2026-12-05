#!/usr/bin/env python3
"""
06_revision4_analyses.py
========================
Every number added or changed in the fourth revision, computed from
data/extracted_signals.csv (and, for the NLP benchmark, from
data/nlp_baseline_predictions.csv):

  1. Engagement-rating association within negative reviews (Section 3.6).
  2. Headline results under the primary S+B specification (Sections 4.3, 4.7):
     application means and CIs, group means, Cohen's d and Cliff's delta with
     bootstrap CIs, ceiling shares, review- and application-level validity,
     ANOVA / Kruskal-Wallis, mean AQI by star, country means.
  3. Sensitivity battery with S+B as baseline (Table 7).
  4. Temporal decomposition and within-application change under S+B
     (Tables 10-11), via 05_revision3_analyses.py with the S+B weights.
  5. Application and year fixed effects, SE clustered by application, t(5)
     confidence intervals and wild cluster restricted bootstrap p-values (Webb
     six-point weights) for Tables 12, 13, 17 and 18.
  6. Reliability-cluster share with the non-conforming 'reliability' labels.
  7. NLP benchmark on all reviews (Tables 21-23) and the index recomputed with
     mBERT sentiment labels.

    python scripts/06_revision4_analyses.py                 # everything
    python scripts/06_revision4_analyses.py --boot 0        # skip the bootstrap (fast)
    python scripts/06_revision4_analyses.py --raw DIR       # + exact-text-duplicate row

The wild cluster bootstrap uses numpy default_rng(42) and 1,999 replications;
with all 28 bootstrapped coefficients it takes roughly 30 minutes.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import aqi_core  # noqa: E402
from aqi_core import (load, build_components, aqi, cohens_d, cliffs_delta, kendall,  # noqa: E402
                      partition_preserved, parse_list, normalise_label, DECLARED_BARRIERS,
                      RELIABILITY_BARRIERS, HIGHER, LOWER, APP_ORDER, APP_LABEL)

SB = (0.5, 0.0, 0.2)
SIB = (0.5, 0.3, 0.2)
DRIVERS = ["ease of use", "reliability", "transaction speed", "low fees", "access without bank",
           "merchant payments", "24h availability", "wide agent network", "local language"]
GROUPINGS = [
    ("Narrow (stability only)", ["app crashes"]),
    ("Reliability cluster", ["app crashes", "failed transactions"]),
    ("Broad", ["app crashes", "failed transactions", "slow loading"]),
    ("Broadest", ["app crashes", "failed transactions", "slow loading", "network connectivity"]),
    ("Transaction failure only", ["failed transactions"]),
    ("Service quality (comparison)", ["poor customer service", "kyc verification", "high fees"]),
    ("Feature gap (comparison)", ["limited features"]),
]
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def r(x, d=3):
    return round(float(x), d)


# ------------------------------------------------------------------ inference helpers
def _cluster_t(X, XtXi, y, j, g, ng):
    b = XtXi @ (X.T @ y)
    u = y - X @ b
    S = np.zeros((ng, X.shape[1]))
    np.add.at(S, g, X * u[:, None])
    n, k = X.shape
    V = (ng / (ng - 1)) * ((n - 1) / (n - k)) * XtXi @ (S.T @ S) @ XtXi
    return b[j] / np.sqrt(V[j, j])


def wild_cluster_p(y, X, col, g, B, rng):
    """Wild cluster restricted bootstrap p-value for H0: beta_col = 0 (Webb weights)."""
    Xa = np.asarray(X.values, float); j = list(X.columns).index(col); ng = g.max() + 1
    XtXi = np.linalg.pinv(Xa.T @ Xa)
    t0 = _cluster_t(Xa, XtXi, y, j, g, ng)
    Xr = np.delete(Xa, j, 1)
    fit = Xr @ np.linalg.lstsq(Xr, y, rcond=None)[0]; u = y - fit
    hits = sum(abs(_cluster_t(Xa, XtXi, fit + u * rng.choice(WEBB, ng)[g], j, g, ng)) >= abs(t0)
               for _ in range(B))
    return (1 + hits) / (B + 1)


def pooled_and_fe(y, X, keys, FE, g, B, rng):
    m0 = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HC1")
    Xf = sm.add_constant(X.join(FE))
    mf = sm.OLS(y, Xf).fit(cov_type="cluster", cov_kwds={"groups": g}, use_t=True)
    out = dict(R2_pooled=r(m0.rsquared), R2_fe=r(mf.rsquared), coef={})
    for k in keys:
        ci = mf.conf_int().loc[k]
        out["coef"][k] = dict(pooled=r(m0.params[k]), pooled_p=float(m0.pvalues[k]),
                              fe=r(mf.params[k]), fe_ci=[r(ci[0]), r(ci[1])],
                              wcb_p=(r(wild_cluster_p(np.asarray(y, float), Xf, k, g, B, rng))
                                     if B else None))
    return out


def main(a):
    R = {}
    df = load(a.data)
    s, i, b = build_components(df)
    df["S"], df["I"], df["B"] = s, i, b
    df["AQI"] = aqi(s, i, b, SB)          # primary
    df["SIB"] = aqi(s, i, b, SIB)         # declared alternative
    y = df["rating"].astype(float)
    g = df["app"].astype("category").cat.codes.values
    FE = (pd.get_dummies(df[["app"]].astype(str), drop_first=True)
          .join(pd.get_dummies(df["year"].astype(str), prefix="y", drop_first=True)).astype(float))
    rng = np.random.default_rng(42)

    # 1 ----------------------------------------------------------- engagement in negatives
    neg = df[df["sentiment"] == "negative"]
    mfe = sm.OLS(neg["rating"].astype(float), sm.add_constant(
        neg[["I", "B"]].join(pd.get_dummies(neg["app"], drop_first=True).astype(float)))).fit()
    R["neg_engagement"] = dict(n=int(len(neg)), share_I=r(100 * neg["I"].mean(), 1),
                               rating_I1=r(neg[neg["I"] == 1]["rating"].mean(), 2),
                               rating_I0=r(neg[neg["I"] == 0]["rating"].mean(), 2),
                               r=r(neg["I"].corr(neg["rating"]), 3),
                               p=float(stats.pearsonr(neg["I"], neg["rating"])[1]),
                               b_I_app_fe=r(mfe.params["I"], 3))
    print("1. negatives:", R["neg_engagement"])

    # 2 ----------------------------------------------------------- headline S+B results
    hi = df[df["app"].isin(HIGHER)]["AQI"].values; lo = df[df["app"].isin(LOWER)]["AQI"].values
    bd, bc = [], []
    rb = np.random.default_rng(42)
    for _ in range(2000):
        xa = rb.choice(hi, len(hi)); xb = rb.choice(lo, len(lo))
        bd.append(cohens_d(xa, xb)); bc.append(cliffs_delta(xa, xb))
    app = df.groupby("app").agg(m=("AQI", "mean"), sd=("AQI", "std"), n=("AQI", "size"),
                                rating=("rating", "mean"),
                                pos=("sentiment", lambda x: (x == "positive").mean()),
                                neg=("sentiment", lambda x: (x == "negative").mean()))
    rr = df["AQI"].corr(df["rating"]); z = np.arctanh(rr); se = 1 / np.sqrt(len(df) - 3)
    groups = [x["AQI"].values for _, x in df.groupby("rating")]
    F, _ = stats.f_oneway(*groups); H, _ = stats.kruskal(*groups); gm = df["AQI"].mean()
    R["headline"] = dict(
        app_means={APP_LABEL[k]: [r(app.loc[k, "m"]), r(app.loc[k, "m"] - 1.96 * app.loc[k, "sd"] / np.sqrt(app.loc[k, "n"])),
                                  r(app.loc[k, "m"] + 1.96 * app.loc[k, "sd"] / np.sqrt(app.loc[k, "n"]))] for k in APP_ORDER},
        app_means_SIB={APP_LABEL[k]: r(v) for k, v in df.groupby("app")["SIB"].mean().reindex(APP_ORDER).items()},
        medians={APP_LABEL[k]: r(v, 2) for k, v in df.groupby("app")["AQI"].median().reindex(APP_ORDER).items()},
        at_max={APP_LABEL[k]: r(100 * v, 1) for k, v in df.groupby("app")["AQI"].apply(lambda x: (x == 1.0).mean()).reindex(APP_ORDER).items()},
        at_max_all=r(100 * (df["AQI"] == 1.0).mean(), 1), at_max_SIB=r(100 * (df["SIB"] == 1.0).mean(), 1),
        at_max_higher=r(100 * (hi == 1.0).mean(), 1), at_max_lower=r(100 * (lo == 1.0).mean(), 1),
        distinct=int(df["AQI"].nunique()),
        group_means=[r(hi.mean()), r(lo.mean())],
        cohens_d=[r(cohens_d(hi, lo), 2), r(np.percentile(bd, 2.5), 2), r(np.percentile(bd, 97.5), 2)],
        cliffs_delta=[r(cliffs_delta(hi, lo), 2), r(np.percentile(bc, 2.5), 2), r(np.percentile(bc, 97.5), 2)],
        r_review=[r(rr), r(np.tanh(z - 1.96 * se)), r(np.tanh(z + 1.96 * se))],
        rho_review=r(df["AQI"].corr(df["rating"], method="spearman")),
        anova_F=round(float(F)), eta2=r(sum(len(x) * (x.mean() - gm) ** 2 for x in groups) / ((df["AQI"] - gm) ** 2).sum()),
        kw_H=round(float(H)), eps2=r(H / ((len(df) ** 2 - 1) / (len(df) + 1))),
        by_star={int(k): r(v) for k, v in df.groupby("rating")["AQI"].mean().items()},
        app_r={c: r(app["m"].corr(app[c])) for c in ["rating", "pos", "neg"]},
        country={k: r(v) for k, v in df.groupby("country")["AQI"].mean().items()},
    )
    print("2. headline:", json.dumps(R["headline"]))

    # 3 ----------------------------------------------------------- sensitivity, S+B baseline
    base = df.groupby("app")["AQI"].mean(); rows = {}

    def add(label, score, sub=None):
        d = df if sub is None else sub
        m = score.groupby(d["app"]).mean()
        rows[label] = dict(tau=r(kendall(base, m)), r=r(score.corr(d["rating"])),
                           partition=partition_preserved(m), max_mean_diff=r((m - base.reindex(m.index)).abs().max()))
    add("engagement added (S+I+B)", df["SIB"])
    s2, i2, b2 = build_components(df, neutral=0.5); add("neutral 0.50", aqi(s2, i2, b2, SB))
    for mode in ["binary", "reciprocal", "reliability_x2"]:
        s3, i3, b3 = build_components(df, barrier_mode=mode); add("penalty " + mode, aqi(s3, i3, b3, SB))
    w = sm.OLS(y, sm.add_constant(df[["S", "B"]])).fit().params[["S", "B"]]; w = w / w.sum()
    add(f"empirical weights ({w['S']:.3f}/{w['B']:.3f})", aqi(s, i, b, (w["S"], 0, w["B"])))
    add("equal weights (.5/.5)", aqi(s, i, b, (0.5, 0, 0.5)))
    add("barrier-heavy (.4/.6)", aqi(s, i, b, (0.4, 0, 0.6)))
    sub = df[df["year"] >= 2021]; add("2021-2024", sub["AQI"], sub)
    s5, i5, b5 = build_components(df, labels="all"); add("all extracted labels", aqi(s5, i5, b5, SB))
    if a.raw:
        spec = importlib.util.spec_from_file_location("cr", HERE / "compute_results.py")
        cr = importlib.util.module_from_spec(spec); spec.loader.exec_module(cr)
        keep = ~cr.exact_text_duplicate_flags(df, a.raw)["drop"].values
        sub = df[keep]; add("exact-text duplicates removed", sub["AQI"], sub)
    R["sensitivity_SB"] = rows
    for k, v in rows.items():
        print(f"3. {k:34s} {v}")

    # 4 ----------------------------------------------------------- temporal under S+B
    spec = importlib.util.spec_from_file_location("m05", HERE / "05_revision3_analyses.py")
    m05 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m05)
    orig = aqi_core.aqi
    m05.aqi = lambda s_, i_, b_, weights=SB: orig(s_, i_, b_, weights)
    print("4. Tables 10-11, drivers and d/delta under the primary S+B specification:")
    m05.main(a.data, None)

    # 5 ----------------------------------------------------------- fixed effects (Tables 12, 13, 17, 18)
    B = a.boot
    BL = sorted(DECLARED_BARRIERS)
    XB = pd.DataFrame({k: df["_barriers"].map(lambda l, k=k: 1.0 if k in l else 0.0) for k in BL}, index=df.index)
    R["table17"] = {name: pooled_and_fe(y, df[cols], cols, FE, g, B if name in ("S+B", "S+I+B") else 0, rng)
                    for name, cols in [("S", ["S"]), ("S+I", ["S", "I"]), ("S+B", ["S", "B"]), ("S+I+B", ["S", "I", "B"])]}
    R["table18"] = pooled_and_fe(y, XB.assign(S=df["S"]), BL, FE, g, B, rng)
    R["table12"] = {}
    for name, members in GROUPINGS:
        cl = df["_barriers"].map(lambda l, ms=members: any(x in l for x in ms)).astype(float)
        X = pd.DataFrame({"cluster": cl}, index=df.index)
        for k in BL:
            if k not in members:
                X[k] = XB[k]
        X["S"] = df["S"]
        R["table12"][name] = dict(share=r(100 * cl.mean(), 2), **pooled_and_fe(y, X, ["cluster"], FE, g, B, rng))
    drv = df["adoption_drivers"].map(parse_list).map(
        lambda l: {normalise_label(x) for x in l if normalise_label(x) in DRIVERS})
    XD = pd.DataFrame({k: drv.map(lambda st, k=k: 1.0 if k in st else 0.0) for k in DRIVERS}, index=df.index)
    R["table13"] = pooled_and_fe(df["AQI"], XD, DRIVERS, FE, g, B, rng)
    print("5. fixed effects:", json.dumps({k: R[k] for k in ["table17", "table18", "table12", "table13"]}))

    # 6 ----------------------------------------------------------- reliability labels
    rel = df["_barriers_raw"].map(lambda l: any(normalise_label(x) == "reliability" for x in l))
    cl = df["_barriers"].map(lambda l: any(x in l for x in RELIABILITY_BARRIERS))
    R["reliability_labels"] = dict(reviews=int(rel.sum()), already_in_cluster=int((rel & cl).sum()),
                                   share_declared=r(100 * cl.mean(), 2), share_with_labels=r(100 * (cl | rel).mean(), 2),
                                   n_with_labels=int((cl | rel).sum()))
    print("6. reliability labels:", R["reliability_labels"])

    # 7 ----------------------------------------------------------- NLP benchmark
    if Path(a.predictions).exists():
        p = pd.read_csv(a.predictions)
        d = df.merge(p, on="review_id")
        d["truth"] = np.where(d["rating"] <= 2, "negative", np.where(d["rating"] == 3, "neutral", "positive"))
        d["gem"] = d["sentiment"].replace({"mixed": "neutral"})
        lang = "lang_corrected" if "lang_corrected" in d.columns else "lang"
        bench = {}
        for name, sub in [("A_all_mixed_to_neutral", d), ("B_three_star_excluded", d[d["rating"] != 3]),
                          ("previous_gemini_mixed_excluded", d[d["sentiment"] != "mixed"])]:
            bench[name] = dict(n=int(len(sub)), overall={
                m: dict(acc=r(accuracy_score(sub.truth, sub[c])), f1=r(f1_score(sub.truth, sub[c], average="weighted")),
                        kappa=r(cohen_kappa_score(sub.truth, sub[c])))
                for m, c in [("VADER", "vader"), ("mBERT", "mbert"), ("Gemini", "gem")]},
                by_language={k: dict(n=int(len(x)), **{m: r(accuracy_score(x.truth, x[c])) for m, c in
                                                      [("VADER", "vader"), ("mBERT", "mbert"), ("Gemini", "gem")]})
                             for k, x in sub.groupby(lang)},
                by_app={APP_LABEL[k]: dict(n=int(len(x)), **{m: r(accuracy_score(x.truth, x[c])) for m, c in
                                                             [("VADER", "vader"), ("mBERT", "mbert"), ("Gemini", "gem")]})
                        for k, x in sub.groupby("app")})
        bench["A_macro_f1"] = {m: r(f1_score(d.truth, d[c], average="macro")) for m, c in [("mBERT", "mbert"), ("Gemini", "gem")]}
        bench["mixed_reviews_4_5_stars"] = int(((d["sentiment"] == "mixed") & (d["rating"] >= 4)).sum())
        sm_ = d["mbert"].map({"positive": 1.0, "neutral": 0.3, "negative": 0.0})
        s6, i6, b6 = build_components(d)
        alt = aqi(sm_, i6, b6, SB).groupby(d["app"]).mean()
        bench["index_with_mbert_sentiment"] = dict(tau=r(kendall(base, alt)), partition=partition_preserved(alt))
        R["benchmark"] = bench
        print("7. benchmark:", json.dumps(bench))

    if a.out:
        Path(a.out).write_text(json.dumps(R, indent=1, default=str))
        print("written", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/extracted_signals.csv")
    ap.add_argument("--predictions", default="data/nlp_baseline_predictions.csv")
    ap.add_argument("--raw", default=None)
    ap.add_argument("--boot", type=int, default=1999)
    ap.add_argument("--out", default="results_r4.json")
    main(ap.parse_args())
