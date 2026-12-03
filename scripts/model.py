import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import sys; sys.path.insert(0, os.path.dirname(__file__))
from features import load

d = load(os.environ.get("TURF_CSV", "data/historique_pmu.csv"))
d = d[d.discipline.isin(["PLAT", "ATTELE", "MONTE"])].copy()


def zs(s):  # standardise within race (mean 0) then global scale
    return s


def prep(df, cols):
    X = df[cols].astype(float).copy()
    for c in cols:
        X[c] = X[c] - df.groupby("race")[c].transform("mean")  # relative to race
        X[c] = X[c].fillna(0)
        sd = X[c].std()
        if sd > 0:
            X[c] = X[c] / sd
    return X.values


def nll(beta, X, races, y, l2=0.01):
    u = X @ beta
    u = u - pd.Series(u).groupby(races).transform("max").values
    eu = np.exp(u)
    den = pd.Series(eu).groupby(races).transform("sum").values
    lp = u - np.log(den)
    return -(lp * y).sum() + l2 * (beta ** 2).sum()


def fit(df, cols):
    X = prep(df, cols)
    r = df.race.values
    y = df.win.values
    res = minimize(nll, np.zeros(len(cols)), args=(X, r, y), method="L-BFGS-B")
    return res.x, res.fun


def evaluate(df, cols, beta):
    X = prep(df, cols)
    u = X @ beta
    df = df.assign(u=u)
    df["eu"] = np.exp(df.u - df.groupby("race").u.transform("max"))
    df["p"] = df.eu / df.groupby("race").eu.transform("sum")
    ll = -np.log(df.loc[df.win == 1, "p"].clip(1e-9)).mean()
    top = df.loc[df.groupby("race").p.idxmax()]
    return ll, top.win.mean(), top.top3.mean()


def report(df, label):
    df = df.copy()
    df["lp_mkt"] = np.log(df.p_cote_direct)
    df["lp_ref"] = np.log(df.p_cote_reference)
    races = sorted(df.race.unique())
    dates = sorted(df.date.unique())
    cut = dates[int(len(dates) * 0.6)]
    tr, te = df[df.date < cut], df[df.date >= cut]
    print(f"\n===== {label} : {df.race.nunique()} courses (train {tr.race.nunique()} / test {te.race.nunique()}) =====")
    base_ll = np.log(te.groupby('race').size()).mean()
    print(f"hasard : logloss {base_ll:.3f}")
    form_cols = ["form", "reg", "last_top3", "form_long", "car_win", "car_place", "rel_gains", "age_rel"]
    if df.poids_kg.notna().mean() > 0.5:
        form_cols += ["rel_weight", "draw_rel"]
    sets = {
        "forme ancienne (40/30/20/10)": ["form_old"],
        "forme nouvelle (25..15)": ["form"],
        "forme decroissance 0.75": ["form_decay"],
        "methode sans cotes (tous criteres)": form_cols,
    }
    has_mkt = df.p_cote_direct.notna()
    for k, cols in sets.items():
        b, _ = fit(tr, cols)
        ll, hit, t3 = evaluate(te, cols, b)
        print(f"{k:38s} logloss {ll:.3f} | 1er choix gagne {hit:.1%} | 1er choix placé {t3:.1%}")
        if k.startswith("methode"):
            print("   coefficients :", dict(zip(cols, np.round(b, 2))))
    trm, tem = tr[tr.p_cote_direct.notna()], te[te.p_cote_direct.notna()]
    for k, cols in {"cote matin seule": ["lp_ref"], "cote départ seule": ["lp_mkt"],
                    "cote départ + critères": ["lp_mkt"] + form_cols,
                    "cote matin + critères": ["lp_ref"] + form_cols,
                    "cote matin + dérive + critères": ["lp_ref", "drift"] + form_cols}.items():
        sub_tr = trm.dropna(subset=["lp_ref"]) if "lp_ref" in cols else trm
        sub_te = tem.dropna(subset=["lp_ref"]) if "lp_ref" in cols else tem
        b, _ = fit(sub_tr, cols)
        ll, hit, t3 = evaluate(sub_te, cols, b)
        print(f"{k:38s} logloss {ll:.3f} | 1er choix gagne {hit:.1%} | 1er choix placé {t3:.1%}")
        if "crit" in k:
            print("   coefficients :", dict(zip(cols, np.round(b, 2))))


report(d[d.discipline == "PLAT"], "PLAT")
report(d[d.discipline.isin(["ATTELE", "MONTE"])], "TROT")
report(d, "TOUTES")
