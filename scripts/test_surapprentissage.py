import json, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
import os; sys.path.insert(0, os.path.dirname(__file__))
from monte_carlo import simuler

R = json.load(open(os.path.join(os.path.dirname(__file__), "..", "config", "reglages.json")))
d = pd.read_pickle("d.pkl")
d = d[(d.date >= "2026-11-01") & d.fam.isin(["PLAT", "TROT"])].copy()
rng = np.random.default_rng(2026)
all_r = sorted(d.race.unique())
A = list(rng.choice(all_r, 100, replace=False))          # same 100 races as before
rest = [r for r in all_r if r not in set(A)]
B = list(np.random.default_rng(7).choice(rest, 100, replace=False))  # 100 new races

FEAT = ["lp", "form_decay", "reg", "last_top3", "form_long", "car_win", "car_place", "rel_gains", "age_rel",
        "jock_rate", "ent_rate", "n_mus", "draw_rel", "rel_weight", "n"]


def prep(df):
    df = df.copy()
    df["lp"] = np.log(df.p_cote_direct)
    X = df[FEAT].astype(float)
    rel = X.drop(columns=["n"]) - X.drop(columns=["n"]).groupby(df.race.values).transform("mean")
    rel.columns = [c + "_rel" for c in rel.columns]
    X = pd.concat([X, rel], axis=1).fillna(0)
    return df, X


dA, XA = prep(d[d.race.isin(A)])
dB, XB = prep(d[d.race.isin(B)])


def race_probs(df, score):
    s = pd.Series(score, index=df.index)
    s = s.clip(1e-6)
    return s / s.groupby(df.race).transform("sum")


def evaluate(df, p, label):
    t = df.assign(p=p.values)
    res = []
    for r, g in t.groupby("race"):
        g = g.sort_values("num")
        k = len(g); npl = 3 if k >= 8 else 2
        pp = g.p.values / g.p.sum()
        i1 = int(np.argmax(pp))
        pl = g.place_arrivee.fillna(99).values
        sim = simuler(pp, n=8000)
        cg = sim["couple_gagnant"]
        a, b = np.unravel_index(np.argmax(cg), cg.shape)
        res.append(dict(gagne=int(pl[i1] == 1), place=int(pl[i1] <= npl), couple=int({a, b} == set(np.where(pl <= 2)[0])),
                        gain=(g.cote_direct.values[i1] if pl[i1] == 1 else 0) - 1,
                        ll=-np.log(max(pp[pl == 1][0], 1e-6)) if (pl == 1).any() else np.nan))
    o = pd.DataFrame(res)
    return {"méthode": label, "gagnants": int(o.gagne.sum()), "placés": int(o.place.sum()), "couplés": int(o.couple.sum()),
            "gain 1 € gagnant": round(o.gain.sum(), 1), "logloss": round(o.ll.mean(), 3)}


rows = []
# 1. current method: market odds with favourite-longshot exponent
for name, df in [("A", dA), ("B", dB)]:
    a = df.fam.map(R["marche"]["exposant_biais_favori_outsider"])
    rows.append((name, evaluate(df, race_probs(df, df.p_cote_direct ** a), "Méthode actuelle (cote corrigée)")))

# 2. gradient boosting deep trees trained on the 100 races A (memorises them)
gb = GradientBoostingClassifier(n_estimators=600, max_depth=6, learning_rate=0.2, subsample=1.0, random_state=0)
gb.fit(XA, dA.win)
for name, df, X in [("A", dA, XA), ("B", dB, XB)]:
    rows.append((name, evaluate(df, race_probs(df, gb.predict_proba(X)[:, 1]), "Réglée sur A : arbres de décision")))

# 3. nearest-neighbour memorisation (1-NN)
mu, sd = XA.mean(), XA.std() + 1e-9
knn = KNeighborsClassifier(n_neighbors=1).fit((XA - mu) / sd, dA.win)
for name, df, X in [("A", dA, XA), ("B", dB, XB)]:
    pr = knn.predict_proba((X - mu) / sd)[:, 1] + 1e-3 * df.p_cote_direct.values  # tie-break by odds
    rows.append((name, evaluate(df, race_probs(df, pr), "Réglée sur A : mémorisation (1 voisin)")))

out = pd.DataFrame([dict(echantillon=n, **r) for n, r in rows])
print(out.to_string(index=False))
out.to_csv("journal/tests/comparatif_surapprentissage.csv", index=False)
