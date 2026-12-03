import sys, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import os; sys.path.insert(0, os.path.dirname(__file__))
from monte_carlo import simuler

R = json.load(open(os.path.join(os.path.dirname(__file__), "..", "config", "reglages.json")))
d = pd.read_pickle("d.pkl")
d = d[(d.date >= "2026-11-01") & d.fam.isin(["PLAT", "TROT"])].copy()
rng = np.random.default_rng(2026)
races = rng.choice(sorted(d.race.unique()), 100, replace=False)
T = d[d.race.isin(races)].copy()
OTHER = d[~d.race.isin(races)].copy()  # other November races (never used for tuning)

rows = []
for r in races:
    g = T[T.race == r].sort_values("num")
    fam = g.fam.iloc[0]
    a = R["marche"]["exposant_biais_favori_outsider"][fam]
    lam = R["couple"]["lambda_harville"][fam]
    p = g.p_cote_direct.values ** a
    p /= p.sum()
    sim = simuler(p, n=20000)
    k = len(g)
    npl = 3 if k >= 8 else 2
    # couple gagnant via discounted Harville
    q = p ** lam
    best, bp = None, -1
    for i in range(k):
        for j in range(i + 1, k):
            v = p[i] * q[j] / (q.sum() - q[i]) + p[j] * q[i] / (q.sum() - q[j])
            if v > bp:
                bp, best = v, (i, j)
    i1 = int(np.argmax(p))
    pl = g.place_arrivee.fillna(99).values
    top2 = set(np.where(pl <= 2)[0])
    rows.append(dict(race=r, fam=fam, partants=k, nom=g.nom.iloc[i1], num=int(g.num.iloc[i1]), cote=g.cote_direct.iloc[i1],
                     p_gagne=p[i1], gagne=int(pl[i1] == 1), p_place=sim["place"][i1], place=int(pl[i1] <= npl),
                     couple=f"{int(g.num.iloc[best[0]])}-{int(g.num.iloc[best[1]])}", p_couple=bp,
                     couple_ok=int(set(best) == top2),
                     rang_gagnant=int((p > p[np.where(pl == 1)[0][0]]).sum() + 1) if (pl == 1).any() else None,
                     cote_gagnant=g.cote_direct.values[np.where(pl == 1)[0][0]] if (pl == 1).any() else None))
o = pd.DataFrame(rows)
o.to_csv("journal/tests/controle_100_courses.csv", index=False)
print(f"100 courses ({(o.fam=='PLAT').sum()} plat, {(o.fam=='TROT').sum()} trot), novembre 2026")
print(f"Gagnant : {o.gagne.sum()} trouvés sur 100 | attendu par le modèle {o.p_gagne.sum():.1f}")
print(f"Placé (1er choix) : {o.place.sum()} sur 100 | attendu {o.p_place.sum():.1f}")
print(f"Couplé gagnant (meilleur couplé) : {o.couple_ok.sum()} sur 100 | attendu {o.p_couple.sum():.1f}")
print("Rang du vrai gagnant dans le classement du modèle :", o.rang_gagnant.value_counts().sort_index().to_dict())
print(f"Cote moyenne des gagnants : {o.cote_gagnant.mean():.1f} ; médiane {o.cote_gagnant.median():.1f}")
gain = (o.gagne * o.cote).sum() - 100
print(f"Si 1 € gagnant sur chaque premier choix : {gain:+.1f} € pour 100 € misés")
# calibration by probability band
o["bande"] = pd.cut(o.p_gagne, [0, 0.25, 0.35, 0.5, 1])
print(o.groupby("bande", observed=True).agg(n=("gagne", "size"), prevu=("p_gagne", "mean"), reel=("gagne", "mean")).round(3).to_string())


# ---------- demonstration: tuning to be 100 % right on these 100 races ----------
def design(df):
    base = ["lp", "form_decay", "reg", "last_top3", "car_win", "car_place", "rel_gains", "age_rel", "jock_rate", "ent_rate", "n_mus", "draw_rel", "rel_weight", "drift"]
    df = df.copy()
    df["lp"] = np.log(df.p_cote_direct)
    df["drift"] = np.log(df.cote_direct / df.cote_reference)
    X = df[base].astype(float)
    X = X - X.groupby(df.race.values).transform("mean")
    X = X.fillna(0)
    cols = list(X.columns)
    for i in range(len(cols)):  # pairwise interactions -> lots of parameters
        for j in range(i, len(cols)):
            X[cols[i] + "*" + cols[j]] = X[cols[i]] * X[cols[j]]
    return df, X


def fit_cl(df, X, l2):
    r = df.race.values
    _, start = np.unique(r, return_index=True); start = np.sort(start)
    idx = np.repeat(np.arange(len(start)), np.diff(np.append(start, len(r))))
    Xv = X.values; mu, sd = Xv.mean(0), Xv.std(0) + 1e-9; Z = (Xv - mu) / sd
    y = df.win.values.astype(float)
    def f(b):
        u = Z @ b; mx = np.maximum.reduceat(u, start); e = np.exp(u - mx[idx]); den = np.add.reduceat(e, start); p = e / den[idx]
        return -(y * (u - mx[idx] - np.log(den[idx]))).sum() / len(start) + l2 * b @ b, -(Z * (y - p)[:, None]).sum(0) / len(start) + 2 * l2 * b
    b = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 5000}).x
    return b, mu, sd


def hit(df, X, b, mu, sd):
    u = ((X.values - mu) / sd) @ b
    t = df.assign(u=u)
    top = t.loc[t.groupby("race").u.idxmax()]
    return top.win.mean()


T2 = T[T.groupby("race").cote_reference.transform(lambda x: (x.notna() & (x > 1)).all())]
O2 = OTHER[OTHER.groupby("race").cote_reference.transform(lambda x: (x.notna() & (x > 1)).all())]
dT, XT = design(T2); dO, XO = design(O2)
print(f"\nDémonstration sur-apprentissage : {XT.shape[1]} paramètres réglés sur {T2.race.nunique()} courses ; contrôle sur {O2.race.nunique()} autres courses de novembre")
mkT = dT.loc[dT.groupby("race").p_cote_direct.idxmax()].win.mean(); mkO = dO.loc[dO.groupby("race").p_cote_direct.idxmax()].win.mean()
print(f"Méthode actuelle (cote) : gagnants trouvés {mkT:.0%} sur les 100 | {mkO:.1%} sur les autres courses")
for l2 in [0.0, 1e-4, 1e-2]:
    b, mu, sd = fit_cl(dT, XT, l2)
    print(f"Réglée sur les 100 (régularisation {l2}) : {hit(dT, XT, b, mu, sd):.0%} sur les 100 | {hit(dO, XO, b, mu, sd):.1%} sur les autres courses")
