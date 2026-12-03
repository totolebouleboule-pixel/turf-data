"""Suite de exploration_pistes.py (03/12/2026).
1. Les règles « gagnantes sur A et sur B » de la recherche massive ont-elles un thème commun,
   et sont-elles plus nombreuses que ce que le hasard produirait ?
2. Gain indicatif des pistes « prometteuses » (surréaction du public au passé récent) ajoutées
   à l'équation du départ. ATTENTION : ces pistes ont été repérées en regardant A et B,
   le test sur B est donc contaminé ; il ne peut servir qu'à mesurer un ordre de grandeur.
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(__file__))
import features as F

ROOT = os.path.join(os.path.dirname(__file__), "..")
REG = json.load(open(os.path.join(ROOT, "config/reglages.json")))
EXP = REG["marche"]["exposant_biais_favori_outsider"]
CUT = "2026-06-01"
fs = sorted(glob.glob(os.path.join(ROOT, "data/*.csv.gz"))) + sorted(glob.glob(os.path.join(ROOT, "data/quotidien/*.csv")))
raw = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
tmp = "/tmp/explo2.csv"; raw.to_csv(tmp, index=False); d = F.load(tmp); os.remove(tmp)
d["fam"] = np.where(d.discipline.eq("PLAT"), "PLAT", np.where(d.discipline.isin(["ATTELE", "MONTE"]), "TROT", "OBSTACLE"))
d = d.sort_values(["date", "reunion", "course", "num"]).reset_index(drop=True)
d["dow"] = pd.to_datetime(d.date).dt.dayofweek
d["etranger"] = (d.pays.fillna("FRANCE") != "FRANCE").astype(int)
d["full"] = ((d.cote_direct > 1).groupby(d.race).transform("all") & (d.cote_reference > 1).groupby(d.race).transform("all")).values
a = d.fam.map(EXP).values
for col, nm in [("cote_direct", "p"), ("cote_reference", "pm")]:
    w = np.where(d.full, (1 / d[col].where(d.full, 2.0)) ** a, np.nan)
    d[nm] = w / pd.Series(w).groupby(d.race.values).transform("sum").values
d["drift"] = d.cote_direct / d.cote_reference - 1
d["rang"] = d.groupby("race").p.rank(ascending=False, method="first")

# Elo (identique à exploration_pistes.py)
ratings, counts = {}, {}
pre = np.full(len(d), 1500.0); prec = np.zeros(len(d))
names = d.nom.values; pos = d.place_arrivee.values.astype(float)
for idx in sorted(d.groupby("race", sort=False).indices.values(), key=lambda ix: ix[0]):
    nm = names[idx]; r = np.array([ratings.get(k, 1500.0) for k in nm]); pre[idx] = r
    prec[idx] = [counts.get(k, 0) for k in nm]
    if len(idx) < 2: continue
    pp = np.where(np.isnan(pos[idx]), 99.0, pos[idx])
    S = ((pp[:, None] < pp[None, :]) + 0.5 * (pp[:, None] == pp[None, :])).sum(1) - 0.5
    E = (1 / (1 + 10 ** ((r[None, :] - r[:, None]) / 400))).sum(1) - 0.5
    for k, v in zip(nm, r + 64 * (S - E) / (len(idx) - 1)):
        ratings[k] = v; counts[k] = counts.get(k, 0) + 1
d["elo"] = pre; d["elo_n"] = prec
m = d[d.full].copy().reset_index(drop=True)
isA = (m.date < CUT).values

# ---------------------------------------------------------- 1. règles gagnantes sur A et B
codes = [pd.Categorical(m.fam, ["PLAT", "TROT", "OBSTACLE"]).codes, m.etranger.values,
         np.digitize(m.cote_direct, [2, 3, 4, 6, 8, 12, 20, 50]), np.digitize(m.drift, [-.4, -.2, -.05, .05, .2, .5, 1]),
         np.digitize(m.rang, [2, 3, 4, 7]), np.digitize(m.n, [9, 13, 17]), m.dow.values,
         np.digitize(m.course, [3, 6, 9]), np.digitize(m.num, [4, 7, 10, 13])]
LAB = [["plat", "trot", "obstacle"], ["France", "étranger"], ["cote<2", "2-3", "3-4", "4-6", "6-8", "8-12", "12-20", "20-50", "50+"],
       ["baisse>40%", "baisse 20-40%", "baisse 5-20%", "stable", "hausse 5-20%", "hausse 20-50%", "hausse 50-100%", "hausse>100%"],
       ["favori", "2e", "3e", "4e-6e", "7e+"], ["<=8 partants", "9-12", "13-16", "17+"],
       ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"], ["C1-2", "C3-5", "C6-8", "C9+"], ["n°1-3", "n°4-6", "n°7-9", "n°10-12", "n°13+"]]
DIM = ["discipline", "pays", "cote", "mouvement", "rang", "champ", "jour", "course", "numéro"]
shape = tuple(len(x) for x in LAB); ordinal = [False, False, True, True, True, True, False, True, True]
flat = np.ravel_multi_index(codes, shape); ret = (m.win * m.cote_direct).values
SA = np.bincount(flat[isA], ret[isA], np.prod(shape)).reshape(shape); NA = np.bincount(flat[isA], minlength=np.prod(shape)).reshape(shape)
SB = np.bincount(flat[~isA], ret[~isA], np.prod(shape)).reshape(shape); NB = np.bincount(flat[~isA], minlength=np.prod(shape)).reshape(shape)
rng = np.random.default_rng(42); rules = []; seen = set()
for _ in range(20000):
    sl = []
    for L, o in zip(shape, ordinal):
        if rng.random() < 0.5: sl.append(slice(None))
        elif o:
            lo = rng.integers(0, L); hi = rng.integers(lo, L); sl.append(slice(lo, hi + 1))
        else:
            v = rng.integers(0, L); sl.append(slice(v, v + 1))
    sl = tuple(sl); nA = NA[sl].sum(); nB = NB[sl].sum()
    key = (nA, nB, round(SA[sl].sum(), 6))
    if nA >= 300 and nB >= 100 and key not in seen:  # supprime les doublons (même ensemble de paris)
        seen.add(key); rules.append((SA[sl].sum() / nA - 1, SB[sl].sum() / nB - 1, nA, nB, sl))
Rr = pd.DataFrame(rules, columns=["roiA", "roiB", "nA", "nB", "regle"])
both = Rr[(Rr.roiA > 0) & (Rr.roiB > 0)]
pa, pb = (Rr.roiA > 0).mean(), (Rr.roiB > 0).mean()
perm = [((Rr.roiA.values > 0) & (rng.permutation(Rr.roiB.values) > 0)).sum() for _ in range(2000)]
print(f"Règles distinctes : {len(Rr)} | positives sur A : {pa:.1%} | sur B : {pb:.1%} | sur les deux : {len(both)} "
      f"(le hasard en donnerait {np.mean(perm):.0f} en moyenne, 95 % : {np.percentile(perm, 95):.0f})")


def decrit(sl):
    out = []
    for k, s in enumerate(sl):
        if s == slice(None): continue
        lo, hi = s.start, s.stop - 1
        out.append(f"{DIM[k]} {LAB[k][lo]}" if lo == hi else f"{DIM[k]} {LAB[k][lo]} -> {LAB[k][hi]}")
    return " ; ".join(out)


for _, r in both.sort_values("roiB", ascending=False).iterrows():
    print(f"  A {r.roiA:+.1%} ({r.nA}) | B {r.roiB:+.1%} ({r.nB}) | {decrit(r.regle)}")

# ---------------------------------------------------------- 2. gain indicatif des pistes prometteuses
mu = m.musique.fillna("").astype(str).str.upper().str.replace(r"\(\d+\)", "", regex=True).str.findall(r"([0-9A-Z])[A-Z]")
t1, t2 = mu.str[0].fillna("-"), mu.str[1].fillna("-")
race = pd.factorize(m.race)[0]; y = m.win.values.astype(float)


def zr(col):
    x = m[col].astype(float); g = x.groupby(race)
    return ((x - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0).clip(-4, 4).values


X = pd.DataFrame({f"lp_{f}": np.log(m.p) * (m.fam == f) for f in ["PLAT", "TROT", "OBSTACLE"]})
X["regularite_z"] = zr("reg")
X["baisse_forte"] = (m.drift < -0.4).astype(float); X["hausse_forte"] = (m.drift > 1).astype(float)
X["drift_log"] = np.log1p(m.drift.clip(-0.9, 5))
X["trot_derniere_D"] = ((m.fam == "TROT") & (t1 == "D")).astype(float)
X["plat_deux_places"] = ((m.fam == "PLAT") & t1.isin(list("23")) & t2.isin(list("23"))).astype(float)
X["elo_z"] = np.where(m.elo_n >= 3, zr("elo"), 0)
X = X.fillna(0)


def fit(cols, idx):
    Xa = X.loc[idx, cols].values; r = pd.factorize(race[idx])[0]; yy = y[idx]; R = r.max() + 1

    def f(b):
        u = Xa @ b; mx = np.full(R, -np.inf); np.maximum.at(mx, r, u); u = u - mx[r]
        e = np.exp(u); s = np.bincount(r, e, minlength=R); win = yy == 1
        return -(u[win] - np.log(s[r[win]])).sum() / R + 1e-4 * b @ b, -(Xa[win].sum(0) - (e / s[r]) @ Xa) / R + 2e-4 * b
    b0 = np.array([1.0 if c.startswith("lp_") else 0.0 for c in cols])
    return minimize(f, b0, jac=True, method="L-BFGS-B").x


def ll(cols, b, idx):
    u = X.loc[idx, cols].values @ b; rr = race[idx]
    u = u - pd.Series(u).groupby(rr).transform("max").values; e = np.exp(u)
    p = e / pd.Series(e).groupby(rr).transform("sum").values
    return -np.log(p[y[idx] == 1]).sum() / len(np.unique(rr))


base = ["lp_PLAT", "lp_TROT", "lp_OBSTACLE", "regularite_z", "baisse_forte", "hausse_forte", "drift_log"]
iA, iB = np.flatnonzero(isA), np.flatnonzero(~isA)
l0 = ll(base, fit(base, iA), iB)
print(f"\nÉquation du départ actuelle, logloss B : {l0:.4f}")
for extra in [["trot_derniere_D"], ["plat_deux_places"], ["elo_z"], ["trot_derniere_D", "plat_deux_places", "elo_z"]]:
    c = base + extra; b = fit(c, iA)
    print(f"  + {', '.join(extra):45s} logloss B {ll(c, b, iB):.4f} (gain {l0 - ll(c, b, iB):+.4f} nat) | coefficients {dict(zip(extra, np.round(b[-len(extra):], 3)))}")
