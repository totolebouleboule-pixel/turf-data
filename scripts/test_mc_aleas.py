"""Apprend le modèle d'aléas (non classés) sur A, puis compare sur B (6 derniers mois) :
  1. Monte Carlo actuel (temps de course normal, sans aléas)
  2. Monte Carlo avec aléas (incidents par cheval)
  3. Monte Carlo avec aléas + incertitude sur nos probabilités
Mesures : placé (logloss par cheval), couplé (2 premiers, sans ordre), trio (3 premiers, sans ordre).
Sorties : config/aleas.json, journal/tests/mc_aleas_2026-12-03.csv
"""
import glob, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(__file__))
import features as F
import composite as C
import aleas as AL
from monte_carlo import calibrer

ROOT = os.path.join(os.path.dirname(__file__), "..")
REG = json.load(open(os.path.join(ROOT, "config/reglages.json")))
EXP = REG["marche"]["exposant_biais_favori_outsider"]
CUT = "2026-06-01"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


fs = sorted(glob.glob(os.path.join(ROOT, "data/*.csv.gz"))) + sorted(glob.glob(os.path.join(ROOT, "data/quotidien/*.csv")))
raw = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
tmp = "/tmp/mc_aleas.csv"; raw.to_csv(tmp, index=False); d = F.load(tmp); os.remove(tmp)
d["fam"] = np.where(d.discipline.eq("PLAT"), "PLAT", np.where(d.discipline.isin(["ATTELE", "MONTE"]), "TROT", "OBSTACLE"))
d = d.sort_values(["date", "reunion", "course", "num"]).reset_index(drop=True)
d["elo"] = 1500.0; d["elo_n"] = 0
d = C.enrich(d, EXP)
d = d[d.full].reset_index(drop=True)
race = pd.factorize(d.race)[0]
off = REG["modele_optimal"]["depart"]["coefficients"]
b_eq = np.array([off.get(k.replace("lp_", "lp_depart_"), off.get(k, 0.0)) for k in C.BASE])
d["p_eq"] = C.predict(C.design(d, {}, []), race, b_eq)
d["non_classe"] = d.place_arrivee.isna().astype(int)
isA = (d.date < CUT).values
log(f"{d.race.nunique()} courses ; non classés : {d.non_classe.mean():.1%}")

# ------------------------------------------------------------ 1. modèle des aléas
X = AL.variables(d)
cols = list(X.columns)
lr = LogisticRegression(C=1.0, max_iter=2000).fit(X[isA].values, d.non_classe[isA])
q = lr.predict_proba(X.values)[:, 1]
base = d[isA].groupby("discipline").non_classe.mean()
q0 = d.discipline.map(base).fillna(d.non_classe[isA].mean()).values


def bll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()


yB = d.non_classe.values[~isA]
print("\n=== Aléas : probabilité d'être non classé (test sur B) ===")
print(f"logloss : taux moyen par discipline {bll(yB, q0[~isA]):.4f} -> modèle (historique du cheval) {bll(yB, q[~isA]):.4f}")
t = pd.DataFrame({"q": q[~isA], "y": yB}); t["tranche"] = pd.qcut(t.q, 10, duplicates="drop")
print(t.groupby("tranche", observed=True).agg(prevu=("q", "mean"), reel=("y", "mean"), n=("y", "size")).round(3).to_string())
co = pd.Series(lr.coef_[0], index=cols)
print("Coefficients :"); print(co.round(3).to_string())
rates = d.groupby(["fam", "discipline"]).non_classe.mean()
json.dump({"variables": cols, "coefficients": lr.coef_[0].round(5).tolist(), "constante": float(lr.intercept_[0]),
           "taux_non_classes_par_discipline": {k: round(v, 4) for k, v in d.groupby("discipline").non_classe.mean().items()},
           "test_B_logloss": {"taux_moyen": round(bll(yB, q0[~isA]), 4), "modele": round(bll(yB, q[~isA]), 4)}},
          open(os.path.join(ROOT, "config/aleas.json"), "w"), ensure_ascii=False, indent=1)
d["q"] = q

# ------------------------------------------------------------ 2. Monte Carlo comparés sur B
rng = np.random.default_rng(2026)
FAMS = os.environ.get("MC_FAMILLES", "PLAT,TROT,OBSTACLE").split(",")
TAILLE = os.environ.get("MC_ECHANTILLON", "700")
INCERT = os.environ.get("MC_INCERTITUDE", "1") == "1"
SORTIE = os.environ.get("MC_SORTIE", "mc_aleas_2026-12-03.csv")
racesB = d.loc[~isA & (d.n >= 4) & d.fam.isin(FAMS)].race.unique()
echant = racesB if TAILLE == "tout" else rng.choice(racesB, size=min(int(TAILLE), len(racesB)), replace=False)
groupes = {r: g for r, g in d[d.race.isin(echant)].groupby("race")}


def logp_ensemble(ordre, cible, m, inc=None):
    """Probabilité simulée que l'ensemble des m premiers soit exactement « cible » (sans ordre)."""
    top = np.sort(ordre[:, :m], 1)
    ok = (top == np.sort(cible)[None, :]).all(1)
    if inc is not None:
        ok &= ~inc[np.arange(len(ordre))[:, None], ordre[:, :m]].any(1)
    return np.log(max(ok.mean(), 0.5 / len(ordre)))


def evalue(r):
    g = groupes[r]
    p = g.p_eq.values; qq = g.q.values; k = len(p)
    pos = g.place_arrivee.values
    npl = 3 if k >= 8 else 2
    yplace = (np.nan_to_num(pos, nan=99) <= npl).astype(float)
    classes = np.argsort(np.nan_to_num(pos, nan=99))
    n_classes = int(np.isfinite(pos).sum())
    out = {"race": r, "fam": g.fam.iloc[0], "n": k}
    # 1. Monte Carlo actuel
    mu = calibrer(p, n=20000, iters=80, rng=np.random.default_rng(0))
    rg = np.random.default_rng(1)
    perf = mu + rg.standard_normal((40000, k))
    ordre = np.argsort(-perf, 1)
    rang = np.empty_like(ordre); np.put_along_axis(rang, ordre, np.arange(k)[None, :].repeat(len(ordre), 0), 1)
    pl = (rang < npl).mean(0)
    out["place_actuel"] = bll(yplace, pl)
    if n_classes >= 2: out["couple_actuel"] = -logp_ensemble(ordre, classes[:2], 2)
    if n_classes >= 3: out["trio_actuel"] = -logp_ensemble(ordre, classes[:3], 3)
    # 2. et 3. avec aléas (sans / avec incertitude)
    for lab, inc_ in [("aleas", 0.0)] + ([("aleas_incertitude", 100.0)] if INCERT else []):
        s = AL.simuler_aleas(p, qq, n=40000, incertitude=inc_, seed=0)
        out[f"place_{lab}"] = bll(yplace, s["place"])
        if n_classes >= 2: out[f"couple_{lab}"] = -logp_ensemble(s["ordre"], classes[:2], 2, s["incidents"])
        if n_classes >= 3: out[f"trio_{lab}"] = -logp_ensemble(s["ordre"], classes[:3], 3, s["incidents"])
    return out


if __name__ == "__main__":
    log(f"Monte Carlo sur {len(echant)} courses de B (40 000 courses simulées par variante)")
    with Pool(2) as pool:
        res = pd.DataFrame(pool.map(evalue, list(echant), chunksize=10))
    res.to_csv(os.path.join(ROOT, "journal/tests", SORTIE), index=False)
    print("\n=== Comparaison sur B (plus bas = meilleur) ===")
    for fam, x in [("toutes", res)] + list(res.groupby("fam")):
        lig = [f"-- {fam} ({len(x)} courses)"]
        for m in ["place", "couple", "trio"]:
            a = x[f"{m}_actuel"]; b = x[f"{m}_aleas"]
            dif = (b - a).dropna()
            txt = f"   {m:7s} actuel {a.mean():.4f} | aléas {b.mean():.4f} (écart {dif.mean():+.4f} ± {1.96 * dif.std() / np.sqrt(len(dif)):.4f}, mieux dans {(dif < 0).mean():.0%} des courses)"
            if f"{m}_aleas_incertitude" in x:
                dif2 = (x[f"{m}_aleas_incertitude"] - a).dropna()
                txt += f" | aléas + incertitude écart {dif2.mean():+.4f} ± {1.96 * dif2.std() / np.sqrt(len(dif2)):.4f}"
            lig.append(txt)
        print("\n".join(lig))
    log("terminé")
