"""Notre propre cote, sans aucune cote du marché (03/12/2026).

Modèle « fondamental » : uniquement des critères connus avant la course (forme, régularité, carrière,
classe, jockey, entraîneur, classement Elo des confrontations, âge, repos, corde, poids, expérience,
disqualifications récentes, taille du champ, distance, discipline). Notre cote = 1 / probabilité.
Protocole : apprentissage déc. 2024 -> fév. 2026 (A1, toutes les courses avec arrivée, même sans cote),
choix sur mars -> mai 2026 (A2), test sur juin -> déc. 2026 (B), résultats masqués jusqu'au test final.
Comparaisons sur B : marché, équation officielle (v2), notre cote (équation et arbres), et la combinaison
« notre cote + marché » (méthode de Benter, apprise sur A2). Paris « valeur » : jouer quand la cote du PMU
dépasse notre cote (notre probabilité x cote PMU >= seuil).
"""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(__file__))
import features as F
import equation_depart_v2 as EQ2

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "journal/tests")
REG = json.load(open(os.path.join(ROOT, "config/reglages.json")))
EXP = REG["marche"]["exposant_biais_favori_outsider"]
V0, CUT = "2026-03-01", "2026-06-01"
T0 = time.time()
pd.set_option("display.width", 250)


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


fs = sorted(glob.glob(os.path.join(ROOT, "data/*.csv.gz"))) + sorted(glob.glob(os.path.join(ROOT, "data/quotidien/*.csv")))
raw = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
tmp = "/tmp/sans_cote.csv"; raw.to_csv(tmp, index=False); d = F.load(tmp); os.remove(tmp)
d["fam"] = np.where(d.discipline.eq("PLAT"), "PLAT", np.where(d.discipline.isin(["ATTELE", "MONTE"]), "TROT", "OBSTACLE"))
d = d.sort_values(["date", "reunion", "course", "num"]).reset_index(drop=True)

# ---------------------------------------------- critères sans cote (seulement le passé)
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
d["elo"] = np.where(prec >= 1, pre, np.nan); d["elo_n"] = prec


def rolling_rate(key, k=20):
    g = d.groupby([key, "fam", "date"], sort=True).agg(w=("win", "sum"), n=("win", "size")).reset_index()
    g["cw"] = g.groupby([key, "fam"]).w.cumsum() - g.w; g["cn"] = g.groupby([key, "fam"]).n.cumsum() - g.n
    base = d.groupby("fam").win.mean().to_dict()
    g["rate"] = (g.cw + k * g.fam.map(base)) / (g.cn + k)
    return d[[key, "fam", "date"]].merge(g[[key, "fam", "date", "rate"]], how="left").rate.values


d["jock_rate"] = rolling_rate("jockey"); d["ent_rate"] = rolling_rate("entraineur")
h = d[["nom", "date"]].copy(); h["dt"] = pd.to_datetime(h.date)
h = h.sort_values(["nom", "dt"]); h["prev"] = h.groupby("nom").dt.shift()
h["prev"] = h.groupby(["nom", "date"]).prev.transform("first")
d = d.join(h[["dt", "prev"]])
d["log_repos"] = np.log1p((d.dt - d.prev).dt.days.clip(0, 365))
d["inconnu_base"] = d.prev.isna().astype(float)
d["lg_gains"] = np.log1p(d.gains_per_run.clip(0, None))
mu = d.musique.fillna("").astype(str).str.upper().str.replace(r"\(\d+\)", "", regex=True).str.findall(r"([0-9A-Z])[A-Z]")
d["nb_D_5"] = mu.map(lambda l: sum(t == "D" for t in l[:5])).astype(float)
d["derniere_D"] = mu.map(lambda l: 1.0 if l and l[0] == "D" else 0.0)
d["is_plat"] = (d.fam == "PLAT").astype(float); d["is_trot"] = (d.fam == "TROT").astype(float)
d["ldist"] = np.log(d.distance.astype(float).clip(800, 8000))
d["etranger"] = (d.pays.fillna("FRANCE") != "FRANCE").astype(float)
d["handicap"] = (d.libelle.fillna("") + " " + d.conditions.fillna("")).str.upper().str.contains("HANDICAP").astype(float)
NUMF = ["form_decay", "reg", "form_long", "car_win", "car_place", "lg_gains", "jock_rate", "ent_rate", "n_mus", "age",
        "log_repos", "draw_rel", "rel_weight", "elo", "nb_D_5"]
for c in NUMF:
    d[c + "_r"] = d[c] - d.groupby("race")[c].transform("mean")
OTHER = ["last_top3", "last_win", "derniere_D", "inconnu_base", "elo_n", "n", "is_plat", "is_trot", "ldist", "etranger", "handicap"]
FEATS = NUMF + [c + "_r" for c in NUMF] + OTHER
MONO = {"jock_rate_r": 1, "ent_rate_r": 1, "lg_gains_r": 1, "car_win_r": 1, "elo_r": 1}
full = ((d.cote_direct > 1).groupby(d.race).transform("all") & (d.cote_reference > 1).groupby(d.race).transform("all")).values
a = d.fam.map(EXP).values
for c, nm in [("cote_reference", "p_matin"), ("cote_direct", "p_depart")]:
    w = np.where(full, (1 / d[c].where(full, 2.0)) ** a, np.nan)
    d[nm] = w / pd.Series(w).groupby(d.race.values).transform("sum").values
race = pd.factorize(d.race)[0]; y = d.win.values.astype(float)
iA1 = np.flatnonzero((d.date < V0).values); iA2 = np.flatnonzero(((d.date >= V0) & (d.date < CUT)).values)
iA = np.flatnonzero((d.date < CUT).values); iB = np.flatnonzero((d.date >= CUT).values)
iA2f = np.intersect1d(iA2, np.flatnonzero(full)); iBf = np.intersect1d(iB, np.flatnonzero(full))
log(f"{d.race.nunique()} courses avec arrivée (dont {d[full].race.nunique()} avec toutes les cotes) | test B masqué : {len(np.unique(race[iBf]))} courses avec cotes")


def norm(p, idx):
    return p / pd.Series(p).groupby(race[idx]).transform("sum").values


def ll(idx, p):
    return -np.log(np.clip(p[y[idx] == 1], 1e-9, None)).sum() / len(np.unique(race[idx]))


def zr(col, idx=None):
    x = d[col].astype(float); g = x.groupby(race)
    return ((x - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0).clip(-4, 4).values


def fit_logit(Xm, idx, b0=None, l2=1e-4):
    Xa = Xm[idx]; r = pd.factorize(race[idx])[0]; yy = y[idx]; R = r.max() + 1; win = yy == 1

    def f(b):
        u = Xa @ b; mx = np.full(R, -np.inf); np.maximum.at(mx, r, u); u = u - mx[r]
        e = np.exp(u); s = np.bincount(r, e, minlength=R)
        return -(u[win] - np.log(s[r[win]])).sum() / R + l2 * b @ b, -(Xa[win].sum(0) - (e / s[r]) @ Xa) / R + 2 * l2 * b
    return minimize(f, np.zeros(Xm.shape[1]) if b0 is None else b0, jac=True, method="L-BFGS-B").x


def pred_logit(Xm, idx, b):
    u = Xm[idx] @ b; u = u - pd.Series(u).groupby(race[idx]).transform("max").values
    e = np.exp(u); return e / pd.Series(e).groupby(race[idx]).transform("sum").values


# ---------------------------------------------- 1. notre cote : arbres (choix sur A2)
configs = {"arbres moyens": dict(max_iter=400, max_leaf_nodes=31, min_samples_leaf=100, learning_rate=0.05, l2_regularization=1.0),
           "arbres simples": dict(max_iter=300, max_leaf_nodes=15, min_samples_leaf=300, learning_rate=0.05, l2_regularization=1.0),
           "arbres très simples": dict(max_iter=300, max_leaf_nodes=7, min_samples_leaf=1000, learning_rate=0.05, l2_regularization=1.0)}
best = None
for nm, prm in configs.items():
    for mono in [False, True]:
        cst = [MONO.get(c, 0) for c in FEATS] if mono else None
        m = HistGradientBoostingClassifier(early_stopping=False, random_state=0, monotonic_cst=cst, **prm).fit(d.loc[iA1, FEATS], y[iA1])
        v = ll(iA2, norm(m.predict_proba(d.loc[iA2, FEATS])[:, 1], iA2))
        log(f"notre cote, {nm}{' + cohérence' if mono else ''} : logloss A2 {v:.4f}")
        if best is None or v < best[0]: best = (v, nm, mono, prm)
_, nmT, monoT, prmT = best
log(f"retenu : {nmT}{' + cohérence' if monoT else ''}")
cst = [MONO.get(c, 0) for c in FEATS] if monoT else None
mT_A1 = HistGradientBoostingClassifier(early_stopping=False, random_state=0, monotonic_cst=cst, **prmT).fit(d.loc[iA1, FEATS], y[iA1])
mT_A = HistGradientBoostingClassifier(early_stopping=False, random_state=0, monotonic_cst=cst, **prmT).fit(d.loc[iA, FEATS], y[iA])
pT = np.full(len(d), np.nan)
pT[iA2] = norm(mT_A1.predict_proba(d.loc[iA2, FEATS])[:, 1], iA2)
pT[iB] = norm(mT_A.predict_proba(d.loc[iB, FEATS])[:, 1], iB)
pT_A1model_B = norm(mT_A1.predict_proba(d.loc[iB, FEATS])[:, 1], iB)

# ---------------------------------------------- 2. notre cote : équation à morceaux (choix sur A2)
Z = {c: zr(c) for c in NUMF + ["last_top3", "last_win", "derniere_D", "inconnu_base"]}


def eq_design(feats):
    cols = []
    for c in feats:
        z = Z[c]; cols += [z, np.maximum(0, z + 1), np.maximum(0, z), np.maximum(0, z - 1)]
    return np.column_stack(cols)


rng = np.random.default_rng(0); imp = {}
base_v = ll(iA2, pT[iA2])
for c in NUMF + ["last_top3", "last_win", "derniere_D", "inconnu_base"]:
    Xp = d.loc[iA2, FEATS].copy()
    for cc in [c, c + "_r"]:
        if cc in Xp: Xp[cc] = rng.permutation(Xp[cc].values)
    imp[c] = ll(iA2, norm(mT_A1.predict_proba(Xp)[:, 1], iA2)) - base_v
imp = pd.Series(imp).sort_values(ascending=False)
print("\nCe qui compte le plus pour notre cote (perte de précision sur A2 si on le mélange) :")
print(imp.round(4).to_string())
order = [c for c in imp.index if imp[c] > 0]
bestE = None
for k in [3, 5, 8, 11, len(order)]:
    k = min(k, len(order)); Xm = eq_design(order[:k]); b = fit_logit(Xm, iA1)
    v = ll(iA2, pred_logit(Xm, iA2, b))
    log(f"notre cote, équation à {k} critères : logloss A2 {v:.4f}")
    if bestE is None or v < bestE[0] - 0.0003: bestE = (v, k)
kE = bestE[1]; XmE = eq_design(order[:kE])
bE_A1 = fit_logit(XmE, iA1); bE_A = fit_logit(XmE, iA)
pE = np.full(len(d), np.nan); pE[iA2] = pred_logit(XmE, iA2, bE_A1); pE[iB] = pred_logit(XmE, iB, bE_A)

# ---------------------------------------------- 3. combinaison notre cote + marché (Benter), apprise sur A2
pE_A1model_B = pred_logit(XmE, iB, bE_A1)
pfond_A2 = 0.5 * pT[iA2f] + 0.5 * pE[iA2f]  # notre cote = moyenne des deux versions
pfond_B_A1 = 0.5 * pT_A1model_B[np.searchsorted(iB, iBf)] + 0.5 * pE_A1model_B[np.searchsorted(iB, iBf)]
res = []
for marche, col in [("départ", "p_depart"), ("matin", "p_matin")]:
    XB = np.zeros((len(d), 2))
    XB[iA2f, 0] = np.log(d[col].values[iA2f]); XB[iA2f, 1] = np.log(pfond_A2)
    XB[iBf, 0] = np.log(d[col].values[iBf]); XB[iBf, 1] = np.log(pfond_B_A1)
    bB = fit_logit(XB, iA2f, b0=np.array([1.0, 0.0]))
    log(f"Benter ({marche}) : poids du marché {bB[0]:.3f}, poids de notre cote {bB[1]:.3f}")
    res.append((f"Notre cote + marché du {marche} (Benter)", pred_logit(XB, iBf, bB), col))

# ---------------------------------------------- 4. TEST FINAL sur B (résultats démasqués ici)
dB = d.iloc[iBf]
reg_ = REG["modele_optimal"]
p_off = EQ2.probas(dB.reset_index(drop=True), pd.factorize(dB.race)[0], reg_["depart_v2"]["coefficients"])
pfond_B = 0.5 * pT[iBf] + 0.5 * pE[iBf]
preds = [("Marché du matin (cote corrigée)", d.p_matin.values[iBf], "p_matin"),
         ("Marché au départ (cote corrigée)", d.p_depart.values[iBf], "p_depart"),
         ("Équation officielle au départ (v2)", p_off, "p_depart"),
         (f"NOTRE COTE, arbres ({nmT})", pT[iBf], None),
         (f"NOTRE COTE, équation ({kE} critères)", pE[iBf], None),
         ("NOTRE COTE, moyenne des deux", pfond_B, None)] + res
rows = []
for lab, p, col in preds:
    t = dB[["race", "win", "cote_direct", "cote_reference"]].assign(p=p)
    top = t.loc[t.groupby("race").p.idxmax()]
    g = t.groupby(pd.cut(t.p, [0, .02, .05, .1, .15, .2, .3, .4, .5, .6, 1]), observed=True).agg(n=("win", "size"), w=("win", "mean"), pm=("p", "mean"))
    row = dict(modele=lab, gagnants_1er=round(top.win.mean(), 4), rendement_1er=round((top.win * top.cote_direct).mean() - 1, 4),
               logloss=round(-np.log(t.p[t.win == 1]).sum() / t.race.nunique(), 4), err_calib=round((g.n * (g.w - g.pm).abs()).sum() / g.n.sum(), 4))
    for s in [1.2, 1.5, 2.0]:
        vb = t[(t.p * t.cote_direct >= s) & (t.cote_direct <= 20)]
        row[f"valeur>={s}"] = f"{len(vb)} paris, {(vb.win * vb.cote_direct).sum() / max(len(vb), 1) - 1:+.1%}"
    rows.append(row)
o = pd.DataFrame(rows)
print(f"\n=== TEST FINAL sur les 6 mois masqués ({dB.race.nunique()} courses avec cotes) ===")
print(o.to_string(index=False))
# mois par mois : la meilleure combinaison contre le marché au départ et l'équation officielle
mois = sorted(dB.date.str[:7].unique())
for lab, p, _ in res:
    m1 = m2 = 0
    for mo in mois:
        sel = (dB.date.str[:7] == mo).values; yy = dB.win.values[sel] == 1; nr = dB.race[sel].nunique()
        l = -np.log(p[sel][yy]).sum() / nr
        m1 += l < -np.log(d.p_depart.values[iBf][sel][yy]).sum() / nr
        m2 += l < -np.log(p_off[sel][yy]).sum() / nr
    print(f"{lab} : meilleur que le marché au départ {m1}/{len(mois)} mois, que l'équation officielle {m2}/{len(mois)} mois")
# exemple : notre cote contre la cote du PMU sur une course de B
ex = dB.assign(notre_cote=1 / pfond_B).loc[lambda t: t.race == t.race.iloc[len(t) // 2]]
print("\nExemple (une course de B) :")
print(ex[["race", "num", "nom", "cote_direct", "notre_cote", "place_arrivee"]].round(1).to_string(index=False))
o.to_csv(os.path.join(OUT, "modele_sans_cote_2026-12-03.csv"), index=False)
imp.to_csv(os.path.join(OUT, "modele_sans_cote_importance_2026-12-03.csv"))
log("terminé")
