"""Recherche du meilleur modèle (03/12/2026).

Équation : logit conditionnel par course (Benter / McFadden)
    P(i gagne) = exp(U_i) / somme_j exp(U_j),
    U_i = somme_k beta_k * x_ik   (termes de marché par discipline, courbure, interactions, critères)
Critères choisis par sélection pas à pas sur une période de VALIDATION (mars -> mai 2026),
jamais sur le test (juin -> décembre 2026).
Dose de hasard : bagging (ré-échantillonnage des courses, 25 modèles moyennés) + mélange avec
des arbres régularisés ; puis Monte Carlo pour placé / couplé / trio à l'usage.
Vérification : test 6 mois puis glissant mois par mois sur toute la base.
"""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(__file__))
import features as F

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "journal/tests")
REG = json.load(open(os.path.join(ROOT, "config/reglages.json")))
EXP = REG["marche"]["exposant_biais_favori_outsider"]
VAL0, CUT = "2026-03-01", "2026-06-01"
T0 = time.time()
pd.set_option("display.width", 250)


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


# ------------------------------------------------------------------ données
fs = sorted(glob.glob(os.path.join(ROOT, "data/*.csv.gz"))) + sorted(glob.glob(os.path.join(ROOT, "data/quotidien/*.csv")))
raw = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
tmp = "/tmp/modele_optimal_all.csv"; raw.to_csv(tmp, index=False)
d = F.load(tmp); os.remove(tmp)
d["fam"] = np.where(d.discipline.eq("PLAT"), "PLAT", np.where(d.discipline.isin(["ATTELE", "MONTE"]), "TROT", "OBSTACLE"))
ok = d.groupby("race").apply(lambda x: (x.cote_reference > 1).all() and (x.cote_direct > 1).all(), include_groups=False)
d = d[d.race.isin(ok[ok].index)].sort_values(["date", "race", "num"]).reset_index(drop=True)
d["etranger"] = (d.pays.fillna("FRANCE") != "FRANCE").astype(float)
d["handicap"] = (d.libelle.fillna("") + " " + d.conditions.fillna("")).str.upper().str.contains("HANDICAP").astype(float)
d["drift"] = d.cote_direct / d.cote_reference - 1
a = d.fam.map(EXP).values
for c, nm in [("cote_reference", "p_matin"), ("cote_direct", "p_depart")]:
    w = (1 / d[c].values) ** a
    d[nm] = w / pd.Series(w).groupby(d.race.values).transform("sum").values
log(f"Base : {d.race.nunique()} courses, {len(d)} partants")


# ---------------------------------------- critères sans fuite (seulement le passé)
def rolling_rate(key, k=20):
    """Taux de victoire lissé de key (jockey, entraîneur) avec les jours PRÉCÉDENTS seulement, par discipline."""
    g = d.groupby([key, "fam", "date"], sort=True).agg(w=("win", "sum"), n=("win", "size")).reset_index()
    g["cw"] = g.groupby([key, "fam"]).w.cumsum() - g.w
    g["cn"] = g.groupby([key, "fam"]).n.cumsum() - g.n
    base = d.groupby("fam").win.mean().to_dict()
    g["rate"] = (g.cw + k * g.fam.map(base)) / (g.cn + k)
    return d[[key, "fam", "date"]].merge(g[[key, "fam", "date", "rate", "cn"]], how="left").rate.values


d["jock_rate"] = rolling_rate("jockey")
d["ent_rate"] = rolling_rate("entraineur")
# historique du cheval dans la base : jours depuis sa dernière course, cote du marché à sa dernière course
h = d[["nom", "date", "p_depart", "place_arrivee"]].copy()
h["dt"] = pd.to_datetime(h.date)
h = h.sort_values(["nom", "dt"])
h["prev_dt"] = h.groupby("nom").dt.shift()
h["prev_p"] = h.groupby("nom").p_depart.shift()
h["prev_top3"] = h.groupby("nom").place_arrivee.shift().isin([1, 2, 3]).astype(float)
h.loc[h.prev_dt.isna(), "prev_top3"] = np.nan
h["prev_dt"] = h.groupby(["nom", "date"]).prev_dt.transform("first")  # même jour : pas de fuite
d = d.join(h[["dt", "prev_dt", "prev_p", "prev_top3"]])
d["jours_repos"] = (d.dt - d.prev_dt).dt.days
d["log_repos"] = np.log1p(d.jours_repos.clip(0, 365))
d["inconnu_base"] = d.prev_dt.isna().astype(float)
d["lg_gains"] = np.log1p(d.gains_per_run.clip(0, None))


def z(col):
    x = d[col].astype(float)
    m = x.groupby(d.race.values).transform("mean")
    s = x.groupby(d.race.values).transform("std").replace(0, np.nan)
    return ((x - m) / s).fillna(0).clip(-4, 4).values


lp = np.log(d.p_depart.clip(1e-6)).values
lm = np.log(d.p_matin.clip(1e-6)).values
X = {}
for f in ["PLAT", "TROT", "OBSTACLE"]:
    m = (d.fam == f).values.astype(float)
    X[f"lp_depart_{f}"] = lp * m
    X[f"lp_matin_{f}"] = lm * m
X["lp_depart_carre"] = lp ** 2
X["lp_matin_carre"] = lm ** 2
X["lp_depart_x_etranger"] = lp * d.etranger.values
X["lp_depart_x_handicap"] = lp * d.handicap.values
X["lp_depart_x_grand_champ"] = lp * (d.n > 12).values
X["baisse_forte"] = (d.drift < -0.4).values.astype(float)
X["hausse_forte"] = (d.drift > 1).values.astype(float)
X["drift_log"] = np.log1p(d.drift.clip(-0.9, 5)).values
for c, nm in [("form_decay", "forme"), ("reg", "regularite"), ("form_long", "forme_longue"), ("car_win", "taux_victoire"),
              ("car_place", "taux_places"), ("lg_gains", "classe_gains"), ("jock_rate", "jockey"), ("ent_rate", "entraineur"),
              ("n_mus", "experience"), ("log_repos", "repos"), ("age", "age")]:
    X[f"{nm}_z"] = z(c)
X["derniere_top3"] = d.last_top3.values.astype(float)
X["derniere_gagnee"] = d.last_win.values.astype(float)
X["inconnu_base"] = d.inconnu_base.values
X["corde_plat_z"] = z("draw_rel") * (d.fam == "PLAT").values
X["poids_plat_z"] = z("rel_weight") * (d.fam == "PLAT").values
X["repos_long"] = (d.jours_repos > 60).values.astype(float)
X["prev_marche_z"] = z("prev_p")
GROUPS = {  # critères proposés à la sélection (un groupe = un critère sensé)
    "marche_depart": [f"lp_depart_{f}" for f in ["PLAT", "TROT", "OBSTACLE"]],
    "marche_matin": [f"lp_matin_{f}" for f in ["PLAT", "TROT", "OBSTACLE"]],
    "courbure_depart": ["lp_depart_carre"], "courbure_matin": ["lp_matin_carre"],
    "etranger": ["lp_depart_x_etranger"], "handicap": ["lp_depart_x_handicap"], "grand_champ": ["lp_depart_x_grand_champ"],
    "mouvement_cote": ["baisse_forte", "hausse_forte", "drift_log"],
    **{k: [k] for k in ["forme_z", "regularite_z", "forme_longue_z", "taux_victoire_z", "taux_places_z", "classe_gains_z", "jockey_z",
                        "entraineur_z", "experience_z", "repos_z", "age_z", "derniere_top3", "derniere_gagnee", "inconnu_base",
                        "corde_plat_z", "poids_plat_z", "repos_long", "prev_marche_z"]},
}
XM = pd.DataFrame(X).fillna(0)
race = pd.factorize(d.race)[0]
y = d.win.values.astype(float)


# ---------------------------------------------------------- logit conditionnel
def fit_logit(idx, cols, l2=1e-4, b0=None, poids=None):
    """poids : poids de chaque course (bagging = nombre de tirages de la course), indexé par numéro de course global."""
    Xa = XM.loc[idx, cols].values; r = pd.factorize(race[idx])[0]; yy = y[idx]; R = r.max() + 1
    wr = np.ones(R) if poids is None else poids[pd.unique(race[idx])].astype(float)
    W = wr.sum()

    def f(b):
        u = Xa @ b
        mx = np.full(R, -np.inf); np.maximum.at(mx, r, u); u = u - mx[r]
        e = np.exp(u); s = np.bincount(r, e, minlength=R)
        win = yy == 1
        ll = -(wr[r[win]] * (u[win] - np.log(s[r[win]]))).sum() / W + l2 * (b @ b)
        g = -((wr[r[win]][:, None] * Xa[win]).sum(0) - (wr[r] * e / s[r]) @ Xa) / W + 2 * l2 * b
        return ll, g
    if b0 is None:
        b0 = np.array([1.0 if c.startswith("lp_depart_") and c.split("_")[-1] in ("PLAT", "TROT", "OBSTACLE") else 0.0 for c in cols])
        if not b0.any():
            b0 = np.array([1.0 if c.startswith("lp_matin_") and c.split("_")[-1] in ("PLAT", "TROT", "OBSTACLE") else 0.0 for c in cols])
    return minimize(f, b0, jac=True, method="L-BFGS-B").x


def pred_logit(idx, cols, b):
    u = XM.loc[idx, cols].values @ b
    rr = race[idx]
    u = u - pd.Series(u).groupby(rr).transform("max").values
    e = np.exp(u)
    return e / pd.Series(e).groupby(rr).transform("sum").values


def ll(idx, p):
    yy = y[idx]
    return -np.log(np.clip(p[yy == 1], 1e-9, None)).sum() / len(np.unique(race[idx]))


def score(idx, p, lab, cote_jeu):
    t = d.loc[idx].assign(p=p)
    top = t.loc[t.groupby("race").p.idxmax()]
    bins = [0, .02, .05, .1, .15, .2, .3, .4, .5, .6, 1]
    g = t.groupby(pd.cut(t.p, bins), observed=True).agg(n=("win", "size"), w=("win", "mean"), pm=("p", "mean"))
    vb = t[(t.p * t[cote_jeu] >= 1.2) & (t[cote_jeu] <= 20)]
    return dict(modele=lab, courses=t.race.nunique(), gagnants_1er=round(top.win.mean(), 4), place_1er=round((top.place_arrivee <= np.where(top.n >= 8, 3, 2)).mean(), 4),
                logloss=round(ll(idx, p), 4), err_calib=round((g.n * (g.w - g.pm).abs()).sum() / g.n.sum(), 4),
                paris_valeur=len(vb), rendement_valeur=round((vb.win * vb.cote_direct).sum() / max(len(vb), 1) - 1, 4))


itr = d.index[d.date < VAL0]; iva = d.index[(d.date >= VAL0) & (d.date < CUT)]
ifit = d.index[d.date < CUT]; ite = d.index[d.date >= CUT]
resultats, choix = [], {}

for contexte, depart_ok in [("depart", True), ("matin", False)]:
    groupes = {k: v for k, v in GROUPS.items() if depart_ok or not any(("depart" in c) or c in ("baisse_forte", "hausse_forte", "drift_log") for c in v)}
    base_g = ["marche_depart"] if depart_ok else ["marche_matin"]
    sel = list(base_g)
    cols = sum((groupes[g] for g in sel), [])
    cur = ll(iva, pred_logit(iva, cols, fit_logit(itr, cols)))
    log(f"[{contexte}] départ de la sélection : {sel} logloss validation {cur:.4f}")
    while True:
        best = None
        for g in groupes:
            if g in sel: continue
            c2 = cols + groupes[g]
            v = ll(iva, pred_logit(iva, c2, fit_logit(itr, c2)))
            if best is None or v < best[1]: best = (g, v)
        if best is None or cur - best[1] < 0.0005:  # seuil : un critère doit apporter un gain net (pas du bruit)
            break
        sel.append(best[0]); cols += groupes[best[0]]; cur = best[1]
        log(f"[{contexte}] + {best[0]:18s} logloss validation {cur:.4f}")
    choix[contexte] = sel
    # modèle final sur tout l'apprentissage
    b = fit_logit(ifit, cols)
    coefs = pd.Series(b, index=cols)
    # dose de hasard 1 : bagging (25 ré-échantillonnages des courses)
    rng = np.random.default_rng(2026)
    races_fit = np.unique(race[ifit])
    pb = np.zeros(len(ite))
    for _ in range(25):
        tir = rng.choice(races_fit, size=len(races_fit), replace=True)
        poids = np.bincount(tir, minlength=race.max() + 1)
        pb += pred_logit(ite, cols, fit_logit(ifit, cols, b0=b, poids=poids))
    pb /= 25
    # dose de hasard 2 : arbres régularisés sur les mêmes critères, mélangés au logit (poids choisi sur la validation)
    gbcols = cols
    gb = HistGradientBoostingClassifier(max_iter=300, max_depth=5, learning_rate=0.05, min_samples_leaf=300, l2_regularization=1.0, random_state=0)
    gb.fit(XM.loc[itr, gbcols], y[itr])
    pv_l = pred_logit(iva, cols, fit_logit(itr, cols))
    pv_g = gb.predict_proba(XM.loc[iva, gbcols])[:, 1]; pv_g = pv_g / pd.Series(pv_g).groupby(race[iva]).transform("sum").values
    ws = [0, .1, .2, .3, .4, .5]
    lls = [ll(iva, (1 - w) * pv_l + w * pv_g) for w in ws]
    wbest = ws[int(np.argmin(lls))]
    gb.fit(XM.loc[ifit, gbcols], y[ifit])
    pt_g = gb.predict_proba(XM.loc[ite, gbcols])[:, 1]; pt_g = pt_g / pd.Series(pt_g).groupby(race[ite]).transform("sum").values
    pt_l = pred_logit(ite, cols, b)
    ref = "p_depart" if depart_ok else "p_matin"
    cote_jeu = "cote_direct" if depart_ok else "cote_reference"
    for idx, nm in [(ite, "test 6 mois")]:
        resultats.append(dict(contexte=contexte, jeu=nm, **score(idx, d.loc[idx, ref].values, "Méthode actuelle (cote corrigée)", cote_jeu)))
        resultats.append(dict(contexte=contexte, jeu=nm, **score(idx, pt_l, f"Équation ({len(sel)} critères)", cote_jeu)))
        resultats.append(dict(contexte=contexte, jeu=nm, **score(idx, pb, "Équation + bagging (hasard)", cote_jeu)))
        resultats.append(dict(contexte=contexte, jeu=nm, **score(idx, (1 - wbest) * pb + wbest * pt_g, f"Équation + bagging + arbres ({wbest:.0%})", cote_jeu)))
    log(f"[{contexte}] critères retenus : {sel} ; poids des arbres {wbest:.0%}")
    print(coefs.round(4).to_string())
    coefs.to_csv(os.path.join(OUT, f"modele_optimal_coefficients_{contexte}_2026-12-03.csv"))
    # vérification glissante sur toute la base (équation seule, ré-entraînée chaque mois)
    mois = sorted(d.date.str[:7].unique())
    rows = []
    pw = pd.Series(np.nan, index=d.index)
    for m in mois[3:]:
        im = d.index[d.date.str[:7] == m]; itm = d.index[d.date < m + "-01"]
        bm = fit_logit(itm, cols, b0=b)
        pw.loc[im] = pred_logit(im, cols, bm)
        rows.append(dict(mois=m, ll_actuel=ll(im, d.loc[im, ref].values), ll_equation=ll(im, pw.loc[im].values)))
    rows = pd.DataFrame(rows); rows["mieux"] = rows.ll_equation < rows.ll_actuel
    iw = pw.dropna().index
    resultats.append(dict(contexte=contexte, jeu=f"glissant {mois[3]} -> {mois[-1]}", **score(iw, d.loc[iw, ref].values, "Méthode actuelle (cote corrigée)", cote_jeu)))
    resultats.append(dict(contexte=contexte, jeu=f"glissant {mois[3]} -> {mois[-1]}", **score(iw, pw.loc[iw].values, f"Équation ({len(sel)} critères)", cote_jeu)))
    log(f"[{contexte}] glissant : l'équation fait mieux {rows.mieux.sum()}/{len(rows)} mois")
    rows.to_csv(os.path.join(OUT, f"modele_optimal_glissant_{contexte}_2026-12-03.csv"), index=False)

o = pd.DataFrame(resultats)
print(o.to_string(index=False))
o.to_csv(os.path.join(OUT, "modele_optimal_2026-12-03.csv"), index=False)
json.dump(choix, open(os.path.join(OUT, "modele_optimal_criteres_2026-12-03.json"), "w"), ensure_ascii=False, indent=1)
