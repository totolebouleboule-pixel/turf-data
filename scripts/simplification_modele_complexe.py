"""Du modèle complexe « 100 % » à un modèle simple et cohérent (03/12/2026).

Protocole (les résultats de la période de test restent masqués jusqu'à la fin) :
  A1 = déc. 2024 -> fév. 2026 : apprentissage
  A2 = mars -> mai 2026      : choix des simplifications (validation)
  B  = juin -> déc. 2026     : test final, résultats utilisés une seule fois, à la toute fin
Étapes : (1) arbres très complexes (100 % sur A1) ; (2) chemin de régularisation jusqu'au modèle
le plus simple qui prévoit le mieux A2 ; (3) contraintes de cohérence (sens des effets) et élagage
des critères inutiles ; (4) logique extraite : importance et forme de chaque critère ;
(5) équation simple (logit conditionnel à morceaux) tirée de cette logique ; (6) test sur B contre
le modèle actuel (équation officielle de config/reglages.json), au départ et le matin.
"""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import partial_dependence

sys.path.insert(0, os.path.dirname(__file__))
import features as F

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "journal/tests")
REG = json.load(open(os.path.join(ROOT, "config/reglages.json")))
EXP = REG["marche"]["exposant_biais_favori_outsider"]
V0, CUT = "2026-03-01", "2026-06-01"
T0 = time.time()
pd.set_option("display.width", 250)


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


# ------------------------------------------------------------------ données (sans fuite)
fs = sorted(glob.glob(os.path.join(ROOT, "data/*.csv.gz"))) + sorted(glob.glob(os.path.join(ROOT, "data/quotidien/*.csv")))
raw = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
tmp = "/tmp/simplif_all.csv"; raw.to_csv(tmp, index=False); d = F.load(tmp); os.remove(tmp)
d["fam"] = np.where(d.discipline.eq("PLAT"), "PLAT", np.where(d.discipline.isin(["ATTELE", "MONTE"]), "TROT", "OBSTACLE"))
ok = (d.cote_direct > 1).groupby(d.race).transform("all") & (d.cote_reference > 1).groupby(d.race).transform("all")
d = d[ok.values].sort_values(["date", "race", "num"]).reset_index(drop=True)
a = d.fam.map(EXP).values
for c, nm in [("cote_reference", "p_matin"), ("cote_direct", "p_depart")]:
    w = (1 / d[c].values) ** a
    d[nm] = w / pd.Series(w).groupby(d.race.values).transform("sum").values
d["drift"] = d.cote_direct / d.cote_reference - 1
d["etranger"] = (d.pays.fillna("FRANCE") != "FRANCE").astype(float)
d["handicap"] = (d.libelle.fillna("") + " " + d.conditions.fillna("")).str.upper().str.contains("HANDICAP").astype(float)


def rolling_rate(key, k=20):
    g = d.groupby([key, "fam", "date"], sort=True).agg(w=("win", "sum"), n=("win", "size")).reset_index()
    g["cw"] = g.groupby([key, "fam"]).w.cumsum() - g.w
    g["cn"] = g.groupby([key, "fam"]).n.cumsum() - g.n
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
d["lp"] = np.log(d.p_depart); d["lpr"] = np.log(d.p_matin); d["drift_l"] = np.log(d.cote_direct / d.cote_reference)
d["mkt_rank"] = d.groupby("race").cote_direct.rank(); d["ref_rank"] = d.groupby("race").cote_reference.rank()
d["is_plat"] = (d.fam == "PLAT").astype(float); d["is_trot"] = (d.fam == "TROT").astype(float)
d["ldist"] = np.log(d.distance.astype(float).clip(800, 8000))
NUM = ["lp", "lpr", "drift_l", "form_decay", "reg", "form_long", "car_win", "car_place", "lg_gains", "jock_rate", "ent_rate",
       "n_mus", "age", "log_repos", "draw_rel", "rel_weight"]
for c in NUM:
    d[c + "_r"] = d[c] - d.groupby("race")[c].transform("mean")
OTHER = ["mkt_rank", "ref_rank", "last_top3", "last_win", "inconnu_base", "n", "is_plat", "is_trot", "ldist", "etranger", "handicap"]
ALL = NUM + [c + "_r" for c in NUM] + OTHER
DEPART_ONLY = {"lp", "lp_r", "drift_l", "drift_l_r", "mkt_rank"}
FEATS = {"depart": ALL, "matin": [c for c in ALL if c not in DEPART_ONLY]}
MONO_POS = {"depart": {"lp", "lp_r", "jock_rate", "jock_rate_r", "ent_rate", "ent_rate_r", "lg_gains_r", "car_win_r"},
            "matin": {"lpr", "lpr_r", "jock_rate", "jock_rate_r", "ent_rate", "ent_rate_r", "lg_gains_r", "car_win_r"}}
MONO_NEG = {"depart": {"mkt_rank", "drift_l", "drift_l_r"}, "matin": {"ref_rank"}}
race = pd.factorize(d.race)[0]; y = d.win.values.astype(float)
iA1 = np.flatnonzero((d.date < V0).values); iA2 = np.flatnonzero(((d.date >= V0) & (d.date < CUT)).values)
iA = np.flatnonzero((d.date < CUT).values); iB = np.flatnonzero((d.date >= CUT).values)
log(f"{d.race.nunique()} courses | A1 {len(np.unique(race[iA1]))}, A2 {len(np.unique(race[iA2]))}, B (masqué) {len(np.unique(race[iB]))}")


def norm(p, idx):
    return p / pd.Series(p).groupby(race[idx]).transform("sum").values


def score(idx, p, cote_jeu="cote_direct"):
    t = d.iloc[idx][["race", "win", "cote_direct", "cote_reference"]].assign(p=p)
    top = t.loc[t.groupby("race").p.idxmax()]
    ll = -np.log(np.clip(t.p[t.win == 1], 1e-9, None)).sum() / t.race.nunique()
    g = t.groupby(pd.cut(t.p, [0, .02, .05, .1, .15, .2, .3, .4, .5, .6, 1]), observed=True).agg(n=("win", "size"), w=("win", "mean"), pm=("p", "mean"))
    vb = t[(t.p * t[cote_jeu] >= 1.2) & (t.cote_direct <= 20)]
    return dict(courses=t.race.nunique(), gagnants_1er=round(top.win.mean(), 4), rendement_1er=round((top.win * top.cote_direct).mean() - 1, 4),
                logloss=round(ll, 4), err_calib=round((g.n * (g.w - g.pm).abs()).sum() / g.n.sum(), 4),
                paris_valeur=len(vb), rendement_valeur=round((vb.win * vb.cote_direct).sum() / max(len(vb), 1) - 1, 4))


CONFIGS = [("C0 très complexe (vise 100 %)", dict(max_iter=2000, max_leaf_nodes=255, max_depth=None, min_samples_leaf=1, learning_rate=0.1, l2_regularization=0.0)),
           ("C1", dict(max_iter=800, max_leaf_nodes=63, min_samples_leaf=20, learning_rate=0.1, l2_regularization=0.0)),
           ("C2", dict(max_iter=400, max_leaf_nodes=31, min_samples_leaf=100, learning_rate=0.05, l2_regularization=1.0)),
           ("C3", dict(max_iter=300, max_leaf_nodes=15, min_samples_leaf=300, learning_rate=0.05, l2_regularization=1.0)),
           ("C4", dict(max_iter=300, max_leaf_nodes=7, min_samples_leaf=1000, learning_rate=0.05, l2_regularization=1.0))]


def gb(params, cols, ctx, mono=False):
    cst = [1 if c in MONO_POS[ctx] else (-1 if c in MONO_NEG[ctx] else 0) for c in cols] if mono else None
    return HistGradientBoostingClassifier(early_stopping=False, random_state=0, monotonic_cst=cst, **params)


# ---------------------------------------------------------- logit conditionnel (équations)
def fit_logit(Xm, idx, l2=1e-4):
    Xa = Xm[idx]; r = pd.factorize(race[idx])[0]; yy = y[idx]; R = r.max() + 1; win = yy == 1

    def f(b):
        u = Xa @ b; mx = np.full(R, -np.inf); np.maximum.at(mx, r, u); u = u - mx[r]
        e = np.exp(u); s = np.bincount(r, e, minlength=R)
        return -(u[win] - np.log(s[r[win]])).sum() / R + l2 * b @ b, -(Xa[win].sum(0) - (e / s[r]) @ Xa) / R + 2 * l2 * b
    b0 = np.zeros(Xm.shape[1]); b0[:3] = 1.0
    return minimize(f, b0, jac=True, method="L-BFGS-B").x


def pred_logit(Xm, idx, b):
    u = Xm[idx] @ b; u = u - pd.Series(u).groupby(race[idx]).transform("max").values
    e = np.exp(u); return e / pd.Series(e).groupby(race[idx]).transform("sum").values


def zr(col):
    x = d[col].astype(float); g = x.groupby(race)
    return ((x - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0).clip(-4, 4).values


def officielle(ctx):
    co = REG["modele_optimal"][ctx]["coefficients"]
    cols = {}
    for f in ["PLAT", "TROT", "OBSTACLE"]:
        m = (d.fam == f).values
        cols[f"lp_depart_{f}"] = d.lp.values * m; cols[f"lp_matin_{f}"] = d.lpr.values * m
    cols["lp_matin_carre"] = d.lpr.values ** 2
    cols["regularite_z"] = zr("reg"); cols["jockey_z"] = zr("jock_rate"); cols["classe_gains_z"] = zr("lg_gains"); cols["age_z"] = zr("age")
    cols["baisse_forte"] = (d.drift < -0.4).values.astype(float); cols["hausse_forte"] = (d.drift > 1).values.astype(float)
    cols["drift_log"] = np.log1p(d.drift.clip(-0.9, 5)).values
    u = sum(v * cols[k] for k, v in co.items())
    u = u - pd.Series(u).groupby(race).transform("max").values; e = np.exp(u)
    return e / pd.Series(e).groupby(race).transform("sum").values


resultats, logique = [], {}
for ctx in ["depart", "matin"]:
    cols = FEATS[ctx]; cote_jeu = "cote_direct" if ctx == "depart" else "cote_reference"
    XA1, XA2 = d.loc[iA1, cols], d.loc[iA2, cols]
    chemin = []
    modeles = {}
    for nm, prm in CONFIGS:
        m = gb(prm, cols, ctx).fit(XA1, y[iA1]); modeles[nm] = (m, cols, False)
        s1 = score(iA1, norm(m.predict_proba(XA1)[:, 1], iA1)); s2 = score(iA2, norm(m.predict_proba(XA2)[:, 1], iA2))
        chemin.append(dict(contexte=ctx, modele=nm, gagnants_A1=s1["gagnants_1er"], logloss_A1=s1["logloss"], gagnants_A2=s2["gagnants_1er"], logloss_A2=s2["logloss"]))
        log(f"[{ctx}] {nm:30s} A1 {s1['gagnants_1er']:.1%} / {s1['logloss']:.4f} | A2 {s2['gagnants_1er']:.1%} / {s2['logloss']:.4f}")
    # C5 : C3 + contraintes de cohérence (sens des effets imposé)
    nm = "C5 = C3 + cohérence"
    m5 = gb(CONFIGS[3][1], cols, ctx, mono=True).fit(XA1, y[iA1]); modeles[nm] = (m5, cols, True)
    p2 = norm(m5.predict_proba(XA2)[:, 1], iA2); s2 = score(iA2, p2); s1 = score(iA1, norm(m5.predict_proba(XA1)[:, 1], iA1))
    chemin.append(dict(contexte=ctx, modele=nm, gagnants_A1=s1["gagnants_1er"], logloss_A1=s1["logloss"], gagnants_A2=s2["gagnants_1er"], logloss_A2=s2["logloss"]))
    log(f"[{ctx}] {nm:30s} A1 {s1['gagnants_1er']:.1%} / {s1['logloss']:.4f} | A2 {s2['gagnants_1er']:.1%} / {s2['logloss']:.4f}")
    # importance de chaque critère pour C5 sur A2 (permutation), puis élagage
    base_ll = s2["logloss"]; rng = np.random.default_rng(0); imp = {}
    for c in cols:
        Xp = XA2.copy(); Xp[c] = rng.permutation(Xp[c].values)
        imp[c] = score(iA2, norm(m5.predict_proba(Xp)[:, 1], iA2))["logloss"] - base_ll
    imp = pd.Series(imp).sort_values(ascending=False)
    garde = [c for c in cols if imp[c] > 0.0002]
    nm = f"C6 = C5 élagué ({len(garde)} critères)"
    m6 = gb(CONFIGS[3][1], garde, ctx, mono=True).fit(d.loc[iA1, garde], y[iA1]); modeles[nm] = (m6, garde, True)
    s1 = score(iA1, norm(m6.predict_proba(d.loc[iA1, garde])[:, 1], iA1)); s2 = score(iA2, norm(m6.predict_proba(d.loc[iA2, garde])[:, 1], iA2))
    chemin.append(dict(contexte=ctx, modele=nm, gagnants_A1=s1["gagnants_1er"], logloss_A1=s1["logloss"], gagnants_A2=s2["gagnants_1er"], logloss_A2=s2["logloss"]))
    log(f"[{ctx}] {nm:30s} A1 {s1['gagnants_1er']:.1%} / {s1['logloss']:.4f} | A2 {s2['gagnants_1er']:.1%} / {s2['logloss']:.4f}")
    ch = pd.DataFrame(chemin)
    # choix sur A2 : meilleure logloss ; à 0,0005 près, on préfère le plus simple et cohérent (ordre : C6, C5, C4, C3...)
    best = ch.logloss_A2.min()
    pref = [r for r in ch.modele[::-1] if ch.set_index("modele").loc[r, "logloss_A2"] <= best + 0.0005]
    choisi = pref[0]
    log(f"[{ctx}] modèle simplifié retenu sur A2 : {choisi}")
    mC, colsC, monoC = modeles[choisi]
    # logique extraite : forme des principaux critères (dépendance partielle, sur un échantillon de A2)
    samp = d.loc[iA2, colsC].sample(20000, random_state=0)
    samp = samp.fillna(samp.median())  # la grille de dépendance partielle ne gère pas les valeurs manquantes
    formes = {}
    for c in imp.index[:8]:
        if c not in colsC: continue
        pdp = partial_dependence(mC, samp, [colsC.index(c)], grid_resolution=5, kind="average")
        g = pdp["grid_values"][0] if "grid_values" in pdp else pdp["values"][0]
        v = pdp["average"][0]
        sens = "monte" if v[-1] > v[0] * 1.05 else ("descend" if v[-1] < v[0] * 0.95 else "plat")
        formes[c] = dict(importance=round(float(imp[c]), 5), sens=sens, grille=[round(float(x), 3) for x in g], proba=[round(float(x), 4) for x in v])
    logique[ctx] = dict(chemin=chemin, choisi=choisi, criteres_gardes=colsC, importance=imp.round(5).to_dict(), formes=formes)
    print(f"\n[{ctx}] Importance des critères (perte de précision sur A2 si on les mélange) :")
    print(imp.head(15).round(5).to_string())
    print(f"[{ctx}] Forme des principaux critères dans le modèle retenu :")
    for c, f_ in formes.items():
        print(f"   {c:14s} {f_['sens']:8s} grille {f_['grille']} -> probabilité moyenne {f_['proba']}")
    # ------------------------------------------- équation simple tirée de cette logique (à morceaux)
    lead = "lp" if ctx == "depart" else "lpr"
    cand = []
    for c in imp.index:  # critères utiles, sous leur nom de base (c et c_r donnent la même variable centrée-réduite)
        b_ = c[:-2] if c.endswith("_r") else c
        if imp[c] > 0.0002 and b_ not in (lead, "mkt_rank", "ref_rank", "is_plat", "is_trot", "n", "ldist", "etranger", "handicap") and b_ not in cand:
            cand.append(b_)
    def eq_design(feats):
        cols_ = []
        for f in ["PLAT", "TROT", "OBSTACLE"]:
            cols_.append(d[lead].values * (d.fam == f).values)
        cols_.append(d[lead].values ** 2)
        for c in feats:
            z = zr(c)
            cols_ += [z, np.maximum(0, z + 1), np.maximum(0, z), np.maximum(0, z - 1)]
        return np.column_stack(cols_)
    best_k, best_ll = 0, None
    for k in [0, 2, 4, 6, 8]:
        Xm = eq_design(cand[:k]); b = fit_logit(Xm, iA1)
        v = score(iA2, pred_logit(Xm, iA2, b))["logloss"]
        log(f"[{ctx}] équation à morceaux, {k} critères ({', '.join(cand[:k])}) : logloss A2 {v:.4f}")
        if best_ll is None or v < best_ll - 0.0003: best_k, best_ll = k, v
    feats_eq = cand[:best_k]; logique[ctx]["equation_criteres"] = feats_eq
    # ------------------------------------------- TEST FINAL sur B (résultats démasqués ici seulement)
    XmE = eq_design(feats_eq); bE = fit_logit(XmE, iA)
    PARAMS = {n.split(" ")[0]: prm for n, prm in CONFIGS}
    prmC = PARAMS.get(choisi.split(" ")[0], PARAMS["C3"])  # C5 et C6 reprennent les réglages de C3
    mC_full = gb(prmC, colsC, ctx, mono=monoC).fit(d.loc[iA, colsC], y[iA])
    m0_full = gb(CONFIGS[0][1], cols, ctx).fit(d.loc[iA, cols], y[iA])
    ref = d.p_depart.values if ctx == "depart" else d.p_matin.values
    pof = officielle(ctx)
    preds = {"Marché (cote corrigée)": ref[iB], "Équation officielle (actuelle)": pof[iB],
             "Modèle complexe 100 %": norm(m0_full.predict_proba(d.loc[iB, cols])[:, 1], iB),
             f"Nouveau modèle simplifié ({choisi.split(' ')[0]}, {len(colsC)} critères)": norm(mC_full.predict_proba(d.loc[iB, colsC])[:, 1], iB),
             f"Nouvelle équation ({len(feats_eq)} critères + cote)": pred_logit(XmE, iB, bE)}
    pA = norm(m0_full.predict_proba(d.loc[iA, cols])[:, 1], iA)
    resultats.append(dict(contexte=ctx, modele="Modèle complexe 100 % (sur ses propres courses A)", **score(iA, pA, cote_jeu)))
    for lab, p in preds.items():
        resultats.append(dict(contexte=ctx, modele=lab, **score(iB, p, cote_jeu)))
    # mois par mois contre l'équation officielle
    mois = sorted(d.date.iloc[iB].str[:7].unique())
    for lab in list(preds)[3:]:
        mieux = 0
        for mo in mois:
            sel = np.flatnonzero(d.date.iloc[iB].str[:7].values == mo)
            yy = y[iB][sel] == 1; nr = len(np.unique(race[iB][sel]))
            mieux += (-np.log(preds[lab][sel][yy]).sum() / nr) < (-np.log(pof[iB][sel][yy]).sum() / nr)
        logique[ctx][f"mois_mieux_que_officielle::{lab}"] = f"{mieux}/{len(mois)}"
        log(f"[{ctx}] {lab} : meilleur que l'équation officielle {mieux} mois sur {len(mois)}")

o = pd.DataFrame(resultats)
print("\n=== TEST FINAL sur les 6 mois masqués (juin -> déc. 2026) ===")
print(o.to_string(index=False))
o.to_csv(os.path.join(OUT, "simplification_test_final_2026-12-03.csv"), index=False)
json.dump(logique, open(os.path.join(OUT, "simplification_logique_2026-12-03.json"), "w"), ensure_ascii=False, indent=1, default=str)
log("terminé")
