import os, sys, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
sys.path.insert(0, os.path.dirname(__file__))
from features import load

CUT = "2026-06-01"
d = load(os.environ.get("TURF_CSV", "data/historique_2024-12-02_2026-12-01.csv.gz"))
d["fam"] = np.select([d.discipline == "PLAT", d.discipline.isin(["ATTELE", "MONTE"])], ["PLAT", "TROT"], "OBSTACLE")
# all runners priced
ok = d.groupby("race").cote_direct.transform(lambda s: (s.notna() & (s > 1)).all())
d = d[ok & (d.n >= 4)].copy()
d = d.sort_values(["race", "num"]).reset_index(drop=True)
d["lp"] = np.log(d.p_cote_direct)

# leakage-free jockey / trainer rolling win rate (strictly earlier dates)
for who in ["jockey", "entraineur"]:
    g = d.sort_values("date")
    day = g.groupby([who, "date"]).agg(w=("win", "sum"), s=("win", "size")).reset_index().sort_values([who, "date"])
    day["cw"] = day.groupby(who).w.cumsum() - day.w
    day["cs"] = day.groupby(who).s.cumsum() - day.s
    d = d.merge(day[[who, "date", "cw", "cs"]], on=[who, "date"], how="left")
    d[{"jockey": "jock_rate", "entraineur": "ent_rate"}[who]] = (d.cw + 1) / (d.cs + 10)  # shrunk towards 10%
    d = d.drop(columns=["cw", "cs"])
d = d.sort_values(["race", "num"]).reset_index(drop=True)
print("courses retenues (toutes cotes connues):", d.race.nunique(), "| partants:", len(d))
print(d.groupby("fam").race.nunique().to_dict())


# ---------- fast conditional logit ----------
class CL:
    def __init__(self, df, cols):
        self.cols = cols
        X = df[cols].astype(float).values.copy()
        r = df.race.values
        _, start = np.unique(r, return_index=True)
        self.start = np.sort(start)
        idx = np.repeat(np.arange(len(self.start)), np.diff(np.append(self.start, len(r))))
        self.idx = idx
        # centre within race
        cnt = np.bincount(idx)
        for j in range(X.shape[1]):
            col = np.nan_to_num(X[:, j], nan=np.nan)
            m = np.isnan(col)
            col[m] = 0
            mean = np.bincount(idx, col) / np.maximum(np.bincount(idx, ~m), 1)
            col = np.where(m, 0, col - mean[idx])
            X[:, j] = col
        self.X = X
        self.y = df.win.values.astype(float)

    def nll(self, b, l2=1e-3):
        u = self.X @ b
        mx = np.maximum.reduceat(u, self.start)
        e = np.exp(u - mx[self.idx])
        den = np.add.reduceat(e, self.start)
        p = e / den[self.idx]
        ll = -(self.y * (u - mx[self.idx] - np.log(den[self.idx]))).sum()
        g = -(self.X * (self.y - p)[:, None]).sum(0)
        nr = len(self.start)
        return ll / nr + l2 * b @ b, g / nr + 2 * l2 * b

    def fit(self):
        res = minimize(self.nll, np.zeros(self.X.shape[1]), jac=True, method="L-BFGS-B")
        self.b = res.x
        return res.x

    def proba(self, b=None):
        b = self.b if b is None else b
        u = self.X @ b
        mx = np.maximum.reduceat(u, self.start)
        e = np.exp(u - mx[self.idx])
        return e / np.add.reduceat(e, self.start)[self.idx]


def metr(df, p):
    t = df.assign(p=p)
    ll = -np.log(np.clip(t.loc[t.win == 1, "p"], 1e-9, 1)).sum() / t.race.nunique()
    top = t.loc[t.groupby("race").p.idxmax()]
    return ll, top.win.mean(), top.top3.mean()


def roi(df):
    return (df.win * df.cote_direct).sum() / max(len(df), 1) - 1


out = {}
fund_cols_base = ["form_decay", "reg", "last_top3", "form_long", "car_win", "car_place", "rel_gains", "age_rel", "jock_rate", "ent_rate", "n_mus"]
for fam in ["PLAT", "TROT", "OBSTACLE"]:
    f = d[d.fam == fam]
    tr, te = f[f.date < CUT], f[f.date >= CUT]
    print(f"\n================ {fam} : train {tr.race.nunique()} courses / test {te.race.nunique()} courses ================")
    res = {}
    # 1 favourite & calibration
    fav = te.loc[te.groupby("race").cote_direct.idxmin()]
    print(f"Favori (test) : gagne {fav.win.mean():.1%}, placé (top3) {fav.top3.mean():.1%}, rendement gagnant {roi(fav):+.1%}")
    # 2 FLB
    m_tr = CL(tr, ["lp"]); a = m_tr.fit()[0]
    m_te = CL(te, ["lp"])
    ll0 = metr(te, m_te.proba(np.array([1.0])))
    ll1 = metr(te, m_te.proba(np.array([a])))
    print(f"Biais favori-outsider : exposant {a:.3f} | test logloss {ll0[0]:.4f} -> {ll1[0]:.4f}")
    res["alpha"] = round(float(a), 3)
    # 3 ROI by odds bucket
    bins = [1, 2, 3, 5, 8, 12, 20, 35, 1000]
    for nm, s in [("train", tr), ("test", te)]:
        b = pd.cut(s.cote_direct, bins)
        t = s.groupby(b, observed=True).apply(lambda x: pd.Series({"n": len(x), "gagne": x.win.mean(), "attendu": x.p_cote_direct.mean(), "rendement": roi(x)}), include_groups=False)
        print(f"Rendement par tranche de cote ({nm})"); print(t.round(3).to_string())
    # 4 morning + drift
    s_tr = tr.copy(); s_te = te.copy()
    s_tr = s_tr[s_tr.groupby("race").cote_reference.transform(lambda x: (x.notna() & (x > 1)).all())]
    s_te = s_te[s_te.groupby("race").cote_reference.transform(lambda x: (x.notna() & (x > 1)).all())]
    for s in (s_tr, s_te):
        s["lpr"] = np.log(s.p_cote_reference)
        s["drift_l"] = np.log(s.cote_direct / s.cote_reference)
    mm = CL(s_tr, ["lpr"]); mm.fit(); mmt = CL(s_te, ["lpr"])
    print(f"Cote du matin seule (test) : logloss {metr(s_te, mmt.proba(mm.b))[0]:.4f} | 1er choix gagne {metr(s_te, mmt.proba(mm.b))[1]:.1%}")
    # 5 fundamentals
    cols = fund_cols_base + (["rel_weight", "draw_rel"] if fam != "TROT" else [])
    fm = CL(tr, cols); fm.fit()
    fmt = CL(te, cols)
    lf = metr(te, fmt.proba(fm.b))
    print(f"Critères sans cote (test) : logloss {lf[0]:.4f} | 1er choix gagne {lf[1]:.1%} | placé {lf[2]:.1%}")
    print("  coefficients (standardisés par course, non normalisés) :", {c: round(float(v), 3) for c, v in zip(cols, fm.b)})
    print(f"Cote seule (test) : logloss {ll1[0]:.4f} | 1er choix gagne {ll1[1]:.1%} | placé {ll1[2]:.1%}")
    res["coef_criteres"] = {c: round(float(v), 3) for c, v in zip(cols, fm.b)}
    # 6 Benter two stage: stage1 on early train, stage2 on late train
    dates = sorted(tr.date.unique()); c1 = dates[len(dates) // 2]
    a_, b_ = tr[tr.date < c1], tr[tr.date >= c1]
    f1 = CL(a_, cols); f1.fit()
    b2 = b_.copy(); b2["fund"] = CL(b_, cols).proba(f1.b); b2["fund"] = np.log(b2.fund)
    t2 = te.copy(); t2["fund"] = np.log(CL(te, cols).proba(f1.b))
    st = CL(b2, ["lp", "fund"]); w = st.fit()
    stt = CL(t2, ["lp", "fund"]); pc = stt.proba(w)
    lc = metr(te, pc)
    print(f"Benter cote+critères (test) : poids cote {w[0]:.3f}, poids critères {w[1]:.3f} | logloss {lc[0]:.4f} (cote seule {ll1[0]:.4f}) | 1er choix gagne {lc[1]:.1%}")
    res["benter"] = [round(float(w[0]), 3), round(float(w[1]), 3)]
    # with drift (morning odds + drift is only available at race time; final odds already include it)
    # 7 value bets on test
    tt = te.assign(pc=pc)
    for thr in [1.05, 1.10, 1.20, 1.30]:
        for cmax in [5, 10, 20]:
            vb = tt[(tt.pc * tt.cote_direct > thr) & (tt.cote_direct <= cmax)]
            if len(vb) >= 30:
                print(f"  paris valeur seuil {thr} cote<= {cmax}: {len(vb)} paris, gagne {vb.win.mean():.1%}, rendement {roi(vb):+.1%}")
    # same on train (stage2 period) to see if stable
    bb = b_.assign(pc=st.proba(w))
    vb = bb[(bb.pc * bb.cote_direct > 1.10) & (bb.cote_direct <= 20)]
    print(f"  (contrôle période d'entraînement 2 : seuil 1.10 cote<=20 : {len(vb)} paris, rendement {roi(vb):+.1%})")
    # 8 Harville lambda
    rows = []
    for race, g in f.groupby("race"):
        if (g.place_arrivee == 1).sum() == 1 and (g.place_arrivee == 2).sum() == 1:
            rest = g[g.place_arrivee != 1]
            rows.append((rest.p_cote_direct.values, (rest.place_arrivee == 2).values, race >= CUT))
    def ll2(lam, sel):
        s = 0
        for p, y, _ in sel:
            q = p ** lam; s -= np.log(q[y][0] / q.sum())
        return s / len(sel)
    trr = [r for r in rows if not r[2]]; ter = [r for r in rows if r[2]]
    lam = minimize_scalar(lambda l: ll2(l, trr), bounds=(0.3, 1.5), method="bounded").x
    print(f"Harville λ (2e place) : {lam:.3f} | test logloss λ=1 {ll2(1, ter):.4f} -> λ {ll2(lam, ter):.4f}")
    res["lambda"] = round(float(lam), 3)
    # 9 pockets: country x odds bucket and hippodrome, stable on train & test
    for key in ["pays", "hippodrome"]:
        g1 = tr.assign(b=pd.cut(tr.cote_direct, [1, 3, 6, 10, 20])).groupby([key, "b"], observed=True)
        g2 = te.assign(b=pd.cut(te.cote_direct, [1, 3, 6, 10, 20])).groupby([key, "b"], observed=True)
        a1 = g1.apply(lambda x: pd.Series({"n": len(x), "r": roi(x)}), include_groups=False)
        a2 = g2.apply(lambda x: pd.Series({"n": len(x), "r": roi(x)}), include_groups=False)
        j = a1.join(a2, lsuffix="_train", rsuffix="_test", how="inner")
        j = j[(j.n_train >= 300) & (j.n_test >= 100)]
        cand = j[(j.r_train > 0.05)].sort_values("r_train", ascending=False)
        print(f"Poches rentables à l'entraînement par {key} (n>=300) et leur résultat en test :")
        print(cand.head(10).round(3).to_string() if len(cand) else "  aucune")
    out[fam] = res

json.dump(out, open("resultats_calibration.json", "w"), indent=1, ensure_ascii=False)
d.to_pickle("d.pkl")
