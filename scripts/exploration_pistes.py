"""Exploration de toutes les pistes mathématiques (03/12/2026).

Principe « triche contrôlée » : on cherche librement des schémas sur la période A
(déc. 2024 -> mai 2026, résultats connus), puis on juge chaque schéma sur la période B
(juin -> déc. 2026), jamais regardée pendant la recherche. Correction de Bonferroni pour le
nombre de tests. Deux questions distinctes :
  - information : le schéma prédit-il mieux que le marché (gagnants réels contre attendus) ?
  - rentabilité : le schéma bat-il aussi le prélèvement du PMU (rendement > 0 sur A et B) ?
Pistes : numérologie, séries et hasard (série de défaites, jour, Fourier, autocorrélation,
Hurst), chaînes de Markov (musique), entropie et information (Kullback-Leibler), graphe des
confrontations (Elo), profils de courses (k-moyennes), recherche massive de règles (data
snooping), théorie de l'information de Kelly, simulations de bankroll et de martingale.
Usage : python scripts/exploration_pistes.py   (sorties dans journal/tests/)
"""
import glob, json, os, re, sys, time
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, chisquare
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.dirname(__file__))
import features as F

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "journal/tests")
REG = json.load(open(os.path.join(ROOT, "config/reglages.json")))
EXP = REG["marche"]["exposant_biais_favori_outsider"]
CUT = "2026-06-01"
T0 = time.time()
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


# ------------------------------------------------------------------ données
fs = sorted(glob.glob(os.path.join(ROOT, "data/*.csv.gz"))) + sorted(glob.glob(os.path.join(ROOT, "data/quotidien/*.csv")))
raw = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
tmp = "/tmp/explo_all.csv"; raw.to_csv(tmp, index=False)
d = F.load(tmp); os.remove(tmp)
d["fam"] = np.where(d.discipline.eq("PLAT"), "PLAT", np.where(d.discipline.isin(["ATTELE", "MONTE"]), "TROT", "OBSTACLE"))
d = d.sort_values(["date", "reunion", "course", "num"]).reset_index(drop=True)
dt = pd.to_datetime(d.date)
d["periode"] = np.where(d.date < CUT, "A", "B")
d["dow"] = dt.dt.dayofweek; d["jour"] = dt.dt.day; d["mois"] = dt.dt.month
d["etranger"] = (d.pays.fillna("FRANCE") != "FRANCE").astype(int)
d["handicap"] = (d.libelle.fillna("") + " " + d.conditions.fillna("")).str.upper().str.contains("HANDICAP").astype(int)
d["full"] = ((d.cote_direct > 1).groupby(d.race).transform("all") & (d.cote_reference > 1).groupby(d.race).transform("all")).values
a = d.fam.map(EXP).values
for col, nm in [("cote_direct", "p"), ("cote_reference", "pm")]:
    w = np.where(d.full, (1 / d[col].where(d.full, 2.0)) ** a, np.nan)
    d[nm] = w / pd.Series(w).groupby(d.race.values).transform("sum").values
d["drift"] = d.cote_direct / d.cote_reference - 1
d["rang"] = d.groupby("race").p.rank(ascending=False, method="first")
log(f"Base : {d.race.nunique()} courses ({d[d.full].race.nunique()} avec toutes les cotes), {len(d)} partants")

WIN, P, COTE, PER, FULL = d.win.values, d.p.values, d.cote_direct.values, d.periode.values, d.full.values
RES = []


def test(famille, hyp, mask):
    mask = np.asarray(mask, dtype=bool) & FULL
    row = dict(famille=famille, hypothese=hyp)
    for per in ["A", "B"]:
        s = mask & (PER == per)
        n = int(s.sum()); W = WIN[s].sum(); p = P[s]; E = p.sum(); V = (p * (1 - p)).sum()
        row.update({f"n{per}": n, f"gagne{per}": W / n if n else np.nan, f"attendu{per}": E / n if n else np.nan,
                    f"ratio{per}": W / E if E > 0 else np.nan, f"z{per}": (W - E) / np.sqrt(V) if V > 0 else np.nan,
                    f"roi{per}": (WIN[s] * COTE[s]).sum() / n - 1 if n else np.nan})
    RES.append(row)


fav = (d.rang.values == 1)

# ------------------------------------------------------- 1. numérologie
num = d.num.values
print("\n=== 1. Numérologie : victoires par numéro, contre le hasard pur (1/partants), toutes les courses ===")
for fam in ["PLAT", "TROT"]:
    x = d[d.fam == fam]
    t = x.groupby("num").agg(courses=("win", "size"), gagnes=("win", "sum"), hasard=("n", lambda s: (1 / s).sum()))
    t["ratio_vs_hasard"] = t.gagnes / t.hasard
    print(f"-- {fam} (numéros 1 à 14)"); print(t.loc[1:14, ["courses", "gagnes", "ratio_vs_hasard"]].round(2).T.to_string())
for k in range(1, 17):
    test("Numérologie", f"numéro {k}", num == k)
test("Numérologie", "numéro = numéro de la course", num == d.course.values)
test("Numérologie", "numéro = numéro de la réunion", num == d.reunion.values)
test("Numérologie", "numéro = jour du mois", num == d.jour.values)
test("Numérologie", "numéro = mois", num == d.mois.values)
test("Numérologie", "numéro pair", num % 2 == 0)
test("Numérologie", "numéro premier", np.isin(num, [2, 3, 5, 7, 11, 13, 17, 19, 23]))
test("Numérologie", "numéro de Fibonacci", np.isin(num, [1, 2, 3, 5, 8, 13, 21]))
c = d.cote_direct.dropna(); c = c[c >= 1]
fd = c.astype(str).str.replace(".", "", regex=False).str.lstrip("0").str[0].astype(int)
obs = fd.value_counts(normalize=True).sort_index()
ben = pd.Series(np.log10(1 + 1 / np.arange(1, 10)), index=range(1, 10))
print("\n  Loi de Benford sur le premier chiffre des cotes (description, pas prédiction) :")
print(pd.DataFrame({"observé": obs, "Benford": ben}).round(3).T.to_string())

# ------------------------------------------------------- 2. séries, calendrier, Fourier
R = d[FULL & fav][["race", "date", "reunion", "course", "periode", "win", "p", "dow", "mois"]].sort_values(["date", "reunion", "course"])
pl, gl, first = [], [], []
key0 = None
for key, won in zip(zip(R.date.values, R.reunion.values), R.win.values):
    if key != key0:
        L = G = 0; key0 = key; first.append(True)
    else:
        first.append(False)
    pl.append(L); gl.append(G)
    if won: G += 1; L = 0
    else: L += 1; G = 0
R["pertes_avant"], R["gains_avant"], R["premiere"] = pl, gl, first
mp = d.race.map(R.set_index("race").pertes_avant).values
mg = d.race.map(R.set_index("race").gains_avant).values
mf = d.race.map(R.set_index("race").premiere).fillna(False).values.astype(bool)
test("Séries", "favori, premier de la réunion", fav & mf)
test("Séries", "favori après 1 défaite du favori précédent", fav & (mp == 1))
test("Séries", "favori après 2 défaites de suite", fav & (mp == 2))
test("Séries", "favori après 3 défaites ou plus", fav & (mp >= 3))
test("Séries", "favori après 1 victoire du favori précédent", fav & (mg == 1))
test("Séries", "favori après 2 victoires ou plus", fav & (mg >= 2))
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
for k in range(7):
    test("Calendrier", f"favori le {JOURS[k]}", fav & (d.dow.values == k))
for k in range(1, 13):
    test("Calendrier", f"favori au mois {k}", fav & (d.mois.values == k))
for k in range(1, 10):
    m = (d.course.values == k) if k < 9 else (d.course.values >= 9)
    test("Calendrier", f"favori de la course n°{k}{'+' if k == 9 else ''}", fav & m)


def hurst(x):
    x = np.asarray(x, float); N = len(x)
    sizes = np.unique(np.floor(np.logspace(np.log10(8), np.log10(N // 2), 12)).astype(int))
    rs = []
    for s in sizes:
        v = []
        for i in range(N // s):
            seg = x[i * s:(i + 1) * s]; y = np.cumsum(seg - seg.mean()); sd = seg.std()
            if sd > 0: v.append((y.max() - y.min()) / sd)
        rs.append(np.mean(v))
    return np.polyfit(np.log(sizes), np.log(rs), 1)[0]


print("\n=== 2. Séries temporelles du résultat des favoris (réel - attendu, par jour) ===")
rng = np.random.default_rng(0)
for per in ["A", "B"]:
    s = R[R.periode == per].groupby("date").apply(lambda x: (x.win - x.p).mean(), include_groups=False).values
    s = s - s.mean(); T = len(s)
    pw = np.abs(np.fft.rfft(s)) ** 2; fr = np.fft.rfftfreq(T)
    k = 1 + np.argmax(pw[1:]); pmax = pw[1:].max()
    perm = [np.max(np.abs(np.fft.rfft(rng.permutation(s)))[1:] ** 2) for _ in range(500)]
    acf = [np.corrcoef(s[:-l], s[l:])[0, 1] for l in range(1, 15)]
    band = 1.96 / np.sqrt(T)
    hs = hurst(s); href = [hurst(rng.permutation(s)) for _ in range(100)]
    print(f"-- période {per} : {T} jours | Fourier : cycle le plus fort {1 / fr[k]:.1f} jours, p-valeur {np.mean(np.array(perm) >= pmax):.2f} | "
          f"autocorrélations hors bande (14 décalages) : {sum(abs(x) > band for x in acf)} (attendu ~0,7 par hasard) | "
          f"Hurst {hs:.3f} (série mélangée : {np.mean(href):.3f} ± {np.std(href):.3f})")

# ------------------------------------------------------- 3. chaînes de Markov (musique)
mu = d.musique.fillna("").astype(str).str.upper().str.replace(r"\(\d+\)", "", regex=True)
toks = mu.str.findall(r"([0-9A-Z])[A-Z]")


def cat(t):
    if not isinstance(t, str): return "première course"
    if t == "1": return "gagné"
    if t in "23": return "2e-3e"
    if t in "45": return "4e-5e"
    if t in "6789": return "6e-9e"
    if t == "0": return "non classé"
    if t == "D": return "disqualifié"
    return "arrêté-tombé-autre"


c1 = toks.str[0].map(cat).values
c2 = toks.str[1].map(cat).values
for fam in ["PLAT", "TROT", "OBSTACLE"]:
    for cc in ["gagné", "2e-3e", "4e-5e", "6e-9e", "non classé", "disqualifié", "arrêté-tombé-autre", "première course"]:
        test("Markov (dernière course)", f"{fam} : dernière course = {cc}", (d.fam.values == fam) & (c1 == cc))
COARSE = {"gagné": "G", "2e-3e": "P", "4e-5e": "M", "6e-9e": "M", "non classé": "N", "disqualifié": "D", "arrêté-tombé-autre": "X", "première course": "-"}
k1 = pd.Series(c1).map(COARSE).values; k2 = pd.Series(c2).map(COARSE).values
for fam in ["PLAT", "TROT"]:
    for x1 in "GPMNDX":
        for x2 in "GPMNDX":
            m = (d.fam.values == fam) & (k1 == x1) & (k2 == x2)
            if (m & FULL & (PER == "A")).sum() >= 500:
                test("Markov (2 dernières)", f"{fam} : dernière {x1}, avant-dernière {x2}", m)

# ------------------------------------------------------- 4. entropie et information
rf = d[FULL].groupby("race").agg(n=("p", "size"), H=("p", lambda p: -(p * np.log(p)).sum()),
                                  pfav=("p", "max"), periode=("periode", "first"))
rf["Hn"] = rf.H / np.log(rf.n)
x = d[FULL].assign(kl=lambda t: t.p * np.log(t.p / t.pm))
rf["KL"] = x.groupby("race").kl.sum()
rf["gap"] = d[FULL].groupby("race").p.apply(lambda s: np.sort(s.values)[-1] - np.sort(s.values)[-2] if len(s) > 1 else np.nan)
rf["absdrift"] = d[FULL].assign(ad=lambda t: t.drift.abs()).groupby("race").ad.mean()
money = d[FULL].loc[d[FULL].groupby("race").drift.idxmin()].index
is_money = np.zeros(len(d), bool); is_money[money] = True
for col, lab in [("Hn", "entropie (incertitude)"), ("KL", "information arrivée matin -> départ (KL)"), ("gap", "écart entre les 2 premiers")]:
    q = rf.loc[rf.periode == "A", col].quantile([.2, .4, .6, .8]).values
    b = d.race.map(pd.Series(np.digitize(rf[col].values, q), index=rf.index)).values
    for k in range(5):
        test("Information", f"favori, {lab} quintile {k + 1}", fav & (b == k))
        if col == "Hn":
            test("Information", f"outsiders (p<3 %), {lab} quintile {k + 1}", (P < 0.03) & (b == k))
        if col == "KL":
            test("Information", f"cheval dont la cote baisse le plus, {lab} quintile {k + 1}", is_money & (b == k))

# ------------------------------------------------------- 5. graphe des confrontations : Elo
log("Elo : calcul séquentiel des classements")
ratings, counts = {}, {}
pre = np.full(len(d), 1500.0); prec = np.zeros(len(d))
names = d.nom.values; pos = d.place_arrivee.values.astype(float)
for idx in sorted(d.groupby("race", sort=False).indices.values(), key=lambda ix: ix[0]):
    nm = names[idx]
    r = np.array([ratings.get(k, 1500.0) for k in nm]); pre[idx] = r
    prec[idx] = [counts.get(k, 0) for k in nm]
    if len(idx) < 2: continue
    pp = np.where(np.isnan(pos[idx]), 99.0, pos[idx])
    S = ((pp[:, None] < pp[None, :]) + 0.5 * (pp[:, None] == pp[None, :])).sum(1) - 0.5
    E = (1 / (1 + 10 ** ((r[None, :] - r[:, None]) / 400))).sum(1) - 0.5
    newr = r + 32 * (S - E) / (len(idx) - 1) * 2
    for k, v in zip(nm, newr):
        ratings[k] = v; counts[k] = counts.get(k, 0) + 1
d["elo"] = pre; d["elo_n"] = prec
g = d.groupby("race").elo
d["elo_z"] = ((d.elo - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0)
known = d.elo_n.values >= 3
top_elo = (d.assign(e=np.where(known, d.elo, -1e9)).groupby("race").e.rank(ascending=False, method="first").values == 1) & known
test("Elo (confrontations)", "meilleur Elo de la course", top_elo)
test("Elo (confrontations)", "meilleur Elo, pas favori du marché", top_elo & (d.rang.values > 1))
test("Elo (confrontations)", "meilleur Elo, 4e favori ou plus loin", top_elo & (d.rang.values >= 4))
q = d.loc[(PER == "A") & FULL & known, "elo_z"].quantile([.2, .4, .6, .8]).values
b = np.digitize(d.elo_z.values, q)
for k in range(5):
    test("Elo (confrontations)", f"Elo relatif quintile {k + 1}", known & (b == k))

# ------------------------------------------------------- 6. profils de courses (k-moyennes)
rf["etranger"] = d[FULL].groupby("race").etranger.first(); rf["handicap"] = d[FULL].groupby("race").handicap.first()
fm = d[FULL].groupby("race").fam.first()
for f in ["PLAT", "TROT", "OBSTACLE"]: rf[f] = (fm == f).astype(float)
rf["ldist"] = np.log(d[FULL].groupby("race").distance.first().clip(800, 8000))
cols = ["n", "Hn", "pfav", "gap", "KL", "absdrift", "etranger", "handicap", "PLAT", "TROT", "OBSTACLE", "ldist"]
Z = rf[cols].fillna(0); mu_, sd_ = Z[rf.periode == "A"].mean(), Z[rf.periode == "A"].std() + 1e-9
km = KMeans(8, n_init=5, random_state=0).fit(((Z - mu_) / sd_)[rf.periode == "A"])
rf["profil"] = km.predict((Z - mu_) / sd_)
print("\n=== 6. Profils de courses (k-moyennes, appris sur A) ===")
print(rf[rf.periode == "A"].groupby("profil")[["n", "pfav", "Hn", "KL", "etranger", "handicap", "PLAT", "TROT", "OBSTACLE"]].mean().round(2).to_string())
b = d.race.map(rf.profil).values
for k in range(8):
    test("Profils de courses", f"favori, profil {k}", fav & (b == k))
    test("Profils de courses", f"outsiders (p<5 %), profil {k}", (P < 0.05) & (b == k))

# ------------------------------------------------------- jugement des tests
T = pd.DataFrame(RES)
M = len(T); zc = norm.isf(0.05 / (2 * M))
T["info_survit"] = (T.zA.abs() >= zc) & (np.sign(T.zB) == np.sign(T.zA)) & (T.zB.abs() >= 2)
T["rentable_survit"] = (T.roiA > 0) & (T.roiB > 0) & (T.nA >= 300) & (T.nB >= 100)
T.to_csv(os.path.join(OUT, "exploration_pistes_tests_2026-12-03.csv"), index=False)
print(f"\n=== Jugement : {M} hypothèses testées, seuil corrigé |z| >= {zc:.2f} sur A, puis confirmation sur B ===")
show = ["famille", "hypothese", "nA", "ratioA", "zA", "roiA", "nB", "ratioB", "zB", "roiB", "info_survit", "rentable_survit"]
print("-- Les 30 schémas les plus forts sur A (triche) et ce qu'ils deviennent sur B :")
print(T.reindex(T.zA.abs().sort_values(ascending=False).index)[show].head(30).round(3).to_string(index=False))
print("-- Survivants (information) :"); print(T[T.info_survit][show].round(3).to_string(index=False))
print("-- Survivants (rentables sur A et B) :"); print(T[T.rentable_survit][show].round(3).to_string(index=False))
for f, x in T.groupby("famille"):
    print(f"   {f:28s} {len(x):3d} tests | significatifs sur A : {(x.zA.abs() >= zc).sum():2d} | confirmés sur B : {x.info_survit.sum():2d} | rentables A et B : {x.rentable_survit.sum():2d}")

# ------------------------------------------------------- 7. triche massive : 20 000 règles
log("Recherche massive de règles")
m = d[FULL].copy()
codes = [pd.Categorical(m.fam, ["PLAT", "TROT", "OBSTACLE"]).codes, m.etranger.values,
         np.digitize(m.cote_direct, [2, 3, 4, 6, 8, 12, 20, 50]), np.digitize(m.drift, [-.4, -.2, -.05, .05, .2, .5, 1]),
         np.digitize(m.rang, [2, 3, 4, 7]), np.digitize(m.n, [9, 13, 17]), m.dow.values,
         np.digitize(m.course, [3, 6, 9]), np.digitize(m.num, [4, 7, 10, 13])]
shape = (3, 2, 9, 8, 5, 4, 7, 4, 5); ordinal = [False, False, True, True, True, True, False, True, True]
flat = np.ravel_multi_index(codes, shape)
ret = (m.win * m.cote_direct).values; isA = (m.periode == "A").values
SA = np.bincount(flat[isA], ret[isA], np.prod(shape)).reshape(shape); NA = np.bincount(flat[isA], minlength=np.prod(shape)).reshape(shape)
SB = np.bincount(flat[~isA], ret[~isA], np.prod(shape)).reshape(shape); NB = np.bincount(flat[~isA], minlength=np.prod(shape)).reshape(shape)
rng = np.random.default_rng(42); rules = []
for _ in range(20000):
    sl = []
    for k, (L, o) in enumerate(zip(shape, ordinal)):
        if rng.random() < 0.5: sl.append(slice(None))
        elif o:
            lo = rng.integers(0, L); hi = rng.integers(lo, L); sl.append(slice(lo, hi + 1))
        else:
            v = rng.integers(0, L); sl.append(slice(v, v + 1))
    sl = tuple(sl); nA = NA[sl].sum(); nB = NB[sl].sum()
    if nA >= 300 and nB >= 100:
        rules.append((SA[sl].sum() / nA - 1, SB[sl].sum() / nB - 1, nA, nB, sl))
Rr = pd.DataFrame(rules, columns=["roiA", "roiB", "nA", "nB", "regle"])
top = Rr.sort_values("roiA", ascending=False)
t1 = top.head(max(1, len(Rr) // 100))
rho = spearmanr(Rr.roiA, Rr.roiB).correlation
print(f"\n=== 7. Triche massive : {len(Rr)} règles valides (sur 20 000 tirées) ===")
print(f"Meilleure règle sur A : {top.roiA.iloc[0]:+.1%} -> sur B : {top.roiB.iloc[0]:+.1%}")
print(f"Top 1 % sur A ({len(t1)} règles) : rendement moyen A {t1.roiA.mean():+.1%} -> B {t1.roiB.mean():+.1%} ; positives sur B : {(t1.roiB > 0).mean():.0%}")
print(f"Toutes les règles : rendement moyen A {Rr.roiA.mean():+.1%}, B {Rr.roiB.mean():+.1%} ; positives sur B : {(Rr.roiB > 0).mean():.0%}")
print(f"Corrélation de rang entre rendement A et B : {rho:.2f}")
print(f"Règles positives sur A ET sur B : {((Rr.roiA > 0) & (Rr.roiB > 0)).sum()} sur {len(Rr)} ; dont positives à +5 % sur les deux : {((Rr.roiA > .05) & (Rr.roiB > .05)).sum()}")
print(top.head(10)[["roiA", "roiB", "nA", "nB"]].round(3).to_string(index=False))
hp = m.assign(ob=np.digitize(m.cote_direct, [2, 3, 4, 6, 8, 12, 20, 50]))
g = hp.groupby(["hippodrome", "ob", "periode"]).apply(lambda x: pd.Series({"n": len(x), "roi": (x.win * x.cote_direct).sum() / len(x) - 1}), include_groups=False).unstack("periode")
g = g[(g[("n", "A")] >= 300) & (g[("n", "B")] >= 50)]
best = g.sort_values(("roi", "A"), ascending=False).head(15)
print(f"\n  Hippodrome x tranche de cote : 15 meilleures poches sur A -> rendement moyen A {best[('roi', 'A')].mean():+.1%}, B {best[('roi', 'B')].mean():+.1%} ; positives sur B : {(best[('roi', 'B')] > 0).sum()}/15")

# ------------------------------------------------------- 8. théorie de l'information (Kelly 1956)
x = d[FULL & (PER == "B")]
llm = -np.log(x.loc[x.win == 1, "p"]).mean()
llu = np.log(x.groupby("race").n.first()).mean()
Rret = 1 / x.groupby("race").cote_direct.apply(lambda c: (1 / c).sum())
print("\n=== 8. Théorie de l'information (Kelly 1956) sur B ===")
print(f"Information du marché par course : {llu - llm:.3f} nat (hasard {llu:.3f} -> marché {llm:.3f})")
print(f"Taux de retour médian du PMU : {Rret.median():.3f} -> pour gagner à long terme, il faut un avantage d'information d'au moins -log(R) = {-np.log(Rret.median()):.3f} nat par course")
print("Meilleure équation trouvée (voir modele_optimal) : +0,0024 nat par course au départ")

# ------------------------------------------------------- 9. bankroll et martingale (Monte Carlo)
print("\n=== 9. Simulations de bankroll (20 000 parieurs, mise de 1 unité, 1 pari par jour) ===")
rng = np.random.default_rng(7)
for lab, p_, roi_ in [("favori « très sûr »", 0.626, -0.087), ("filtre + contrôle", 0.531, -0.076), ("argent tardif (cote <= 10)", 0.21, -0.04)]:
    o = (1 + roi_) / p_
    for h in [30, 365]:
        res = (rng.random((20000, h)) < p_).sum(1) * o - h
        print(f"{lab:28s} sur {h:3d} jours : en bénéfice {np.mean(res > 0):5.1%} | médiane {np.median(res):+6.1f} | 5 % / 95 % : {np.percentile(res, 5):+6.1f} / {np.percentile(res, 95):+6.1f} unités")
p_, o = 0.531, 0.924 / 0.531
ruine = []; fin = []
for _ in range(20000):
    bk, perte = 100.0, 0.0
    for _ in range(365):
        mise = (perte + 1) / (o - 1)
        if mise > bk: ruine.append(1); break
        if rng.random() < p_: bk += mise * (o - 1); perte = 0.0
        else: bk -= mise; perte += mise
    else:
        ruine.append(0)
    fin.append(bk)
print(f"Martingale (rattraper les pertes) sur le filtre + contrôle, bankroll 100 : ruine {np.mean(ruine):.1%} en un an, bankroll médiane finale {np.median(fin):.0f}, moyenne {np.mean(fin):.0f}")
log("terminé")
