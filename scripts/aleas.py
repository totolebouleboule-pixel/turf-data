"""Aléas de course (03/12/2026) : probabilité qu'un partant ne soit pas classé
(disqualification pour allure irrégulière, chute, arrêt…), et Monte Carlo qui en tient compte.

Mesuré sur 2 ans (cheval « non classé » = place d'arrivée vide alors qu'il était partant) :
trot attelé ≈ 22 %, trot monté ≈ 28 %, obstacles ≈ 18-19 %, plat ≈ 0,5 % (courses françaises).

Monte Carlo avec aléas : à chaque course simulée, chaque cheval peut d'abord subir un incident
(tirage selon sa probabilité q) ; les autres courent (modèle de temps de course normal, Henery).
Les performances sont recalées pour que les probabilités de VICTOIRE restent exactement celles
de l'équation (pas de double comptage : les cotes intègrent déjà le risque moyen d'incident).
Ce qui change : le placé, le couplé, le trio et le multi, car un cheval à risque est « tout ou rien ».
"""
import json, os
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
DISC = ["ATTELE", "MONTE", "PLAT", "HAIE", "STEEPLECHASE", "CROSS"]
AUTRES = set("ATRCQGJOUP")


def variables(df):
    """df : partants d'une ou plusieurs courses avec musique, discipline, p (probabilité de victoire), n (partants)."""
    mu = df.musique.fillna("").astype(str).str.upper().str.replace(r"\(\d+\)", "", regex=True).str.findall(r"([0-9A-Z])[A-Z]")
    t5 = mu.map(lambda l: l[:5])
    X = pd.DataFrame(index=df.index)
    X["nb_D_5"] = t5.map(lambda l: sum(t == "D" for t in l)).astype(float)
    X["derniere_D"] = mu.map(lambda l: 1.0 if l and l[0] == "D" else 0.0)
    X["nb_arret_chute_5"] = t5.map(lambda l: sum(t in AUTRES for t in l)).astype(float)
    X["nb_0_5"] = t5.map(lambda l: sum(t == "0" for t in l)).astype(float)
    X["inedit"] = (mu.map(len) == 0).astype(float)
    X["peu_experience"] = mu.map(lambda l: 1.0 if 0 < len(l) < 3 else 0.0)
    X["log_p"] = np.log(np.clip(df.p.values.astype(float), 1e-4, 1))
    X["log_partants"] = np.log(np.clip(df.n.values.astype(float), 2, None))
    for k in DISC:
        X["d_" + k] = (df.discipline.values == k).astype(float)
    for k in ["ATTELE", "MONTE"]:
        X["nb_D_5_x_" + k] = X.nb_D_5 * X["d_" + k]
        X["log_p_x_" + k] = X.log_p * X["d_" + k]
    return X


def proba_incident(df, modele=None):
    m = modele or json.load(open(os.path.join(ROOT, "config/aleas.json")))
    X = variables(df)[m["variables"]].values
    z = X @ np.array(m["coefficients"]) + m["constante"]
    return 1 / (1 + np.exp(-z))


def calibrer_aleas(p, q, n=20000, iters=80, seed=0):
    """Performances moyennes mu telles que, avec incidents, chaque cheval gagne avec la probabilité p."""
    rng = np.random.default_rng(seed)
    p = np.asarray(p, float) / np.sum(p); k = len(p)
    q = np.minimum(np.asarray(q, float), np.maximum(0.0, 1 - p / 0.9))  # un cheval ne peut gagner que s'il finit
    inc = rng.random((n, k)) < q
    ok = ~inc.all(1); inc = inc[ok]
    eps = rng.standard_normal((len(inc), k))
    mu = 0.4 * np.log(p)
    for _ in range(iters):
        perf = np.where(inc, -np.inf, mu + eps)
        ps = np.bincount(np.argmax(perf, 1), minlength=k) / len(perf)
        mu += 0.25 * (np.log(p + 1e-4) - np.log(ps + 1e-4)); mu -= mu.max()
    return mu, q


def simuler_aleas(p, q, n=50000, incertitude=0.0, seed=1):
    """Renvoie gagnant, placé (3 premiers si 8 partants ou plus, sinon 2), non classé, ordre simulé
    (les chevaux victimes d'un incident sont classés derniers) et le masque des incidents."""
    p = np.asarray(p, float) / np.sum(p); k = len(p)
    mu, q = calibrer_aleas(p, q, seed=seed)
    rng = np.random.default_rng(seed + 1)
    inc = rng.random((n, k)) < q
    perf = mu + rng.standard_normal((n, k))
    if incertitude:
        dp = rng.dirichlet(incertitude * p + 1e-3, size=n)
        perf += np.log(dp + 1e-9) - np.log(p + 1e-9)
    perf = np.where(inc, -np.inf, perf)
    ordre = np.argsort(-perf, axis=1, kind="stable")
    npl = 3 if k >= 8 else 2
    rang = np.empty_like(ordre); np.put_along_axis(rang, ordre, np.arange(k)[None, :].repeat(n, 0), 1)
    place = ((rang < npl) & ~inc).mean(0)
    gagnant = np.bincount(ordre[~inc.all(1), 0], minlength=k) / max((~inc.all(1)).sum(), 1)
    return dict(gagnant=gagnant, place=place, non_classe=inc.mean(0), ordre=ordre, incidents=inc)
