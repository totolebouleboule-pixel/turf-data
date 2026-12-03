# turf-data — consignes pour Claude

Dépôt de l'utilisateur pour ses analyses de courses PMU. Répondre en français.

## Contenu
- `data/` : historique des courses produit par `scripts/telecharger_historique_pmu.py`. Base : `data/historique_2024-12-02_2026-12-01.csv.gz` (compressé, pandas le lit directement) ; ajouts journaliers dans `data/quotidien/AAAA-MM.csv`. Ne jamais pousser de fichier de plus de 90 Mo : compresser en .gz.
- `config/reglages.json` : paramètres calibrés de la méthode (historique et résultats dans `config/historique_calibrations.md`). `config/jockeys_12mois.csv` et `config/entraineurs_12mois.csv` : taux de victoire des 12 derniers mois par discipline. Les lire avant chaque analyse ; ils priment sur les valeurs par défaut de la compétence `analyse-turf-probabiliste`.
- `scripts/` : téléchargement (`telecharger_historique_pmu.py`), variables (`features.py`), calibration (`model.py`, `litt.py`), Monte Carlo (`monte_carlo.py`, `test_mc.py`). Fichier analysé : variable d'environnement `TURF_CSV`.
- `journal/paris.csv` : paris proposés chaque matin et leur résultat (date, réunion, course, nom_course, pari, probabilité, cote_matin, valeur, mise_unites, resultat, gain_unites).

## Règles de lecture des CSV
- `gains_carriere` en centimes : diviser par 100.
- `place_arrivee` vide = non placé : garder la ligne. Exclure seulement `statut` ≠ PARTANT.

## Routine du matin (ajout des données)
1. Télécharger la veille : `python scripts/telecharger_historique_pmu.py AAAA-MM-JJ AAAA-MM-JJ` (sortie `historique_pmu.csv`), puis l'ajouter à `data/quotidien/AAAA-MM.csv` (sans répéter l'en-tête).
2. Compléter `journal/paris.csv` avec les résultats des paris de la veille.
3. Commit court en français (« Données du JJ/MM/AAAA »), push sur `main`.
4. Si l'accès au PMU est bloqué depuis le shell (403), ne pas contourner : le signaler dans le rapport et ne pousser que le journal.

## Recalibration (dimanche)
Concaténer `data/*.csv.gz` et `data/quotidien/*.csv`, recalculer les tables jockeys et entraîneurs sur 12 mois glissants, entraîner sur tout sauf les 6 derniers mois (ou les 30 % les plus récents si moins d'un an), tester sur la période récente, par discipline (plat, trot). Ne modifier un paramètre de `config/reglages.json` que si le test s'améliore. Noter les résultats dans `config/historique_calibrations.md`. Re-tester les « pistes à re-tester » de `config/historique_calibrations.md` uniquement sur les courses postérieures au 01/12/2026 (elles ont été repérées en regardant les données antérieures). Lancer aussi `python scripts/evaluer_composite.py` et noter son résultat (modèle composite expérimental, voir plus bas).

## Probabilités (depuis le 03/12/2026)
Calculer les probabilités de victoire avec `python scripts/probas_course.py JJMMAAAA R? C?` (équation `modele_optimal` de `config/reglages.json` : équation du départ v2 `depart_v2` si la cote au départ est connue, sinon équation du matin), puis Monte Carlo avec aléas pour placé, couplé, trio et multi : `python scripts/mc_course.py JJMMAAAA R? C?` (risque de non-classement de chaque cheval, disqualification ou chute, mesuré sur 2 ans ; meilleur que le Monte Carlo simple au trot sur 6 mois de test). Donner le risque de non-classement des chevaux joués et signaler les changements de driver ou de jockey et l'avis de l'entraîneur (information, non calibrés). Filtre, contrôle avant départ et valeur restent calculés comme avant. Relever les cotes du matin tôt : le PMU remplace parfois la cote de référence peu avant le départ.

## Modèle composite EXPÉRIMENTAL (depuis le 03/12/2026)
`python scripts/probas_composite.py JJMMAAAA R? C?` (juste avant le départ, cote au départ nécessaire) : équation du départ + « ce qui a fonctionné » dans chaque piste explorée (Markov, Elo, information, numérologie, calendrier…), en deux versions (`config/modele_composite.json`) : « honnête » (pistes choisies sur déc. 2024 → mai 2026, égale à l'équation sur les 6 mois de test) et « triche » (pistes choisies sur toutes les données, jamais testée). L'afficher à côté de l'équation officielle, jamais à sa place, en le disant expérimental. Chaque dimanche : `python scripts/evaluer_composite.py` (courses postérieures au 01/12/2026, coefficients figés) ; ne l'adopter que s'il bat l'équation officielle en logloss sur au moins 2 000 courses futures.

## Filtre des courses (rapport du matin)
Appliquer `filtre_courses` de `config/reglages.json` : ne proposer les paris du jour et la combinaison la plus sûre que sur les courses où le favori du matin a au moins 35 % de probabilité, avec 12 partants ou moins, hors handicap. Le dire dans le rapport : ce filtre fait gagner le premier choix plus souvent (environ 45 % au lieu de 34 %), mais ne rend pas les paris rentables, car les cotes y sont plus basses.
Pour chaque pari proposé, ajouter le contrôle avant le départ (`filtre_courses.controle_avant_depart`) : ne jouer que si la cote du favori du matin n'a pas monté de plus de 10 % et qu'aucun autre cheval n'a vu sa cote baisser de plus de 40 %. Avec ce contrôle, le favori gagne environ 53 % des courses gardées (rendement environ −8 %). Parler de « mouvements de cotes anormaux », jamais de courses truquées : ces mouvements ont souvent des causes légitimes.
Deux niveaux : marquer « ✅ très sûr » les courses qui passent `filtre_courses.niveau_tres_sur` (favori du matin à 50 % ou plus : environ 63 à 68 % de gagnants, environ 1 course par jour).

## Cotes multi-sources (cote de consensus, depuis le 03/12/2026)
- Sources à relever : PMU pot national (API `.../participants`, référence de toutes les règles), PMU pot internet = cotes affichées dans l'appli PMU Play (`.../participants?specialisation=INTERNET`), Geny (`geny.com/course/.../cotes` : PMU, Genybet, part des enjeux). Courses étrangères : cote prévue du pays de la course (Racing Post « betting forecast » au Royaume-Uni et en Irlande, lu page par page via WebFetch). Betfair, Oddschecker, Timeform, At The Races bloquent l'accès automatique (403) : ne pas contourner.
- Cote de consensus = moyenne pondérée des probabilités de chaque source, après retrait de la marge de chaque source, puis normalisation. Course française : pot national PMU 70 %, autres pots français 30 %. Course étrangère : source du pays de la course 60 %, pot national PMU 25 %, autres pots français 15 %. Un pot minuscule (course étrangère, loin du départ) compte peu : le signaler.
- Le filtre, le contrôle avant départ, la valeur et l'opportunité hors filtre restent calculés sur le pot national PMU tant qu'un test n'a pas montré mieux. La cote de consensus est affichée à côté, à titre d'information. Toujours préciser à l'utilisateur la cote de l'appli (pot internet), car c'est celle à laquelle il sera payé.
- Pour chaque cheval proposé ou analysé, donner le gain pour 1 € joué en simple gagnant : « 1 € → X € rapportés (gain net X − 1 €) », calculé avec la cote de l'appli (pot internet) au moment du relevé, et la cote du pot national entre parenthèses. Rappeler que le rapport définitif n'est connu qu'au départ.
- Journal : noter chaque relevé dans `journal/cotes_sources.csv` (date, reunion, course, num, nom, source, heure, cote). Recalibration du dimanche : quand il y a au moins 4 semaines de relevés, mesurer si la cote de consensus prédit mieux le gagnant (logloss, taux de gagnants) que le pot national seul, en séparant les courses françaises et étrangères ; ajuster les poids ou en faire la référence seulement si le test s'améliore.

## Opportunité hors filtre
Au plus un pari par jour hors filtre, et seulement si toutes les conditions de `opportunite_hors_filtre` sont réunies : valeur ≥ 1,30, cote du matin ≤ 10, cote en baisse d'au moins 30 % juste avant le départ, mise réduite de moitié. Le placer en tête du rapport sous « 🚨 OPPORTUNITÉ HORS FILTRE », en précisant qu'il s'agit d'un pari spéculatif, non prouvé rentable, à confirmer dans l'appli juste avant le départ. Sinon, ne rien afficher.
