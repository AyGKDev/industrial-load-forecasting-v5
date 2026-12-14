# Prévision à court terme de la charge électrique industrielle

[Read in English](README.md)

Prévoir la puissance électrique moyenne d’une usine fictive à **15, 30, 45 et 60 minutes**.
Ces horizons permettent d’anticiper les variations de demande pour la surveillance et la
planification. Ce projet propose un banc d’essai reproductible sur CPU avec un contrat
d’émission explicite.

- **Prétraitement causal.** Les mesures irrégulières sont agrégées par quarts d’heure et étiquetées
  à leur clôture. Le nombre de relevés et l’âge de la dernière mesure décrivent leur qualité.
- **Évaluation comparable.** Des plis chronologiques à historique croissant, une purge des cibles
  aux frontières et une période finale réservée assurent une comparaison sur les mêmes couples.
- **Modèles.** La persistance sert de référence à Ridge et à quatre modèles LightGBM résiduels.
  Un ensemble de deux LSTM compacts est disponible en option.

![Prévisions synthétiques à 30 minutes et valeurs observées sur une journée](docs/images/synthetic_forecasts.png)

## Démarrage rapide

Utiliser Python 3.12 ou 3.13 sous Linux. Depuis la racine du dépôt :

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
forecast-demo run --output-dir outputs/demo
```

La commande entraîne les modèles tabulaires et génère les mesures et prévisions synthétiques,
les erreurs par horizon et par régime, les temps d’exécution et une figure. Elle s’exécute sur CPU
après installation. L’option `--smoke` réduit la simulation à 21 jours et l’option `--covariates`
ajoute des variables électriques et météorologiques fictives.

```bash
forecast-demo generate --output outputs/synthetic_measurements.csv
python -m pip install ".[neural]"
forecast-demo run --lstm --output-dir outputs/neural
```

## Contrat de prévision

À l’émission `t`, l’ancrage est la moyenne observée sur `[t−15 min, t)`. Pour une échéance `h`,
la cible est la moyenne du créneau `[t+h−15 min, t+h)`. Les entrées comprennent des retards, des
statistiques glissantes, des informations calendaires et des mesures de qualité. Une émission
sans ancrage observé est ignorée. Une cible manquante exclut uniquement l’échéance correspondante
de la comparaison. [Chaîne de traitement et schémas](docs/architecture.md)

## Expériences et résultats

Le scénario par défaut simule 84 jours avec une graine fixe. Il comprend des variations selon
l’heure et le jour, des changements rapides, une cadence irrégulière, des interruptions du capteur
et des valeurs manquantes. Le banc restitue RMSE et MAE par horizon, la macro-RMSE et les erreurs
sur les régimes stationnaires ou à forte variation. La méthodologie s’appuie sur les travaux
industriels antérieurs. Les mesures, modèles et résultats de ces travaux restent privés.

Consulter les [résultats synthétiques et leurs limites](docs/synthetic_results.md), les
[enseignements méthodologiques](docs/methodology.md) et la
[vérification locale](docs/verification.md).

## Exécuter le carnet

```bash
python -m pip install ".[notebook]"
jupyter nbconvert --to notebook --execute notebooks/synthetic_forecasting.ipynb \
  --output-dir=outputs --output=synthetic_forecasting.executed
```

Le [carnet](notebooks/synthetic_forecasting.ipynb) présente l’exploration, la prévision causale et
l’évaluation sur le scénario court. Pour l’utiliser de manière interactive, l’ouvrir dans une
interface Jupyter avec le même environnement. La première cellule décrit l’installation sous
Colab à partir de la version publiée.

## Tests et structure du dépôt

```bash
python -m pip install ".[dev]"
ruff check .
ruff format --check .
pytest -q
```

| Chemin | Contenu |
| --- | --- |
| [`src/industrial_forecasting/`](src/industrial_forecasting/) | Générateur, contrat temporel, modèles, scores, figures et interface en ligne de commande |
| [`notebooks/`](notebooks/) | Démonstration synthétique exécutable |
| [`docs/`](docs/) | Schémas, méthodologie, résultats et vérification |
| [`tests/`](tests/) | Tests de causalité, de validation, des modèles et de bout en bout |
| [Workflow GitHub Actions](.github/workflows/ci.yml) | Installation, Ruff, tests et exécution du scénario court |

## Travaux futurs

Le [pilote en observation envisagé](docs/architecture.md#proposed-shadow-pilot) prévoit
l’archivage des prévisions, le suivi de la qualité des entrées et de la dérive, ainsi que
l’évaluation du repli vers la persistance. Il reste au stade de la proposition.

**Auteur** · [AyGKDev](https://github.com/AyGKDev)
