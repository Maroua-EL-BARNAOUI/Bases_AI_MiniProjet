# Mini-Projet — Recherche Heuristique & Processus Décisionnels de Markov

**ENSET Mohammedia — Master SDIA**  
Module : Recherche heuristique et optimisation  
Année universitaire : 2025–2026

---

## Description

Ce projet implémente en Python :

- **Best-First Search (Greedy)**, **Uniform-Cost Search (UCS)** et **A\*** sur des graphes orientés pondérés
- **Weighted A\*** pour l'étude du compromis vitesse/optimalité
- **Chaînes de Markov absorbantes** : résolution analytique + validation Monte Carlo du problème de ruine du joueur
- Plusieurs extensions scientifiques : dominance heuristique, générateur de graphes, sensibilité de E[T], probabilités asymétriques

---

## Structure du projet

```
project/
├── main.py                      # Point d'entrée principal
├── requirements.txt
├── README.md
├── search/
│   ├── __init__.py
│   ├── astar.py                 # A* et Weighted A*
│   ├── ucs.py                   # Uniform-Cost Search
│   ├── greedy.py                # Greedy Best-First Search
│   └── utils.py                 # SearchLog, utilitaires communs
├── markov/
│   ├── __init__.py
│   ├── absorbing_chain.py       # Analyse analytique : Q, R, N, B, t
│   └── simulation.py            # Simulation Monte Carlo
├── experiments/
│   ├── __init__.py
│   ├── graphs.py                # Graphe de référence + générateurs
│   └── benchmarks.py            # Comparaisons, plots, extensions
├── data/                        # (réservé aux données brutes)
└── results/                     # Générés automatiquement
    ├── comparison.json
    └── figures/
        ├── e1_dominance.png
        ├── e3_weighted_astar.png
        ├── e5_sensitivity.png
        └── markov_absorption.png
```

---

## Installation

### Prérequis

- Python **3.9** ou supérieur
- `pip`

### Étapes

```bash
# 1. Cloner ou extraire le projet
cd project/

# 2. (Recommandé) Créer un environnement virtuel
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

# 3. Installer les dépendances
pip install -r requirements.txt
```

Dépendances requises :
| Paquet | Version minimale | Usage |
|--------|-----------------|-------|
| `numpy` | 1.24 | Calculs matriciels (Markov) |
| `matplotlib` | 3.7 | Génération des figures |

---

## Exécution

### Lancer toutes les expériences

```bash
python main.py
# ou explicitement :
python main.py --part all
```

### Lancer une partie spécifique

```bash
# Partie II — Trace pas-à-pas sur le graphe de référence
python main.py --part II

# Partie IV — Comparaison algorithmique + benchmarks
python main.py --part IV

# Partie V — Chaîne de Markov (état initial 2, pièce équitable)
python main.py --part V

# Extension E1 — Dominance heuristique
python main.py --part E1

# Extension E3 — Weighted A* pour plusieurs valeurs de w
python main.py --part E3

# Extension E5 — Sensibilité E[T | start=i]
python main.py --part E5
```

### Options avancées (Partie V)

```bash
# Changer l'état initial, la probabilité de gain, et le nombre d'essais MC
python main.py --part V --start 3 --p 0.4 --trials 500000
```

---

## Ce que produit chaque expérience

| Commande | Sortie console | Fichiers générés |
|----------|---------------|------------------|
| `--part II` | Trace Greedy + A* étape par étape | — |
| `--part IV` | Tableau nœuds/coût/temps par algorithme | `results/comparison.json`, `results/figures/iv_comparison.png` |
| `--part V` | Matrices P, Q, R, N, B, t + validation MC | `results/figures/markov_absorption.png` |
| `--part E1` | Tableau dominance heuristique | `results/figures/e1_dominance.png` |
| `--part E3` | Tableau coût/nœuds vs w | `results/figures/e3_weighted_astar.png` |
| `--part E5` | Tableau E[T] analytique vs MC | `results/figures/e5_sensitivity.png` |

---

## Exemples de résultats attendus

### Graphe de référence (Partie II)

```
Greedy → path=['S', 'A', 'G']   cost=13   nodes=3
A*     → path=['S', 'A', 'B', 'C', 'G']  cost=8   nodes=5
```

A* trouve le chemin **optimal** (coût 8) tandis que Greedy trouve un chemin sous-optimal (coût 13).

### Chaîne de Markov (Partie V, start=2, p=0.5)

```
P(ruin  | start=2) ≈ 0.6667   (analytique exact = 2/3)
P(goal  | start=2) ≈ 0.3333   (analytique exact = 1/3)
E[T | start=2]     ≈ 8.0000
```

---

## Algorithmes implémentés

### A* (`search/astar.py`)
- File de priorité (heap) sur f(n) = g(n) + w·h(n)
- Gestion OPEN/CLOSED complète
- Réouverture des nœuds CLOSED si heuristique non cohérente
- Reconstruction de chemin via `came_from`

### UCS (`search/ucs.py`)
- Cas particulier A* avec h=0
- Optimal et complet pour coûts positifs

### Greedy Best-First (`search/greedy.py`)
- Priorité sur h(n) uniquement
- Rapide mais non optimal en général

### Chaîne de Markov absorbante (`markov/absorbing_chain.py`)
- Construction de P, forme canonique [I 0 ; R Q]
- Calcul N = (I−Q)⁻¹, B = N·R, t = N·1
- Extension E4 : probabilités asymétriques (p ≠ 0.5)

---

## Notes sur la reproductibilité

- Tous les générateurs aléatoires acceptent un paramètre `seed`
- Les simulations Monte Carlo utilisent `seed=42` par défaut
- Les figures sont sauvegardées en PNG dans `results/figures/`

---

## Bibliographie

- Russell, S. & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson.
- Kemeny, J.G. & Snell, J.L. (1976). *Finite Markov Chains*. Springer.
- Hart, P.E., Nilsson, N.J., & Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths. *IEEE TSSC*, 4(2), 100–107.
- Pohl, I. (1970). Heuristic search viewed as path finding in a graph. *Artificial Intelligence*, 1(3-4), 193–204.
