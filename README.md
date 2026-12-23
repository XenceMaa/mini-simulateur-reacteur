# Mini-simulateur de réacteur à eau pressurisée

Un REP de 900 MWe réduit à l'essentiel : cinétique ponctuelle à six groupes de neutrons retardés,
contre-réactions Doppler et modérateur, xénon, puissance résiduelle, générateurs de vapeur et arrêt
automatique. On peut jouer cinq transitoires commentés ou piloter soi-même.

![Retrait incontrôlé des grappes, arrêt automatique et puissance résiduelle](images/retrait.png)

## Utilisation

Il faut Python 3.10 ou plus récent :

```bash
pip install numpy scipy matplotlib
```

```bash
python3 simulateur.py pilotage
```

| Commande | Ce qu'on y voit |
|---|---|
| `python3 simulateur.py echelon` | Saut prompt après +50 pcm, puis stabilisation par contre-réaction |
| `python3 simulateur.py charge` | Le réacteur suit la turbine ; les grappes règlent la température, pas la puissance |
| `python3 simulateur.py divergence` | Multiplication sous-critique, divergence, puis arrêt de la montée par effet Doppler |
| `python3 simulateur.py retrait` | Retrait de grappes, arrêt automatique (AAR) à 109 %, puissance résiduelle |
| `python3 simulateur.py xenon` | Pic xénon et marge d'arrêt pendant trois jours |
| `python3 simulateur.py pilotage` | Pupitre interactif, de × 1 à × 1000 |

Ajouter `-o figure.png` à un scénario enregistre la figure au lieu de l'afficher.

![Pupitre interactif](images/pupitre.png)

## Le modèle

**Neutronique.** Avec des précurseurs normalisés ($c_i = n$ à l'équilibre) et une source $S$ :

$$\frac{dn}{dt} = \frac{(\rho - \beta) n + \sum_i \beta_i c_i + S}{\Lambda}
\qquad \frac{dc_i}{dt} = \lambda_i (n - c_i)$$

**Réactivité.** Le bore critique est calculé au démarrage pour que le bilan soit nul :

$$\rho = \rho_\text{excès} + \rho_\text{grappes}(z) + \alpha_B C_B + \alpha_D (T_c - T_{c0}) +
\alpha_m (T_m - T_{m0}) + \rho_X x$$

L'efficacité des grappes suit la courbe en S : $z - \sin(2\pi z)/2\pi$.

**Thermique.** Quatre nœuds, du combustible au secondaire, avec $T_s - T_e = 2 (T_m - T_e)$ :

$$C_c \dot T_c = P - h (T_c - T_m) \qquad
C_m \dot T_m = h (T_c - T_m) - 2 \dot m c_p (T_m - T_e)$$

$$C_b \dot T_e = 2 \dot m c_p (T_m - T_e) - K (T_m - T_v) \qquad
C_v \dot T_v = K (T_m - T_v) - P_\text{turbine} - P_\text{GCT}$$

Le contournement turbine (GCT) s'ouvre quand $T_v$ dépasse 286 °C. La turbine ne peut pas tirer plus de
vapeur que la pression ne le permet ($p \approx (T/100)^4$ bar, formule de Duperray).

**Poisons.** Iode 135 et xénon 135, avec capture du xénon proportionnelle au flux.

**Puissance résiduelle.** La loi de Way-Wigner, $0{,}066 (t^{-0{,}2} - (t+T)^{-0{,}2})$, est décomposée en huit
exponentielles. On peut ainsi la calculer pour n'importe quel historique de puissance.

Le système, de 21 équations, est raide : ses constantes de temps vont de la milliseconde à l'année. Il est
intégré par le schéma implicite de Radau, qui s'arrête à chaque manœuvre pour ne pas la manquer.

## Validation

```bash
python3 -m unittest
```

| Phénomène | Référence | Écart maximal |
|---|---|---|
| Échelons de −β/2 et −β, réactivité en zigzag | Cas publiés par Ganapol [1], 18 points | 5·10⁻⁸ |
| Période stable à +50, +100 et +200 pcm | Équation de Nordheim | 8·10⁻⁷ |
| Pic xénon après arrêt (1,88 fois l'équilibre, à 8,3 h) | Solution de Bateman | 2·10⁻⁴ |
| Puissance résiduelle, de 10 s à 72 h | Loi de Way-Wigner [4] | 1,7 % |

Les tests vérifient aussi la conservation de l'énergie, l'équilibre initial, l'autorégulation et les protections.

## Données

| Donnée | Valeur | Origine |
|---|---|---|
| $\beta_i$, $\lambda_i$ (uranium 235, β = 650 pcm) | voir `reacteur.py` | [1], tableau A.III |
| Puissance, températures d'entrée et de sortie | 2785 MW, 286 °C, 323,2 °C | [2] |
| Débit primaire | 13 260 kg/s | déduit de [2] : 3 pompes à 21 250 m³/h |
| Combustible, vapeur | 81,6 t d'UO₂, 273 °C | [2] |
| Iode et xénon : rendements, capture, flux | 6,4 % et 0,25 % ; 2,6 Mb ; 3·10¹³ n/cm²/s | [3] |
| Effet du xénon à l'équilibre | −2500 pcm | [3] |

Le reste est constitué d'**ordres de grandeur**, à remplacer par ceux d'un cours ou d'un rapport de sûreté : $\alpha_D$ = −3 pcm/°C, $\alpha_m$ = −30 pcm/°C, bore −10 pcm/ppm, grappes −1500 et −5000 pcm,
Λ = 20 µs, combustible à 650 °C en moyenne, masses d'eau, excès de réactivité et seuils de protection.

## Limites

- Un réacteur ponctuel n'a ni profil axial, ni oscillations xénon, ni point chaud.
- Les coefficients sont constants : loin du régime nominal, les résultats sont qualitatifs.
- La pression primaire est supposée constante, et l'ébullition n'est pas modélisée.
- La puissance résiduelle est sous-estimée pendant les dix premières secondes, hors du domaine de la loi.
- Ce modèle sert à comprendre les phénomènes, pas à faire une étude de sûreté.

## À essayer

Tous les paramètres se modifient avec `replace`. Que devient le suivi de charge sans effet modérateur ?

```python
from dataclasses import replace
from reacteur import REP900, T_MOY, Commande, Simulation

parametres = replace(REP900, alpha_moderateur=0)
simulation = Simulation(parametres, charge=Commande((60, 1), (61, 0.9)))
temps, etats = simulation.avancer(900, pas_max=3)
print("échauffement de l'eau :", etats[T_MOY, -1] - etats[T_MOY, 0], "°C")
print("arrêt automatique :", simulation.t_aar, simulation.cause_aar)
```

- Avec `alpha_moderateur=10`, le réacteur devient instable : pourquoi, et au bout de combien de temps s'arrête-t-il ?
- Avec les $\beta_i$ du plutonium 239 (β ≈ 210 pcm), pourquoi l'échelon de +50 pcm déclenche-t-il l'arrêt automatique ?

## Sources

1. B. Ganapol, [*A precision benchmark suite for nuclear reactor point kinetics equations*](https://arxiv.org/abs/2406.11822), 2024.
2. Wikipédia, [Réacteur à eau pressurisée](https://fr.wikipedia.org/wiki/R%C3%A9acteur_%C3%A0_eau_pressuris%C3%A9e), colonne 900 MWe.
3. nuclear-power.com, [Xenon-135](https://www.nuclear-power.com/nuclear-power/reactor-physics/reactor-operation/xenon-135/) ; périodes : NUBASE2020.
4. Wikipedia, [Decay heat](https://en.wikipedia.org/wiki/Decay_heat).
