"""Mini-simulateur de réacteur à eau pressurisée (REP 900 MWe).

    python3 simulateur.py                       liste des scénarios
    python3 simulateur.py echelon               joue un scénario et trace les courbes
    python3 simulateur.py echelon -o fig.png    enregistre la figure au lieu de l'afficher
    python3 simulateur.py pilotage              ouvre le pupitre interactif
"""

import argparse
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np

from figures import figure_scenario, nombre, paragraphe
from reacteur import REP900, Commande, Simulation

SECONDE, MINUTE, HEURE = ("s", 1), ("min", 60), ("h", 3600)
GRAPPES = REP900.vitesse_grappes


@dataclass(frozen=True)
class Scenario:
    titre: str
    lecture: str  # ce qu'il faut voir sur les courbes
    duree: float  # s
    unite: tuple
    panneaux: tuple = ("puissance", "reactivite", "combustible", "eau")
    puissance: float = 1.0
    commandes: dict = field(default_factory=dict)
    aar: float | None = None  # instant d'un arrêt manuel (s)


SCENARIOS = {
    "echelon": Scenario(
        "Échelon de réactivité de +50 pcm à pleine puissance",
        "La puissance saute de 8 % en quelques dizaines de millisecondes : c'est le saut prompt, "
        "β/(β − ρ). Doppler et modérateur compensent ensuite les 50 pcm. La turbine n'a pas bougé : "
        "la puissance revient donc à 100 %, et seule la température a changé.",
        duree=240, unite=SECONDE,
        commandes={"externe": Commande((10, 0), (10.01, 50))}),
    "charge": Scenario(
        "Baisse de charge de 10 %, puis insertion des grappes",
        "À 1 min, la turbine demande 10 % de moins : l'eau s'échauffe, la réactivité baisse et le "
        "réacteur suit sans qu'on touche aux grappes. À 10 min, on insère les grappes : la puissance "
        "revient à 90 %, et c'est la température de l'eau qui a baissé.",
        duree=20 * 60, unite=MINUTE,
        commandes={"charge": Commande((60, 1), (61, 0.9)),
                   "grappes": Commande.par_paliers(0.2, GRAPPES, (600, 0.31))}),
    "divergence": Scenario(
        "Approche sous-critique, divergence, puis stabilisation par effet Doppler",
        "À chaque palier, |ρ| est divisé par deux et la puissance double : c'est la multiplication "
        "sous-critique. Passé la criticité, la puissance croît exponentiellement (elle double en 40 s) "
        "jusqu'à ce que l'échauffement annule la réactivité, vers 4 % de la puissance nominale.",
        duree=75 * 60, unite=MINUTE, puissance=1.25e-9,
        panneaux=("neutronique", "reactivite", "combustible", "eau"),
        commandes={"grappes": Commande.par_paliers(
            0.7, GRAPPES, (5 * 60, 0.542), (15 * 60, 0.476), (28 * 60, 0.442), (45 * 60, 0.37))}),
    "retrait": Scenario(
        "Retrait incontrôlé des grappes à pleine puissance",
        "Les grappes sortent à leur vitesse maximale. La puissance atteint 109 % et l'arrêt "
        "automatique (AAR) les fait toutes tomber en 2 s. La réaction en chaîne s'arrête, mais les "
        "produits de fission dégagent encore environ 3 % de la puissance nominale après une minute.",
        duree=120, unite=SECONDE,
        commandes={"grappes": Commande.par_paliers(0.4, GRAPPES, (10, 0))}),
    "xenon": Scenario(
        "Arrêt depuis la pleine puissance : pic xénon et marge d'arrêt sur trois jours",
        "L'iode continue de produire du xénon, qu'aucun flux ne détruit plus : le pic arrive 8 h après "
        "l'arrêt. Quand le xénon disparaît à son tour, la réactivité remonte de plus de 4 000 pcm. "
        "C'est pour garder une marge d'arrêt que l'on ajoute du bore.",
        duree=72 * 3600, unite=HEURE, aar=3600,
        panneaux=("poisons", "reactivite", "thermique", "neutronique")),
}

BILAN = {
    "neutronique": "Puissance neutronique (%)",
    "thermique": "Puissance thermique (%)",
    "t_combustible": "Température du combustible (°C)",
    "t_moyenne": "Température moyenne de l'eau (°C)",
    "t_sortie": "Température de sortie du cœur (°C)",
    "rho_total": "Réactivité totale (pcm)",
    "rho_xenon": "Variation due au xénon (pcm)",
}


def jouer(scenario):
    """Déroule un scénario ; renvoie la simulation, les instants et les grandeurs."""
    simulation = Simulation(puissance=scenario.puissance, **scenario.commandes)
    pas_max = scenario.duree / 400  # assez de points pour des courbes lisses
    if scenario.aar is None:
        temps, etats = simulation.avancer(scenario.duree, pas_max)
    else:
        avant = simulation.avancer(scenario.aar, pas_max)
        simulation.arreter()
        apres = simulation.avancer(scenario.duree - scenario.aar, pas_max)
        temps, etats = (np.concatenate(morceaux, axis=-1) for morceaux in zip(avant, apres))
    return simulation, temps, simulation.grandeurs(temps, etats)


def afficher_bilan(simulation, temps, grandeurs):
    """Tableau des valeurs marquantes, dans le terminal."""
    print(f"\n{'':36}{'début':>10}{'minimum':>10}{'maximum':>10}{'fin':>10}")
    for cle, nom in BILAN.items():
        valeurs = grandeurs[cle]
        colonnes = (valeurs[0], valeurs.min(), valeurs.max(), valeurs[-1])
        petites = cle in ("neutronique", "thermique")  # de 1e-8 à 100 %
        print(f"{nom:36}" + "".join(
            f"{nombre(v, '.1e' if petites and v < 0.1 else ',.1f'):>10}" for v in colonnes))
    if simulation.t_aar is not None:
        print(f"\nArrêt automatique à t = {nombre(simulation.t_aar)} s : {simulation.cause_aar}.")


def main():
    parser = argparse.ArgumentParser(
        description="Mini-simulateur de réacteur à eau pressurisée (REP 900 MWe).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="noms possibles :\n" + "\n".join(
            [f"  {nom:12}{s.titre}" for nom, s in SCENARIOS.items()]
            + ["  pilotage    Pupitre interactif, en temps réel ou accéléré"]))
    parser.add_argument("nom", nargs="?", choices=[*SCENARIOS, "pilotage"], metavar="nom",
                        help="scénario à jouer, ou « pilotage »")
    parser.add_argument("-o", "--sortie", metavar="FICHIER",
                        help="enregistre la figure au lieu de l'afficher")
    arguments = parser.parse_args()

    if arguments.nom is None:
        parser.print_help()
        return
    if arguments.nom == "pilotage":
        if arguments.sortie:
            parser.error("-o ne s'applique qu'aux scénarios")
        from pilotage import piloter
        piloter()
        return

    scenario = SCENARIOS[arguments.nom]
    print(f"{scenario.titre}\n\n{paragraphe(scenario.lecture, 90)}")
    simulation, temps, grandeurs = jouer(scenario)
    afficher_bilan(simulation, temps, grandeurs)
    figure = figure_scenario(scenario, simulation, temps, grandeurs)
    if arguments.sortie:
        figure.savefig(arguments.sortie, dpi=150)
        print(f"\nFigure enregistrée : {arguments.sortie}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
