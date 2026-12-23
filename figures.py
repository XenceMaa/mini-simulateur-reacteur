"""Mise en forme des courbes, commune aux scénarios et au pupitre."""

import re
import textwrap
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator

ENCRE, ENCRE_PALE, AXE, GRILLE = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
BLEU, ORANGE, TURQUOISE = "#257de0", "#f47230", "#00b894"
JAUNE, ROSE, VERT = "#f2a600", "#ee7fac", "#008a17"
ROUGE = "#dc3c3d"  # réservé à l'arrêt automatique

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 9,
    "text.color": ENCRE,
    "axes.edgecolor": AXE,
    "axes.labelcolor": ENCRE_PALE,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRILLE,
    "grid.linewidth": 0.8,
    "xtick.color": AXE,
    "ytick.color": AXE,
    "xtick.labelcolor": ENCRE_PALE,
    "ytick.labelcolor": ENCRE_PALE,
    "lines.linewidth": 2,
    "lines.solid_capstyle": "round",
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "legend.labelcolor": ENCRE_PALE,
})


@dataclass(frozen=True)
class Panneau:
    titre: str
    series: tuple  # (clé dans Simulation.grandeurs, nom affiché, couleur)
    etendue_min: float = 0.0  # hauteur minimale de l'axe, pour ne pas zoomer sur du bruit
    log: bool = False


PANNEAUX = {
    "puissance": Panneau("Puissance (% de la puissance nominale)", (
        ("neutronique", "Neutronique", BLEU),
        ("thermique", "Thermique", ORANGE),
        ("turbine", "Turbine", TURQUOISE),
        ("contournement", "Contournement turbine (GCT)", JAUNE)), 10),
    "neutronique": Panneau("Puissance neutronique (% de la puissance nominale)", (
        ("neutronique", "Neutronique", BLEU),), log=True),
    "thermique": Panneau("Puissance thermique (% de la puissance nominale)", (
        ("thermique", "Thermique", ORANGE),), log=True),
    "combustible": Panneau("Température moyenne du combustible (°C)", (
        ("t_combustible", "Combustible", ORANGE),), 10),
    "eau": Panneau("Température de l'eau primaire (°C)", (
        ("t_sortie", "Sortie du cœur", ORANGE),
        ("t_moyenne", "Moyenne", TURQUOISE),
        ("t_entree", "Entrée du cœur", BLEU)), 5),
    "poisons": Panneau("Iode 135 et xénon 135 (équilibre nominal = 1)", (
        ("iode", "Iode", BLEU),
        ("xenon", "Xénon", JAUNE)), 0.1),
    "reactivite": Panneau("Réactivité (pcm ; contributions en écart à l'état initial)", (
        ("rho_grappes", "Grappes", BLEU),
        ("rho_doppler", "Doppler", ORANGE),
        ("rho_moderateur", "Modérateur", TURQUOISE),
        ("rho_xenon", "Xénon", JAUNE),
        ("rho_bore", "Bore", ROSE),
        ("rho_externe", "Externe", VERT),
        ("rho_total", "Totale", ENCRE)), 20),
}


def nombre(valeur, format_=",.1f"):
    """Écrit un nombre à la française : virgule décimale, vrai signe moins, milliers espacés."""
    texte = format(valeur, format_)
    if float(texte.replace(",", "")) == 0:
        texte = texte.replace("-", "")  # « -0.0 »
    return texte.replace(",", " ").replace(".", ",").replace("-", "−")


def paragraphe(texte, largeur):
    """Coupe un texte en lignes, sans séparer un nombre de son unité."""
    return textwrap.fill(re.sub(r"(?<=[\d−]) | (?=[:;%−])", "\u00a0", texte), largeur)


VIRGULE = FuncFormatter(lambda valeur, _: f"{valeur:g}".replace(".", ",").replace("-", "−"))


def cadrer(ax, valeurs, etendue_min):
    """Cadre l'axe vertical sur les valeurs, sans descendre sous `etendue_min`."""
    bas, haut = min(v.min() for v in valeurs), max(v.max() for v in valeurs)
    demi = max(haut - bas, etendue_min) / 2 * 1.08
    ax.set_ylim((bas + haut) / 2 - demi, (bas + haut) / 2 + demi)


def preparer(ax, panneau, series):
    """Habille un panneau et y crée une courbe vide par série."""
    ax.set_title(panneau.titre, pad=22)
    ax.tick_params(which="both", length=0)
    ax.grid(axis="x", visible=False)
    if panneau.log:
        ax.set_yscale("log")
    else:
        ax.yaxis.set_major_formatter(VIRGULE)
    courbes = {cle: ax.plot([], [], color=couleur, label=nom)[0] for cle, nom, couleur in series}
    if len(series) > 1:
        ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), borderaxespad=0.1,
                  ncols=len(series), handlelength=1.2, columnspacing=1.2, handletextpad=0.5)
    return courbes


def figure_scenario(scenario, simulation, temps, grandeurs):
    """Quatre panneaux qui partagent l'axe des temps."""
    nom_unite, secondes = scenario.unite
    seuil, t_aar = 100 * simulation.p.seuil_flux, simulation.t_aar
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), sharex=True, layout="constrained")
    fig.get_layout_engine().set(rect=(0.005, 0, 0.99, 0.875), hspace=0.06, wspace=0.04)
    fig.text(0.012, 0.965, scenario.titre, fontsize=14, fontweight="bold", va="center")
    fig.text(0.012, 0.94, paragraphe(scenario.lecture, 150), fontsize=9.5, color=ENCRE_PALE, va="top",
             linespacing=1.4)

    for ax, nom in zip(axes.flat, scenario.panneaux):
        panneau = PANNEAUX[nom]
        # Une série négligeable devant les autres n'apprend rien : on ne la trace pas.
        amplitudes = {cle: np.abs(grandeurs[cle]).max() for cle, _, _ in panneau.series}
        series = [s for s in panneau.series if amplitudes[s[0]] > 0.01 * max(amplitudes.values())]
        courbes = preparer(ax, panneau, series)
        for cle, courbe in courbes.items():
            courbe.set_data(temps / secondes, grandeurs[cle])
        if panneau.log:
            ax.relim()
            ax.autoscale_view()
        else:
            cadrer(ax, [grandeurs[cle] for cle in courbes], panneau.etendue_min)
        if nom == "puissance" and grandeurs["neutronique"].max() > seuil - 3:
            ax.axhline(seuil, color=ENCRE_PALE, linewidth=1.5, linestyle=(0, (4, 2.7)), zorder=1)
            ax.annotate(f"Seuil d'arrêt automatique : {seuil:.0f} %", (1, seuil),
                        xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points",
                        ha="right", color=ENCRE_PALE, fontsize=8.5)
            ax.set_ylim(top=max(ax.get_ylim()[1], seuil + 0.12 * np.ptp(ax.get_ylim())))
        if t_aar is not None:
            ax.axvline(t_aar / secondes, color=ROUGE, linewidth=1, zorder=1)
            ax.annotate("AAR", (t_aar / secondes, 1), xycoords=("data", "axes fraction"), va="top",
                        xytext=(4, 0), textcoords="offset points", color=ENCRE_PALE, fontsize=8.5)
    axes[0, 0].set_xlim(0, temps[-1] / secondes)
    axes[0, 0].xaxis.set_major_locator(MaxNLocator(8, integer=True))
    for ax in axes[1]:
        ax.set_xlabel(f"Temps ({nom_unite})")
    return fig
