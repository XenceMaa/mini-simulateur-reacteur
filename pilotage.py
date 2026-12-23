"""Pupitre interactif : agir sur les grappes, la turbine et le bore, en temps réel ou accéléré."""

import time
from collections import deque
from math import log

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, RadioButtons, Slider

from figures import (AXE, BLEU, ENCRE, ENCRE_PALE, GRILLE, PANNEAUX, ROUGE, cadrer, nombre,
                     paragraphe, preparer)
from reacteur import REP900, N, Simulation

INTERVALLE = 100  # ms entre deux images
POINTS_AFFICHES = 1200  # soit deux minutes de temps réel

# Commande : nom affiché, unité, bornes du curseur, facteur vers l'unité du modèle,
# vitesse maximale (par seconde, dans l'unité du modèle)
CURSEURS = {
    "grappes": ("Grappes insérées", "%", (0, 100), 0.01, REP900.vitesse_grappes),
    "charge": ("Demande de la turbine", "%", (0, 100), 0.01, 0.01),
    "bore": ("Bore", "ppm", (400, 1400), 1, 0.1),
}
ACCELERATIONS = {"× 1": 1, "× 10": 10, "× 100": 100, "× 1000": 1000}
CADRANS = ("Temps simulé", "Puissance neutronique", "Température moyenne", "Réactivité",
           "Temps de doublement", "Grappes insérées", "Bore", "Xénon")


def duree_lisible(secondes):
    minutes, s = divmod(int(secondes), 60)
    heures, m = divmod(minutes, 60)
    if heures:
        return f"{heures} h {m:02d} min"
    return f"{m} min {s:02d} s" if m else f"{s} s"


class Pupitre:
    def __init__(self):
        self.fig = plt.figure("Pupitre REP 900 MWe", figsize=(13, 8))
        self.acceleration = 1
        self.en_marche = True
        self._creer_cadrans()
        self._creer_panneaux()
        self._creer_commandes()
        self.reinitialiser()

    # --- Construction de la fenêtre ---------------------------------------------

    def _creer_cadrans(self):
        self.cadrans = {}
        for k, nom in enumerate(CADRANS):
            x = 0.05 + k * 0.118
            self.fig.text(x, 0.972, nom, fontsize=8.5, color=ENCRE_PALE, va="center")
            self.cadrans[nom] = self.fig.text(x, 0.938, "", fontsize=14, fontweight="bold", va="center")
        self.message = self.fig.text(0.05, 0.897, "", fontsize=9.5, va="center")

    def _creer_panneaux(self):
        grille = self.fig.add_gridspec(2, 2, left=0.05, right=0.985, top=0.79, bottom=0.27,
                                       hspace=0.55, wspace=0.12)
        self.panneaux = []
        for case, nom in zip(grille, ("puissance", "reactivite", "combustible", "eau")):
            ax = self.fig.add_subplot(case)
            series = [s for s in PANNEAUX[nom].series if s[0] != "rho_externe"]
            self.panneaux.append((ax, PANNEAUX[nom], preparer(ax, PANNEAUX[nom], series)))

    def _creer_commandes(self):
        self.curseurs = {}
        for k, (cle, (nom, unite, bornes, _, _)) in enumerate(CURSEURS.items()):
            curseur = Slider(self.fig.add_axes((0.17, 0.155 - 0.05 * k, 0.36, 0.03)), f"{nom}  ", *bornes,
                             valstep=1, valfmt=f"  %d {unite.replace('%', '%%')}", color=BLEU,
                             track_color=GRILLE, initcolor="none")
            curseur.on_changed(lambda valeur, cle=cle: self.agir(cle, valeur))
            self.curseurs[cle] = curseur

        self.fig.text(0.655, 0.185, "Vitesse de simulation", fontsize=8.5, color=ENCRE_PALE)
        axe = self.fig.add_axes((0.645, 0.03, 0.1, 0.15))
        axe.axis("off")
        self.choix_vitesse = RadioButtons(axe, list(ACCELERATIONS), activecolor=BLEU)
        self.choix_vitesse.on_clicked(self.accelerer)

        self.boutons = {}
        for k, (nom, action) in enumerate((("Arrêt automatique (AAR)", lambda _: self.sim.arreter()),
                                           ("Pause", self.basculer_pause),
                                           ("Réinitialiser", lambda _: self.reinitialiser()))):
            axe = self.fig.add_axes((0.8, 0.145 - 0.055 * k, 0.185, 0.043))
            plt.setp(axe.spines.values(), visible=True, color=AXE)
            bouton = Button(axe, nom, color="white", hovercolor=GRILLE)
            bouton.on_clicked(action)
            self.boutons[nom] = bouton
        self.boutons["Arrêt automatique (AAR)"].label.set(color=ROUGE, fontweight="bold")

    # --- Actions ----------------------------------------------------------------

    def reinitialiser(self):
        """Repart de l'équilibre à pleine puissance."""
        self.sim = Simulation()
        self.points = deque(maxlen=POINTS_AFFICHES)
        for cle, curseur in self.curseurs.items():
            curseur.eventson = False  # replacer le curseur n'est pas une action de pilotage
            curseur.set_val(round(float(self.sim.commandes[cle](0)) / CURSEURS[cle][3]))
            curseur.eventson = True
        self.derniere_image = time.perf_counter()
        self._enregistrer()
        self.dessiner()

    def agir(self, cle, valeur):
        """Donne une nouvelle consigne ; la commande la rejoint à sa vitesse maximale."""
        if cle == "grappes" and self.sim.t_aar is not None:
            return  # les grappes sont tombées
        _, _, _, facteur, vitesse = CURSEURS[cle]
        commandes = self.sim.commandes
        commandes[cle] = commandes[cle].vers(self.sim.t, valeur * facteur, vitesse)

    def accelerer(self, nom):
        self.acceleration = ACCELERATIONS[nom]

    def basculer_pause(self, _=None):
        self.en_marche = not self.en_marche
        self.boutons["Pause"].label.set_text("Pause" if self.en_marche else "Reprendre")
        self.fig.canvas.draw_idle()

    # --- Boucle -----------------------------------------------------------------

    def image(self):
        """Avance du temps écoulé depuis l'image précédente, puis redessine."""
        maintenant = time.perf_counter()
        ecoule = min(maintenant - self.derniere_image, 0.5)  # pas de bond si la fenêtre a gelé
        self.derniere_image = maintenant
        if self.en_marche:
            self.sim.avancer(ecoule * self.acceleration)
            self._enregistrer()
            self.dessiner()

    def _enregistrer(self):
        self.points.append((self.sim.t, self.sim.grandeurs(self.sim.t, self.sim.y)))

    def dessiner(self):
        temps = np.array([t for t, _ in self.points])
        nom_unite, secondes = next(
            u for u in (("s", 1), ("min", 60), ("h", 3600)) if temps[-1] < 600 * u[1] or u[0] == "h")
        for k, (ax, panneau, courbes) in enumerate(self.panneaux):
            valeurs = {cle: np.array([g[cle] for _, g in self.points]) for cle in courbes}
            for cle, courbe in courbes.items():
                courbe.set_data(temps / secondes, valeurs[cle])
            cadrer(ax, list(valeurs.values()), panneau.etendue_min)
            ax.set_xlim(temps[0] / secondes, max(temps[-1], temps[0] + 30) / secondes)
            if k >= 2:
                ax.set_xlabel(f"Temps ({nom_unite})")
        self._mettre_a_jour_cadrans(self.points[-1][1])
        self.fig.canvas.draw_idle()

    def _mettre_a_jour_cadrans(self, g):
        sim = self.sim
        variation = sim.derivees(sim.t, sim.y)[N]
        doublement = log(2) * sim.y[N] / variation if variation else float("inf")
        textes = (
            duree_lisible(sim.t),
            f"{nombre(g['neutronique'], ',.1f' if g['neutronique'] >= 0.1 else '.1e')} %",
            f"{nombre(g['t_moyenne'])} °C",
            f"{nombre(g['rho_total'], ',.0f')} pcm",
            f"{nombre(doublement, ',.0f')} s" if abs(doublement) < 1000 else "stable",
            f"{nombre(100 * float(sim.insertion(sim.t)[0]), '.0f')} %",
            f"{nombre(float(sim.commandes['bore'](sim.t)), ',.0f')} ppm",
            f"{nombre(sim.p.rho_xenon * g['xenon'], ',.0f')} pcm",
        )
        for texte, cadran in zip(textes, self.cadrans.values()):
            cadran.set_text(texte)

        demande = 100 * float(sim.commandes["charge"](sim.t))
        if sim.t_aar is not None:
            message = (f"Arrêt automatique à {duree_lisible(sim.t_aar)} : {sim.cause_aar}. Toutes les "
                       "grappes sont tombées ; il reste à évacuer la puissance résiduelle.")
        elif g["contournement"] > 1:
            message = ("Contournement turbine ouvert : le réacteur produit plus que la turbine ne demande. "
                       "Insérer les grappes ou borer.")
        elif g["turbine"] < demande - 1:
            message = ("Pression de vapeur trop basse pour tenir la charge demandée. "
                       "Extraire les grappes ou diluer le bore.")
        else:
            message = "La turbine fixe la puissance ; les grappes et le bore fixent la température."
        self.message.set_text(paragraphe(message, 200))
        self.message.set_color(ROUGE if sim.t_aar is not None else ENCRE)


def piloter():
    pupitre = Pupitre()
    minuterie = pupitre.fig.canvas.new_timer(interval=INTERVALLE)
    minuterie.add_callback(pupitre.image)
    minuterie.start()
    plt.show()
