"""Validation du modèle contre des solutions publiées ou analytiques.

    python3 -m unittest -v
"""

import unittest
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from reacteur import (N, PCM, REP900, T_COMB, T_ENT, T_MOY, T_VAP, TAILLE_ETAT, XENON, Commande,
                      Simulation, efficacite)
from simulateur import SCENARIOS, jouer

HEURE = 3600
AN = 365.25 * 86400

# Neutronique seule : ni source, ni contre-réactions.
SANS_RETROACTION = dict(source=0, alpha_doppler=0, alpha_moderateur=0, rho_xenon=0)

# « Thermal Reactor I » de B. Ganapol, arXiv:2406.11822, tableau A.II.
GANAPOL = replace(
    REP900, temps_generation=5e-4,
    beta_i=(0.000285, 0.0015975, 0.00141, 0.0030525, 0.00096, 0.000195),
    lambda_i=(0.0127, 0.0317, 0.115, 0.311, 1.40, 3.87), **SANS_RETROACTION)


def periode_nordheim(p, rho):
    """Période stable (s), par l'équation de Nordheim : ρ = ωΛ + Σ β_i ω / (ω + λ_i)."""
    beta, lambda_ = np.array(p.beta_i), np.array(p.lambda_i)
    omega = brentq(lambda w: w * p.temps_generation + (beta * w / (w + lambda_)).sum() - rho * PCM, 0, 1)
    return 1 / omega


class Cinetique(unittest.TestCase):
    def comparer_a_ganapol(self, externe, reference):
        n0 = 1e-9  # assez bas pour ne rien échauffer : la réponse est proportionnelle à n0
        simulation = Simulation(GANAPOL, puissance=n0, externe=externe)
        for t, attendu in reference.items():
            simulation.avancer(t - simulation.t)
            with self.subTest(t=t):
                self.assertAlmostEqual(simulation.y[N] / n0 / attendu, 1, delta=1e-6)

    def test_echelon_moins_un_demi_dollar(self):  # tableau 2a
        self.comparer_a_ganapol(Commande((0, -375)), {
            0.1: 6.989252255707e-1, 1: 6.070535656062e-1, 5: 4.825530299222e-1,
            10: 3.960776907155e-1, 100: 7.158285443859e-2, 200: 1.693479165875e-2})

    def test_echelon_moins_un_dollar(self):  # tableau 2b
        self.comparer_a_ganapol(Commande((0, -750)), {
            0.1: 5.205642866088e-1, 1: 4.333334453006e-1, 5: 3.106777684278e-1,
            10: 2.361106507888e-1, 100: 2.866764245448e-2, 200: 5.590596793349e-3})

    def test_reactivite_en_zigzag(self):  # tableau 4 ; la puissance est multipliée par 7e7
        self.comparer_a_ganapol(Commande((0, 0), (0.5, 375), (1, 0), (1.5, 375)), {
            0.5: 1.721422422085, 1: 1.211127414825, 1.5: 1.892226140394,
            2: 2.521600530004, 10: 1.204710535483e1, 100: 6.815556888477e7})

    def test_periode_stable(self):
        p = replace(REP900, **SANS_RETROACTION)
        for rho in (50, 100, 200):
            with self.subTest(rho=rho):
                periode = periode_nordheim(p, rho)
                simulation = Simulation(p, puissance=1e-9, externe=Commande((0, rho)))
                simulation.avancer(8 * periode)  # extinction des termes transitoires
                avant = simulation.y[N]
                simulation.avancer(periode)
                self.assertAlmostEqual(np.log(simulation.y[N] / avant), 1, delta=1e-3)

    def test_multiplication_sous_critique(self):
        simulation = Simulation(puissance=REP900.source / (800 * PCM), externe=Commande((0, 400)))
        simulation.avancer(HEURE)
        self.assertAlmostEqual(simulation.y[N] / (REP900.source / (400 * PCM)), 1, delta=1e-3)


class Thermique(unittest.TestCase):
    def test_equilibre_initial(self):
        for puissance in (1e-9, 0.1, 0.5, 1.0):
            with self.subTest(puissance=puissance):
                simulation = Simulation(puissance=puissance)
                np.testing.assert_allclose(simulation.derivees(0, simulation.y), 0, atol=1e-10)

    def test_temperatures_nominales(self):
        y = Simulation().y
        self.assertAlmostEqual(y[T_ENT], REP900.t_entree)
        self.assertAlmostEqual(2 * y[T_MOY] - y[T_ENT], REP900.t_sortie)
        self.assertAlmostEqual(y[T_COMB], REP900.t_combustible)

    def test_conservation_de_l_energie(self):
        """Loin de l'équilibre, la chaleur stockée = produite - évacuée."""
        simulation = Simulation()
        p = simulation.p
        y = simulation.y * np.random.default_rng(0).uniform(0.9, 1.1, TAILLE_ETAT)
        dy = simulation.derivees(0, y)
        stockee = (p.capacite_combustible * dy[T_COMB] + simulation._capacite_coeur * dy[T_MOY]
                   + simulation._capacite_boucles * dy[T_ENT] + p.capacite_secondaire * dy[T_VAP])
        produite, turbine, contournement = simulation.puissances(0, y)
        self.assertAlmostEqual(stockee, produite - turbine - contournement, places=6)

    def test_le_reacteur_suit_la_turbine(self):
        """Grappes fixes, charge à 90 % : l'eau s'échauffe jusqu'à annuler la réactivité."""
        p = replace(REP900, rho_xenon=0)
        simulation = Simulation(p, charge=Commande((0, 0.9)))
        t_moyenne = simulation.y[T_MOY]
        simulation.avancer(6 * HEURE)
        # α_D (ΔT_m - 0,1 (T_comb - T_moy)) + α_m ΔT_m = 0
        attendu = (0.1 * (p.t_combustible - p.t_moyenne) * p.alpha_doppler
                   / (p.alpha_doppler + p.alpha_moderateur))
        self.assertAlmostEqual(simulation.y[N], 0.9, delta=1e-3)
        self.assertAlmostEqual(simulation.y[T_MOY] - t_moyenne, attendu, delta=0.02)


class ApresArret(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.simulation = Simulation()
        cls.simulation.arreter()
        cls.temps, cls.etats = cls.simulation.avancer(72 * HEURE, pas_max=300)

    def test_pic_xenon(self):
        """Solution de Bateman pour la chaîne iode → xénon, sans flux."""
        p = self.simulation.p
        rendement = p.rendement_iode / (p.rendement_iode + p.rendement_xenon)
        t = self.temps
        bateman = (np.exp(-p.lambda_xenon * t)
                   + rendement * (p.lambda_xenon + p.sigma_phi) / (p.lambda_iode - p.lambda_xenon)
                   * (np.exp(-p.lambda_xenon * t) - np.exp(-p.lambda_iode * t)))
        np.testing.assert_allclose(self.etats[XENON], bateman, atol=2e-3)

    def test_puissance_residuelle(self):
        """Loi de Way-Wigner après un an d'irradiation : 0,066 (t^-0,2 - (t + T)^-0,2)."""
        thermique = self.simulation.puissances(self.temps, self.etats)[0] / REP900.puissance
        for heures in (1, 8, 24, 72):
            with self.subTest(heures=heures):
                t = heures * HEURE
                attendu = 0.066 * (t**-0.2 - (t + AN) ** -0.2)
                self.assertAlmostEqual(np.interp(t, self.temps, thermique) / attendu, 1, delta=0.03)


class Protections(unittest.TestCase):
    def test_haut_flux(self):
        retrait = Commande.par_paliers(0.4, REP900.vitesse_grappes, (10, 0))
        simulation = Simulation(grappes=retrait)
        temps, etats = simulation.avancer(60)
        self.assertEqual(simulation.cause_aar, "haut flux neutronique")
        self.assertAlmostEqual(np.interp(simulation.t_aar, temps, etats[N]), REP900.seuil_flux, places=4)

        # Toutes les grappes sont au fond, d'où qu'elles soient parties.
        self.assertEqual(simulation.insertion(60), (1, 1))
        chute = simulation.grandeurs(60, simulation.y)["rho_grappes"]
        attendu = REP900.rho_arret + REP900.rho_regulation * (1 - efficacite(0.4))
        self.assertAlmostEqual(chute, attendu)

    def test_seuil_deja_depasse(self):
        simulation = Simulation()
        simulation.y[N] = 1.2
        simulation.avancer(1)
        self.assertEqual(simulation.t_aar, 0)


class Integration(unittest.TestCase):
    def test_petits_pas_ou_grand_pas(self):
        """Le pupitre avance par petits pas : le résultat ne doit pas en dépendre."""
        def simulation():
            return Simulation(grappes=Commande.par_paliers(0.4, REP900.vitesse_grappes, (3, 0)))

        directe, hachee = simulation(), simulation()
        directe.avancer(30)
        for _ in range(300):
            hachee.avancer(0.1)
        self.assertAlmostEqual(directe.t_aar, hachee.t_aar, places=3)
        np.testing.assert_allclose(directe.y, hachee.y, rtol=1e-4)

    def test_manoeuvre_breve_apres_un_long_equilibre(self):
        """Une impulsion de 0,1 s après une heure de calme ne doit pas être sautée."""
        impulsion = Commande((3600, 0), (3600.01, 50), (3600.11, 50), (3600.12, 0))
        _, etats = Simulation(externe=impulsion).avancer(2 * HEURE)
        self.assertGreater(etats[N].max(), 1.07)

    def test_commande_inconnue(self):
        with self.assertRaises(ValueError):
            Simulation(grappe=Commande((0, 0.5)))


class Scenarios(unittest.TestCase):
    def test_tous_se_deroulent(self):
        for nom, scenario in SCENARIOS.items():
            with self.subTest(nom=nom):
                simulation, temps, grandeurs = jouer(scenario)
                self.assertAlmostEqual(temps[-1], scenario.duree)
                self.assertEqual(simulation.t_aar is not None, nom in ("retrait", "xenon"))
                self.assertTrue(all(np.isfinite(v).all() for v in grandeurs.values()))


if __name__ == "__main__":
    unittest.main()
