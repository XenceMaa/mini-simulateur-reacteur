"""Réacteur à eau pressurisée de 900 MWe en cinétique ponctuelle.

Le cœur est réduit à un point : une seule puissance, des températures moyennes.
L'état est un vecteur de 21 variables. Les températures sont en °C ; les autres
grandeurs sont rapportées à leur valeur d'équilibre à puissance nominale.

    N       puissance neutronique
    C       précurseurs de neutrons retardés (6 groupes)
    T_COMB  température moyenne du combustible
    T_MOY   température moyenne de l'eau dans le cœur
    T_ENT   température d'entrée du cœur (branche froide)
    T_VAP   température de saturation au secondaire des générateurs de vapeur
    IODE    iode 135
    XENON   xénon 135
    RESID   produits de fission responsables de la puissance résiduelle (8 groupes)

Unités : réactivité en pcm, puissance en MW, temps en s.
"""

from dataclasses import dataclass
from math import gamma, log, pi

import numpy as np
from scipy.integrate import solve_ivp

N, C, T_COMB, T_MOY, T_ENT, T_VAP, IODE, XENON, RESID = (
    0, slice(1, 7), 7, 8, 9, 10, 11, 12, slice(13, 21))
TAILLE_ETAT = 21

PCM = 1e-5

# Puissance résiduelle : la loi de Way-Wigner, 0,066 t^-0,2, est une intégrale
# d'exponentielles, qu'un seul point par décade de λ suffit à évaluer :
#   t^-0,2 = 1/Γ(0,2) ∫ λ^-0,8 exp(-λt) dλ ≈ ln(10)/Γ(0,2) Σ λ_j^0,2 exp(-λ_j t)
# Le dernier facteur est la part de chaque groupe formée après un an d'irradiation.
LAMBDA_RESID = 10.0 ** -np.arange(1, 9)
GAMMA_RESID = (0.066 * log(10) / gamma(0.2) * LAMBDA_RESID**0.2
               * (1 - np.exp(-LAMBDA_RESID * 365.25 * 86400)))


@dataclass(frozen=True)
class Parametres:
    """Données du réacteur. L'origine de chaque valeur est donnée dans le README."""

    # Cinétique
    beta_i: tuple = (0.000215, 0.001424, 0.001274, 0.002568, 0.000748, 0.000273)
    lambda_i: tuple = (0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01)  # s⁻¹
    temps_generation: float = 2e-5  # s
    source: float = 1e-11  # source de neutrons : à l'équilibre sous-critique, n = source / |ρ|

    # Bilan de réactivité
    alpha_doppler: float = -3.0  # pcm/°C de combustible
    alpha_moderateur: float = -30.0  # pcm/°C d'eau
    alpha_bore: float = -10.0  # pcm/ppm
    rho_xenon: float = -2500.0  # pcm, à l'équilibre nominal
    rho_regulation: float = -1500.0  # pcm, groupe de régulation inséré à fond
    rho_arret: float = -5000.0  # pcm, groupes d'arrêt insérés à fond
    rho_exces: float = 11_500.0  # pcm, cœur à chaud sans bore, ni xénon, ni grappes

    # Xénon
    lambda_iode: float = log(2) / (6.58 * 3600)  # s⁻¹
    lambda_xenon: float = log(2) / (9.14 * 3600)  # s⁻¹
    rendement_iode: float = 0.064
    rendement_xenon: float = 0.0025
    sigma_phi: float = 2.6e-18 * 3e13  # s⁻¹, capture par le xénon au flux nominal

    # Thermique à puissance nominale
    puissance: float = 2785.0  # MW
    t_entree: float = 286.0  # °C
    t_sortie: float = 323.2  # °C
    t_combustible: float = 650.0  # °C
    t_vapeur: float = 273.0  # °C
    t_vapeur_charge_nulle: float = 286.0  # °C
    debit: float = 13_260.0  # kg/s
    masse_eau_coeur: float = 10_700.0  # kg
    masse_eau_boucles: float = 155_000.0  # kg
    capacite_combustible: float = 24.9  # MJ/°C
    capacite_secondaire: float = 730.0  # MJ/°C
    gain_contournement: float = 278.5  # MW/°C au-dessus de t_vapeur_charge_nulle
    marge_turbine: float = 1.05  # débit vapeur maximal, soupapes grandes ouvertes

    # Arrêt automatique (AAR)
    seuil_flux: float = 1.09
    seuil_t_sortie: float = 340.0  # °C
    retard_aar: float = 0.5  # s
    duree_chute: float = 2.0  # s

    vitesse_grappes: float = 72 / 60 / 228  # s⁻¹ : 72 pas/min au plus, pour 228 pas

    @property
    def beta(self):
        return sum(self.beta_i)

    @property
    def t_moyenne(self):
        return (self.t_entree + self.t_sortie) / 2


REP900 = Parametres()


def efficacite(z):
    """Part de l'antiréactivité d'une grappe insérée de z (0 à 1) : la courbe en S.

    Elle vient du flux axial en cosinus : l'efficacité locale varie comme φ².
    """
    return z - np.sin(2 * pi * z) / (2 * pi)


class Commande:
    """Commande affine par morceaux, définie par ses nœuds (instant, valeur)."""

    def __init__(self, *noeuds):
        self.instants, self.valeurs = np.array(noeuds, dtype=float).T

    def __call__(self, t):
        return np.interp(t, self.instants, self.valeurs)

    @classmethod
    def par_paliers(cls, depart, vitesse, *etapes):
        """Commande qui part de `depart` et rejoint, à chaque étape (instant, cible), la cible."""
        noeuds = [(0, depart)]
        for instant, cible in etapes:
            valeur = noeuds[-1][1]
            noeuds += [(instant, valeur), (instant + abs(cible - valeur) / vitesse, cible)]
        return cls(*noeuds)

    def vers(self, t, cible, vitesse):
        """Commande qui quitte la valeur atteinte en t pour `cible`, à vitesse constante."""
        depart = float(self(t))
        if depart == cible:
            return Commande((t, cible))
        return Commande((t, depart), (t + abs(cible - depart) / vitesse, cible))


class Simulation:
    """Un réacteur, ses commandes et son état à l'instant t.

    Le réacteur part d'un équilibre à la `puissance` demandée (1 = nominale) ; le
    bore est ajusté pour cela. Commandes possibles, sous forme d'objets Commande :

        grappes   insertion du groupe de régulation, de 0 (extrait) à 1 (inséré)
        charge    puissance demandée par la turbine (1 = nominale)
        bore      concentration en bore (ppm)
        externe   réactivité ajoutée à la main (pcm)
    """

    def __init__(self, parametres=REP900, puissance=1.0, **commandes):
        if puissance <= 0:
            raise ValueError("la puissance initiale doit être positive (niveau source : environ 1e-9)")
        self.p = p = parametres
        self._beta_i = np.array(p.beta_i)
        self._lambda_i = np.array(p.lambda_i)

        # Coefficients d'échange déduits du régime nominal (MW/°C)
        self._h_combustible = p.puissance / (p.t_combustible - p.t_moyenne)
        self._debit_calorifique = p.puissance / (p.t_sortie - p.t_entree)
        self._h_gv = p.puissance / (p.t_moyenne - p.t_vapeur)
        chaleur_massique = self._debit_calorifique / p.debit  # MJ/kg/°C
        self._capacite_coeur = p.masse_eau_coeur * chaleur_massique
        self._capacite_boucles = p.masse_eau_boucles * chaleur_massique

        self.t = 0.0
        self.t_aar = None
        self.cause_aar = None
        self.commandes = {
            "grappes": Commande((0, 0.2)),
            "charge": Commande((0, puissance)),
            "bore": Commande((0, 0)),
            "externe": Commande((0, 0)),
        }
        inconnues = commandes.keys() - self.commandes.keys()
        if inconnues:
            raise ValueError(f"commandes inconnues : {', '.join(sorted(inconnues))}")
        self.commandes.update(commandes)

        self.y = self._etat_stationnaire(puissance)
        if "bore" not in commandes:
            self.commandes["bore"] = Commande((0, self._bore_critique(puissance)))
        self._bilan_initial = self.bilan_reactivite(0.0, self.y)
        self._evenements = [self._evenement(cause) for cause in self._ecarts_aux_seuils(self.y)]

    # --- État initial -----------------------------------------------------------

    def _etat_stationnaire(self, n):
        p = self.p
        y = np.empty(TAILLE_ETAT)
        y[[N, IODE]] = n
        y[C] = y[RESID] = n
        y[XENON] = n * (p.lambda_xenon + p.sigma_phi) / (p.lambda_xenon + p.sigma_phi * n)
        y[T_VAP] = p.t_vapeur_charge_nulle + n * (p.t_vapeur - p.t_vapeur_charge_nulle)
        y[T_MOY] = y[T_VAP] + n * p.puissance / self._h_gv
        y[T_ENT] = y[T_MOY] - n * p.puissance / (2 * self._debit_calorifique)
        y[T_COMB] = y[T_MOY] + n * p.puissance / self._h_combustible
        return y

    def _bore_critique(self, n):
        """Bore (ppm) qui équilibre le réacteur : ρ = -source/n, soit 0 en puissance."""
        bilan = self.bilan_reactivite(0.0, self.y)
        sans_bore = self.p.rho_exces + sum(bilan.values()) - bilan["bore"] - bilan["externe"]
        return (-self.p.source / n / PCM - sans_bore) / self.p.alpha_bore

    # --- Physique ---------------------------------------------------------------

    def insertion(self, t):
        """Insertion (0 à 1) du groupe de régulation, puis des groupes d'arrêt."""
        if self.t_aar is None:
            return self.commandes["grappes"](t), 0.0
        debut = self.t_aar + self.p.retard_aar
        chute = np.clip((t - debut) / self.p.duree_chute, 0, 1)
        return np.minimum(1, self.commandes["grappes"](np.minimum(t, debut)) + chute), chute

    def bilan_reactivite(self, t, y):
        """Contributions à la réactivité (pcm), hors réactivité en excès du cœur."""
        p = self.p
        regulation, arret = self.insertion(t)
        return {
            "grappes": p.rho_regulation * efficacite(regulation) + p.rho_arret * efficacite(arret),
            "doppler": p.alpha_doppler * (y[T_COMB] - p.t_combustible),
            "moderateur": p.alpha_moderateur * (y[T_MOY] - p.t_moyenne),
            "xenon": p.rho_xenon * y[XENON],
            "bore": p.alpha_bore * self.commandes["bore"](t),
            "externe": self.commandes["externe"](t),
        }

    def reactivite(self, t, y):
        """Réactivité totale (pcm)."""
        return self.p.rho_exces + sum(self.bilan_reactivite(t, y).values())

    def puissances(self, t, y):
        """Puissances (MW) : dégagée dans le combustible, tirée par la turbine, contournée."""
        p = self.p
        thermique = (1 - GAMMA_RESID.sum()) * y[N] + GAMMA_RESID @ y[RESID]
        # La turbine ne peut pas tirer plus de vapeur que la pression n'en laisse
        # passer ; formule de Duperray : p_sat (bar) ≈ (T/100)^4.
        vapeur_max = p.marge_turbine * (y[T_VAP] / p.t_vapeur) ** 4
        turbine = np.minimum(self.commandes["charge"](t), vapeur_max)
        if self.t_aar is not None:
            turbine = np.where(t < self.t_aar, turbine, 0.0)
        contournement = p.gain_contournement * np.maximum(0, y[T_VAP] - p.t_vapeur_charge_nulle)
        return p.puissance * thermique, p.puissance * turbine, contournement

    def derivees(self, t, y):
        """Second membre du système différentiel dy/dt = f(t, y)."""
        p = self.p
        n = y[N]
        rho = self.reactivite(t, y) * PCM
        thermique, turbine, contournement = self.puissances(t, y)

        combustible_vers_eau = self._h_combustible * (y[T_COMB] - y[T_MOY])
        coeur_vers_boucles = 2 * self._debit_calorifique * (y[T_MOY] - y[T_ENT])
        primaire_vers_secondaire = self._h_gv * (y[T_MOY] - y[T_VAP])

        rendement = p.rendement_iode + p.rendement_xenon
        production_xenon = (p.rendement_iode * y[IODE] + p.rendement_xenon * n) / rendement

        dy = np.empty(TAILLE_ETAT)
        dy[N] = ((rho - p.beta) * n + self._beta_i @ y[C] + p.source) / p.temps_generation
        dy[C] = self._lambda_i * (n - y[C])
        dy[T_COMB] = (thermique - combustible_vers_eau) / p.capacite_combustible
        dy[T_MOY] = (combustible_vers_eau - coeur_vers_boucles) / self._capacite_coeur
        dy[T_ENT] = (coeur_vers_boucles - primaire_vers_secondaire) / self._capacite_boucles
        dy[T_VAP] = (primaire_vers_secondaire - turbine - contournement) / p.capacite_secondaire
        dy[IODE] = p.lambda_iode * (n - y[IODE])
        dy[XENON] = ((p.lambda_xenon + p.sigma_phi) * production_xenon
                     - (p.lambda_xenon + p.sigma_phi * n) * y[XENON])
        dy[RESID] = LAMBDA_RESID * (n - y[RESID])
        return dy

    # --- Protections ------------------------------------------------------------

    def _ecarts_aux_seuils(self, y):
        """Écart au seuil de chaque protection ; positif, il déclenche l'AAR."""
        return {
            "haut flux neutronique": y[N] - self.p.seuil_flux,
            "haute température de sortie cœur": 2 * y[T_MOY] - y[T_ENT] - self.p.seuil_t_sortie,
        }

    def _evenement(self, cause):
        def ecart(t, y):
            return self._ecarts_aux_seuils(y)[cause]

        ecart.cause, ecart.terminal, ecart.direction = cause, True, 1
        return ecart

    def arreter(self, cause="manuel"):
        """Déclenche l'arrêt automatique : chute des grappes et arrêt de la turbine."""
        if self.t_aar is None:
            self.t_aar, self.cause_aar = self.t, cause

    # --- Intégration ------------------------------------------------------------

    def _prochain_noeud(self, fin):
        """Prochaine rupture de pente d'une commande, ou `fin` si elle vient avant.

        L'intégration s'y arrête : à l'équilibre, le solveur allonge son pas et
        sauterait par-dessus une manœuvre brève sans la voir.
        """
        noeuds = [t for commande in self.commandes.values() for t in commande.instants]
        if self.t_aar is not None:
            debut = self.t_aar + self.p.retard_aar
            noeuds += [debut, debut + self.p.duree_chute]
        return min([t for t in noeuds if t > self.t] + [fin])

    def avancer(self, duree, pas_max=np.inf):
        """Fait avancer le réacteur de `duree` secondes.

        Les constantes de temps vont de la milliseconde (neutrons prompts) à l'année
        (puissance résiduelle) : il faut un schéma implicite, ici Radau. LSODA, qui
        choisit seul entre explicite et implicite, s'enlise près de l'équilibre.

        Renvoie les instants calculés et les états correspondants (un par colonne).
        """
        tolerance = np.full(TAILLE_ETAT, 1e-10)
        tolerance[N] = tolerance[C] = 1e-18  # la puissance peut descendre à 1e-10
        tolerance[[T_COMB, T_MOY, T_ENT, T_VAP]] = 1e-6

        fin = self.t + duree
        instants, etats = [np.array([self.t])], [self.y[:, None]]
        while self.t < fin:
            for cause, ecart in self._ecarts_aux_seuils(self.y).items():
                if ecart > 0:
                    self.arreter(cause)
            solution = solve_ivp(
                self.derivees, (self.t, self._prochain_noeud(fin)), self.y, method="Radau",
                rtol=1e-6, atol=tolerance, max_step=pas_max,
                events=self._evenements if self.t_aar is None else None)
            if not solution.success:
                raise RuntimeError(f"échec de l'intégration à t = {self.t:.3f} s : {solution.message}")
            instants.append(solution.t[1:])
            etats.append(solution.y[:, 1:])
            self.t, self.y = float(solution.t[-1]), solution.y[:, -1]
            if solution.status == 1:  # une protection a arrêté l'intégration
                self.arreter(next(evenement.cause for evenement, passages
                                  in zip(self._evenements, solution.t_events) if passages.size))
        return np.concatenate(instants), np.concatenate(etats, axis=1)

    # --- Grandeurs affichées ----------------------------------------------------

    def grandeurs(self, t, y):
        """Grandeurs lisibles : puissances en %, températures en °C, réactivités en pcm.

        Les contributions à la réactivité sont données en écart à l'état initial.
        """
        p = self.p
        thermique, turbine, contournement = self.puissances(t, y)
        bilan = self.bilan_reactivite(t, y)
        return {
            "neutronique": 100 * y[N],
            "thermique": 100 * thermique / p.puissance,
            "turbine": 100 * turbine / p.puissance,
            "contournement": 100 * contournement / p.puissance,
            "t_combustible": y[T_COMB],
            "t_entree": y[T_ENT],
            "t_moyenne": y[T_MOY],
            "t_sortie": 2 * y[T_MOY] - y[T_ENT],
            "iode": y[IODE],
            "xenon": y[XENON],
            "rho_total": p.rho_exces + sum(bilan.values()),
            **{f"rho_{nom}": valeur - self._bilan_initial[nom] for nom, valeur in bilan.items()},
        }
