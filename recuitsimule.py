import random
import math
import time
import matplotlib.pyplot as plt
import numpy as np

# --- Paramètres ---
NUM_VILLES = 50  # Augmentation du nombre de villes
MAX_ITER = 2000  # Augmentation des itérations
TEMP_INIT = 1000
ALPHA = 0.995  # Refroidissement plus lent pour meilleure exploration

# --- Génération aléatoire des villes ---
print(f"Génération de {NUM_VILLES} villes...")
villes = [(random.randint(0, 100), random.randint(0, 100)) for _ in range(NUM_VILLES)]

# --- Matrice des distances pour optimisation ---
print("Création de la matrice des distances...")
matrice_distances = [[0] * NUM_VILLES for _ in range(NUM_VILLES)]
for i in range(NUM_VILLES):
    for j in range(NUM_VILLES):
        matrice_distances[i][j] = math.sqrt((villes[i][0] - villes[j][0]) ** 2 +
                                            (villes[i][1] - villes[j][1]) ** 2)


# --- Calcul du coût total d'un trajet (optimisé) ---
def cout_trajet(trajet, matrice=matrice_distances):
    total = 0
    n = len(trajet)
    for i in range(n):
        total += matrice[trajet[i]][trajet[(i + 1) % n]]
    return total


# --- Génération de voisins avec différentes stratégies ---
def voisin_echange(trajet):
    """Échange deux villes aléatoires"""
    i, j = random.sample(range(len(trajet)), 2)
    nouveau = trajet[:]
    nouveau[i], nouveau[j] = nouveau[j], nouveau[i]
    return nouveau


def voisin_inversion(trajet):
    """Inverse une sous-séquence du trajet"""
    i, j = sorted(random.sample(range(len(trajet)), 2))
    nouveau = trajet[:]
    nouveau[i:j + 1] = reversed(nouveau[i:j + 1])
    return nouveau


def voisin_deplacement(trajet):
    """Déplace une ville à une autre position"""
    if len(trajet) < 3:
        return trajet[:]
    i = random.randint(0, len(trajet) - 1)
    j = random.randint(0, len(trajet) - 1)
    while j == i:
        j = random.randint(0, len(trajet) - 1)

    nouveau = trajet[:]
    ville = nouveau.pop(i)
    nouveau.insert(j, ville)
    return nouveau


def generer_voisin(trajet):
    """Choisit aléatoirement une stratégie de voisinage"""
    strategies = [voisin_echange, voisin_inversion, voisin_deplacement]
    return random.choice(strategies)(trajet)


# --- Recuit Simulé amélioré avec suivi des statistiques ---
def recuit_simule_ameliore(villes, max_iter, temp_init, alpha):
    # Initialisation des statistiques
    historique_couts = []
    historique_meilleur_cout = []
    historique_temperature = []
    historique_acceptations = []

    temps_debut = time.time()

    # Solution initiale
    solution = list(range(len(villes)))
    random.shuffle(solution)
    cout_courant = cout_trajet(solution)

    meilleur_solution = solution[:]
    meilleur_cout = cout_courant

    temp = temp_init
    acceptations = 0

    print(f"\n--- Début du Recuit Simulé ---")
    print(f"Nombre de villes : {NUM_VILLES}")
    print(f"Nombre d'itérations : {max_iter}")
    print(f"Température initiale : {temp_init}")
    print(f"Taux de refroidissement : {alpha}")
    print(f"Coût initial : {cout_courant:.2f}\n")

    for iteration in range(max_iter):
        # Génération d'un voisin
        voisin = generer_voisin(solution)
        cout_voisin = cout_trajet(voisin)
        delta = cout_voisin - cout_courant

        # Critère d'acceptation
        if delta < 0 or random.random() < math.exp(-delta / temp):
            solution = voisin
            cout_courant = cout_voisin
            acceptations += 1

            # Mise à jour de la meilleure solution
            if cout_voisin < meilleur_cout:
                meilleur_solution = voisin[:]
                meilleur_cout = cout_voisin
                if iteration % 100 == 0:  # Affichage périodique des améliorations
                    print(f"Itération {iteration}: Nouveau meilleur coût = {meilleur_cout:.2f}")

        # Refroidissement
        temp *= alpha

        # Enregistrement des statistiques
        historique_couts.append(cout_courant)
        historique_meilleur_cout.append(meilleur_cout)
        historique_temperature.append(temp)
        historique_acceptations.append(acceptations / (iteration + 1))

    temps_execution = time.time() - temps_debut

    return (meilleur_solution, meilleur_cout, historique_couts,
            historique_meilleur_cout, historique_temperature,
            historique_acceptations, temps_execution)


# --- Analyse et affichage des résultats ---
def analyser_resultats(meilleur_solution, meilleur_cout, historique_couts,
                       historique_meilleur_cout, historique_temperature,
                       historique_acceptations, temps_execution):
    print("\n" + "=" * 70)
    print("RÉSULTATS DÉTAILLÉS - RECUIT SIMULÉ")
    print("=" * 70)

    # Statistiques de base
    cout_initial = historique_couts[0]
    amelioration_absolue = cout_initial - meilleur_cout
    amelioration_relative = (amelioration_absolue / cout_initial) * 100

    print(f"Nombre de villes : {NUM_VILLES}")
    print(f"Temps d'exécution : {temps_execution:.2f} secondes")
    print(f"Nombre d'itérations : {MAX_ITER}")
    print(f"Température finale : {historique_temperature[-1]:.6f}")
    print(f"Taux d'acceptation moyen : {historique_acceptations[-1]:.3f}")
    print(f"\n--- PERFORMANCE ---")
    print(f"Coût initial : {cout_initial:.2f}")
    print(f"Meilleur coût trouvé : {meilleur_cout:.2f}")
    print(f"Amélioration absolue : {amelioration_absolue:.2f}")
    print(f"Amélioration relative : {amelioration_relative:.1f}%")

    # Analyse statistique des coûts explorés
    couts_array = np.array(historique_couts)
    print(f"\n--- STATISTIQUES DES COÛTS ---")
    print(f"Coût minimum : {couts_array.min():.2f}")
    print(f"Coût maximum : {couts_array.max():.2f}")
    print(f"Coût moyen : {couts_array.mean():.2f}")
    print(f"Écart-type : {couts_array.std():.2f}")
    print(f"Médiane : {np.median(couts_array):.2f}")

    # Analyse de convergence
    iterations_meilleur = np.argmin(historique_meilleur_cout)
    print(f"\n--- CONVERGENCE ---")
    print(f"Meilleure solution trouvée à l'itération : {iterations_meilleur}")
    print(
        f"Dernière amélioration à l'itération : {len(historique_meilleur_cout) - 1 - np.argmin(historique_meilleur_cout[::-1])}")

    return {
        'cout_initial': cout_initial,
        'meilleur_cout': meilleur_cout,
        'amelioration_absolue': amelioration_absolue,
        'amelioration_relative': amelioration_relative,
        'temps_execution': temps_execution,
        'statistiques_couts': {
            'min': couts_array.min(),
            'max': couts_array.max(),
            'moyenne': couts_array.mean(),
            'ecart_type': couts_array.std(),
            'mediane': np.median(couts_array)
        }
    }


# --- Visualisation des résultats ---
def visualiser_resultats(historique_couts, historique_meilleur_cout,
                         historique_temperature, historique_acceptations,
                         stats, temps_execution):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Graphique 1: Évolution des coûts
    axes[0, 0].plot(historique_couts, 'b-', alpha=0.5, label='Coût courant', linewidth=0.5)
    axes[0, 0].plot(historique_meilleur_cout, 'r-', linewidth=2, label='Meilleur coût')
    axes[0, 0].set_xlabel('Itérations')
    axes[0, 0].set_ylabel('Distance')
    axes[0, 0].set_title(f'Évolution des Coûts\nVilles: {NUM_VILLES} - Temps: {temps_execution:.2f}s')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Graphique 2: Évolution de la température
    axes[0, 1].semilogy(historique_temperature, 'g-')
    axes[0, 1].set_xlabel('Itérations')
    axes[0, 1].set_ylabel('Température (échelle log)')
    axes[0, 1].set_title('Évolution de la Température')
    axes[0, 1].grid(True, alpha=0.3)

    # Graphique 3: Distribution des coûts explorés
    axes[1, 0].hist(historique_couts, bins=50, alpha=0.7, color='blue', edgecolor='black')
    axes[1, 0].axvline(stats['meilleur_cout'], color='red', linestyle='--',
                       label=f"Meilleur: {stats['meilleur_cout']:.2f}")
    axes[1, 0].axvline(stats['statistiques_couts']['moyenne'], color='orange', linestyle='--',
                       label=f"Moyenne: {stats['statistiques_couts']['moyenne']:.2f}")
    axes[1, 0].set_xlabel('Distance')
    axes[1, 0].set_ylabel('Fréquence')
    axes[1, 0].set_title('Distribution des Coûts Explorés')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Graphique 4: Taux d'acceptation
    axes[1, 1].plot(historique_acceptations, 'purple')
    axes[1, 1].set_xlabel('Itérations')
    axes[1, 1].set_ylabel('Taux d\'acceptation')
    axes[1, 1].set_title('Évolution du Taux d\'Acceptation')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# --- Exécution principale ---
if __name__ == "__main__":
    print("Démarrage du Recuit Simulé pour le Problème du Voyageur de Commerce")
    print("=" * 70)

    # Exécution de l'algorithme
    (meilleur_solution, meilleur_cout, historique_couts,
     historique_meilleur_cout, historique_temperature,
     historique_acceptations, temps_execution) = recuit_simule_ameliore(
        villes, MAX_ITER, TEMP_INIT, ALPHA)

    # Analyse des résultats
    stats = analyser_resultats(meilleur_solution, meilleur_cout, historique_couts,
                               historique_meilleur_cout, historique_temperature,
                               historique_acceptations, temps_execution)

    # Affichage du meilleur trajet (formaté)
    print(f"\n--- MEILLEUR TRAJET TROUVÉ ({NUM_VILLES} villes) ---")
    for i in range(0, len(meilleur_solution), 10):
        print(f"  {meilleur_solution[i:i + 10]}")

    # Visualisation
    visualiser_resultats(historique_couts, historique_meilleur_cout,
                         historique_temperature, historique_acceptations,
                         stats, temps_execution)