import random
import math
import time
import matplotlib.pyplot as plt

# ---Paramètres---
NUM_VILLES = 50  # Augmentation du nombre de villes
MAX_ITER = 500  # Augmentation du nombre d'itérations
TABU_TAILLE = 15  # Ajustement de la taille de la liste tabou

# --- Génération aléatoire des coordonnées des villes ---
print(f"Génération de {NUM_VILLES} villes...")
villes = [(random.randint(0, 100), random.randint(0, 100)) for _ in range(NUM_VILLES)]

# --- Création de la matrice des distances ---
print("Création de la matrice des distances...")
matrice_distances = [[0] * NUM_VILLES for _ in range(NUM_VILLES)]
for i in range(NUM_VILLES):
    for j in range(NUM_VILLES):
        matrice_distances[i][j] = math.sqrt((villes[i][0] - villes[j][0]) ** 2 + (villes[i][1] - villes[j][1]) ** 2)


# --- Calcul de la distance totale d'une solution ---
def calculer_distance_totale(solution, matrice):
    total = 0
    for i in range(len(solution)):
        total += matrice[solution[i]][solution[(i + 1) % len(solution)]]
    return total


# --- Génération des voisins par échange de deux villes (optimisé) ---
def generer_voisins(solution, max_voisins=1000):
    """Génère un nombre limité de voisins aléatoires pour les grandes instances"""
    voisins = []
    n = len(solution)

    # Pour les grandes instances, on génère un sous-ensemble de voisins
    if n > 20:
        for _ in range(max_voisins):
            i, j = random.sample(range(n), 2)
            voisin = solution[:]
            voisin[i], voisin[j] = voisin[j], voisin[i]
            voisins.append((voisin, (i, j)))
    else:
        # Pour les petites instances, on génère tous les voisins
        for i in range(n):
            for j in range(i + 1, n):
                voisin = solution[:]
                voisin[i], voisin[j] = voisin[j], voisin[i]
                voisins.append((voisin, (i, j)))

    return voisins


# --- Algorithme Tabou amélioré ---
def tabu_search(matrice_distance, max_iter, taille_tabu):
    # Statistiques
    historique_couts = []
    historique_meilleur_cout = []
    temps_debut = time.time()

    # Initialisation
    solution = list(range(len(matrice_distance)))
    random.shuffle(solution)
    meilleur_solution = solution[:]
    cout_courant = calculer_distance_totale(solution, matrice_distance)
    meilleur_cout = cout_courant

    tabu_list = []
    iterations_sans_amelioration = 0

    print(f"\n--- Début de la recherche Tabou ---")
    print(f"Nombre de villes : {NUM_VILLES}")
    print(f"Nombre d'itérations : {max_iter}")
    print(f"Taille de la liste Tabou : {taille_tabu}")
    print(f"Coût initial : {cout_courant:.2f}\n")

    for iteration in range(max_iter):
        voisins = generer_voisins(solution)
        # Tri des voisins par coût croissant
        voisins_avec_cout = [(voisin, move, calculer_distance_totale(voisin, matrice_distance))
                             for voisin, move in voisins]
        voisins_avec_cout.sort(key=lambda x: x[2])

        solution_trouvee = False
        for voisin, move, cout_voisin in voisins_avec_cout:
            # Critère d'aspiration ou mouvement non tabou
            if move not in tabu_list or cout_voisin < meilleur_cout:
                solution = voisin[:]
                cout_courant = cout_voisin

                # Mise à jour de la meilleure solution
                if cout_voisin < meilleur_cout:
                    meilleur_solution = voisin[:]
                    meilleur_cout = cout_voisin
                    iterations_sans_amelioration = 0
                    print(f"Itération {iteration + 1}: NOUVEAU MEILLEUR COÛT = {meilleur_cout:.2f}")
                else:
                    iterations_sans_amelioration += 1

                # Mise à jour de la liste tabou
                tabu_list.append(move)
                if len(tabu_list) > taille_tabu:
                    tabu_list.pop(0)

                solution_trouvee = True
                break

        # Si aucun voisin acceptable n'est trouvé, on prend le meilleur voisin non tabou
        if not solution_trouvee and voisins_avec_cout:
            solution, move, cout_voisin = voisins_avec_cout[0]
            cout_courant = cout_voisin
            tabu_list.append(move)
            if len(tabu_list) > taille_tabu:
                tabu_list.pop(0)

        # Enregistrement des statistiques
        historique_couts.append(cout_courant)
        historique_meilleur_cout.append(meilleur_cout)

        # Affichage de progression
        if (iteration + 1) % 50 == 0:
            print(f"Itération {iteration + 1}: coût courant = {cout_courant:.2f}, meilleur = {meilleur_cout:.2f}")

    temps_execution = time.time() - temps_debut

    # --- Résultats détaillés ---
    print("\n" + "=" * 60)
    print("RÉSULTATS DÉTAILLÉS")
    print("=" * 60)
    print(f"Nombre de villes : {NUM_VILLES}")
    print(f"Temps d'exécution : {temps_execution:.2f} secondes")
    print(f"Nombre d'itérations : {max_iter}")
    print(f"Taille de la liste Tabou : {taille_tabu}")
    print(f"Meilleur coût trouvé : {meilleur_cout:.2f}")
    print(
        f"Amélioration par rapport au coût initial : {historique_couts[0] - meilleur_cout:.2f} ({((historique_couts[0] - meilleur_cout) / historique_couts[0] * 100):.1f}%)")

    # Analyse des performances
    cout_min = min(historique_couts)
    cout_max = max(historique_couts)
    cout_moyen = sum(historique_couts) / len(historique_couts)

    print(f"\nAnalyse des coûts pendant la recherche:")
    print(f"  - Coût minimum : {cout_min:.2f}")
    print(f"  - Coût maximum : {cout_max:.2f}")
    print(f"  - Coût moyen : {cout_moyen:.2f}")
    print(
        f"  - Écart-type : {math.sqrt(sum((x - cout_moyen) ** 2 for x in historique_couts) / len(historique_couts)):.2f}")

    return meilleur_solution, meilleur_cout, historique_couts, historique_meilleur_cout, temps_execution


# --- Visualisation des résultats ---
def visualiser_resultats(historique_couts, historique_meilleur_cout, temps_execution):
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(historique_couts, 'b-', alpha=0.7, label='Coût courant')
    plt.plot(historique_meilleur_cout, 'r-', linewidth=2, label='Meilleur coût')
    plt.xlabel('Itérations')
    plt.ylabel('Distance')
    plt.title(f'Évolution des coûts\nTemps: {temps_execution:.2f}s - Villes: {NUM_VILLES}')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.hist(historique_couts, bins=30, alpha=0.7, color='blue', edgecolor='black')
    plt.xlabel('Distance')
    plt.ylabel('Fréquence')
    plt.title('Distribution des coûts explorés')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# --- Exécution et analyse ---
if __name__ == "__main__":
    print("Démarrage de l'algorithme Tabou pour le problème du voyageur de commerce")
    print("=" * 70)

    solution_finale, cout_final, historique_couts, historique_meilleur_cout, temps_execution = tabu_search(
        matrice_distances, MAX_ITER, TABU_TAILLE)

    # Affichage du meilleur trajet
    print(f"\nMeilleur trajet trouvé ({len(solution_finale)} villes):")
    for i in range(0, len(solution_finale), 10):
        print(f"  {solution_finale[i:i + 10]}")

    # Visualisation
    visualiser_resultats(historique_couts, historique_meilleur_cout, temps_execution)