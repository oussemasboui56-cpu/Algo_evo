import random
import math
import time
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

# --- Paramètres optimisés ---
NUM_VILLES = 50  # Augmentation du nombre de villes
POP_SIZE = 100  # Population plus grande
GEN_MAX = 500  # Plus de générations
MUTATION_RATE = 0.3  # Taux de mutation augmenté
ELITISM_COUNT = 2  # Nombre d'individus élites préservés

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


# --- Initialisation de la population ---
def initial_population():
    population = []
    for _ in range(POP_SIZE):
        t = list(range(NUM_VILLES))
        random.shuffle(t)
        population.append(t)
    return population


# --- Sélection par rang améliorée ---
def selection_rang(population):
    """Sélection par rang avec gestion des doublons et élitisme optionnel"""
    # Tri de la population par coût croissant
    pop_triee = sorted(population, key=cout_trajet)

    # Assignation des probabilités proportionnelles au rang inverse
    # Le meilleur a le rang le plus élevé
    total_rank = sum(range(1, POP_SIZE + 1))
    probs = [rank / total_rank for rank in range(POP_SIZE, 0, -1)]

    # Sélection de deux parents distincts
    parent1 = random.choices(pop_triee, weights=probs, k=1)[0]
    parent2 = random.choices(pop_triee, weights=probs, k=1)[0]

    # Éviter les parents identiques
    attempts = 0
    while parent1 == parent2 and attempts < 10:
        parent2 = random.choices(pop_triee, weights=probs, k=1)[0]
        attempts += 1

    return parent1, parent2


# --- Différents opérateurs de croisement ---
def croisement_ox(parent1, parent2):
    """Order Crossover (OX)"""
    start, end = sorted(random.sample(range(NUM_VILLES), 2))
    child = [None] * NUM_VILLES
    child[start:end] = parent1[start:end]

    pointer = 0
    for gene in parent2:
        if gene not in child:
            while child[pointer] is not None:
                pointer += 1
            child[pointer] = gene
    return child


def croisement_pmx(parent1, parent2):
    """Partially Mapped Crossover (PMX)"""
    size = len(parent1)
    start, end = sorted(random.sample(range(size), 2))

    child = [None] * size
    child[start:end] = parent1[start:end]

    # Remplir le reste avec les gènes de parent2
    for i in range(size):
        if child[i] is None:
            gene = parent2[i]
            while gene in child[start:end]:
                gene = parent2[parent1.index(gene)]
            child[i] = gene

    return child


# --- Fonction de croisement principale ---
def croisement(parent1, parent2):
    croisements = [croisement_ox, croisement_pmx]
    return random.choice(croisements)(parent1, parent2)


# --- Différents opérateurs de mutation ---
def mutation_echange(trajet):
    """Échange deux villes"""
    i, j = random.sample(range(len(trajet)), 2)
    trajet[i], trajet[j] = trajet[j], trajet[i]


def mutation_inversion(trajet):
    """Inverse une sous-séquence"""
    i, j = sorted(random.sample(range(len(trajet)), 2))
    trajet[i:j + 1] = reversed(trajet[i:j + 1])


def mutation_deplacement(trajet):
    """Déplace une ville à une autre position"""
    i = random.randint(0, len(trajet) - 1)
    j = random.randint(0, len(trajet) - 1)
    while j == i:
        j = random.randint(0, len(trajet) - 1)

    ville = trajet.pop(i)
    trajet.insert(j, ville)


# --- Fonction de mutation principale ---
def mutation(trajet):
    if random.random() < MUTATION_RATE:
        mutations = [mutation_echange, mutation_inversion, mutation_deplacement]
        random.choice(mutations)(trajet)


# --- Algorithme génétique avec sélection par rang amélioré ---
def algorithme_genetique_rang():
    # Statistiques
    historique_meilleur_cout = []
    historique_moyen_cout = []
    historique_pire_cout = []
    historique_diversite = []
    historique_pression_selection = []  # Mesure de la pression de sélection

    temps_debut = time.time()

    print(f"\n--- Début de l'Algorithme Génétique avec Sélection par Rang ---")
    print(f"Nombre de villes : {NUM_VILLES}")
    print(f"Taille de la population : {POP_SIZE}")
    print(f"Nombre de générations : {GEN_MAX}")
    print(f"Taux de mutation : {MUTATION_RATE}")
    print(f"Élitisme : {ELITISM_COUNT} individus\n")

    # Initialisation
    population = initial_population()
    meilleur = min(population, key=cout_trajet)
    meilleur_cout = cout_trajet(meilleur)
    cout_initial = meilleur_cout

    for gen in range(GEN_MAX):
        # Évaluation de la population actuelle
        couts = [cout_trajet(ind) for ind in population]
        meilleur_gen = min(couts)
        moyen_gen = sum(couts) / len(couts)
        pire_gen = max(couts)

        # Calcul de la pression de sélection (écart entre meilleur et pire)
        pression_selection = pire_gen - meilleur_gen

        # Mise à jour du meilleur global
        if meilleur_gen < meilleur_cout:
            meilleur_cout = meilleur_gen
            meilleur = population[couts.index(meilleur_gen)]

        # Calcul de la diversité
        diversite = len(set(tuple(ind) for ind in population)) / POP_SIZE

        # Enregistrement des statistiques
        historique_meilleur_cout.append(meilleur_cout)
        historique_moyen_cout.append(moyen_gen)
        historique_pire_cout.append(pire_gen)
        historique_diversite.append(diversite)
        historique_pression_selection.append(pression_selection)

        # Création de la nouvelle population avec élitisme
        new_pop = []

        # Élitisme : conserver les meilleurs individus
        population_triee = sorted(population, key=cout_trajet)
        new_pop.extend(population_triee[:ELITISM_COUNT])

        # Remplir le reste de la population
        while len(new_pop) < POP_SIZE:
            # Sélection par rang
            parent1, parent2 = selection_rang(population)

            # Croisement
            enfant = croisement(parent1, parent2)

            # Mutation
            mutation(enfant)

            new_pop.append(enfant)

        population = new_pop

        # Affichage de progression
        if (gen + 1) % 50 == 0:
            print(f"Génération {gen + 1}: Meilleur = {meilleur_cout:.2f}, "
                  f"Moyen = {moyen_gen:.2f}, Diversité = {diversite:.3f}")

    temps_execution = time.time() - temps_debut

    return (meilleur, meilleur_cout, historique_meilleur_cout,
            historique_moyen_cout, historique_pire_cout,
            historique_diversite, historique_pression_selection,
            temps_execution, cout_initial)


# --- Analyse des résultats ---
def analyser_resultats(meilleur, meilleur_cout, historique_meilleur_cout,
                       historique_moyen_cout, historique_pire_cout,
                       historique_diversite, historique_pression_selection,
                       temps_execution, cout_initial):
    print("\n" + "=" * 70)
    print("RÉSULTATS DÉTAILLÉS - ALGORITHME GÉNÉTIQUE (SÉLECTION PAR RANG)")
    print("=" * 70)

    amelioration_absolue = cout_initial - meilleur_cout
    amelioration_relative = (amelioration_absolue / cout_initial) * 100

    print(f"Nombre de villes : {NUM_VILLES}")
    print(f"Temps d'exécution : {temps_execution:.2f} secondes")
    print(f"Nombre de générations : {GEN_MAX}")
    print(f"Taille de la population : {POP_SIZE}")
    print(f"\n--- PERFORMANCE ---")
    print(f"Coût initial : {cout_initial:.2f}")
    print(f"Meilleur coût trouvé : {meilleur_cout:.2f}")
    print(f"Amélioration absolue : {amelioration_absolue:.2f}")
    print(f"Amélioration relative : {amelioration_relative:.1f}%")

    # Analyse de convergence
    derniere_amelioration = 0
    for i in range(1, len(historique_meilleur_cout)):
        if historique_meilleur_cout[i] < historique_meilleur_cout[i - 1]:
            derniere_amelioration = i

    print(f"\n--- CONVERGENCE ---")
    print(f"Dernière amélioration à la génération : {derniere_amelioration}")
    print(f"Diversité finale : {historique_diversite[-1]:.3f}")
    print(f"Pression de sélection finale : {historique_pression_selection[-1]:.2f}")

    # Statistiques finales
    print(f"\n--- STATISTIQUES FINALES ---")
    print(f"Meilleur coût final : {historique_meilleur_cout[-1]:.2f}")
    print(f"Coût moyen final : {historique_moyen_cout[-1]:.2f}")
    print(f"Coût pire final : {historique_pire_cout[-1]:.2f}")
    print(f"Écart final meilleur/moyen : {historique_moyen_cout[-1] - historique_meilleur_cout[-1]:.2f}")

    # Analyse de l'efficacité de la sélection par rang
    amelioration_totale = cout_initial - meilleur_cout
    efficacite = (amelioration_totale / temps_execution) if temps_execution > 0 else 0
    print(f"Efficacité (amélioration/seconde) : {efficacite:.2f}")

    return {
        'cout_initial': cout_initial,
        'meilleur_cout': meilleur_cout,
        'amelioration_absolue': amelioration_absolue,
        'amelioration_relative': amelioration_relative,
        'temps_execution': temps_execution,
        'derniere_amelioration': derniere_amelioration,
        'diversite_finale': historique_diversite[-1],
        'pression_selection_finale': historique_pression_selection[-1],
        'efficacite': efficacite
    }


# --- Visualisation des résultats ---
def visualiser_resultats(historique_meilleur_cout, historique_moyen_cout,
                         historique_pire_cout, historique_diversite,
                         historique_pression_selection, stats):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Graphique 1: Évolution des coûts
    generations = range(len(historique_meilleur_cout))
    axes[0, 0].plot(generations, historique_meilleur_cout, 'g-', linewidth=2, label='Meilleur coût')
    axes[0, 0].plot(generations, historique_moyen_cout, 'b-', alpha=0.7, label='Coût moyen')
    axes[0, 0].plot(generations, historique_pire_cout, 'r-', alpha=0.7, label='Pire coût')
    axes[0, 0].set_xlabel('Générations')
    axes[0, 0].set_ylabel('Distance')
    axes[0, 0].set_title('Évolution des Coûts (Sélection par Rang)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Graphique 2: Évolution de la diversité
    axes[0, 1].plot(generations, historique_diversite, 'purple', linewidth=2)
    axes[0, 1].set_xlabel('Générations')
    axes[0, 1].set_ylabel('Diversité')
    axes[0, 1].set_title('Évolution de la Diversité de la Population')
    axes[0, 1].grid(True, alpha=0.3)

    # Graphique 3: Pression de sélection
    axes[0, 2].plot(generations, historique_pression_selection, 'orange', linewidth=2)
    axes[0, 2].set_xlabel('Générations')
    axes[0, 2].set_ylabel('Pression de sélection')
    axes[0, 2].set_title('Évolution de la Pression de Sélection')
    axes[0, 2].grid(True, alpha=0.3)

    # Graphique 4: Amélioration relative
    amelioration_relative = [(historique_meilleur_cout[0] - cout) / historique_meilleur_cout[0] * 100
                             for cout in historique_meilleur_cout]
    axes[1, 0].plot(generations, amelioration_relative, 'red', linewidth=2)
    axes[1, 0].set_xlabel('Générations')
    axes[1, 0].set_ylabel('Amélioration (%)')
    axes[1, 0].set_title('Amélioration Relative')
    axes[1, 0].grid(True, alpha=0.3)

    # Graphique 5: Distribution des rangs
    couts_finaux = [cout_trajet(ind) for ind in initial_population()]
    axes[1, 1].hist(couts_finaux, bins=20, alpha=0.7, color='lightblue', edgecolor='black', label='Début')
    axes[1, 1].axvline(stats['meilleur_cout'], color='red', linestyle='--',
                       label=f"Meilleur final: {stats['meilleur_cout']:.2f}")
    axes[1, 1].set_xlabel('Coût')
    axes[1, 1].set_ylabel('Fréquence')
    axes[1, 1].set_title('Distribution des Coûts Initiaux')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # Graphique 6: Résumé des performances
    metrics = ['Amélioration', 'Diversité', 'Pression']
    values = [stats['amelioration_relative'], stats['diversite_finale'] * 100,
              stats['pression_selection_finale']]
    colors = ['green', 'blue', 'orange']
    axes[1, 2].bar(metrics, values, color=colors, alpha=0.7)
    axes[1, 2].set_ylabel('Valeurs')
    axes[1, 2].set_title('Indicateurs de Performance Finaux')
    for i, v in enumerate(values):
        axes[1, 2].text(i, v + max(values) * 0.01, f'{v:.1f}', ha='center')

    plt.tight_layout()
    plt.show()


# --- Exécution principale ---
if __name__ == "__main__":
    print("Démarrage de l'Algorithme Génétique avec Sélection par Rang")
    print("=" * 70)

    # Exécution de l'algorithme
    (meilleur, meilleur_cout, historique_meilleur_cout,
     historique_moyen_cout, historique_pire_cout,
     historique_diversite, historique_pression_selection,
     temps_execution, cout_initial) = algorithme_genetique_rang()

    # Analyse des résultats
    stats = analyser_resultats(meilleur, meilleur_cout, historique_meilleur_cout,
                               historique_moyen_cout, historique_pire_cout,
                               historique_diversite, historique_pression_selection,
                               temps_execution, cout_initial)

    # Affichage du meilleur trajet
    print(f"\n--- MEILLEUR TRAJET TROUVÉ ({NUM_VILLES} villes) ---")
    for i in range(0, len(meilleur), 10):
        print(f"  {meilleur[i:i + 10]}")

    # Visualisation
    visualiser_resultats(historique_meilleur_cout, historique_moyen_cout,
                         historique_pire_cout, historique_diversite,
                         historique_pression_selection, stats)