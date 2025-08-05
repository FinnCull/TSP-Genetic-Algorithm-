import math
from random import choices, randint, randrange, random, sample, shuffle, choice
from collections import defaultdict

# ----------------------------- GENOME AND POPULATION GENERATION ----------------------------

#methos to generate a genome for a given number of cities i.e. genome length
def generate_genome(num_cities):
    # create a list of integers representing each city
    genome = list(range(1, num_cities + 1))
    # Shuffle to create a random route
    shuffle(genome)
    return genome

#method to generate the population give pop size and genome length
def generate_population(pop_size,genome_l):
    #iteratively use the generate genome method as many times as to create the desired pop size
    return [generate_genome(genome_l) for _ in range(pop_size)]

# ----------------------------- FITNESS AND TOUR DISTANCE ----------------------------

#method to calculated eculidean distance of two given cities
def euclidean_distance(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

#method to calculate total distance of the tour
def total_tour_distance(route, nodes):
    distance = 0
    num_cities = len(route)

# loop through the cities in the order of the tour and find the distance between adjacent cities
# continuously add up the total distance as we pass through each city
    for i in range(num_cities - 1):
        city1, city2 = route[i], route[i + 1]
        distance += euclidean_distance(nodes[city1], nodes[city2])

#calculate distance to return to start again
    distance += euclidean_distance(nodes[route[-1]], nodes[route[0]])

    return distance

#fitness function  - works by calculating the reciprocal of the total route distance
def fitness_function(route, nodes):
    distance = total_tour_distance(route, nodes)
    if distance <= 0:
        print(distance)
    return 1 / distance if distance > 0 else 'inf'


# --------------------------- SELECTION MECHANISMS ---------------------------------


def roulette_wheel_selection_mechanism(population,nodes):
    # randomly select 2 genomes from the population based on weights from the fitness function - those with greater fitness are more likely to be selected
    return choices(
        population=population,
        weights=[fitness_function(gene,nodes) for gene in population],
        k=2
    )

def tournament_selection_mechanism(population,tournament_size,nodes):
    # randomly select a group equal to tournament_size from the pop
    # then sort this group based on total tour size and pick the first element of this sorted list - ie element with lowest tour distance
    return sorted(choices(population, k=tournament_size),key=lambda x: total_tour_distance(x, nodes))[0]


# --------------------------- CROSSOVER METHODS ---------------------------------


def order_crossover(parent1, parent2):
    # get the size of genome
    size = len(parent1)
    # select two random cities in genome
    start, end = sorted(sample(range(size), 2))

# create empty list of size equal tp parent genome
    child = [None] * size
    # copy segment from parent genome into child genome
    child[start:end] = parent1[start:end]

    #fill in the remaining space in child genome using genes from parent 2 IN ORDER if they are not already present in the child
    remaining = [gene for gene in parent2 if gene not in child]
    child = [remaining.pop(0) if gene is None else gene for gene in child]

    return child


def pmx_crossover(parent1, parent2):
    size = len(parent1)
    # randomly select start and end points fo the segement
    start, end = sorted(sample(range(size), 2))
    #create empty child
    child = [None] * size
    # create empty mapping
    mapping = {}

    # loop through the segement and copy genes to child while filling in the mapping -  mapping is done by mapping the genes from the copied segment taken from parent 1 to the gene in the corresponding position in parent 2
    for i in range(start, end):
        child[i] = parent1[i]
        mapping[parent1[i]] = parent2[i]

# loop through the genome length
    for i in range(size):
        # if a position in the genome is empty
        if child[i] is None:
            # select the candidate city as the city in this position from parent 2
            candidate = parent2[i]
            # if this city is in the mapping, follow the mapping through until and update the candidate
            while candidate in mapping:
                candidate = mapping[candidate]
            # add it to the child
            child[i] = candidate

    return child

def edge_recombination_crossover(parent1, parent2):
    size = len(parent1)
    #create an emptpy adjacency list
    adjacency_list = defaultdict(set)

    # loop through the two parents and fill in the adjacency table
    for p in [parent1, parent2]:
        for i in range(size):
            adjacency_list[p[i]].update([p[i - 1], p[(i + 1) % size]])

    # start the child gene by randomly selecting a city from parent 1
    child = [choice(parent1)]
    # loop through child gene
    while len(child) < size:
        # select the cities that are adjacent to the current gene in the parents
        neighbours = adjacency_list[child[-1]]
        # if neighnours are not already in the child
        neighbours = [n for n in neighbours if n not in child]
        if neighbours:
            # choose city with fewest neighbours in parent
            child.append(min(neighbours, key=lambda n: len(adjacency_list[n])))
        else:
            # otherwise randomly choose the next city from the cities in parent1 that are not in the child
            remaining = [c for c in parent1 if c not in child]
            child.append(choice(remaining))
    return child

def alternating_crossover(parent1, parent2):
    #select crossoevr method based on a probability
    crossover_methods = [order_crossover,pmx_crossover,edge_recombination_crossover]
    probabilities = [0.4,0.3,0.3]
    selected_crossover = choices(crossover_methods, weights=probabilities)[0]

    return selected_crossover(parent1, parent2)


def heuristic_crossover(parent1, parent2, nodes):
    # get size of the genome and create empty child genome
    size = len(parent1)
    offspring = []

    #randomly choose a city from the parent genome as the starting point
    current_city = choice(parent1)
    #add it to child genome
    offspring.append(current_city)

    #loop through rest of child genome
    while len(offspring) < size:
        # get the two candidate cities by taking the cities that are adjactent in the parent genomes to the city we currently are on
        next_city_p1 = parent1[(parent1.index(current_city) + 1) % size]
        next_city_p2 = parent2[(parent2.index(current_city) + 1) % size]

        #if neither candidate city is already in the child, find which one has lower distance to the city we are currently on
        #choose this as the next city to be added to child
        if next_city_p1 not in offspring and next_city_p2 not in offspring:
            if euclidean_distance(nodes[current_city], nodes[next_city_p1]) < euclidean_distance(nodes[current_city],
                                                                                                 nodes[next_city_p2]):
                next_city = next_city_p1
            else:
                next_city = next_city_p2
        # if one candidate city is already in genome, add the other one by defualt
        elif next_city_p1 not in offspring:
            next_city = next_city_p1
        elif next_city_p2 not in offspring:
            next_city = next_city_p2
        # if bother are in the genome already,
        else:
            # get the remaining cities as the cities in parent 1 not already in the genome
            remaining = [city for city in parent1 if city not in offspring]
            # select the next city as the closest city not already in the child from parent 1
            next_city = min(remaining, key=lambda city: euclidean_distance(nodes[current_city], nodes[city]))

        # add next city  to child genome
        offspring.append(next_city)
        #update current city to the city we just added
        current_city = next_city

    return offspring


# --------------------------- MUTATION METHODS ---------------------------------

def swap_mutation(genome):

    # calculate the number of swaps to occur depending on the lenght of the genome
    # if longer than 3, then num swaps is l/3 otherwise only one swap
    if len(genome) > 3:
        num_swaps = len(genome) // 3
    else:
        num_swaps = 1

    #  select the positions to swap
    positions_to_swap = sample(range(len(genome)), num_swaps * 2)

    # loop through the number of swaps and swap the genes between genomes
    for i in range(num_swaps):
        idx1, idx2 = positions_to_swap[i*2], positions_to_swap[i*2+1]
        genome[idx1], genome[idx2] = genome[idx2], genome[idx1]

    return genome

def scramble_mutation(genome):
    # select random segment of genome
    start, end = sorted(sample(range(len(genome)), 2))
    subset = genome[start:end]
    #shuffle this segment
    shuffle(subset)
    # replace original segment with shuffled segemtn
    genome[start:end] = subset
    return genome

def inversion_mutation(genome):
    #select  random segment of parent gene
    start, end = sorted(sample(range(len(genome)), 2))
    #reverse this segment of genome
    genome[start:end] = reversed(genome[start:end])
    return genome