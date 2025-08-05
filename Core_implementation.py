import time
from random import random, choice, uniform

from genetic_alg import generate_population, \
    fitness_function, order_crossover, scramble_mutation, pmx_crossover, total_tour_distance, \
    edge_recombination_crossover, tournament_selection_mechanism, alternating_crossover, inversion_mutation, \
    heuristic_crossover, roulette_wheel_selection_mechanism

import matplotlib.pyplot as plt

# emthod to read in tsplib files
def read_tsplib(filename,desired_prob):
    with open(filename, 'r') as file:
        lines = file.readlines()

    section = None
    nodes = {}
    distance_matrix = []
    dimension = 0
    edge_weight_type = None
    problem_found = False
    ##loop through each line of file
    for line in lines:
        line = line.strip()
        # finding name of problem  - if it matches desired problem set problem found to true so we process rest of info about this problem
        if line.startswith("NAME"):
            problem = line.split("NAME:")[1].strip()
            if problem == desired_prob:
                problem_found = True
            continue

        if problem_found:
            # read in problem info
            if line.startswith("DIMENSION"):
                dimension = int(line.split(":")[1])

            elif line.startswith("EDGE_WEIGHT_TYPE"):
                edge_weight_type = line.split(":")[1].strip()

            elif line.startswith("NODE_COORD_SECTION"):
                section = "NODE_COORD"
                continue

            elif line.startswith("EDGE_WEIGHT_SECTION"):
                section = "EDGE_WEIGHT"
                continue
            # end of file encountered break the loop
            elif line.startswith("EOF"):
                break
             # read in node coordinates
            elif section == "NODE_COORD":
                parts = line.split()
                node_id = int(parts[0])
                x, y = float(parts[1]), float(parts[2])
                nodes[node_id] = (x, y)
            # read in edge weight
            elif section == "EDGE_WEIGHT":
                row = list(map(float, line.split()))
                distance_matrix.append(row)
    # return dictionary of the info
    return {
        "dimension": dimension,
        "edge_weight_type": edge_weight_type,
        "nodes": nodes if nodes else None,
        "distance_matrix": distance_matrix if distance_matrix else None
    }

#overall evolution method for algorithm
def evolution(max_gen,nodes,elite_size,genome_l,pop_size,initial_crossover_rate,initial_mutation_rate):
    pop = generate_population(pop_size, genome_l)
    num_gens = 1
    crossover_rate = initial_crossover_rate
    mutation_rate = initial_mutation_rate
    opt_genome= pop[0]
    no_improvement_count =0
    # history arrays for later plotting
    fitness_history = []
    best_route_dist_history = []
    # loop until max generations reached
    for i in range(max_gen):
        # find best distance genome from population
        pop = sorted(pop, key=lambda x: total_tour_distance(x, nodes))
        best_distance = total_tour_distance(pop[0], nodes)
        #print details on each generation
        print(f"Generation {num_gens} | Best Distance: {best_distance} | Worst Distance: {total_tour_distance(pop[9], nodes)}")
        # update history arrays
        best_route_dist_history.append(best_distance)
        fitness_history.append(fitness_function(pop[0], nodes))

        # update no improvement counter to detect stagnation of the algorithm
        # if the optimum genome remains the same from one gen to the next, increase the counter
        if opt_genome == pop[0]:
            no_improvement_count += 1
        #otherwise set counter to zero
        else:
            no_improvement_count =0

        # adapt mutation and crossover rates according to stagnation
        #if stagnation occurs over 10 generations, increase mutaion and decreae crossover
        if no_improvement_count > 10:
            mutation_rate = mutation_rate * 1.5
            crossover_rate = crossover_rate * 0.8
        #if no stagnation increase crossover and decrease mutation
        if no_improvement_count == 0:
            mutation_rate = mutation_rate * 0.6
            crossover_rate = crossover_rate * 1.25
        # update the optimally found genome
        opt_genome = pop[0]
        # create the next gen starting with empty list
        next_gen = []
        # append the elite members of the population so they are preserved in next generation
        next_gen.extend(pop[:elite_size])

        # for the rest of the population, populate it using crossover to produce offspring
        for _ in range(int((len(pop) - elite_size) / 2)):
            # select the parents using tournament selection
            parent_1 = tournament_selection_mechanism(pop, 5,nodes)
            parent_2 = tournament_selection_mechanism(pop, 5,nodes)

            # generate a random number between 0 and 1 to decide on whetehr crossover should occur
            if random() < crossover_rate:
                # if so create two children using heuristic crossover from the selected parents
                offspring_a = heuristic_crossover(parent_1, parent_2,nodes)
                offspring_b = heuristic_crossover(parent_2, parent_1,nodes)
            else:
                #otherwise copy down the parents
                offspring_a,offspring_b = parent_1[:], parent_2[:]
            # decide if mutation should occur using random number in same way as crossover
            if random() < mutation_rate:
                # use scramble mutaion on both offspring
                offspring_a = inversion_mutation(offspring_a)
                offspring_b = inversion_mutation(offspring_b)

            # add the two offspring to  the next generation
            next_gen += [offspring_a, offspring_b]
        # increase the generation counter
        num_gens += 1
        # update the population
        pop = next_gen

    #return the final population, number of generations, optimum genome, best distance found and the history of the evolution
    return pop, num_gens, opt_genome,best_distance, fitness_history, best_route_dist_history

# method for plotting the performance of the algorithm over generations
def plot_fitness(fitness_history, distance_history, prob_name, population_size, crossover_rate, mutation_rate, rel_performance, time_taken):
    fig, axs = plt.subplots(2, 1, figsize=(8, 10))

    # create a plot for the fitness history
    axs[0].plot(range(1, len(fitness_history) + 1), fitness_history, linestyle='-', color='blue')
    axs[0].set_xlabel("Generation")
    axs[0].set_ylabel("Best Fitness")
    axs[0].set_title("Fitness Over Generations")
    axs[0].grid()

    # create a plot for the distance of the best route in each generation
    axs[1].plot(range(1, len(distance_history) + 1), distance_history, linestyle='-', color='red')
    axs[1].set_xlabel("Generation")
    axs[1].set_ylabel("Best Tour Distance")
    axs[1].set_title("Best Tour Distance Over Generations")
    axs[1].grid()
    # add subtitle giving info on the performance
    fig.suptitle(
        f"{prob_name} | Population Size: {population_size} | Crossover Rate: {crossover_rate} | Mutation Rate: {mutation_rate} \n Relative Performance: {rel_performance} | Time Taken: {time_taken}",
        fontsize=12)
    # set up layout
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    plt.show()


opt_soln =1

# handle user input prompt them to choose a preloaded problem or one of their own
problem_name = input("choose a tsp problem from the following: berlin52, kroA100, pr1002 (Enter the name of your chosen problem) or enter \"o\" to specify another problem:\t")
# if user chooses their own problem, prompt for detials ont that
if problem_name == "o":
    file_path = input("Please Enter the path to the TSPLIB File containing your problem:\t")
    problem_name = input("Please Enter the Name of your TSP problem:\t")
    opt_soln = float(input("Please Enter the best known solution in terms of distance for your TSP problem:\t"))
    tsp_problem = read_tsplib(file_path, problem_name)
# if they choose preloaded problem
else:
    tsp_problem = read_tsplib("Data Sets TSP.txt", problem_name)

# extract dimension and nodes
dimension = tsp_problem['dimension']
n = tsp_problem['nodes']

# prompt user to enter the parameters they want the algorithm to use
pop_size = int(input("Enter the population size: \t"))
crossover_rate = float(input("Enter the crossover rate: \t"))
mutation_rate = float(input("Enter the mutation rate: \t"))
elite_size = int(input("Enter the elite size: \t"))
max_gen = int(input("Enter the maximum generations: \t"))

# optimum solutions for the preloaded probelms
BERLIN52_OPT = 7542
KROA100_OPT = 21282
PR1002_OPT = 259045

# set the optimum solution the preloaded problem solutions if one has been chosen
if problem_name == "berlin52" :
    opt_soln = BERLIN52_OPT
if problem_name == "kroA100" :
    opt_soln = KROA100_OPT
if problem_name == "pr1002":
    opt_soln = PR1002_OPT

# get start time
start_time = time.time()
# run the algorithm
final_pop,total_generations,optimal_genome,opt_route_distance,fitness_hist,distance_hist = evolution(max_gen,n, elite_size, dimension,pop_size,crossover_rate,mutation_rate)
#get finish time
finish_time=time.time()
#calculate relative performance as a percentage of known optimum solution
performance_rel_to_opt = (1/opt_route_distance)/(1/opt_soln) * 100
# use plot method
plot_fitness(fitness_hist,distance_hist,problem_name,pop_size,crossover_rate,mutation_rate,performance_rel_to_opt,finish_time-start_time)
# print out perforamnce details
print(f"Best Solution Found: {total_tour_distance(optimal_genome,n)}km | Performance relative to known optimum: {performance_rel_to_opt}% | Time Taken: {finish_time-start_time}s")
print(f"Optimal Route: {optimal_genome}")
from itertools import product

#method used when trying to find best parameters for algorithm whens solving berlin52 problem
def tune_berlin52():
    # test values for each parameter
    pop_sizes = [400, 600, 800]  # Example: Test 3 values
    crossover_rates = [0.6, 0.8, 0.9]
    mutation_rates = [0.2, 0.4, 0.6]
    elite_sizes = [4, 6, 8]
    #empty best params and distance
    best_params = None
    best_distance = float("inf")

    # carry out a Grid Search type approach
    for pop_size, crossover_rate, mutation_rate, elite_size in product(pop_sizes, crossover_rates, mutation_rates,elite_sizes):
        #run the algorithm with current parameters
        final_pop, total_generations, optimal_genome, opt_route_distance, fitness_hist, distance_hist = evolution(
            max_gen, n, elite_size, dimension, pop_size, crossover_rate, mutation_rate
        )
        #compare it to current best solution
        if opt_route_distance < best_distance:
            #if better performance, update best params and best distance
            best_distance = opt_route_distance
            best_params = (pop_size, crossover_rate, mutation_rate, elite_size)
        #print out how it performed
        print(
            f"Tested: pop_size={pop_size}, crossover_rate={crossover_rate}, mutation_rate={mutation_rate}, elite_size={elite_size} | Distance: {opt_route_distance}")
    #finally print the best parameter combination
    print(
        f"\nBest Parameters Found: pop_size={best_params[0]}, crossover_rate={best_params[1]}, mutation_rate={best_params[2]}, elite_size={best_params[3]}")
    print(f"Best Route Distance Achieved: {best_distance}")