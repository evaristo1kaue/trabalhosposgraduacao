import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import random
from typing import List, Tuple
import copy

class GeneticAlgorithmTSP:
    def __init__(self, 
                 n_cities: int = 100,
                 population_size: int = 100,
                 n_generations: int = 1000,
                 mutation_rate: float = 0.01,
                 crossover_rate: float = 0.90,
                 elitism: bool = True):
        """
        Inicializa o Algoritmo Genético para o TSP
        
        Parâmetros:
        - n_cities: número de cidades (padrão: 100)
        - population_size: tamanho da população (padrão: 100)
        - n_generations: número de gerações (padrão: 1000)
        - mutation_rate: taxa de mutação (padrão: 0.01 = 1%)
        - crossover_rate: taxa de cruzamento (padrão: 0.90 = 90%)
        - elitism: se True, preserva a melhor solução (padrão: True)
        """
        self.n_cities = n_cities
        self.population_size = population_size
        self.n_generations = n_generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elitism = elitism
        
        # Gera as coordenadas aleatórias das cidades
        self.cities = self.generate_cities()
        
        # Escolhe aleatoriamente a cidade de início
        self.start_city = random.randint(0, n_cities - 1)
        
        # Armazena estatísticas
        self.best_distances = []
        self.avg_distances = []
        self.first_best_solution = None
        self.first_best_distance = None
        self.final_best_solution = None
        self.final_best_distance = None
        
    def generate_cities(self) -> np.ndarray:
        """
        Gera coordenadas aleatórias para as cidades em um espaço 100x100
        Retorna: array numpy com shape (n_cities, 2) contendo coordenadas (x, y)
        """
        np.random.seed(42)  # Para reprodutibilidade
        cities = np.random.rand(self.n_cities, 2) * 100
        return cities
    
    def calculate_distance(self, city1_idx: int, city2_idx: int) -> float:
        """
        Calcula a distância euclidiana entre duas cidades
        """
        city1 = self.cities[city1_idx]
        city2 = self.cities[city2_idx]
        return np.sqrt((city1[0] - city2[0])**2 + (city1[1] - city2[1])**2)
    
    def calculate_route_distance(self, route: List[int]) -> float:
        """
        Calcula a distância total de uma rota (cromossomo)
        A rota começa e termina na cidade inicial
        """
        total_distance = 0
        
        # Distância da cidade inicial até a primeira cidade da rota
        total_distance += self.calculate_distance(self.start_city, route[0])
        
        # Distância entre cidades consecutivas da rota
        for i in range(len(route) - 1):
            total_distance += self.calculate_distance(route[i], route[i + 1])
        
        # Distância da última cidade da rota até a cidade inicial
        total_distance += self.calculate_distance(route[-1], self.start_city)
        
        return total_distance
    
    def create_individual(self) -> List[int]:
        """
        Cria um indivíduo (cromossomo) aleatório
        O cromossomo é uma permutação das cidades (exceto a cidade inicial)
        """
        cities_list = list(range(self.n_cities))
        cities_list.remove(self.start_city)  # Remove a cidade inicial
        random.shuffle(cities_list)
        return cities_list
    
    def create_initial_population(self) -> List[List[int]]:
        """
        Cria a população inicial com indivíduos aleatórios
        """
        population = [self.create_individual() for _ in range(self.population_size)]
        return population
    
    def fitness(self, individual: List[int]) -> float:
        """
        Calcula o fitness de um indivíduo
        Como queremos MINIMIZAR a distância, o fitness é o inverso da distância
        """
        distance = self.calculate_route_distance(individual)
        return 1 / distance if distance > 0 else 0
    
    def selection_tournament(self, population: List[List[int]], 
                            fitnesses: List[float], 
                            tournament_size: int = 5) -> List[int]:
        """
        Seleção por torneio: escolhe os melhores indivíduos de um grupo aleatório
        """
        tournament_indices = random.sample(range(len(population)), tournament_size)
        tournament_fitnesses = [fitnesses[i] for i in tournament_indices]
        winner_idx = tournament_indices[tournament_fitnesses.index(max(tournament_fitnesses))]
        return population[winner_idx]
    
    def crossover_ox(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        """
        Operador de Cruzamento OX (Order Crossover)
        
        Este é um crossover específico para problemas de permutação como o TSP.
        Funciona assim:
        1. Seleciona um segmento aleatório do Parent1
        2. Copia este segmento para o Child1 na mesma posição
        3. Preenche o restante do Child1 com os genes do Parent2 na ordem em que aparecem
        """
        size = len(parent1)
        
        # Escolhe dois pontos de corte aleatórios
        start, end = sorted(random.sample(range(size), 2))
        
        # Inicializa os filhos
        child1 = [None] * size
        child2 = [None] * size
        
        # Copia o segmento do parent1 para child1
        child1[start:end] = parent1[start:end]
        
        # Copia o segmento do parent2 para child2
        child2[start:end] = parent2[start:end]
        
        # Preenche child1 com genes de parent2
        current_pos = end
        for gene in parent2[end:] + parent2[:end]:
            if gene not in child1:
                if current_pos >= size:
                    current_pos = 0
                child1[current_pos] = gene
                current_pos += 1
        
        # Preenche child2 com genes de parent1
        current_pos = end
        for gene in parent1[end:] + parent1[:end]:
            if gene not in child2:
                if current_pos >= size:
                    current_pos = 0
                child2[current_pos] = gene
                current_pos += 1
        
        return child1, child2
    
    def mutation_swap(self, individual: List[int]) -> List[int]:
        """
        Operador de Mutação por Troca (Swap Mutation)
        Troca aleatoriamente duas cidades de posição no cromossomo
        """
        mutated = individual.copy()
        
        # Escolhe duas posições aleatórias diferentes
        idx1, idx2 = random.sample(range(len(mutated)), 2)
        
        # Troca as cidades de posição
        mutated[idx1], mutated[idx2] = mutated[idx2], mutated[idx1]
        
        return mutated
    
    def mutation_inversion(self, individual: List[int]) -> List[int]:
        """
        Operador de Mutação por Inversão
        Inverte a ordem de um segmento aleatório do cromossomo
        """
        mutated = individual.copy()
        
        # Escolhe dois pontos aleatórios
        start, end = sorted(random.sample(range(len(mutated)), 2))
        
        # Inverte o segmento
        mutated[start:end] = reversed(mutated[start:end])
        
        return mutated
    
    def evolve_population(self, population: List[List[int]]) -> List[List[int]]:
        """
        Evolui a população para a próxima geração
        """
        # Calcula fitness de todos os indivíduos
        fitnesses = [self.fitness(ind) for ind in population]
        
        # Encontra o melhor indivíduo (elitismo)
        best_idx = fitnesses.index(max(fitnesses))
        best_individual = population[best_idx].copy()
        
        new_population = []
        
        # Elitismo: preserva o melhor indivíduo
        if self.elitism:
            new_population.append(best_individual)
        
        # Calcula quantos indivíduos devem ser gerados por cada operador
        n_crossover = int(self.population_size * self.crossover_rate)
        n_mutation = int(self.population_size * self.mutation_rate)
        
        # Garante que o número de indivíduos por crossover seja par
        if n_crossover % 2 != 0:
            n_crossover -= 1
        
        # Gera novos indivíduos por CROSSOVER
        while len(new_population) < n_crossover + (1 if self.elitism else 0):
            parent1 = self.selection_tournament(population, fitnesses)
            parent2 = self.selection_tournament(population, fitnesses)
            
            child1, child2 = self.crossover_ox(parent1, parent2)
            
            new_population.append(child1)
            if len(new_population) < n_crossover + (1 if self.elitism else 0):
                new_population.append(child2)
        
        # Gera novos indivíduos por MUTAÇÃO
        for _ in range(n_mutation):
            parent = self.selection_tournament(population, fitnesses)
            
            # Alterna entre dois tipos de mutação
            if random.random() < 0.5:
                mutated = self.mutation_swap(parent)
            else:
                mutated = self.mutation_inversion(parent)
            
            new_population.append(mutated)
        
        # Completa a população com seleção direta (sem modificação)
        while len(new_population) < self.population_size:
            individual = self.selection_tournament(population, fitnesses)
            new_population.append(individual.copy())
        
        # Garante que a população tenha o tamanho correto
        new_population = new_population[:self.population_size]
        
        return new_population
    
    def run(self):
        """
        Executa o Algoritmo Genético
        """
        print(f"Iniciando Algoritmo Genético para TSP")
        print(f"Número de cidades: {self.n_cities}")
        print(f"Cidade inicial: {self.start_city}")
        print(f"Tamanho da população: {self.population_size}")
        print(f"Número de gerações: {self.n_generations}")
        print(f"Taxa de mutação: {self.mutation_rate * 100}%")
        print(f"Taxa de crossover: {self.crossover_rate * 100}%")
        print("=" * 60)
        
        # Cria população inicial
        population = self.create_initial_population()
        
        # Avalia a população inicial
        fitnesses = [self.fitness(ind) for ind in population]
        best_idx = fitnesses.index(max(fitnesses))
        best_individual = population[best_idx]
        best_distance = self.calculate_route_distance(best_individual)
        
        # Armazena a primeira melhor solução
        self.first_best_solution = best_individual.copy()
        self.first_best_distance = best_distance
        
        print(f"\nGeração 0:")
        print(f"Melhor distância: {best_distance:.2f}")
        
        # Evolui por n_generations gerações
        for generation in range(1, self.n_generations + 1):
            # Evolui a população
            population = self.evolve_population(population)
            
            # Avalia a nova população
            fitnesses = [self.fitness(ind) for ind in population]
            best_idx = fitnesses.index(max(fitnesses))
            best_individual = population[best_idx]
            best_distance = self.calculate_route_distance(best_individual)
            avg_distance = np.mean([self.calculate_route_distance(ind) for ind in population])
            
            # Armazena estatísticas
            self.best_distances.append(best_distance)
            self.avg_distances.append(avg_distance)
            
            # Imprime progresso a cada 100 gerações
            if generation % 100 == 0:
                print(f"\nGeração {generation}:")
                print(f"Melhor distância: {best_distance:.2f}")
                print(f"Distância média: {avg_distance:.2f}")
        
        # Armazena a melhor solução final
        self.final_best_solution = best_individual.copy()
        self.final_best_distance = best_distance
        
        print("\n" + "=" * 60)
        print("RESULTADOS FINAIS:")
        print(f"Primeira melhor distância (Geração 0): {self.first_best_distance:.2f}")
        print(f"Melhor distância final (Geração {self.n_generations}): {self.final_best_distance:.2f}")
        print(f"Melhoria: {((self.first_best_distance - self.final_best_distance) / self.first_best_distance * 100):.2f}%")
        print("=" * 60)
    
    def plot_route(self, route: List[int], title: str, filename: str):
        """
        Plota a rota em 2D
        """
        plt.figure(figsize=(12, 10))
        
        # Plota as cidades
        plt.scatter(self.cities[:, 0], self.cities[:, 1], 
                   c='blue', s=100, zorder=3, alpha=0.6, edgecolors='black', linewidth=1.5)
        
        # Destaca a cidade inicial em vermelho
        plt.scatter(self.cities[self.start_city, 0], self.cities[self.start_city, 1], 
                   c='red', s=300, zorder=4, marker='*', edgecolors='black', linewidth=2,
                   label=f'Cidade Inicial ({self.start_city})')
        
        # Cria a rota completa (incluindo início e fim)
        complete_route = [self.start_city] + route + [self.start_city]
        
        # Plota as linhas conectando as cidades
        for i in range(len(complete_route) - 1):
            city1 = self.cities[complete_route[i]]
            city2 = self.cities[complete_route[i + 1]]
            
            plt.plot([city1[0], city2[0]], [city1[1], city2[1]], 
                    'g-', alpha=0.6, linewidth=1.5, zorder=1)
            
            # Adiciona setas para mostrar a direção
            dx = city2[0] - city1[0]
            dy = city2[1] - city1[1]
            plt.arrow(city1[0], city1[1], dx * 0.85, dy * 0.85,
                     head_width=2, head_length=2, fc='green', ec='green', 
                     alpha=0.4, zorder=2, length_includes_head=True)
        
        # Adiciona números nas cidades (apenas algumas para não poluir)
        for i in range(0, self.n_cities, max(1, self.n_cities // 20)):
            plt.annotate(str(i), 
                        (self.cities[i, 0], self.cities[i, 1]),
                        fontsize=8, ha='center', va='center',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))
        
        plt.xlabel('Coordenada X', fontsize=12)
        plt.ylabel('Coordenada Y', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xlim(-5, 105)
        plt.ylim(-5, 105)
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Imagem salva: {filename}")
        plt.show()
    
    def plot_evolution(self, filename: str = 'evolution.png'):
        """
        Plota a evolução das distâncias ao longo das gerações
        """
        plt.figure(figsize=(12, 6))
        
        generations = range(1, len(self.best_distances) + 1)
        
        plt.plot(generations, self.best_distances, 'b-', linewidth=2, label='Melhor Distância')
        plt.plot(generations, self.avg_distances, 'r--', linewidth=1.5, alpha=0.7, label='Distância Média')
        
        plt.xlabel('Geração', fontsize=12)
        plt.ylabel('Distância Total', fontsize=12)
        plt.title('Evolução do Algoritmo Genético - TSP', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Gráfico de evolução salvo: {filename}")
        plt.show()


# EXECUÇÃO DO ALGORITMO
if __name__ == "__main__":
    # Configuração dos parâmetros
    ga_tsp = GeneticAlgorithmTSP(
        n_cities=100,           # 100 cidades
        population_size=100,    # População de 100 indivíduos
        n_generations=1000,     # 1000 gerações
        mutation_rate=0.01,     # 1% de mutação
        crossover_rate=0.90,    # 90% de crossover
        elitism=True            # Preserva melhor solução
    )
    
    # Executa o algoritmo genético
    ga_tsp.run()
    
    # Plota a primeira melhor solução (geração 0)
    ga_tsp.plot_route(
        ga_tsp.first_best_solution,
        f'Primeira Melhor Solução (Geração 0)\nDistância: {ga_tsp.first_best_distance:.2f}',
        'primeira_solucao.png'
    )
    
    # Plota a melhor solução final (após 1000 gerações)
    ga_tsp.plot_route(
        ga_tsp.final_best_solution,
        f'Melhor Solução Final (Geração 1000)\nDistância: {ga_tsp.final_best_distance:.2f}',
        'solucao_final.png'
    )
    
    # Plota a evolução do algoritmo
    ga_tsp.plot_evolution('evolucao.png')
