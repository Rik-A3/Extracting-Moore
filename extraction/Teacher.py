from Quantisations import SVMDecisionTreeQuantisation
from extraction.WhiteboxOracleCounterexampleGenerator import WhiteboxOracleCounterexampleGenerator
from time import perf_counter

class Teacher:
    def __init__(self, network, num_dims_initial_split=10, starting_examples=None):
        self.network = network
        self.alphabet = network.alphabet
        self.recorded_words = {}
        partitioning = SVMDecisionTreeQuantisation(num_dims_initial_split)
        self.counterexample_generator = WhiteboxOracleCounterexampleGenerator(network, partitioning, starting_examples or [])
        self.dfas = []
        self.counterexamples_with_times = []

    def update_words(self, words):
        for w in set(words) - self.recorded_words.keys():
            self.recorded_words[w] = self.network.classify_word(w)

    def classify_word(self, w):
        return self.network.classify_word(w)

    def equivalence_query(self, moore):
        self.dfas.append(moore)
        start = perf_counter()
        counterexample = self.counterexample_generator.counterexample(moore)
        if counterexample is not None:
            self.counterexamples_with_times.append((counterexample, perf_counter() - start))
        return counterexample
