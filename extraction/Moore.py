from copy import deepcopy
import pickle
import graphviz as gv
from IPython.display import Image
from IPython.display import display
import functools
from collections import deque

digraph = functools.partial(gv.Digraph, format='png')

class Moore():
    def __init__(self,obs_table):
        if obs_table is not None:
            self.alphabet = obs_table.A
            self.Q = obs_table.all_live_rows()
            self.q0 = obs_table.minimum_matching_row("")
            self.delta = {q: {a: obs_table.minimum_matching_row(q + a) for a in self.alphabet} for q in self.Q}
            self.X = self._make_output_function(obs_table)
    
    def initialize_static(alphabet, Q, q0, delta, X):
        dfa = Moore(None)

        dfa.alphabet = alphabet
        dfa.Q = Q
        dfa.q0 = q0
        dfa.delta = delta   
        dfa.X = X

        return dfa
    
    def _make_output_function(self, obs_table):
        X = {self.q0 : obs_table.T[self.q0]}
        for s in self.Q:
            for a in self.alphabet:
                if self.delta[s][a] in X:
                    assert X[self.delta[s][a]] == obs_table.T[s+a], "This observation table does not contain a Moore machine!"
                else:
                    X[self.delta[s][a]] = obs_table.T[s+a] 
        return X
    
    def draw_nicely(self, force=False, maximum=60, name=None):
        if not force and len(self.Q) > maximum:
            return
        g = digraph()
        for q in self.Q:
            g.node(str(self.Q.index(q)), label=str(self.X[q]), color='black', shape='hexagon' if q == self.q0 else 'ellipse')
        edges = {}
        for q in self.Q:
            for a in self.alphabet:
                edges.setdefault((str(self.Q.index(q)), str(self.Q.index(self.delta[q][a]))), []).append(a)
        for (start, end), letters in edges.items():
            g.edge(start, end, label=",".join(sorted(letters)), color='black')
        display(Image(filename=g.render(filename=f'img/{name or "automaton"}')))

    """
    Use breadth first search, no duplicates, until max_depth
    """
    def get_returning_suffixes(self, start_state, max_depth=5, optimize_garbage_state=False, garbage_state=None, max_suffixes=None):
        curr_states = {start_state: [""]}
        returning_suffixes = []

        for d in range(max_depth):
            print(f"searching depth {d}", end="\r")

            next_states = {}
            for state in curr_states.keys():
                for a in self.alphabet:
                    next_state = self.delta[state][a]

                    prev_suffixes = next_states.get(next_state)
                    curr_suffixes = curr_states[state]
                    new_suffixes = [suffix + a for suffix in curr_suffixes]
                    if prev_suffixes is None:
                        next_states.update({next_state: new_suffixes})
                    else:
                        next_states.update({next_state: prev_suffixes + new_suffixes})

        
            if max_suffixes is not None:
                for state in next_states.keys():
                    if len(next_states[state]) > max_suffixes:
                        next_states[state] = np.random.choice(next_states[state], max_suffixes, replace=False).tolist()
            curr_returning_suffixes = next_states.get(start_state)
            if curr_returning_suffixes is not None:
                returning_suffixes += curr_returning_suffixes
            if optimize_garbage_state and next_states.get(garbage_state) is not None:
                next_states.pop(garbage_state)
            curr_states = next_states
        
        return returning_suffixes
        
    """
    All ways to reach a state from the start state
    Up to max_length and without passing through the target state before
    """
    def get_arriving_prefixes(self, target_state, max_length, optimize_garbage_state=False, garbage_states=[]):
        arriving_prefixes = []
        curr_states_prefixes = {(self.q0, "")}

        for _ in range(max_length):
            next_states_prefixes = []
            for curr_state, curr_prefix in curr_states_prefixes:
                for a in self.alphabet:
                    next_state = self.delta[curr_state][a]
                    next_prefix = curr_prefix + a
                    if next_state == target_state:
                        arriving_prefixes.append(next_prefix)
                    elif optimize_garbage_state and next_state in garbage_states:
                        pass
                    else:
                        next_states_prefixes.append((next_state, next_prefix))
            curr_states_prefixes = next_states_prefixes

        return arriving_prefixes
        
    """
    Get word return output of last transition taken
    """
    def classify_word(self, word):
        q, token = self.q0, ""
        for c in word:
            token += c
            if token in self.alphabet:
                q, token = self.delta[q][token], ""
        return self.X[q]

    def minimal_diverging_suffix(self, state1, state2):
        queue = deque([("", state1, state2)])
        seen = {(state1, state2)}
        while queue:
            suffix, q1, q2 = queue.popleft()
            if self.X[q1] != self.X[q2]:
                return suffix
            for a in self.alphabet:
                pair = (self.delta[q1][a], self.delta[q2][a])
                if pair not in seen:
                    seen.add(pair)
                    queue.append((suffix + a, *pair))
        return None

    """
    Return list of labels for each character in the word
    """
    def label_word(self, word):
        curr_q = self.q0
        labels = []
        for c in word:
            curr_q = self.delta[curr_q][c]
            labels.append(self.X[curr_q])
        
        return labels

    """
    file_name: just name - no extension
    """
    def save(self, file_path):
        with open("automata/"+file_path+".pkl", mode="wb") as f:
            pickle.dump(self, f)

    def load(file_name):
        with open("automata/"+file_name+".pkl", mode="rb") as f:
            dfa = pickle.load(f)

        return dfa
    
    def copy(self):
        return Moore.initialize_static(
            alphabet=self.alphabet.copy(), 
            Q=self.Q.copy(), 
            q0=self.q0, 
            delta=deepcopy(self.delta),
            X=deepcopy(self.X))