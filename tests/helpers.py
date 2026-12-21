import contextlib
import io

import numpy as np

import src
from extraction import extract


class MooreNetwork:
    def __init__(self, target):
        self.target = target
        self.alphabet = target.alphabet

    def _state(self, q):
        vector = np.zeros(len(self.target.Q))
        vector[self.target.Q.index(q)] = 1
        return vector, self.target.X[q]

    def classify_word(self, word):
        return self.target.classify_word(word)

    def get_first_RState(self):
        return self._state(self.target.q0)

    def get_next_RState(self, state, char):
        q = self.target.Q[int(np.argmax(state))]
        return self._state(self.target.delta[q][char])


def canonical(moore):
    alphabet = sorted(moore.alphabet)
    order = [moore.q0]
    for q in order:
        for a in alphabet:
            if moore.delta[q][a] not in order:
                order.append(moore.delta[q][a])
    return [[moore.X[q], [order.index(moore.delta[q][a]) for a in alphabet]] for q in order]


def equivalent(m1, m2):
    seen, todo = set(), [(m1.q0, m2.q0)]
    while todo:
        pair = todo.pop()
        if pair in seen:
            continue
        seen.add(pair)
        if m1.X[pair[0]] != m2.X[pair[1]]:
            return False
        todo += [(m1.delta[pair[0]][a], m2.delta[pair[1]][a]) for a in m1.alphabet]
    return True


def quiet_extract(network, time_limit=30, initial_split_depth=10, starting_examples=None):
    with contextlib.redirect_stdout(io.StringIO()):
        moore, _ = extract(network, time_limit, initial_split_depth, starting_examples)
    return moore
