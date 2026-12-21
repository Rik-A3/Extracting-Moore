from collections import deque
from time import perf_counter


class WhiteboxOracleCounterexampleGenerator:
	def __init__(self, network, partitioning, starting_examples):
		self.network = network
		self.partitioning = partitioning
		self.starting_examples = {w: network.classify_word(w) for w in starting_examples if w != ""}
		self.deadline = None

	def set_time_limit(self, time_limit, start_time):
		self.deadline = start_time + time_limit

	def counterexample(self, moore):
		for word, label in self.starting_examples.items():
			if moore.classify_word(word) != label:
				return word
		while True:
			state, label = self.network.get_first_RState()
			queue = deque([("", state, label, moore.q0)])
			clusters = {}
			while True:
				if not queue or (self.deadline is not None and perf_counter() > self.deadline):
					return None
				word, state, label, q = queue[0]
				if label != moore.X[q]:
					return word
				cluster = self.partitioning.get_partition(state)
				if cluster not in clusters:
					clusters[cluster] = (q, [word], [state])
					queue.popleft()
					for a in moore.alphabet:
						next_state, next_label = self.network.get_next_RState(state, a)
						queue.append((word + a, next_state, next_label, moore.delta[q][a]))
				elif clusters[cluster][0] == q:
					clusters[cluster][1].append(word)
					clusters[cluster][2].append(state)
					queue.popleft()
				else:
					old_q, words, states = clusters[cluster]
					suffix = moore.minimal_diverging_suffix(old_q, q)
					for w in sorted(words + [word], key=len):
						if self.network.classify_word(w + suffix) != moore.classify_word(w + suffix):
							return w + suffix
					self.partitioning.refine(states, state)
					still_valid = self.partitioning.refinement_doesnt_hurt_other_clusters \
						and all(self.partitioning.get_partition(s) == cluster for s in states) \
						and self.partitioning.get_partition(state) != cluster
					if not still_valid:
						break
