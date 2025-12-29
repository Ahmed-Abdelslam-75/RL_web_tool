import numpy as np

class SarsaAgent:
    def __init__(self, action_space_n, state_space_n, alpha=0.1, gamma=0.99, epsilon=0.1):
        self.action_space_n = action_space_n
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = np.zeros((state_space_n, action_space_n))

    def choose_action(self, state):
        if np.random.uniform(0, 1) < self.epsilon:
            return np.random.choice(self.action_space_n)
        return np.random.choice(np.flatnonzero(self.q_table[state] == self.q_table[state].max()))

    def learn(self, state, action, reward, next_state, next_action):
        current_q = self.q_table[state, action]
        next_q = self.q_table[next_state, next_action]
        target = reward + (self.gamma * next_q)
        self.q_table[state, action] += self.alpha * (target - current_q)