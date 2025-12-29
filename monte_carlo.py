import numpy as np

class MonteCarloAgent:
    def __init__(self, action_space_n, state_space_n, alpha=0.1, gamma=0.99, epsilon=0.1):
        self.action_space_n = action_space_n
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = np.zeros((state_space_n, action_space_n))
        self.episode_memory = []

    def choose_action(self, state):
        if np.random.uniform(0, 1) < self.epsilon:
            return np.random.choice(self.action_space_n)
        return np.random.choice(np.flatnonzero(self.q_table[state] == self.q_table[state].max()))

    def learn(self, state, action, reward, next_state, done):
        self.episode_memory.append((state, action, reward))
        
        if done:
            G = 0
            for t in reversed(range(len(self.episode_memory))):
                s_t, a_t, r_t = self.episode_memory[t]
                G = self.gamma * G + r_t
                
                current_q = self.q_table[s_t, a_t]
                self.q_table[s_t, a_t] += self.alpha * (G - current_q)
            self.episode_memory = []