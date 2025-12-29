import numpy as np

class QLearningAgent:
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

    def learn(self, state, action, reward, next_state, done):
        current_q = self.q_table[state, action]
        if done:
            target = reward
        else:
            target = reward + (self.gamma * np.max(self.q_table[next_state]))
        
        self.q_table[state, action] += self.alpha * (target - current_q)