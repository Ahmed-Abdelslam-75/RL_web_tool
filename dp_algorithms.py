import numpy as np

class DPSolver:
    def __init__(self, env, gamma=0.99):
        self.env = env
        self.n_states = env.observation_space.n
        self.n_actions = env.action_space.n
        self.gamma = gamma
        
        # Initialize Value Table (V) with zeros
        self.V = np.zeros(self.n_states)
        
        # Initialize Random Policy (0, 1, 2, or 3 for each state)
        self.policy = np.random.randint(0, self.n_actions, self.n_states)
        
    def policy_evaluation_step(self):
        """
        Policy Evaluation: Updates V based on the CURRENT fixed policy.
        V(s) = Sum(prob * (reward + gamma * V(s'))) for action = policy[s]
        """
        delta = 0
        new_V = np.copy(self.V)
        P = self.env.unwrapped.P
        
        for s in range(self.n_states):
            a = self.policy[s] # We ONLY look at the action the policy dictates
            val = 0
            for prob, next_state, reward, done in P[s][a]:
                future_v = 0 if done else self.V[next_state]
                val += prob * (reward + self.gamma * future_v)
            
            delta = max(delta, abs(self.V[s] - val))
            new_V[s] = val
            
        self.V = new_V
        return delta

    def policy_improvement_step(self):
        """
        Policy Improvement: Updates the policy to be greedy with respect to V.
        Returns True if the policy changed (unstable).
        """
        policy_stable = True
        P = self.env.unwrapped.P
        
        for s in range(self.n_states):
            old_action = self.policy[s]
            
            # Find best action based on current V
            action_values = np.zeros(self.n_actions)
            for a in range(self.n_actions):
                val = 0
                for prob, next_state, reward, done in P[s][a]:
                    future_v = 0 if done else self.V[next_state]
                    val += prob * (reward + self.gamma * future_v)
                action_values[a] = val
            
            best_action = np.argmax(action_values)
            self.policy[s] = best_action
            
            if old_action != best_action:
                policy_stable = False
                
        return not policy_stable

    def value_iteration_sweep(self):
        """
        Value Iteration: Updates V by taking max over ALL actions.
        """
        delta = 0
        new_V = np.copy(self.V)
        P = self.env.unwrapped.P
        
        for s in range(self.n_states):
            q_values = np.zeros(self.n_actions)
            for a in range(self.n_actions):
                val = 0
                for prob, next_state, reward, done in P[s][a]:
                    future_v = 0 if done else self.V[next_state]
                    val += prob * (reward + self.gamma * future_v)
                q_values[a] = val
            
            best_value = np.max(q_values)
            delta = max(delta, abs(self.V[s] - best_value))
            new_V[s] = best_value
            
        self.V = new_V
        return delta

    def get_q_for_visualization(self):
        # Convert V to Q just for the frontend to draw colors
        q_table = np.zeros((self.n_states, self.n_actions))
        P = self.env.unwrapped.P
        for s in range(self.n_states):
            for a in range(self.n_actions):
                val = 0
                for prob, next_state, reward, done in P[s][a]:
                    future_v = 0 if done else self.V[next_state]
                    val += prob * (reward + self.gamma * future_v)
                q_table[s, a] = val
        return q_table