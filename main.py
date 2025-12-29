import base64
import asyncio
import cv2
import json
import gymnasium as gym
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

# Import Agents & Solvers
from agent import QLearningAgent
from sarsa import SarsaAgent
from monte_carlo import MonteCarloAgent
from dp_algorithms import DPSolver # <--- NEW IMPORT

app = FastAPI()

def encode_frame(frame):
    if frame is None: return ""
    if frame.shape[0] < 400:
        frame = cv2.resize(frame, (400, 400), interpolation=cv2.INTER_NEAREST)
    _, buffer = cv2.imencode('.jpg', frame)
    return base64.b64encode(buffer).decode('utf-8')

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    # Defaults
    current_env_name = "FrozenLake-v1"
    env = gym.make(current_env_name, render_mode="rgb_array", is_slippery=False)
    
    # Active Objects
    active_agent = QLearningAgent(env.action_space.n, env.observation_space.n)
    dp_solver = None # For Policy Iteration
    
    current_algo = "Q-Learning"
    state, _ = env.reset()
    speed = 0.05
    episode_count = 0
    current_episode_reward = 0
    next_action = None 

    try:
        while True:
            # --- 1. HANDLE MESSAGES ---
            try:
                message = await asyncio.wait_for(websocket.receive_text(), timeout=0.001)
                data = json.loads(message)
                
                if data['type'] == 'RESET':
                    state, _ = env.reset()
                    episode_count = 0
                    current_episode_reward = 0
                    if dp_solver: dp_solver = DPSolver(env) # Reset DP too

                elif data['type'] == 'PARAMS':
                    params = data['payload']
                    speed = float(params['speed'])
                    # Update standard agents
                    if hasattr(active_agent, 'alpha'): active_agent.alpha = float(params['alpha'])
                    if hasattr(active_agent, 'gamma'): active_agent.gamma = float(params['gamma'])
                    if hasattr(active_agent, 'epsilon'): active_agent.epsilon = float(params['epsilon'])
                    # Update DP solver
                    if dp_solver: dp_solver.gamma = float(params['gamma'])

                elif data['type'] == 'SWITCH_ENV':
                    new_env_name = data['payload']
                    if new_env_name != current_env_name:
                        env.close()
                        current_env_name = new_env_name
                        if new_env_name == "FrozenLake-v1":
                            env = gym.make("FrozenLake-v1", render_mode="rgb_array", is_slippery=False)
                        elif new_env_name == "Taxi-v3":
                            env = gym.make("Taxi-v3", render_mode="rgb_array")
                        
                        # Reset Solver/Agent
                        active_agent = QLearningAgent(env.action_space.n, env.observation_space.n)
                        dp_solver = None
                        current_algo = "Q-Learning" # Reset to safe default
                        state, _ = env.reset()

                elif data['type'] == 'SWITCH_ALGO':
                    current_algo = data['payload']
                    print(f"Switching to {current_algo}")
                    
                    if current_algo in ["Policy Iteration", "Policy Evaluation"]:
                        dp_solver = DPSolver(env)
                    elif current_algo == "SARSA":
                        active_agent = SarsaAgent(env.action_space.n, env.observation_space.n)
                    elif current_algo == "Monte Carlo":
                        active_agent = MonteCarloAgent(env.action_space.n, env.observation_space.n)
                    else:
                        active_agent = QLearningAgent(env.action_space.n, env.observation_space.n)
                    
                    state, _ = env.reset()
                    next_action = None

            except asyncio.TimeoutError:
                pass 

            # --- 2. MAIN LOOP (Branch based on Algo Type) ---
            
            stats = {"done": False, "episode_info": None, "state": int(state)}
            
            # === BRANCH A: DYNAMIC PROGRAMMING ===
# === BRANCH A: DYNAMIC PROGRAMMING ===
            # === BRANCH A: DYNAMIC PROGRAMMING ===
            # === BRANCH A: DYNAMIC PROGRAMMING ===
            if current_algo in ["Policy Iteration", "Policy Evaluation", "Value Iteration"]:
                if dp_solver:
                    # LOGIC 1: Policy Evaluation
                    # Just calculates the value of the current (random) policy.
                    # It might NOT turn green if the random policy is bad!
                    if current_algo == "Policy Evaluation":
                        dp_solver.policy_evaluation_step()

                    # LOGIC 2: Policy Iteration
                    # 1. Evaluate current policy until "pretty good" (e.g. 5 steps or converged)
                    # 2. Improve policy once
                    elif current_algo == "Policy Iteration":
                        # We do a few steps of evaluation for every frame
                        for _ in range(5):
                            dp_solver.policy_evaluation_step()
                        dp_solver.policy_improvement_step()

                    # LOGIC 3: Value Iteration
                    # Direct update using Max
                    elif current_algo == "Value Iteration":
                        dp_solver.value_iteration_sweep()
                    
                    # --- MOVEMENT LOGIC ---
                    # To make it fun, we let the agent move based on what it knows SO FAR
                    q_vis = dp_solver.get_q_for_visualization()
                    
                    # Choose action greedily from the visualization table
                    # (This ensures the agent acts on the latest math)
                    action = np.argmax(q_vis[state])
                    
                    # Step environment
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    
                    if done:
                        state, _ = env.reset()
                        # Note: We do NOT reset the solver here, so the brain keeps its knowledge
                    else:
                        state = next_state

                    # Send to frontend
                    stats["q_table"] = q_vis.tolist()
                    stats["reward"] = 0 
                    stats["state"] = int(state)
                    stats["frame"] = encode_frame(env.render())
                    
                    await asyncio.sleep(speed)
            # === BRANCH B: REINFORCEMENT LEARNING ===
            else:
                # Standard RL Loop (Q-Learning, SARSA, MC)
                if current_algo == "SARSA":
                    if next_action is None: action = active_agent.choose_action(state)
                    else: action = next_action
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    if not done:
                        next_action_prime = active_agent.choose_action(next_state)
                        active_agent.learn(state, action, reward, next_state, next_action_prime)
                        next_action = next_action_prime
                    else:
                        target = reward
                        current_q = active_agent.q_table[state, action]
                        active_agent.q_table[state, action] += active_agent.alpha * (target - current_q)
                        next_action = None
                else:
                    action = active_agent.choose_action(state)
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    active_agent.learn(state, action, reward, next_state, done)

                current_episode_reward += reward
                stats["frame"] = encode_frame(env.render())
                stats["reward"] = reward
                stats["q_table"] = active_agent.q_table.tolist()
                stats["state"] = int(state) # Show agent position

                if done:
                    episode_count += 1
                    stats["episode_info"] = {"episode": episode_count, "total_reward": current_episode_reward}
                    current_episode_reward = 0
                    state, _ = env.reset()
                else:
                    state = next_state
                
                await asyncio.sleep(speed)

            # Send Data
            await websocket.send_json(stats)

    except WebSocketDisconnect:
        print("Client disconnected")
    finally:
        env.close()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)