#
# This code runs the trained PPO model on the LunarLander-v3 environment
# and renders the environment to visualize the agent's performance. You must
# run second.py first to train and save the model.
# 

import gymnasium as gym
from stable_baselines3 import PPO

# Load the trained model
model = PPO.load("ppo-LunarLander-v3")

# Create the environment for rendering
env = gym.make("LunarLander-v3", render_mode="human")
obs, info = env.reset()

try:
    while True:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()
except KeyboardInterrupt:
    env.close()