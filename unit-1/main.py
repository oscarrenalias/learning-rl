# Virtual display (only needed on headless Linux servers, not on macOS)
# Uncomment this block if running on a cloud server without a display
# from pyvirtualdisplay import Display
# virtual_display = Display(visible=0, size=(1400, 900))
# virtual_display.start()

import gymnasium

from huggingface_sb3 import load_from_hub, package_to_hub
from huggingface_hub import (
    notebook_login,
)  # To log to our Hugging Face account to be able to upload models to the Hub.

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

import gymnasium as gym

# First, we create our environment called LunarLander-v3
env = Monitor(gym.make("LunarLander-v3"))
# vectorized environment with 16 parallel environments
# env = make_vec_env("LunarLander-v3", n_envs=16)

# Then we reset this environment
observation, info = env.reset()

# Instantiate the agent
# model = PPO('MlpPolicy', env, verbose=1)
# We added some parameters to accelerate the training
model = PPO(
    policy="MlpPolicy",
    env=env,
    n_steps=1024,
    batch_size=64,
    n_epochs=4,
    gamma=0.999,
    gae_lambda=0.98,
    ent_coef=0.01,
    verbose=1,
)

# Train the agent
total_timesteps = 1000
total_timesteps_a_lot = int(2e5)
model.learn(total_timesteps=total_timesteps)

model_file = "ppo_lunarlander-v3"
model.save(model_file)

for _ in range(20):
    # Take a random action
    action = env.action_space.sample()
    print("Action taken:", action)

    # Do this action in the environment and get
    # next_state, reward, terminated, truncated and info
    observation, reward, terminated, truncated, info = env.step(action)

    # If the game is terminated (in our case we land, crashed) or truncated (timeout)
    if terminated or truncated:
        # Reset the environment
        print("Environment is reset")
        observation, info = env.reset()

env.close()