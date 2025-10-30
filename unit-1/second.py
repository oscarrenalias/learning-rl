# Virtual display (only needed on headless Linux servers, not on macOS)
# Uncomment this block if running on a cloud server without a display
# from pyvirtualdisplay import Display
# virtual_display = Display(visible=0, size=(1400, 900))
# virtual_display.start()

import torch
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

# Check device - for MLP policies like LunarLander, CPU is usually faster!
# GPU (MPS/CUDA) is mainly beneficial for CNN policies (image-based tasks like Atari)
# Uncomment the line below to force CPU (recommended for this simple environment)
device = torch.device("cpu")
print(f"Using CPU device (optimal for MLP policies)")

# Auto-detect if you want to experiment:
# if torch.backends.mps.is_available():
#     device = torch.device("mps")
#     print(f"Using MPS (Apple GPU) device")
# elif torch.cuda.is_available():
#     device = torch.device("cuda")
#     print(f"Using CUDA device")
# else:
#     device = torch.device("cpu")
#     print(f"Using CPU device")
# print(f"PyTorch version: {torch.__version__}")

# First, we create our environment called LunarLander-v3
env = Monitor(gym.make("LunarLander-v3"))

# vectorized environment with 16 parallel environments
# env = make_vec_env("LunarLander-v3", n_envs=16)

# Instantiate the agent with the appropriate device
model = PPO(
    policy = 'MlpPolicy',
    env = env,
    n_steps = 1024,
    batch_size = 64,
    n_epochs = 4,
    gamma = 0.999,
    gae_lambda = 0.98,
    ent_coef = 0.01,
    verbose=1,
    device=device)  # Use GPU (MPS) or CPU

# Train it for 1,000,000 timesteps. Takes 4-5 minutes in my M1 Max MacBook Pro.
model.learn(total_timesteps=5000000)
# Save the model
model_name = "ppo-LunarLander-v3"
model.save(model_name)

# Create vectorized environment for evaluation
eval_env = make_vec_env("LunarLander-v3", n_envs=16)

# No need for Monitor wrapper with vectorized environments
mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10, deterministic=True)
print(f"mean_reward={mean_reward:.2f} +/- {std_reward}")

# Create a fresh clean environment for final testing/rendering
test_env = gym.make("LunarLander-v3", render_mode="human")  # render_mode="human" to see it visually
obs, info = test_env.reset()

# Uncomment below to watch the trained agent play
try:
    while True:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        
        if terminated or truncated:
            obs, info = test_env.reset()

except KeyboardInterrupt:
    test_env.close()