"""Launch the baseline DQN and DDQN runs for all assignment environments.

Use this after testing one short run. It intentionally runs sequentially so a laptop is not overloaded.
"""
import subprocess
import sys

ENVIRONMENTS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]
ALGORITHMS = ["dqn", "ddqn"]

for env in ENVIRONMENTS:
    for algo in ALGORITHMS:
        command = [sys.executable, "run_training.py", "--env", env, "--algo", algo, "--run-name", f"baseline-{env}-{algo}"]
        print("Running:", " ".join(command))
        subprocess.run(command, check=True)
