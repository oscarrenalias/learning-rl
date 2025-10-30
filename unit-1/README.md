Reinforced Learning with Lunar Lander v3

# Pre-requisites

1. Install UV
2. Install dependencies: ```uv sync```
3. Run code: ```uv run python <<file.py>>```

# Code

* ```first.py``` first step, really simple model
* ```second.py``` is the full example; trains the model for up to 1m iterations and then runs it on the screen. It also saves the model to disk, useful for the next code.
* ```runfromsavedmodel.py``` loads the saved model and runs it 