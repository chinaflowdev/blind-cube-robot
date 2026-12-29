# Blind Cube Robot

Heuristic-learning style blindfolded cube solving with a dexterous hand in simulation.
Pure Python, no compilation, no neural network weights.

- Solver: two-phase IDA* search, pruning tables computed by BFS exploration in code.
  Random 50-move scrambles: 20/20 solved, 20-25 moves.
- Perception: RGB center calibration + luminance normalization, 54-sticker classification.
  Six lighting conditions, 20/20 each in synthetic tests.
- Actuation: MuJoCo contact-driven layer rotation. Top/middle/bottom layers
  pushed ~94 degrees by finger contact, no actuator on the layers.
- Hand model: Shadow Hand from MuJoCo Menagerie (downloaded separately, not vendored).

Run: `python3 heuristic.py` / `python3 benchmark.py` / `PYTHONPATH=pylib python3 mujoco_cube3.py`
