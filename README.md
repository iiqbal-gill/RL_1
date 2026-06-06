# GUI-Based Q-Learning on MountainCar-v0

**Lab submission** — A graphical desktop application that implements the tabular
Q-Learning agent from `Q_Learning_MountainCar_Gymnasium.ipynb` with an
interactive GUI built using **Tkinter** and **matplotlib**.

---

## 1. Overview

The original notebook trains a Q-Learning agent on the `MountainCar-v0`
environment from the **Gymnasium** library. Because MountainCar has a
*continuous* state (position, velocity), the state is **discretized into bins**
before tabular Q-Learning is applied.

This project takes that notebook logic and wraps it in a **GUI** so the agent
can be configured, trained, tested, and visualised without editing any code.

| File | Description |
|------|-------------|
| `mountaincar_gui.py` | The GUI application (run this) |
| `Q_Learning_MountainCar_Gymnasium.ipynb` | Original notebook (reference) |
| `README.md` | This document |

---

## 2. Requirements

- Python 3.x
- `gymnasium[classic-control]`
- `numpy`
- `matplotlib`
- `tkinter` (ships with standard Python)

Install dependencies:

```bash
pip install "gymnasium[classic-control]" numpy matplotlib
```

---

## 3. How to Run

```bash
cd path\to\zoom
python mountaincar_gui.py
```

The application window opens with a hyperparameter panel on the left and a live
training plot + log on the right.

---

## 4. Features

| Feature | Description | Notebook section |
|---------|-------------|------------------|
| **Hyperparameter panel** | Edit episodes, learning rate (α), discount (γ), epsilon start/decay/min, position & velocity bins, and test episodes | 4, 5 |
| **Train** | Trains the agent on a background thread (UI stays responsive) with a live progress bar | 6 |
| **Live reward plot** | Shows total reward per episode plus the 100-episode moving average, updating during training | 7, 8 |
| **Log panel** | Streams per-checkpoint reward, steps, and epsilon | 6 |
| **Stop** | Aborts training early while keeping progress so far | — |
| **Test (no render)** | Runs the greedy policy over N episodes; reports average reward/steps and goals reached | 10 |
| **Watch agent play** | Opens the live render window so the trained car can be seen reaching the flag | 11 |
| **Save / Load Q-table** | Persists the learned Q-table to a `.npy` file (with a shape-check on load) | 12, 13 |

---

## 5. Typical Workflow (for the demo)

1. Launch the app: `python mountaincar_gui.py`
2. (Optional) Adjust hyperparameters — defaults are sensible (3000 episodes).
3. Click **Train**. Watch the progress bar fill and the reward curve climb
   from about −200 toward roughly −130 as the agent learns.
4. Click **Test (no render)** to see numeric performance over 20 episodes.
5. Click **Watch agent play** to visually confirm the car reaches the flag.
6. (Optional) Click **Save Q-table** to store the trained model.

> Training 3000 episodes takes roughly 1–2 minutes on a typical laptop.

---

## 6. How It Works

### State discretization
The continuous `[position, velocity]` observation is mapped into a grid of
bins (default 20 × 20). Each continuous state becomes a discrete index used to
look up the Q-table.

### Q-Learning update rule

```
Q(s, a) ← Q(s, a) + α · [ r + γ · max Q(s', a') − Q(s, a) ]
```

- **α** — learning rate
- **γ** — discount factor
- **r** — reward
- **s, a** — current state and action
- **s'** — next state

### Exploration
Actions are chosen with an **epsilon-greedy** policy. Epsilon starts at 1.0
(full exploration) and decays toward a small minimum so the agent gradually
shifts to exploiting its learned Q-table.

---

## 7. Code Structure

```
mountaincar_gui.py
├── QLearningAgent        # Pure RL logic (no UI) extracted from the notebook
│   ├── discretize_state  # Continuous → discrete state mapping
│   ├── train             # Q-Learning training loop (with progress callback)
│   ├── test              # Greedy evaluation, no rendering
│   ├── play_render       # Greedy evaluation with the live render window
│   └── save / load       # Q-table persistence
└── MountainCarGUI(tk.Tk) # Tkinter interface
    ├── Hyperparameter inputs and control buttons
    ├── Background training thread + thread-safe message queue
    └── Embedded matplotlib reward plot + log panel
```

Training runs on a **separate thread** and communicates with the GUI through a
thread-safe queue, so the window never freezes during training.

---

## 8. Lab Discussion Questions (from the notebook)

1. **Why is discretization needed?** MountainCar's state is continuous, but a
   Q-table needs a finite number of discrete states to index.
2. **Effect of more bins?** Finer resolution and potentially better policies,
   but a larger Q-table that takes longer to train.
3. **Effect of epsilon decaying too fast?** The agent stops exploring too soon
   and can get stuck in a poor policy.
4. **Why mostly negative rewards?** MountainCar gives −1 per step until the goal
   is reached, so faster solutions are less negative.
5. **Q-Learning vs. policy gradient (REINFORCE)?** Q-Learning learns
   action-values and acts greedily; policy-gradient methods directly learn a
   parameterized policy.
