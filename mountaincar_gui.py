"""
GUI-based Implementation of Q-Learning on MountainCar-v0
=========================================================

A Tkinter desktop application that wraps the tabular Q-learning agent from the
`Q_Learning_MountainCar_Gymnasium.ipynb` notebook.

Features
--------
- Set all hyperparameters from the GUI (episodes, learning rate, gamma,
  epsilon schedule, bins, etc.)
- Train the agent on a background thread with a live progress bar and log
- Live-updating training reward plot embedded in the window (matplotlib)
- Test the trained agent (numeric results) and watch it play in a render window
- Save / load the learned Q-table (.npy)

Run:  python mountaincar_gui.py
Requires:  gymnasium[classic-control], numpy, matplotlib  (tkinter ships with Python)
"""

import os
import threading
import queue
import time

import numpy as np
import gymnasium as gym

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# --------------------------------------------------------------------------- #
#  Q-Learning agent (logic extracted from the notebook)                       #
# --------------------------------------------------------------------------- #
class QLearningAgent:
    """Tabular Q-learning agent for MountainCar-v0 with state discretization."""

    def __init__(self, num_bins=(20, 20), seed=42):
        self.seed = seed
        self.num_bins = np.array(num_bins)

        # Probe the environment for the observation bounds.
        env = gym.make("MountainCar-v0")
        self.state_low = env.observation_space.low
        self.state_high = env.observation_space.high
        self.n_actions = env.action_space.n
        env.close()

        self.bin_width = (self.state_high - self.state_low) / self.num_bins
        self.q_table = None
        self.reset_q_table()

        # Training history.
        self.episode_rewards = []
        self.steps_per_episode = []

    def reset_q_table(self):
        np.random.seed(self.seed)
        shape = (self.num_bins[0], self.num_bins[1], self.n_actions)
        self.q_table = np.random.uniform(low=-2, high=0, size=shape)
        self.episode_rewards = []
        self.steps_per_episode = []

    def discretize_state(self, state):
        """Convert a continuous [position, velocity] state to a discrete index."""
        discrete = ((state - self.state_low) / self.bin_width).astype(int)
        discrete = np.clip(discrete, 0, self.num_bins - 1)
        return tuple(discrete)

    # --- training ---------------------------------------------------------- #
    def train(self, params, progress_cb=None, stop_flag=None):
        """Run Q-learning training. `progress_cb(episode, reward, steps, eps)`
        is called periodically. `stop_flag()` returning True aborts early."""
        episodes = params["episodes"]
        max_steps = params["max_steps"]
        lr = params["learning_rate"]
        gamma = params["discount_factor"]
        epsilon = params["epsilon"]
        eps_decay = params["epsilon_decay"]
        min_eps = params["min_epsilon"]
        report_every = max(1, params.get("report_every", 100))

        env = gym.make("MountainCar-v0")
        try:
            for episode in range(episodes):
                if stop_flag is not None and stop_flag():
                    break

                state, _ = env.reset(seed=self.seed + episode)
                discrete_state = self.discretize_state(state)
                total_reward = 0
                step = 0

                for step in range(max_steps):
                    if np.random.random() < epsilon:
                        action = env.action_space.sample()
                    else:
                        action = int(np.argmax(self.q_table[discrete_state]))

                    next_state, reward, terminated, truncated, _ = env.step(action)
                    next_discrete = self.discretize_state(next_state)
                    done = terminated or truncated

                    current_q = self.q_table[discrete_state + (action,)]
                    if terminated:
                        target_q = 0.0
                    else:
                        max_future_q = np.max(self.q_table[next_discrete])
                        target_q = reward + gamma * max_future_q

                    self.q_table[discrete_state + (action,)] = (
                        current_q + lr * (target_q - current_q)
                    )

                    discrete_state = next_discrete
                    total_reward += reward
                    if done:
                        break

                epsilon = max(min_eps, epsilon * eps_decay)
                self.episode_rewards.append(total_reward)
                self.steps_per_episode.append(step + 1)

                if progress_cb is not None and (episode + 1) % report_every == 0:
                    progress_cb(episode + 1, total_reward, step + 1, epsilon)
        finally:
            env.close()

    # --- testing ----------------------------------------------------------- #
    def test(self, test_episodes=20, max_steps=200):
        env = gym.make("MountainCar-v0")
        rewards, steps_list = [], []
        try:
            for episode in range(test_episodes):
                state, _ = env.reset(seed=1000 + episode)
                discrete_state = self.discretize_state(state)
                total_reward, step = 0, 0
                for step in range(max_steps):
                    action = int(np.argmax(self.q_table[discrete_state]))
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    discrete_state = self.discretize_state(next_state)
                    total_reward += reward
                    if terminated or truncated:
                        break
                rewards.append(total_reward)
                steps_list.append(step + 1)
        finally:
            env.close()
        return rewards, steps_list

    def play_render(self, max_steps=200, seed=123):
        """Open a render window and let the trained agent play one episode."""
        env = gym.make("MountainCar-v0", render_mode="human")
        total_reward, step = 0, 0
        try:
            state, _ = env.reset(seed=seed)
            discrete_state = self.discretize_state(state)
            for step in range(max_steps):
                action = int(np.argmax(self.q_table[discrete_state]))
                next_state, reward, terminated, truncated, _ = env.step(action)
                discrete_state = self.discretize_state(next_state)
                total_reward += reward
                if terminated or truncated:
                    break
        finally:
            env.close()
        return total_reward, step + 1

    # --- persistence ------------------------------------------------------- #
    def save(self, path):
        np.save(path, self.q_table)

    def load(self, path):
        q = np.load(path)
        if q.shape != self.q_table.shape:
            raise ValueError(
                f"Q-table shape {q.shape} does not match current bins "
                f"{self.q_table.shape}. Set bins to match before loading."
            )
        self.q_table = q


# --------------------------------------------------------------------------- #
#  Tkinter application                                                          #
# --------------------------------------------------------------------------- #
class MountainCarGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Q-Learning  •  MountainCar-v0  •  GUI")
        self.geometry("1040x680")
        self.minsize(940, 600)

        self.agent = QLearningAgent()
        self.train_thread = None
        self.stop_requested = False
        self.msg_queue = queue.Queue()
        self.trained = False

        self._build_widgets()
        self.after(100, self._poll_queue)

    # --- layout ------------------------------------------------------------ #
    def _build_widgets(self):
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        # Left: controls -----------------------------------------------------
        left = ttk.Frame(root)
        left.pack(side="left", fill="y", padx=(0, 10))

        title = ttk.Label(left, text="Hyperparameters",
                          font=("Segoe UI", 12, "bold"))
        title.pack(anchor="w", pady=(0, 6))

        self.vars = {}
        fields = [
            ("Episodes", "episodes", 3000),
            ("Max steps / episode", "max_steps", 200),
            ("Learning rate (alpha)", "learning_rate", 0.1),
            ("Discount factor (gamma)", "discount_factor", 0.99),
            ("Start epsilon", "epsilon", 1.0),
            ("Epsilon decay", "epsilon_decay", 0.9995),
            ("Min epsilon", "min_epsilon", 0.01),
            ("Position bins", "bins_pos", 20),
            ("Velocity bins", "bins_vel", 20),
            ("Test episodes", "test_episodes", 20),
        ]
        grid = ttk.Frame(left)
        grid.pack(fill="x")
        for r, (label, key, default) in enumerate(fields):
            ttk.Label(grid, text=label).grid(row=r, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=str(default))
            ttk.Entry(grid, textvariable=var, width=10).grid(
                row=r, column=1, sticky="e", pady=2, padx=(8, 0))
            self.vars[key] = var

        # Buttons
        btns = ttk.Frame(left)
        btns.pack(fill="x", pady=(12, 0))
        self.train_btn = ttk.Button(btns, text="Train", command=self.start_training)
        self.train_btn.grid(row=0, column=0, sticky="ew", padx=2, pady=2)
        self.stop_btn = ttk.Button(btns, text="Stop", command=self.stop_training,
                                   state="disabled")
        self.stop_btn.grid(row=0, column=1, sticky="ew", padx=2, pady=2)
        self.test_btn = ttk.Button(btns, text="Test (no render)",
                                   command=self.test_agent, state="disabled")
        self.test_btn.grid(row=1, column=0, columnspan=2, sticky="ew", padx=2, pady=2)
        self.render_btn = ttk.Button(btns, text="Watch agent play",
                                     command=self.render_agent, state="disabled")
        self.render_btn.grid(row=2, column=0, columnspan=2, sticky="ew", padx=2, pady=2)
        self.save_btn = ttk.Button(btns, text="Save Q-table",
                                   command=self.save_qtable, state="disabled")
        self.save_btn.grid(row=3, column=0, sticky="ew", padx=2, pady=2)
        self.load_btn = ttk.Button(btns, text="Load Q-table", command=self.load_qtable)
        self.load_btn.grid(row=3, column=1, sticky="ew", padx=2, pady=2)
        btns.columnconfigure(0, weight=1)
        btns.columnconfigure(1, weight=1)

        # Progress
        ttk.Label(left, text="Progress").pack(anchor="w", pady=(12, 2))
        self.progress = ttk.Progressbar(left, mode="determinate", length=240)
        self.progress.pack(fill="x")
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(left, textvariable=self.status_var, wraplength=240,
                  foreground="#0a5").pack(anchor="w", pady=(6, 0))

        # Right: plot + log --------------------------------------------------
        right = ttk.Frame(root)
        right.pack(side="left", fill="both", expand=True)

        self.fig = Figure(figsize=(6, 3.6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self._init_plot()
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        ttk.Label(right, text="Log", font=("Segoe UI", 10, "bold")).pack(
            anchor="w", pady=(8, 2))
        self.log = tk.Text(right, height=9, wrap="word", state="disabled",
                           font=("Consolas", 9))
        self.log.pack(fill="both", expand=False)

    def _init_plot(self):
        self.ax.clear()
        self.ax.set_title("Q-Learning Training Rewards on MountainCar-v0")
        self.ax.set_xlabel("Episode")
        self.ax.set_ylabel("Total Reward")
        self.ax.grid(True)

    # --- helpers ----------------------------------------------------------- #
    def _log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _read_params(self):
        try:
            p = {
                "episodes": int(float(self.vars["episodes"].get())),
                "max_steps": int(float(self.vars["max_steps"].get())),
                "learning_rate": float(self.vars["learning_rate"].get()),
                "discount_factor": float(self.vars["discount_factor"].get()),
                "epsilon": float(self.vars["epsilon"].get()),
                "epsilon_decay": float(self.vars["epsilon_decay"].get()),
                "min_epsilon": float(self.vars["min_epsilon"].get()),
                "bins_pos": int(float(self.vars["bins_pos"].get())),
                "bins_vel": int(float(self.vars["bins_vel"].get())),
                "test_episodes": int(float(self.vars["test_episodes"].get())),
            }
        except ValueError:
            messagebox.showerror("Invalid input",
                                 "All hyperparameters must be numbers.")
            return None
        p["report_every"] = max(1, p["episodes"] // 100)
        return p

    # --- training control -------------------------------------------------- #
    def start_training(self):
        if self.train_thread and self.train_thread.is_alive():
            return
        params = self._read_params()
        if params is None:
            return

        # Rebuild the agent if bins changed.
        bins = (params["bins_pos"], params["bins_vel"])
        if tuple(self.agent.num_bins) != bins:
            self.agent = QLearningAgent(num_bins=bins)
        else:
            self.agent.reset_q_table()

        self.stop_requested = False
        self.trained = False
        self.progress.configure(maximum=params["episodes"], value=0)
        self._init_plot()
        self.canvas.draw()
        self.status_var.set("Training...")
        self._log(f"Training started: {params['episodes']} episodes, "
                  f"bins={bins}, alpha={params['learning_rate']}, "
                  f"gamma={params['discount_factor']}")

        self._set_busy(True)

        def worker():
            def cb(ep, reward, steps, eps):
                self.msg_queue.put(("progress", ep, reward, steps, eps))
            t0 = time.time()
            self.agent.train(params, progress_cb=cb,
                             stop_flag=lambda: self.stop_requested)
            self.msg_queue.put(("done", time.time() - t0))

        self.train_thread = threading.Thread(target=worker, daemon=True)
        self.train_thread.start()

    def stop_training(self):
        self.stop_requested = True
        self.status_var.set("Stopping...")

    def _set_busy(self, busy):
        state = "disabled" if busy else "normal"
        self.train_btn.configure(state=state)
        self.load_btn.configure(state=state)
        self.stop_btn.configure(state="normal" if busy else "disabled")
        post = "normal" if (self.trained and not busy) else "disabled"
        self.test_btn.configure(state=post)
        self.render_btn.configure(state=post)
        self.save_btn.configure(state=post)

    # --- queue polling (thread -> UI) -------------------------------------- #
    def _poll_queue(self):
        try:
            while True:
                msg = self.msg_queue.get_nowait()
                if msg[0] == "progress":
                    _, ep, reward, steps, eps = msg
                    self.progress.configure(value=ep)
                    recent = self.agent.episode_rewards[-len(self.agent.episode_rewards):]
                    avg = np.mean(self.agent.episode_rewards[-100:])
                    self.status_var.set(
                        f"Episode {ep}  |  avg(100) {avg:.1f}  |  eps {eps:.3f}")
                    self._log(f"Ep {ep:5d} | reward {reward:7.1f} | "
                              f"steps {steps:4d} | eps {eps:.3f}")
                    self._update_plot()
                elif msg[0] == "done":
                    elapsed = msg[1]
                    self.trained = len(self.agent.episode_rewards) > 0
                    self._set_busy(False)
                    self._update_plot()
                    if self.stop_requested:
                        self.status_var.set("Training stopped.")
                        self._log(f"Stopped after {len(self.agent.episode_rewards)} "
                                  f"episodes ({elapsed:.1f}s).")
                    else:
                        self.status_var.set("Training complete.")
                        self._log(f"Training complete in {elapsed:.1f}s.")
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _update_plot(self):
        rewards = self.agent.episode_rewards
        if not rewards:
            return
        self.ax.clear()
        self.ax.plot(rewards, linewidth=0.8, color="#3b6", label="Reward")
        if len(rewards) >= 100:
            window = 100
            ma = np.convolve(rewards, np.ones(window) / window, mode="valid")
            self.ax.plot(range(window - 1, len(rewards)), ma,
                         color="#c33", linewidth=1.6, label="Moving avg (100)")
            self.ax.legend(loc="lower right")
        self.ax.set_title("Q-Learning Training Rewards on MountainCar-v0")
        self.ax.set_xlabel("Episode")
        self.ax.set_ylabel("Total Reward")
        self.ax.grid(True)
        self.canvas.draw()

    # --- test / render / persistence --------------------------------------- #
    def test_agent(self):
        if not self.trained:
            return
        p = self._read_params()
        n = p["test_episodes"] if p else 20
        self.status_var.set("Testing...")
        rewards, steps = self.agent.test(test_episodes=n)
        avg_r, avg_s = np.mean(rewards), np.mean(steps)
        solved = sum(1 for s in steps if s < 200)
        self._log(f"--- Test over {n} episodes ---")
        self._log(f"Avg reward: {avg_r:.2f} | Avg steps: {avg_s:.2f} | "
                  f"reached goal: {solved}/{n}")
        self.status_var.set(f"Test avg reward {avg_r:.1f} | goal {solved}/{n}")
        messagebox.showinfo(
            "Test results",
            f"Episodes: {n}\nAverage reward: {avg_r:.2f}\n"
            f"Average steps: {avg_s:.2f}\nReached goal: {solved}/{n}")

    def render_agent(self):
        if not self.trained:
            return
        self.status_var.set("Opening render window...")
        self._log("Launching render window (a separate pygame window will open).")

        def worker():
            try:
                reward, steps = self.agent.play_render()
                self.msg_queue.put(("render_done", reward, steps))
            except Exception as exc:  # rendering can fail on headless setups
                self.msg_queue.put(("render_err", str(exc)))

        threading.Thread(target=worker, daemon=True).start()
        # Handle render outcomes via the queue too.
        self._render_after()

    def _render_after(self):
        try:
            while True:
                msg = self.msg_queue.get_nowait()
                if msg[0] == "render_done":
                    _, reward, steps = msg
                    self.status_var.set(f"Render done: reward {reward:.0f}, "
                                        f"steps {steps}")
                    self._log(f"Render episode: reward {reward:.0f}, steps {steps}")
                    return
                elif msg[0] == "render_err":
                    messagebox.showerror("Render failed", msg[1])
                    self.status_var.set("Render failed.")
                    return
                else:
                    self.msg_queue.put(msg)  # not ours; requeue
                    break
        except queue.Empty:
            pass
        self.after(150, self._render_after)

    def save_qtable(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".npy",
            initialfile="mountaincar_q_table.npy",
            filetypes=[("NumPy array", "*.npy")])
        if path:
            self.agent.save(path)
            self._log(f"Q-table saved to {os.path.basename(path)}")
            self.status_var.set("Q-table saved.")

    def load_qtable(self):
        path = filedialog.askopenfilename(
            filetypes=[("NumPy array", "*.npy")])
        if not path:
            return
        try:
            self.agent.load(path)
            self.trained = True
            self._set_busy(False)
            self._log(f"Q-table loaded from {os.path.basename(path)}")
            self.status_var.set("Q-table loaded. You can Test / Watch now.")
        except Exception as exc:
            messagebox.showerror("Load failed", str(exc))


if __name__ == "__main__":
    app = MountainCarGUI()
    app.mainloop()
