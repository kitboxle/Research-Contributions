import math
import random
import collections
import os
from typing import List, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
"""
Tic-Tac-Toe: Multi-Agent MCTS Ensemble (Wi, Ni UCB)
===================================================
* Trains **N** AlphaZero-style agents separately.
* Saves every network to `models/agent_k.pt`.
* **Ensemble strategy**: for each move we aggregate `(W_i, N_i)` pairs from
  *every agent’s* root after running its own MCTS, then compute a plain UCB
  score using the combined totals — no heuristic θ, no mean ± β·std tricks.
* Evaluates the ensemble against each constituent agent and prints W-D-L.
UCB used (same as AlphaZero):
```
score = Q + c_puct * P * sqrt(total_N) / (1 + N)
Q     = W / N  (0 if N==0)
```
Aggregated quantities:
```
N  = Σ_i N_i     (visit count)
W  = Σ_i W_i     (total value)
P  = mean_i P_i  (average prior)
```
"""
# ---------------------------------------------------------------------
# 0.  Global device ----------------------------------------------------
Device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ---------------------------------------------------------------------
# 1.  Tic-Tac-Toe environment -----------------------------------------
class TicTacToe:
    WIN_LINES = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
        (0, 3, 6), (1, 4, 7), (2, 5, 8),  # cols
        (0, 4, 8), (2, 4, 6)              # diags
    ]
    def __init__(self):
        self.board = [0] * 9
        self.turn = 1           # 1 = X, -1 = O
        self.winner: int | None = None  # 1 / -1 / 0(draw) / None
    # ---------- helpers ----------
    @staticmethod
    def legal_moves(board):
        return [i for i, b in enumerate(board) if b == 0]
    @staticmethod
    def check_winner(board):
        for a, b, c in TicTacToe.WIN_LINES:
            s = board[a] + board[b] + board[c]
            if s == 3:  return 1
            if s == -3: return -1
        return 0
    def clone(self):
        g = TicTacToe()
        g.board = self.board.copy(); g.turn = self.turn; g.winner = self.winner
        return g
    def step(self, action):
        assert self.board[action] == 0
        self.board[action] = self.turn
        res = TicTacToe.check_winner(self.board)
        if res or all(b != 0 for b in self.board):
            self.winner = res
        self.turn *= -1
        return self
    def tensor(self):
        x = torch.zeros(3, 3, 3, device=Device)
        for idx, b in enumerate(self.board):
            r, c = divmod(idx, 3)
            if b == 1:
                x[0, r, c] = 1
            elif b == -1:
                x[1, r, c] = 1
        if self.turn == 1:
            x[2] = 1
        return x
# ---------------------------------------------------------------------
# 2.  Tiny Policy-Value Network ---------------------------------------
class PVNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3), nn.ReLU(), nn.Flatten()
        )
        self.fc_p = nn.Linear(16, 9)
        self.fc_v = nn.Linear(16, 1)
    def forward(self, x):
        x = self.conv(x)
        return self.fc_p(x), torch.tanh(self.fc_v(x))
# ---------------------------------------------------------------------
# 3.  MCTS for individual agents --------------------------------------
class Node:
    def __init__(self, P: float):
        self.P = P; self.N = 0; self.W = 0.0; self.child: Dict[int, "Node"] = {}
    def Q(self):
        return 0.0 if self.N == 0 else self.W / self.N
def mcts_stats(root_game: TicTacToe, net: nn.Module, *, n_sim=40, c_puct=1.5):
    """Run MCTS and return tuple-maps per child: a -> (N, W, P)."""
    root = Node(0.0)
    with torch.no_grad():
        logits, _ = net(root_game.tensor().unsqueeze(0))
    priors = torch.softmax(logits, -1).squeeze().tolist()
    for a in TicTacToe.legal_moves(root_game.board):
        root.child[a] = Node(priors[a])
    for _ in range(n_sim):
        game = root_game.clone(); node = root; path = [node]
        # --- selection ---
        while node.child:
            a, node = max(
                node.child.items(),
                key=lambda kv: kv[1].Q() + c_puct * kv[1].P * math.sqrt(max(1, node.N)) / (1 + kv[1].N)
            )
            game.step(a); path.append(node)
        # --- expansion / eval ---
        winner = TicTacToe.check_winner(game.board)
        if winner or all(b != 0 for b in game.board):
            value = float(winner)
        else:
            with torch.no_grad():
                logits, v = net(game.tensor().unsqueeze(0))
            priors_leaf = torch.softmax(logits, -1).squeeze().tolist()
            node.child = {a: Node(priors_leaf[a]) for a in TicTacToe.legal_moves(game.board)}
            value = v.item()
        # --- back-prop ---
        for n in reversed(path):
            n.N += 1; n.W += value; value = -value
    stats = {a: (n.N, n.W, n.P) for a, n in root.child.items()}
    return stats
# ---------------------------------------------------------------------
# 4.  Ensemble move via aggregated UCB --------------------------------
def ensemble_move(root_game: TicTacToe, nets: List[nn.Module], *, n_sim=40, c_puct=1.5):
    agg: Dict[int, Tuple[float, float, List[float]]] = {}
    total_N = 0
    for net in nets:
        stats = mcts_stats(root_game, net, n_sim=n_sim, c_puct=c_puct)
        for a, (N, W, P) in stats.items():
            if a not in agg:
                agg[a] = [0.0, 0.0, []]   # N_total, W_total, P_list
            agg[a][0] += N
            agg[a][1] += W
            agg[a][2].append(P)
        total_N += sum(N for N, _, _ in stats.values())
    best_score = -float('inf'); best_a = None
    for a, (N, W, P_list) in agg.items():
        P_mean = sum(P_list) / len(P_list)
        Q = 0.0 if N == 0 else W / N
        U = c_puct * P_mean * math.sqrt(max(1, total_N)) / (1 + N)
        score = Q + U
        if score > best_score:
            best_score = score; best_a = a
    return best_a if best_a is not None else random.choice(TicTacToe.legal_moves(root_game.board))
# ---------------------------------------------------------------------
# 5.  Standard training helpers ---------------------------------------
def self_play(net: nn.Module, *, n_sim=40):
    g = TicTacToe(); mem = []
    while True:
        stats = mcts_stats(g.clone(), net, n_sim=n_sim)
        visits = torch.tensor([stats.get(a, (0, 0, 0))[0] for a in range(9)], dtype=torch.float32, device=Device)
        if visits.sum() == 0: visits = torch.ones(9, device=Device)
        π = visits / visits.sum()
        a = torch.multinomial(π, 1).item()
        mem.append((g.tensor(), π, None))
        g.step(a)
        if g.winner is not None or all(b != 0 for b in g.board):
            z = float(g.winner)
            for i in range(len(mem)):
                mem[i] = (mem[i][0], mem[i][1], z); z = -z
            return mem
def train(net: nn.Module, *, n_iters=300, games=20, batch=64, n_sim=40, lr=1e-3):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    replay = collections.deque(maxlen=6000)
    for it in range(1, n_iters + 1):
        for _ in range(games):
            replay.extend(self_play(net, n_sim=n_sim))
        if len(replay) < batch: continue
        s, π, z = zip(*random.sample(replay, batch))
        s = torch.stack(s)
        π = torch.stack(π)
        z = torch.tensor(z, dtype=torch.float32, device=Device).unsqueeze(1)
        logits, v = net(s)
        loss = F.mse_loss(v, z) - (π * F.log_softmax(logits, -1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 50 == 0:
            print(f"Iter {it:3d} | loss {loss.item():.4f} | replay {len(replay)}")
# ---------------------------------------------------------------------
# 6.  Match play utilities --------------------------------------------
def play_game(ag_x: nn.Module | List[nn.Module], ag_o: nn.Module | List[nn.Module], *, n_sim=40):
    """Agents can be a single net or a list (ensemble)."""
    g = TicTacToe()
    while True:
        # X move
        if isinstance(ag_x, list):
            a = ensemble_move(g.clone(), ag_x, n_sim=n_sim)
        else:
            stats = mcts_stats(g.clone(), ag_x, n_sim=n_sim)
            a = max(stats.items(), key=lambda kv: kv[1][0])[0]  # most visits
        g.step(a)
        if g.winner is not None or all(b != 0 for b in g.board):
            return g.winner
        # O move
        if isinstance(ag_o, list):
            a = ensemble_move(g.clone(), ag_o, n_sim=n_sim)
        else:
            stats = mcts_stats(g.clone(), ag_o, n_sim=n_sim)
            a = max(stats.items(), key=lambda kv: kv[1][0])[0]
        g.step(a)
        if g.winner is not None or all(b != 0 for b in g.board):
            return g.winner
# ---------------------------------------------------------------------
# 7.  Multi-agent training & evaluation -------------------------------
SCORE = {1: 1.0, 0: 0.5, -1: 0.0}
def train_agents(n_agents=5, *, train_params):
    os.makedirs("models", exist_ok=True)
    agents = []
    for i in range(n_agents):
        print(f"\n=== Training agent {i} (seed {i}) ===")
        torch.manual_seed(i)
        random.seed(i)
        net = PVNet().to(Device)
        train(net, **train_params)
        agents.append(net)
        torch.save(net.state_dict(), f"models/agent_{i}.pt")
    return agents

def evaluate(ensemble: List[nn.Module], agents: List[nn.Module], *, n_games=8, n_sim=40):
    results = []
    for idx, ag in enumerate(agents):
        w = d = l = 0
        for g in range(n_games):
            if g % 2 == 0:
                res = play_game(ensemble, ag, n_sim=n_sim)
                score = SCORE[res]
            else:
                res = play_game(ag, ensemble, n_sim=n_sim)
                score = 1 - SCORE[res]
            if score == 1: w += 1
            elif score == 0.5: d += 1
            else: l += 1
        results.append((idx, w, d, l))
    return results
# ---------------------------------------------------------------------
# 8.  Main -------------------------------------------------------------
import time
import matplotlib.pyplot as plt

def timed_play_game(ag_x, ag_o, agent_idx, time_log, n_sim=40):
    """Like play_game but also records decision time for the given agent."""
    g = TicTacToe()
    while True:
        # X move
        if isinstance(ag_x, list):
            start = time.time()
            a = ensemble_move(g.clone(), ag_x, n_sim=n_sim)
            end = time.time()
        else:
            start = time.time()
            stats = mcts_stats(g.clone(), ag_x, n_sim=n_sim)
            a = max(stats.items(), key=lambda kv: kv[1][0])[0]
            end = time.time()
            time_log[agent_idx].append(end - start)
        g.step(a)
        if g.winner is not None or all(b != 0 for b in g.board):
            return g.winner

        # O move
        if isinstance(ag_o, list):
            start = time.time()
            a = ensemble_move(g.clone(), ag_o, n_sim=n_sim)
            end = time.time()
        else:
            start = time.time()
            stats = mcts_stats(g.clone(), ag_o, n_sim=n_sim)
            a = max(stats.items(), key=lambda kv: kv[1][0])[0]
            end = time.time()
            time_log[agent_idx].append(end - start)
        g.step(a)
        if g.winner is not None or all(b != 0 for b in g.board):
            return g.winner

def time_agents_vs_ensemble(agents: List[nn.Module], n_games=6, n_sim=40):
    time_by_agent = {i: [] for i in range(len(agents))}
    for idx, ag in enumerate(agents):
        for g in range(n_games):
            if g % 2 == 0:
                timed_play_game(agents, ag, idx, time_by_agent, n_sim=n_sim)
            else:
                timed_play_game(ag, agents, idx, time_by_agent, n_sim=n_sim)
    return time_by_agent

def plot_agent_times(time_by_agent: dict):
    agent_ids = sorted(time_by_agent.keys())
    avg_times = [sum(times) / len(times) if times else 0 for times in time_by_agent.values()]

    plt.figure(figsize=(8, 5))
    plt.bar(agent_ids, avg_times)
    plt.title("Average Move Time per Agent")
    plt.xlabel("Agent ID")
    plt.ylabel("Avg Move Time (seconds)")
    plt.xticks(agent_ids)
    plt.grid(True, axis='y')
    plt.tight_layout()
    plt.show()

# -------------------- FINAL MAIN BLOCK ----------------------------
if __name__ == "__main__":
    N_AGENTS = 5
    TRAIN_PARAMS = dict(n_iters=200, games=15, batch=64, n_sim=30, lr=1e-3)
    TOURN_GAMES = 6
    SEARCH_BUDGET = 30

    print("\n### Phase 1: Training individual agents with different seeds ###")
    agents = train_agents(N_AGENTS, train_params=TRAIN_PARAMS)

    print("\n### Phase 2: Timing agents during play vs ensemble ###")
    time_data = time_agents_vs_ensemble(agents, n_games=TOURN_GAMES, n_sim=SEARCH_BUDGET)

    print("\n### Phase 3: Plotting average move time per agent ###")
    plot_agent_times(time_data)