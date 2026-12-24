"""MAPPO-Lagrangian for the asynchronous macro-action CEPS env (CPU-friendly).

Pieces (proposal Sec. 5, "constrained Dec-POMDP, MAPPO-Lagrangian, CTDE"):
  actor   shared MLP pi(a | o_i), invalid actions masked to -inf
  critic  centralised MLP on [global state, o_i] with three heads:
          V_r (reward), V_bat (forced returns), V_cmp (L1 seconds)
  GAE     semi-MDP: delta_k = R_k + gamma^tau_k V(s_{k+1}) - V(s_k),
                    A_k = delta_k + gamma^tau_k * lam * A_{k+1}, per agent sequence
  PPO     clipped surrogate on A = (A_r - l_bat A_bat - l_cmp A_cmp) / (1 + l_bat + l_cmp)
  dual    PID Lagrangian (Stooke, Achiam & Abbeel, ICML 2020), per constraint j:
              e = J_j - d_j on an EMA of J_j;  I <- clip(I + Ki e, 0, l_max);
              l_j = clip(Kp e + I + Kd max(0, dJ_ema), 0, l_max)
          Ki alone is plain dual ascent (trials 1-3: oscillated); Kp damps it. With
          J_bat = forced returns per UAV per episode (d = bat_budget / UAVs) and
          J_cmp = L1 duty per UAV (d = cmp_budget)
Episodes end at the 600 s time limit (truncation), so the last value is bootstrapped.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field, fields

import numpy as np
import torch
import torch.nn as nn

from cover.advice import SSPAdvisor, augment
from cover.parallel import EpisodePool
from envs.ceps.config import CEPSConfig
from envs.ceps.env import CEPSEnv


@dataclass
class TrainConfig:
    iterations: int = 150
    episodes_per_iter: int = 8
    hidden: int = 256
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    gae_lambda: float = 0.95
    clip: float = 0.2
    ppo_epochs: int = 5
    minibatch: int = 512
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    reward_scale: float = 0.1          # per-decision rewards are ~ -3 .. -25
    cost_scale: float = 0.1
    eta_bat: float = 1.0               # Ki (integral gain = old dual step size)
    eta_cmp: float = 1.0               # was 5.0: lambda_cmp oscillated with ~300-episode period (trial 2)
    kp_bat: float = 5.0                # proportional gains (0 = plain dual ascent)
    kp_cmp: float = 10.0
    kd_bat: float = 0.0
    kd_cmp: float = 0.0
    cost_ema: float = 0.7              # smoothing of the per-iteration cost estimates
    lambda_max: float = 10.0
    constraints: str = "bat,cmp"       # which multipliers are learned; others stay 0 (ablations)
    advice: bool = False               # hybrid A: SSP's recommended action as an extra actor input
    kickstart_coef: float = 0.0        # hybrid B: initial weight of -log pi(a_SSP | o)
    kickstart_frac: float = 0.5        # ... fading linearly to 0 over this share of iterations
    seed: int = 0
    train_seed_offset: int = 1_000_000 # env seeds 1,000,000.. for training; evaluation uses 1000+ (held out)
    log_every: int = 1
    workers: int = 0                   # processes collecting episodes; 0 = in this process
    device: str = "cpu"                # where the PPO update runs; "cuda" needs workers > 0


def mlp(n_in: int, n_out: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, n_out))


class Actor(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int):
        super().__init__()
        self.net = mlp(obs_dim, n_actions, hidden)

    def dist(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.distributions.Categorical:
        logits = self.net(obs).masked_fill(~mask, -1e9)
        return torch.distributions.Categorical(logits=logits)


class Critic(nn.Module):
    """Centralised: [global state, own obs] -> (V_r, V_bat, V_cmp)."""
    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.net = mlp(in_dim, 3, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class Buffer:
    obs: list = field(default_factory=list)
    crit: list = field(default_factory=list)
    mask: list = field(default_factory=list)
    act: list = field(default_factory=list)
    logp: list = field(default_factory=list)
    teacher: list = field(default_factory=list)   # SSP's action at this decision
    adv: list = field(default_factory=list)       # (3,) per transition: r, bat, cmp
    ret: list = field(default_factory=list)       # (3,)

    def stacked(self) -> dict[str, np.ndarray]:
        return {f.name: np.asarray(getattr(self, f.name)) for f in fields(self)}

    def extend(self, arrays: dict[str, np.ndarray]) -> None:
        for name, a in arrays.items():
            getattr(self, name).extend(a)


class MAPPOLagrangian:
    def __init__(self, cfg: CEPSConfig | None = None, tc: TrainConfig | None = None):
        self.cfg, self.tc = cfg or CEPSConfig(), tc or TrainConfig()
        if self.tc.device != "cpu" and self.tc.workers == 0:
            raise ValueError("device != cpu needs workers > 0 (episodes are collected on the CPU)")
        torch.manual_seed(self.tc.seed)
        self.rng = np.random.default_rng(self.tc.seed)
        self.env = CEPSEnv(self.cfg)
        e = self.env
        self.advisor = SSPAdvisor() if (self.tc.advice or self.tc.kickstart_coef > 0) else None
        self.in_dim = e.obs_dim + (e.n_actions if self.tc.advice else 0)
        self.actor = Actor(self.in_dim, e.n_actions, self.tc.hidden).to(self.tc.device)
        self.critic = Critic(e.state_dim + self.in_dim, self.tc.hidden).to(self.tc.device)
        self.iteration = 0
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=self.tc.lr_actor)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=self.tc.lr_critic)
        self.lam = np.zeros(2)                    # [bat, cmp]
        self._integral = np.zeros(2)
        self._j_ema: np.ndarray | None = None
        self.episodes_done = 0
        self.pool = EpisodePool(self.cfg, self.tc) if self.tc.workers > 0 else None

    # --- rollout -------------------------------------------------------------------
    @torch.no_grad()
    def collect_episode(self, seed: int, buf: Buffer) -> dict:
        env, tc, cfg = self.env, self.tc, self.cfg
        # own action-sampling stream per episode: same episode in any process, in any order
        gen = torch.Generator().manual_seed(
            int(np.random.SeedSequence([tc.seed, seed]).generate_state(1, np.uint64)[0] >> np.uint64(1)))
        obs, info = env.reset(seed)
        if self.advisor:
            self.advisor.reset(env)
        n = env.n_agents
        traj = [[] for _ in range(n)]             # per agent: list of transition dicts
        pending: list[dict | None] = [None] * n
        done = False
        teacher = np.zeros(n, dtype=int)
        if self.advisor:
            teacher = self.advisor.actions(env, info)
            if tc.advice:
                obs = augment(obs, self.advisor.onehot(env, teacher))
        while not done:
            acts = np.zeros(n, dtype=int)
            ready = np.flatnonzero(info["ready"])
            o = torch.as_tensor(obs[ready])
            m = torch.as_tensor(info["mask"][ready])
            d = self.actor.dist(o, m)
            a = torch.multinomial(d.probs, 1, generator=gen).squeeze(1)
            lp = d.log_prob(a)
            state = info["state"]
            for k, i in enumerate(ready):
                acts[i] = int(a[k])
                pending[i] = {"obs": obs[i], "crit": np.concatenate([state, obs[i]]),
                              "mask": info["mask"][i], "act": int(a[k]), "logp": float(lp[k]),
                              "teacher": int(teacher[i])}
            obs, r, c, tau, done, info = env.step(acts)
            if self.advisor and not done:
                teacher = self.advisor.actions(env, info)
            if tc.advice:
                obs = augment(obs, self.advisor.onehot(env, teacher))
            for i in np.flatnonzero(info["ready"]):
                if pending[i] is None:
                    continue
                t = pending[i]
                t["R"] = np.array([r[i] * tc.reward_scale, c[i, 0] * tc.cost_scale, c[i, 1] * tc.cost_scale])
                t["disc"] = cfg.gamma ** tau[i]
                t["next_crit"] = np.concatenate([info["state"], obs[i]])
                t["last"] = done
                traj[i].append(t)
                pending[i] = None
        self._gae(traj, buf)
        s = env.summary()
        return s

    @torch.no_grad()
    def _gae(self, traj: list[list[dict]], buf: Buffer) -> None:
        lam = self.tc.gae_lambda
        for seq in traj:
            if not seq:
                continue
            v = self.critic(torch.as_tensor(np.stack([t["crit"] for t in seq]))).numpy()
            v_next = self.critic(torch.as_tensor(np.stack([t["next_crit"] for t in seq]))).numpy()
            adv = np.zeros((len(seq), 3))
            running = np.zeros(3)
            for k in range(len(seq) - 1, -1, -1):
                t = seq[k]
                nxt = v_next[k]                    # time-limit truncation: always bootstrap
                delta = t["R"] + t["disc"] * nxt - v[k]
                running = delta + (0.0 if t["last"] else t["disc"] * lam) * running
                adv[k] = running
            for k, t in enumerate(seq):
                buf.obs.append(t["obs"]); buf.crit.append(t["crit"]); buf.mask.append(t["mask"])
                buf.act.append(t["act"]); buf.logp.append(t["logp"]); buf.teacher.append(t["teacher"])
                buf.adv.append(adv[k]); buf.ret.append(adv[k] + v[k])

    # --- update --------------------------------------------------------------------
    def update(self, buf: Buffer) -> dict:
        tc = self.tc
        obs = torch.as_tensor(np.stack(buf.obs))
        crit = torch.as_tensor(np.stack(buf.crit))
        mask = torch.as_tensor(np.stack(buf.mask))
        act = torch.as_tensor(buf.act)
        old_lp = torch.as_tensor(buf.logp, dtype=torch.float32)
        teacher = torch.as_tensor(buf.teacher)
        frac = self.iteration / max(1.0, tc.kickstart_frac * tc.iterations)
        beta = tc.kickstart_coef * max(0.0, 1.0 - frac)
        adv3 = torch.as_tensor(np.stack(buf.adv), dtype=torch.float32)
        ret3 = torch.as_tensor(np.stack(buf.ret), dtype=torch.float32)
        obs, crit, mask, act, old_lp, teacher, adv3, ret3 = (
            x.to(tc.device) for x in (obs, crit, mask, act, old_lp, teacher, adv3, ret3))
        lb, lc = self.lam
        adv = (adv3[:, 0] - lb * adv3[:, 1] - lc * adv3[:, 2]) / (1.0 + lb + lc)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(act)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "kickstart": 0.0}
        steps = 0
        for _ in range(tc.ppo_epochs):
            for idx in torch.randperm(n).to(tc.device).split(tc.minibatch):
                d = self.actor.dist(obs[idx], mask[idx])
                lp = d.log_prob(act[idx])
                ratio = torch.exp(lp - old_lp[idx])
                pl = -torch.min(ratio * adv[idx], ratio.clamp(1 - tc.clip, 1 + tc.clip) * adv[idx]).mean()
                ent = d.entropy().mean()
                ks = -d.log_prob(teacher[idx]).mean() if beta > 0 else torch.zeros((), device=tc.device)
                self.opt_a.zero_grad()
                (pl - tc.entropy_coef * ent + beta * ks).backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), tc.max_grad_norm)
                self.opt_a.step()
                vl = ((self.critic(crit[idx]) - ret3[idx]) ** 2).mean()
                self.opt_c.zero_grad()
                vl.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), tc.max_grad_norm)
                self.opt_c.step()
                stats["policy_loss"] += pl.item(); stats["value_loss"] += vl.item()
                stats["entropy"] += ent.item(); stats["approx_kl"] += (old_lp[idx] - lp).mean().item()
                stats["kickstart"] += ks.item()
                steps += 1
        agree = float((teacher == act).float().mean())         # share of sampled actions = SSP's
        return {k: v / steps for k, v in stats.items()} | {"transitions": n, "beta_kick": beta, "ssp_agree": agree}

    def dual_update(self, summaries: list[dict]) -> None:
        tc, cfg = self.tc, self.cfg
        j = np.array([np.mean([s["forced_returns"] for s in summaries]) / self.env.n_agents,
                      np.mean([s["l1_duty"] for s in summaries])])
        prev = self._j_ema
        self._j_ema = j if prev is None else tc.cost_ema * prev + (1 - tc.cost_ema) * j
        err = self._j_ema - np.array([cfg.bat_budget / self.env.n_agents, cfg.cmp_budget])
        d = np.zeros(2) if prev is None else np.maximum(0.0, self._j_ema - prev)
        ki, kp, kd = (np.array([tc.eta_bat, tc.eta_cmp]), np.array([tc.kp_bat, tc.kp_cmp]),
                      np.array([tc.kd_bat, tc.kd_cmp]))
        self._integral = np.clip(self._integral + ki * err, 0.0, tc.lambda_max)   # capped: no wind-up
        lam = np.clip(kp * err + self._integral + kd * d, 0.0, tc.lambda_max)
        active = tc.constraints.split(",")
        for k, name in enumerate(("bat", "cmp")):
            if name in active:
                self.lam[k] = lam[k]

    # --- loop ----------------------------------------------------------------------
    def train_iteration(self, it: int) -> dict:
        buf = Buffer()
        first = self.tc.train_seed_offset + it * self.tc.episodes_per_iter
        seeds = range(first, first + self.tc.episodes_per_iter)
        t0 = time.perf_counter()
        if self.pool:
            summaries = self.pool.collect(self.actor, self.critic, seeds, buf)
        else:
            threads = torch.get_num_threads()
            torch.set_num_threads(1)               # as in the workers; also faster for tiny batches
            try:
                summaries = [self.collect_episode(s, buf) for s in seeds]
            finally:
                torch.set_num_threads(threads)
        self.episodes_done += len(summaries)
        t1 = time.perf_counter()
        self.iteration = it
        stats = self.update(buf)
        self.dual_update(summaries)
        t2 = time.perf_counter()
        mean = lambda k: float(np.mean([s[k] for s in summaries if s[k] is not None])) \
            if any(s[k] is not None for s in summaries) else float("nan")
        return stats | {
            "iter": it, "episodes": self.episodes_done,
            "return": mean("episode_return"), "l1_duty": mean("l1_duty"),
            "forced_returns": mean("forced_returns"), "confirmed_rate": float(np.mean(
                [s["confirmed"] / s["events"] if s["events"] else 0.0 for s in summaries])),
            "confirm_latency_s": mean("mean_time_to_confirm_s"),
            "crit_verified_aoi_s": mean("critical_verified_aoi_s"),
            "lambda_bat": float(self.lam[0]), "lambda_cmp": float(self.lam[1]),
            "collect_s": round(t1 - t0, 3), "update_s": round(t2 - t1, 3),
        }

    def close(self) -> None:
        if self.pool:
            self.pool.close()

    def checkpoint(self, path: str, next_iteration: int) -> None:
        """Everything training depends on, so that a resumed run equals an uninterrupted one.
        Written to a temporary file first: a crash while saving keeps the previous checkpoint."""
        torch.save({"next_iteration": next_iteration, "episodes": self.episodes_done,
                    "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "opt_a": self.opt_a.state_dict(), "opt_c": self.opt_c.state_dict(),
                    "lam": self.lam, "integral": self._integral, "j_ema": self._j_ema,
                    "torch_rng": torch.get_rng_state()}, path + ".tmp")
        os.replace(path + ".tmp", path)

    def restore(self, path: str) -> int:
        """Load a checkpoint; returns the iteration to continue with."""
        ck = torch.load(path, map_location="cpu", weights_only=False)
        for name in ("actor", "critic", "opt_a", "opt_c"):
            getattr(self, name).load_state_dict(ck[name])
        self.lam, self._integral, self._j_ema = ck["lam"], ck["integral"], ck["j_ema"]
        self.episodes_done = ck["episodes"]
        torch.set_rng_state(ck["torch_rng"])
        return ck["next_iteration"]

    def save(self, path: str) -> None:
        cpu = lambda net: {k: v.cpu() for k, v in net.state_dict().items()}
        torch.save({"actor": cpu(self.actor), "critic": cpu(self.critic),
                    "lambda": self.lam, "episodes": self.episodes_done,
                    "obs_dim": self.in_dim, "n_actions": self.env.n_actions,
                    "hidden": self.tc.hidden, "advice": self.tc.advice}, path)
