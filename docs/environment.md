# Environment specification

This document defines the decision problem that `TTAEnvironment`
(`src/HDRSEnv/manufacturing_env.py`) exposes to a learning agent such as
`PPOAgent`: decision epochs, observation, actions, reward and termination.
All formulas describe the implementation; where a scenario key changes the
behaviour, the key is named.

## Notation

| Symbol | Meaning | Source |
|---|---|---|
| $Q$ | number of processing stages $k = 1, \dots, Q$ | plant file `Q` |
| $N$ | number of components per product, $j = 1, \dots, N$ | plant file `N` |
| $P$ | set of product types $p$ | plant file `product_configs` |
| $M_k$ | machines at stage $k$; $\bar M = \max_k \lvert M_k \rvert$ | plant file `machines_per_stage` |
| $\mathcal{A} \subseteq \lbrace 1,\dots,Q\rbrace$ | agent-controlled stages, $S = \lvert\mathcal{A}\rvert$, ordered $k_1 < \dots < k_S$ | `scheduling_stages` (default: all) |
| $W$ | action window (visible jobs per controlled stage) | `action_window` |
| $T$ | episode length in minutes | `MAX_TIME` |
| $J$ | maximum number of jobs per episode | `max_jobs` |
| $\Delta$ | length of one step | `TIME_STEP` (default 1) |
| $\sigma_k(q, p)$ | setup time at stage $k$ when a machine switches from type $q$ to type $p$ | plant file `setup_time[q][p][k]` |
| $\ell_m$ | product type of the last job completed on machine $m$ (undefined at cold start) | |

For a job $i$ of type $p_i$, $r_{ij} \in \lbrace 0,1\rbrace$ states whether component
$j$ is reused (drawn as $\mathrm{Bernoulli}(0.75^{ p_i+1})$); $\hat r_{ij}$ is
the inspected value, which differs from $r_{ij}$ with probability
`inspection_error` (default 0, then $\hat r = r$).

## Plant dynamics in brief

An arriving product (Poisson process, rate `arrival_rate`, at most `max_jobs`
per episode) has a quality score
$z_i \sim \mathcal{N}(\mu_z, \sigma_z)$. If $z_i > \mu_z + 2\sigma_z$ it
bypasses the plant and counts as finished; if $z_i < \mu_z - 2\sigma_z$ it is
scrapped (all components new, $r_{ij}=0$) and enters stage 1 directly;
otherwise it is disassembled first. All jobs then pass stages $1, \dots, Q$ in
order and a final inspection. A completed operation is repeated (rework) with
probability `rework_prob` $\cdot \frac{1}{N}\sum_j r_{ij}$; each job is reworked
at most `max_rework` times in total, over all stages. Machines fail (exponential or Weibull time to failure) and
and are repaired after a normally distributed time; a job on a failed machine is
paused.

**Randomness and seeding.** All attributes of a job, including its
processing-time noise and rework outcomes, are drawn when it arrives, and
machine failures come from separate per-machine generators. For a given seed all
schedulers therefore face the same jobs and failures (common random numbers).
`reset(seed=s)` reseeds everything; `reset()` continues the random streams. The
`seed` argument of the constructor, or else the config key `seed`, sets the
initial seed. `PPOAgent` also passes the config key to RLlib, which gives every
rollout worker its own seed; PPO training itself is not bit-reproducible.

**Processing time.** The expected processing time of job $i$ at stage $k$
without setup is

$$
\bar p_k(i) = \sum_{j=1}^{N} \Big[(1 - r_{ij}) a^{\mathrm{new}}_{p_i,k,j}
  + r_{ij} f_{jk} a^{\mathrm{rec}}_{p_i,k,j}\Big],
\qquad f_{jk} = \exp\big(-\tfrac{1}{Q} + e^{-j(k-1)}\big),
$$

with $a^{\mathrm{new}}$ and $a^{\mathrm{rec}}$ from `proc_time_new` and
`proc_time_recycled` (rows: stages, columns: components). $\hat p_k(i)$
denotes the same expression with $\hat r_{ij}$ instead of $r_{ij}$, i.e. what
a scheduler can know. When job $i$ starts on machine $m$, its realised time is

$$
\tilde p_k(i) \sim \mathrm{LogNormal}\big(\text{mean } \bar p_k(i),\ \text{CV } c\big),
\qquad \text{duration} = \tilde p_k(i) + \sigma_k(\ell_m, p_i),
$$

with $c$ = `proc_time_cv` (deterministic for $c = 0$); the noise factor
$\tilde p_k(i) / \bar p_k(i)$ of every operation, repetitions included, is drawn at
arrival. At cold start
$\ell_m := p_i$, so only the same-type setup applies.

**Estimates used in observations and rankings.** All of them use the inspected
condition and the same-type setup:

$$
e_k(i) = \hat p_k(i) + \sigma_k(p_i, p_i), \qquad
R_k(i) = \sum_{l=k}^{Q} e_l(i) \quad \text{(remaining time through the plant)}.
$$

**Queues and window.** Each stage keeps a FIFO queue (a job is appended when
it reaches the stage or needs rework). The window $\mathcal{W}_k(t)$ is the
list of the first $\min(W, \text{queue length})$ jobs; position $w = 0$ is the
job that has waited longest at that stage.

**Normalised rank.** For values $x_0, \dots, x_{n-1}$ over the window,
$\rho(x_w)$ is the position of $x_w$ in ascending order (stable sort, ties
broken by window position) divided by $n - 1$; $\rho = 0$ if $n = 1$. Thus
$\rho \in [0,1]$, and $\rho = 0$ marks the smallest value.

## Decision epochs and step order

The environment is a discrete-time simulation with step length $\Delta$
(one minute in all included scenarios). Every call of `step(a)`:

1. advances the clock $t \leftarrow t + \Delta$ and generates arrivals,
2. triggers failures and advances repairs,
3. advances disassembly, all stage machines and the inspection, and moves
   finished jobs to the next queue,
4. assigns jobs at the stages not in $\mathcal{A}$ by FIFO (oldest job to the
   first free machine, repeated while both exist),
5. executes the agent's action $a$ at the stages in $\mathcal{A}$,
6. computes the reward and the next observation.

The agent therefore makes **at most one assignment per step**. If two machines
are free, filling both takes two consecutive steps.

## Action space

$$
\mathcal{U} = \lbrace 0, 1, \dots, SW\rbrace, \qquad
a = (s-1) W + w  \mapsto \text{assign job } \mathcal{W}_{k_s}[w] \text{ at stage } k_s,
\qquad a = SW  \mapsto \text{NOOP},
$$

for $s = 1, \dots, S$ and $w = 0, \dots, W-1$ (`Discrete(S*W + 1)`).

**Machine choice.** The agent chooses only the job. The environment puts it on
the available machine $m \in M_k$ with the smallest expected total time
$\hat p_k(i) + \sigma_k(\ell_m, p_i)$, i.e. the smallest setup (ties go to the
first machine). The processing-time noise is drawn only afterwards, for the
chosen machine.

**Action mask.** Assignment action $(s, w)$ is valid iff stage $k_s$ has at
least one machine that is neither busy nor failed and
$w < \lvert\mathcal{W}_{k_s}\rvert$. NOOP is valid **only if no assignment
action is valid**, so the agent cannot idle while work is possible. An invalid
action passed to `step` is executed as NOOP. The mask is returned in the
observation (`action_mask`) and in `info["action_mask"]`.

## Observation space

The observation is a `gymnasium.spaces.Dict`. All arrays are `float32` in
$[0, 1]$ and cover only the controlled stages: row $s$ belongs to stage $k_s$.
Empty window slots and missing machines (stages with fewer than $\bar M$
machines) are zero.

| Key | Shape | Content | Included |
|---|---|---|---|
| `action_mask` | $(SW + 1)$ | 1 for valid actions | always |
| `queue` | $(S, W, F)$ | per-job features, see below | always |
| `machine_rem_time` | $(S, \bar M)$ | $\min(\text{remaining time of the current operation} / T, 1)$; 0 if idle | always |
| `machine_last_product` | $(S, \bar M, \lvert P\rvert)$ | one-hot of $\ell_m$; zero at cold start | `machine_last_product` |
| `machine_is_failed` | $(S, \bar M)$ | 1 if machine is under repair | `machine_is_failed` |
| `machine_age` | $(S, \bar M)$ | $\min(\text{time since last repair} / T, 1)$ | `machine_age` |
| `global` | $(4)$ | $\big[ t/T,\ \min(n_{\mathrm{sys}}/J, 1),\ n_{\mathrm{fin}}/J,\ n_{\mathrm{fail}}/\sum_k \lvert M_k\rvert \big]$ | `global` |
| `queue_composition` | $(S, \lvert P\rvert)$ | share of each type in the **whole** queue (not only the window) | `queue_composition` |

$n_{\mathrm{sys}}$ is the number of arrived but unfinished jobs, $n_{\mathrm{fin}}$
the number of finished jobs, $n_{\mathrm{fail}}$ the number of failed stage machines.

**Queue features** of job $i = \mathcal{W}_{k}[w]$ at stage $k$, in this fixed
order (only the selected ones are present; `product_id` contributes $\lvert P\rvert$
columns, all others one):

| Feature | Value |
|---|---|
| `product_id` | one-hot of $p_i$ |
| `recycle_prob` | $\frac{1}{N}\sum_j \hat r_{ij}$ (share of reused components, as inspected) |
| `wait_time` | $\min\big((t - t^{\mathrm{arr}}_i)/T, 1\big)$, time since arrival at the plant |
| `est_proc_time` | $\min\big(e_k(i)/T, 1\big)$ |
| `proc_time_rank` | $\rho\big(e_k(i)\big)$ over the window (SPT order) |
| `remaining_pipeline_time` | $\min\big(\sum_{l=k+1}^{Q} e_l(i)/T, 1\big)$, downstream stages only |
| `remaining_pipeline_rank` | $\rho\big(R_k(i)\big)$ over the window (SRPT order) |
| `same_type` | 1 if an available machine at stage $k$ has $\ell_m = p_i$, else 0 |

The rank features ignore cross-type setups. They therefore differ from the
setup-adjusted rank used by the reward (below), which is not part of the
observation.

**Default selection** (`_DEFAULT_OBS_FEATURES`, used by all included
scenarios): `product_id`, `recycle_prob`, `wait_time`, `est_proc_time`,
`remaining_pipeline_time`, `remaining_pipeline_rank`, `same_type`,
`machine_last_product`, `machine_is_failed`, `machine_age`, `global`.
Set `obs_features` in the scenario file to choose another subset.

## Reward

The reward of step $n$ is

$$
r_n = \alpha \Delta F_n
  + \eta B_n
  + \omega \big(1 - \rho^{\mathrm{wait}}_n\big) \mathbb{1}[\text{assignment}]
  + \lambda \big(\gamma_\Phi \Phi(s_{n+1}) - \Phi(s_n)\big)
  - \kappa \frac{\sigma_k(\ell_m, p_i) - \sigma_k(p_i, p_i)}{T} \mathbb{1}[\text{assignment}],
$$

| Symbol | Key | Default |
|---|---|---|
| $\alpha$ | `alpha` | required |
| $\eta$ | `stage_reward` | 0 |
| $\omega$ | `wait_coef` | 0 |
| $\lambda$ | `shaping_coef` | 0 |
| $\gamma_\Phi$ | `gamma_pbrs` | 0.999 |
| $\kappa$ | `setup_coef` | 0 |

A term with weight 0 is off. $\Delta F_n$ is the number of jobs finished in
step $n$ (including high-quality bypasses at arrival). In the changeover term,
$m$ is the machine chosen for job $i$ at stage $k$ in this step.

**Stage term $B_n$.**

- `stage_reward_rank_weighted = false`: flat reward,
  $B_n$ = number of operations completed at controlled stages in step $n$.
- `stage_reward_rank_weighted = true`: rank reward for the job $i$ assigned in
  step $n$, $B_n = 1 - \rho\big(x(i)\big)$, with the rank taken over the window
  of its stage just before the assignment. The highest-ranked job earns
  $\eta$, the lowest 0, and a NOOP earns nothing. With
  `stage_reward_deferred = true` the value $1 - \rho$ is stored and paid when
  the job completes the stage instead.

The ranking criterion $x(i)$ for job $i$ at stage $k$ is

| Keys | $x(i)$ |
|---|---|
| `stage_reward_setup_adjusted = false` | $R_k(i)$ |
| `stage_reward_setup_adjusted = true` | $E_k(i) = \min_{m \in M_k^{\mathrm{free}}} \sigma_k(\ell_m, p_i) + \hat p_k(i) + \sum_{l=k+1}^{Q} e_l(i)$ |
| additionally `stage_reward_sequence_horizon = H > 1` | $\sum_{h=1}^{H'} E^{(h)}$, the summed $E$ of a greedy continuation of $H' = \min(H, n)$ assignments that starts with $i$ |

$M_k^{\mathrm{free}}$ are the available machines at stage $k$; if there are
none, the same-type setup is used. In the sequence variant, the $h$-th step
picks the remaining window job with the smallest $E$ against the simulated
last types $\ell_m$, which are updated after each simulated assignment.
$H = 1$ gives the single-step rank. Like all rankings, $E_k$ uses the
inspected condition, so the reward contains no information the agent cannot
observe.

**Aging term.** $\rho^{\mathrm{wait}}$ is the rank of the assigned job by
*descending* waiting time at its current stage (time since it entered the
queue), so the longest-waiting job in the window gets the full $\omega$. It is
paid only for an actual assignment.

**Potential-based shaping** [Ng et al., 1999]. With $\mathcal{B}$ the set of
jobs currently on stage machines, $m(i)$ the machine of job $i$ and $k(i)$ its
stage,

$$
\Phi(s) = -\frac{1}{T} \sum_{i \in \mathcal{B}} \Big[\text{remaining time on } m(i) + \sum_{l=k(i)+1}^{Q} e_l(i)\Big].
$$

$s_n$ is the state observed by the agent before step $n$, i.e. at the end of
step $n-1$, so the term also covers the work done by the machines during the
step. Queued jobs do not count, so $\Phi = 0$ for an idle plant. If
$\gamma_\Phi$ equals the agent's discount factor (0.99 in `demo/train_ppo.py`),
the discounted shaping terms telescope. The invariance of the optimal policy is
nevertheless only approximate: it requires $\Phi = 0$ at the end of the episode,
but jobs can still be on machines at $t = T$. This mainly affects decisions near
the end of an episode. The term is meant as an add-on to $\alpha$ and defines no
objective on its own.

**Settings in the included scenarios.**

| Scenarios | Reward |
|---|---|
| all except `smartphone_seqreward` | $\eta = 5$, rank-weighted, setup-adjusted, paid at assignment; all other terms 0 |
| `smartphone_seqreward` | as above with $H = 3$ |

## Termination

An episode ends (`terminated = True`) when $t \ge T$ or when all $J$ jobs are
finished. `truncated` is always `False`.

## How PPOAgent uses this interface

`PPOAgent` (`src/HDRSEnv/agents/PPOAgent.py`) trains RLlib PPO with the custom model
`ActionMaskLSTMModel`. All observation arrays except `action_mask` are
flattened and concatenated in alphabetical key order, passed through a fully
connected trunk (default two layers of 256 units) and an LSTM (256 units,
sequence length 20 by default), followed by a policy and a value head. The mask is not a
network input: it is applied to the policy logits as
$\text{logit}_a + \max(\log m_a, -10^{10})$, so invalid actions have
probability (practically) zero. The LSTM state is kept across the steps of an
episode and reset with `reset_lstm_state()`. `demo/train_ppo.py` overrides the
agent defaults with a sequence length of 64 (`--max-seq-len`) and a learning
rate of $3 \cdot 10^{-4}$ (`--lr`; agent default $10^{-4}$); its discount factor
is `--gamma-ppo` (default 0.99).
