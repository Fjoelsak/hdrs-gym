from .jobManager import JobManager
from .machineManager import MachineManager

import json
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt

# Canonical ordering of queue-level observation features.
# Subsets are always built in this order, regardless of how obs_features is specified.
# Note: 'product_id' expands to n_products one-hot features in the observation array.
_ALL_QUEUE_FEATURES = (
    'product_id',
    'recycle_prob',
    'wait_time',
    'est_proc_time',              # processing time at current stage, normalised to [0,1]
    'proc_time_rank',             # rank within stage queue by current-stage time (0 = shortest, SPT-order)
    'remaining_pipeline_time',    # estimated time of the downstream stages (current stage excluded), normalised to [0,1]
    'remaining_pipeline_rank',    # rank within stage queue by time of current + downstream stages (0 = shortest, SRPT-order)
    'same_type',                  # 1 if any available machine at this stage already has this job's product type loaded (no cross-type setup), else 0
    # machine_age is a machine-level observation (not queue-level): see _include_machine_age below
)

# Default feature set for RecurrentPPO.
# machine_last_product is a separate Dict key (not a queue feature): it provides the
# product type last processed by each machine, enabling setup-aware scheduling from
# episode start when the LSTM hidden state is uninitialised.
# queue_composition is omitted: the LSTM can learn aggregate queue statistics from
# per-job product_id features in the action window without the redundant summary.
_DEFAULT_OBS_FEATURES = [
    'product_id', 'recycle_prob', 'wait_time', 'est_proc_time', 'remaining_pipeline_rank',
    'remaining_pipeline_time', 'same_type', 'machine_last_product', 'machine_is_failed',
    'machine_age', 'global',
]


class TTAEnvironment(gym.Env):
    """
    Gymnasium environment for a Hybrid Disassembly-Repair System (HDRS).

    Jobs arrive stochastically, are classified by quality, and routed through
    disassembly, configurable processing stages, and inspection. The agent assigns
    jobs to stage machines; disassembly and inspection are handled automatically.

    Observation space
    -----------------
    Controlled by ``config['obs_features']`` (default: ``_DEFAULT_OBS_FEATURES``).
    Queue features are listed in ``_ALL_QUEUE_FEATURES``. The rank features
    (``proc_time_rank``, ``remaining_pipeline_rank``) ignore setup times, unlike the
    setup-adjusted rank reward.

    Dict with three mandatory and up to five optional arrays:
        ``action_mask``        shape (Q × action_window + 1,) — 1 for feasible actions.
        ``queue``              shape (Q, action_window, F) — per-job feature vectors,
                               normalised to [0, 1]; zero-padded for empty slots.
                               F = total features from selected queue features;
                               ``'product_id'`` expands to n_products one-hot columns.
        ``machine_rem_time``   shape (Q, max_machines) — remaining processing time per machine,
                               normalised to [0, 1] by MAX_TIME.
        ``machine_last_product`` shape (Q, max_machines, n_products) — one-hot product type
                               last processed by each machine (zero if no job completed yet).
                               Only present when ``'machine_last_product'`` is in ``obs_features``.
        ``machine_is_failed``  shape (Q, max_machines) — 1 if the machine is down.
                               Only present when ``'machine_is_failed'`` is in ``obs_features``.
        ``machine_age``        shape (Q, max_machines) — normalised time since last repair.
                               Only present when ``'machine_age'`` is in ``obs_features``.
        ``global``           shape (4,) — [time/MAX_TIME, jobs_in_system/max_jobs,
                               finished_jobs/max_jobs, failed_machines/total_stage_machines].
                               Only present when ``'global'`` is in ``obs_features``.
        ``queue_composition``  shape (Q, n_products) — fraction of each product type in
                               the full queue of each agent-controlled stage. Only present
                               when ``'queue_composition'`` is in ``obs_features``.

    Action space
    ------------
    Discrete(Q × action_window + 1)
    The agent selects a (stage, job_index) pair; the environment automatically
    assigns the job to the available machine with the lowest setup cost at that
    stage. Last action is always NOOP. Updated in ``reset()``.

    Reward
    ------
    The per-step reward is the sum of the following terms; each is off when its
    weight is 0. See the "Reward configuration" section of the README for a
    table of all keys.

    alpha        * newly_finished_jobs
    + stage_reward * stage_completions_at_agent_stages   (flat stage reward)
      OR
    + stage_reward * (1 - rank_norm)                     (rank reward)
    + wait_coef    * (1 - wait_rank_norm)                (aging reward)
    + shaping_coef * (gamma_pbrs * Phi(s') - Phi(s))     (PBRS)
    - setup_coef   * (setup - same_type_setup) / MAX_TIME (changeover penalty)

    Flat stage reward (stage_reward_rank_weighted=False, default):
      stage_reward each time a job completes an agent-controlled stage.

    Rank reward (stage_reward_rank_weighted=True):
      rank_norm in [0, 1] is the normalised rank of the chosen job among the
      jobs in the action window of its stage (0 = highest priority, full
      reward; 1 = lowest, no reward; 0 if the window holds a single job).
      Ranking criterion:
        - stage_reward_setup_adjusted=False (default): estimated remaining
          processing time from the current stage to the end of the plant.
        - stage_reward_setup_adjusted=True: effective remaining time = setup
          time on the best available machine + processing time at this stage
          + remaining processing time downstream.
        - stage_reward_sequence_horizon=H>1 (only with setup adjustment):
          summed effective remaining time of a greedy H-step continuation
          that starts with the candidate.
      stage_reward_deferred=False (default) pays the rank reward at
      assignment; True stores rank_norm and pays it when the job completes the
      stage.

    The PBRS shaping term (Ng et al. 1999) is an optional add-on to a base
    reward such as the job-completion reward ``alpha``; it is off by default
    (``shaping_coef = 0``). Phi is evaluated at the observed states, i.e. at
    the end of consecutive steps. Because the discounted sum of the shaping
    terms then telescopes when ``gamma_pbrs`` equals the agent's discount factor,
    it leaves the optimal policy of the base reward approximately unchanged. The
    invariance is not exact, because jobs can still be on machines when the
    episode ends (Phi != 0). It does not define an objective of its own: with every other reward term set to zero, all
    policies are (almost) equally good. Only jobs currently on machines
    contribute to Phi (queued jobs are excluded), so NOOP on an idle plant
    yields zero shaping.
    """

    def __init__(self, config, seed=None):
        """
        Initialize the TTAEnvironment.

        Parameters
        ----------
        config : dict
            Must contain: ``plant_config_file``, ``alpha``, ``action_window``,
            and all keys required by JobManager / MachineManager.
            Optional keys:
                ``TIME_STEP`` (default 1.0),
                ``MAX_TIME`` (default 1000),
                ``shaping_coef`` (default 0.0, PBRS shaping weight; off),
                ``gamma_pbrs`` (default 0.999, PBRS discount — must match PPO gamma),
                ``setup_coef`` (default 0.0, cross-type changeover penalty weight),
                ``stage_reward`` (default 0.0, per-completion reward for agent-controlled stages),
                ``obs_features`` (default ``_DEFAULT_OBS_FEATURES``) — list of features
                    to include in the observation.  Valid queue-level values are
                    listed in ``_ALL_QUEUE_FEATURES``; further keys are
                    ``'machine_last_product'``, ``'machine_is_failed'``,
                    ``'machine_age'``, ``'global'`` and ``'queue_composition'``.
                    See docs/environment.md.
        seed : int or None
            Seed for job and machine randomness; falls back to ``config['seed']``.
        """
        super(TTAEnvironment, self).__init__()

        # Store original config so PPOAgent can reconstruct the env in evaluation.
        self.env_config = config

        self.alpha = config['alpha']
        # PBRS shaping coefficient: weight of the potential-based shaping term,
        # meant as an add-on to a base reward (e.g. alpha). 0 (default) disables it.
        self.shaping_coef = config.get('shaping_coef', 0.0)
        # Discount factor used in the PBRS term F = gamma_pbrs * Phi(s') - Phi(s).
        # Must match the PPO gamma so that the shaping terms telescope.
        self.gamma_pbrs = config.get('gamma_pbrs', 0.999)
        # Immediate penalty for cross-type changeovers, normalised by MAX_TIME.
        # penalty = -setup_coef * (actual_setup - same_type_setup) / MAX_TIME.
        self.setup_coef = config.get('setup_coef', 0.0)
        # Per-completion reward for jobs finishing any agent-controlled stage.
        # Provides a dense intermediate signal to bridge the credit-assignment
        # gap between assignment actions and the sparse final job-completion
        # reward (alpha). Set to 0 to disable (pure alpha + shaping + setup).
        self.stage_reward = config.get('stage_reward', 0.0)
        # When True: give stage_reward * (1 - rank_norm) instead of a flat reward
        # at stage completion. rank_norm=0 is the job with the shortest remaining
        # time in the window (full reward), rank_norm=1 the longest (zero reward).
        self.stage_reward_rank_weighted = config.get('stage_reward_rank_weighted', False)
        # When True (and rank_weighted=True): store rank_norm at assignment and pay
        # stage_reward*(1-rank_norm) when the job completes the stage, so shorter
        # jobs are rewarded sooner.
        self.stage_reward_deferred = config.get('stage_reward_deferred', False)
        # When True (and rank_weighted=True): rank jobs by effective remaining time
        # including sequence-dependent setup cost at the current stage, mirroring the
        # SetupAwareSRPT criterion. The best available machine (minimum setup cost) is
        # used to compute the setup component. Backward-compatible: default False preserves
        # the existing SRPT-style ranking by remaining pipeline time only.
        self.stage_reward_setup_adjusted = config.get('stage_reward_setup_adjusted', False)
        # When > 1 (and setup_adjusted=True): rank candidates by the cost of the
        # greedy H-step continuation starting at that candidate, instead of
        # by its own single-step effective remaining time (sequence-based rank
        # reward). H=1 (default) reproduces the single-step ranking exactly.
        self.stage_reward_sequence_horizon = config.get('stage_reward_sequence_horizon', 1)
        # Immediate aging reward at assignment time: wait_coef * (1 - wait_time_rank_norm),
        # where wait_time_rank_norm=0 for the longest-waiting job (full reward).
        # Incentivises assigning jobs that have waited longest, directly reducing lead time.
        self.wait_coef = config.get('wait_coef', 0.0)
        self.time_step = config.get("TIME_STEP", 1.0)

        # Load fixed plant configuration
        with open(config['plant_config_file'], "r") as f:
            plant_data = json.load(f)

        if seed is None:
            seed = config.get('seed')
        job_seed, machine_seed = self._split_seed(seed)
        self.job_manager = JobManager(plant_data, config, job_seed)
        self.machine_Manager = MachineManager(plant_data, config, self.job_manager, machine_seed)

        # initialize time tracking
        self.time = 0.0

        self.action_window = config['action_window']
        self.max_machines = self.machine_Manager.max_machines_per_stage

        # --- Scheduling stage configuration ---
        # Agent controls only the listed stages (1-indexed); all others are
        # auto-assigned with FIFO each step. Default: all stages.
        num_stages = self.machine_Manager.number_of_stages
        _sched = config.get('scheduling_stages', list(range(1, num_stages + 1)))
        self._agent_stage_ids = sorted(set(_sched))  # 1-indexed, e.g. [3, 4]
        self._auto_stage_ids = [i for i in range(1, num_stages + 1)
                                if i not in self._agent_stage_ids]  # e.g. [1, 2]

        # --- Observation feature configuration ---
        obs_features = config.get('obs_features', list(_DEFAULT_OBS_FEATURES))
        # Preserve canonical ordering; filter to known queue features
        self._queue_feat_names = [f for f in _ALL_QUEUE_FEATURES if f in obs_features]
        self._include_global = 'global' in obs_features
        self._include_machine_last_product = 'machine_last_product' in obs_features
        # machine_is_failed: binary flag per machine indicating failure state.
        # Allows the agent to distinguish a failed machine (down for repair) from a
        # busy machine (processing a job), which machine_rem_time alone cannot express.
        self._include_machine_is_failed = 'machine_is_failed' in obs_features
        # machine_age: normalised time since last repair per machine, in [0, 1].
        # Under the Weibull degradation model the failure hazard increases with age, so
        # this feature gives the LSTM a direct signal to anticipate upcoming failures and
        # proactively shift load to younger machines.  Zero for all machines when
        # failure_prob=0 (no failures) — harmless but present in obs space for consistency.
        self._include_machine_age = 'machine_age' in obs_features
        # queue_composition: per-stage fraction of each product type in the full queue.
        # Gives the agent a compact summary of what is waiting beyond the action_window.
        self._include_queue_composition = 'queue_composition' in obs_features
        self._n_products = len(self.job_manager.product_ids)
        # product_id expands to n_products one-hot features; all other features contribute 1.
        self._n_queue_feats = max(
            sum(self._n_products if f == 'product_id' else 1
                for f in self._queue_feat_names),
            1,
        )
        n_sched_stages = len(self._agent_stage_ids)

        # queue: per-job features for agent-controlled stages only, normalised to [0,1].
        # machine_rem_time: remaining processing time normalised by MAX_TIME → [0,1].
        # Action space covers only agent-controlled stages.
        self.max_actions = len(self._agent_stage_ids) * self.action_window
        self.action_space = spaces.Discrete(self.max_actions + 1)

        # machine_last_product (optional): one-hot last product per machine → setup-cost signal.
        # global (optional): [time, jobs_in_system, finished, failed] / normalising constants.
        # queue_composition (optional): (n_sched_stages, n_products) product-type fractions.
        # action_mask: always present — boolean validity mask over the full action space,
        #   required by RLlib's ActionMaskLSTMModel for hard action masking during training.
        obs_dict = {
            "action_mask": spaces.Box(
                low=0.0, high=1.0,
                shape=(self.max_actions + 1,),
                dtype=np.float32,
            ),
            "queue": spaces.Box(
                low=0.0, high=1.0,
                shape=(n_sched_stages, self.action_window, self._n_queue_feats),
                dtype=np.float32,
            ),
            "machine_rem_time": spaces.Box(
                low=0.0, high=1.0,
                shape=(n_sched_stages, self.max_machines),
                dtype=np.float32,
            ),
        }
        if self._include_machine_last_product:
            obs_dict["machine_last_product"] = spaces.Box(
                low=0.0, high=1.0,
                shape=(n_sched_stages, self.max_machines, self._n_products),
                dtype=np.float32,
            )
        if self._include_machine_is_failed:
            obs_dict["machine_is_failed"] = spaces.Box(
                low=0.0, high=1.0,
                shape=(n_sched_stages, self.max_machines),
                dtype=np.float32,
            )
        if self._include_machine_age:
            obs_dict["machine_age"] = spaces.Box(
                low=0.0, high=1.0,
                shape=(n_sched_stages, self.max_machines),
                dtype=np.float32,
            )
        if self._include_global:
            obs_dict["global"] = spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)
        if self._include_queue_composition:
            obs_dict["queue_composition"] = spaces.Box(
                low=0.0, high=1.0,
                shape=(n_sched_stages, self._n_products),
                dtype=np.float32,
            )
        self.observation_space = spaces.Dict(obs_dict)

        self.max_time = config.get("MAX_TIME", 1000)  # example max env time

        self.finished_jobs_after_time_step = 0
        self.finished_jobs_before_time_step = 0

    @staticmethod
    def _split_seed(seed):
        """Return independent seeds for jobs and machines, or (None, None)."""
        if seed is None:
            return None, None
        return np.random.SeedSequence(seed).spawn(2)

    def reset(self, seed=None, options=None):
        """
        Reset the environment to an initial state.

        Parameters
        ----------
        seed : int or None
            Reseeds all job and machine randomness. With None the random streams
            continue, so consecutive episodes differ.
        options : dict or None
            Unused; present for Gymnasium API compatibility.

        Returns
        -------
        obs : dict
            Initial observation.
        info : dict
            Contains ``action_mask`` (bool array of length ``action_space.n``).
        """
        super().reset(seed=seed)
        self.time = 0.0
        job_seed, machine_seed = self._split_seed(seed)
        self.job_manager.reset(job_seed)
        self.machine_Manager.reset(machine_seed)

        self.finished_jobs_before_time_step = 0
        self.finished_jobs_after_time_step = 0

        self.wtp = []
        self.wit = []
        self.rw = []
        # Potential of the observed state s_n, carried to the next step so the
        # shaping term compares consecutive observed states.
        self._phi_prev = self._compute_phi()

        self.max_actions = len(self._agent_stage_ids) * self.action_window
        self.action_space = spaces.Discrete(self.max_actions + 1)   # last action is NOOP

        obs = self._get_observation()
        info = {"action_mask": self.get_action_mask()}

        return obs, info

    def step(self, action):
        """
        Advance the simulation by one time step and apply the given action.

        Order of operations per step:
        1. Handle job arrivals.
        2. Trigger machine failure checks.
        3. Process disassembly stage.
        4. Advance all production-stage machines.
        5. Process inspection stage.
        6. Assign jobs at the stages not controlled by the agent (FIFO).
        7. Decode and execute the agent's action.
        8. Compute reward and the next observation.

        Parameters
        ----------
        action : int
            Index into the action lookup table. Values in [0, max_actions - 1]
            encode (stage, job_idx) pairs; the machine is auto-selected by minimum
            setup cost. ``max_actions`` is NOOP.

        Returns
        -------
        obs : dict
            Next observation.
        reward : float
            Reward for this step.
        terminated : bool
            True if ``time >= MAX_TIME`` or all max_jobs are finished.
        truncated : bool
            Always False (no time-limit truncation separate from termination).
        info : dict
            Contains ``action_mask``.
        """
        self.time += self.time_step

        # ---------- Simulation of Env --------------- #

        # 0. Handle job arrivals and creation of new jobs
        self.job_manager.handle_job_arrivals(self.time)

        # 1. Handle the occurrence of possible machine failure
        self.machine_Manager.handle_failures(self.time, self.time_step)

        # 2. Process disassembly if a job is assigned to the disassembly machine
        self.machine_Manager.process_disassembly(self.time, self.time_step)

        # 3. Check which machines finished and push jobs forward.
        stage_completions, stage_completed_jobs = self.machine_Manager.advance_stage_machines(self.time, self.time_step)

        # 4. Handle inspection stage for completed jobs
        self.machine_Manager.process_inspection(self.time, self.time_step)

        # ----------- RL Data stream ------------------ #

        # Auto-assign non-agent stages with FIFO: first available job → first free machine.
        for stage_id in self._auto_stage_ids:
            stage_label = f"S{stage_id}"
            for machine in self.machine_Manager.get_machines_by_stage(stage_label):
                if machine.is_available() and self.job_manager.get_queue(stage_label):
                    job = self.job_manager.pop_next_job(stage_label)
                    processing_time = self.job_manager.get_stage_time(
                        job, stage_id - 1,
                        last_product_type=machine.last_product_type,
                    )
                    job.stage_remaining = processing_time
                    machine.assign_job(job, self.time)

        action_mask = self.get_action_mask()
        if not action_mask[action]:
            action = self.max_actions  # redirect to NOOP

        # Action execution: decode (stage, job_idx), auto-select machine.
        setup_reward = 0.0
        assign_stage_reward = 0.0
        wait_rank_norm = 0.0
        # The aging reward is paid only for an actual assignment, never for NOOP.
        job_assigned = False
        action_lookup = self.get_action_lookup()
        if action < len(action_lookup):
            stage_label, job_idx = action_lookup[action]

            if stage_label != "NOOP":
                # Rank-weighted stage reward: compute proc_time_rank of the
                # selected job BEFORE popping so the queue is still intact.
                rank_norm = 0.0  # default: treat as rank 0 if block does not run
                wait_rank_norm = 0.0  # default: treat as longest-waiting if block does not run
                if int(stage_label[1:]) in self._agent_stage_ids:
                    stage_k_rank = int(stage_label[1:]) - 1
                    window = self.job_manager.get_queue(stage_label)[:self.action_window]
                    n = len(window)
                    if n > 1 and job_idx < n:
                        if self.stage_reward != 0.0 and self.stage_reward_rank_weighted:
                            if self.stage_reward_setup_adjusted:
                                # Setup-adjusted rank: rank by effective remaining time
                                # = setup_cost(best_machine, job) + base_proc + remaining_pipeline.
                                # Mirrors SetupAwareSRPT: penalises cross-type changeovers directly
                                # in the rank signal so PPO learns setup-aware batching from scratch.
                                avail_machines = [
                                    m for m in self.machine_Manager.get_machines_by_stage(stage_label)
                                    if m.is_available()
                                ]
                                if self.stage_reward_sequence_horizon > 1:
                                    # Sequence-rank training signal: rank each candidate by
                                    # the cost of the greedy H-step continuation starting
                                    # with it, not its own single-step cost.
                                    times = [
                                        self._sequence_effective_time(
                                            window, idx, stage_k_rank, avail_machines,
                                            self.stage_reward_sequence_horizon,
                                        )
                                        for idx in range(n)
                                    ]
                                else:
                                    times = [
                                        self._effective_remaining_time(j, stage_k_rank, avail_machines)
                                        for j in window
                                    ]
                            else:
                                times = [self.job_manager.get_remaining_pipeline_time(j, stage_k_rank)
                                         for j in window]
                            order = np.argsort(times, kind='stable')
                            raw_ranks = np.empty(n, dtype=float)
                            raw_ranks[order] = np.arange(n, dtype=float)
                            rank_norm = raw_ranks[job_idx] / (n - 1)
                        if self.wait_coef != 0.0:
                            # Longest-waiting job → rank_norm=0 → full wait_coef reward.
                            # Sort descending by wait time so longest gets raw_rank=0.
                            waits = [self.time - (j.current_time if j.current_time is not None else j.arrival_time)
                                     for j in window]
                            wait_order = np.argsort([-w for w in waits], kind='stable')
                            raw_wait_ranks = np.empty(n, dtype=float)
                            raw_wait_ranks[wait_order] = np.arange(n, dtype=float)
                            wait_rank_norm = raw_wait_ranks[job_idx] / (n - 1)
                    if not self.stage_reward_deferred:
                        assign_stage_reward = self.stage_reward * (1.0 - rank_norm)

                job = self.job_manager.pop_job_at(stage_label, job_idx)
                if job is not None and self.stage_reward_rank_weighted and self.stage_reward_deferred:
                    job.assigned_rank_norm = rank_norm
                if job is not None:
                    stage_k = int(stage_label[1:]) - 1
                    machines = self.machine_Manager.get_machines_by_stage(stage_label)
                    available_machines = [m for m in machines if m.is_available()]

                    if available_machines:
                        # Auto-select: machine with minimum expected total time
                        # (proc_time + setup_time) for this job — prefers same product type.
                        # Uses the deterministic estimate so the choice does not depend on
                        # processing-time noise; only the chosen machine draws a sample.
                        def _machine_cost(m):
                            return self.job_manager.get_stage_time_estimate(
                                job, stage_k, last_product_type=m.last_product_type
                            )
                        machine = min(available_machines, key=_machine_cost)
                        processing_time = self.job_manager.get_stage_time(
                            job, stage_k, last_product_type=machine.last_product_type
                        )
                        job.stage_remaining = processing_time
                        machine.assign_job(job, self.time)
                        job_assigned = True

                        if self.setup_coef > 0.0:
                            from_p = (machine.last_product_type
                                      if machine.last_product_type is not None
                                      else job.product_id)
                            same_setup = self.job_manager._setup_time_matrix[
                                job.product_id, job.product_id, stage_k]
                            actual_setup = self.job_manager._setup_time_matrix[
                                from_p, job.product_id, stage_k]
                            setup_reward = -self.setup_coef * (actual_setup - same_setup) / self.max_time
                    else:
                        # Machine became unavailable between mask computation and step.
                        self.job_manager.push_job_front(stage_label, job)

        # PBRS term gamma * Phi(s_{n+1}) - Phi(s_n) between consecutive observed
        # states (end of the previous step and end of this step), so that it
        # also covers the work done by the machines during the simulation part
        # of the step and the discounted sum telescopes.
        if self.shaping_coef > 0.0:
            phi_next = self._compute_phi()
            shaping_reward = self.gamma_pbrs * phi_next - self._phi_prev
            self._phi_prev = phi_next
        else:
            shaping_reward = 0.0

        all_finished = self.job_manager.get_finished_jobs()
        n_prev = self.finished_jobs_before_time_step
        self.finished_jobs_after_time_step = len(all_finished)
        reward_jobs = self.finished_jobs_after_time_step - n_prev
        self.finished_jobs_before_time_step = self.finished_jobs_after_time_step

        # Count stage completions at agent-controlled stages for flat intermediate
        # reward. Disabled when rank-weighted assignment reward is used instead.
        if self.stage_reward != 0.0 and not self.stage_reward_rank_weighted:
            n_stage_completions = sum(
                stage_completions.get(f"S{sid}", 0) for sid in self._agent_stage_ids
            )
        else:
            n_stage_completions = 0

        # Rank-weighted deferred reward: pay stage_reward*(1-rank_norm) at completion.
        # rank_norm was stored on each job at assignment time.
        if self.stage_reward != 0.0 and self.stage_reward_rank_weighted and self.stage_reward_deferred:
            deferred_stage_reward = sum(
                self.stage_reward * (1.0 - (job.assigned_rank_norm or 0.0))
                for sid in self._agent_stage_ids
                for job in stage_completed_jobs.get(f"S{sid}", [])
            )
        else:
            deferred_stage_reward = 0.0

        aging_reward = (self.wait_coef * (1.0 - wait_rank_norm)
                        if self.wait_coef != 0.0 and job_assigned else 0.0)

        reward = (self.alpha * reward_jobs
                  + self.stage_reward * n_stage_completions
                  + assign_stage_reward
                  + aging_reward
                  + deferred_stage_reward
                  + self.shaping_coef * shaping_reward
                  + setup_reward)

        self.rw.append(reward)

        # Termination condition: max time reached
        terminated = self.time >= self.max_time or self.job_manager.max_jobs == len(self.job_manager.get_finished_jobs())

        truncated = False  # or your truncation condition if needed

        obs = self._get_observation()
        info = {"action_mask": self.get_action_mask()}

        return obs, reward, terminated, truncated, info

    def get_action_lookup(self):
        """
        Build the full action lookup table for the current environment configuration.

        Each entry maps a flat action index to a ``(stage_label, job_idx)`` pair.
        The machine is auto-selected at execution time by minimum setup cost.
        The last entry is always ``("NOOP", -1)``.

        Returns
        -------
        list of tuple
            List of ``(stage_label, job_idx)`` pairs.
        """
        lookup = []
        for stage_id in self._agent_stage_ids:
            stage_label = f"S{stage_id}"
            for job_idx in range(self.action_window):
                lookup.append((stage_label, job_idx))
        lookup.append(("NOOP", -1))
        return lookup

    def get_available_actions(self):
        """
        Return valid (stage, job_idx) pairs for the current state.

        NOOP is included only when no assignment action is possible (all machines
        busy or all queues empty). This prevents agents — especially PPO — from
        choosing NOOP when productive work is available.
        """
        available = []

        for stage_id in self._agent_stage_ids:
            stage_label = f"S{stage_id}"
            jobs = self.job_manager.get_queue(stage_label)
            machines = self.machine_Manager.get_machines_by_stage(stage_label)
            has_available_machine = any(m.is_available() for m in machines)
            if has_available_machine:
                for job_idx in range(min(len(jobs), self.action_window)):
                    available.append((stage_label, job_idx))

        if not available:
            available.append(("NOOP", -1))
        return available

    def get_action_mask(self):
        """
        Compute a boolean mask over the full action space indicating valid actions.

        An action is valid if the corresponding machine is available and the
        referenced job index exists in the stage queue. NOOP is valid only when
        no assignment action exists (same contract as get_available_actions).

        Returns
        -------
        np.ndarray of bool
            Array of shape ``(action_space.n,)`` where True marks a valid action.
        """
        num_actions = self.action_space.n
        mask = np.zeros(num_actions, dtype=np.bool_)

        available_action_tuples = self.get_available_actions()
        lookup = self.get_action_lookup()

        for i, pair in enumerate(lookup):
            if pair in available_action_tuples:
                mask[i] = True

        # NOOP is valid only when no assignment action is available.
        if not mask[:self.max_actions].any():
            mask[self.max_actions] = True

        return mask

    def _compute_phi(self) -> float:
        """
        Compute the PBRS state potential Phi(s).

        Phi(s) = -(remaining work of the jobs on stage machines) / MAX_TIME

        The remaining work of a job on a machine is its remaining time at the
        current stage (including any running setup) plus its estimated
        processing times at all downstream stages. Jobs waiting in queues are
        excluded, so a plant with idle machines has Phi = 0.

        Assigning a job lowers Phi; Phi then rises as the machines work the
        job off. The discounted sum of the shaping terms telescopes, so the
        shaping term changes how reward is distributed over time but not
        which policy is optimal for the base reward (given gamma_pbrs equals
        the agent's discount factor).

        Returns
        -------
        float
            Negative remaining machine processing time normalised by MAX_TIME.
            Closer to 0 means machines are less loaded (or finishing up).
        """
        total = 0.0
        num_stages = self.machine_Manager.number_of_stages

        for stage_id in range(1, num_stages + 1):
            stage_label = f"S{stage_id}"
            stage_k = stage_id - 1
            for machine in self.machine_Manager.get_machines_by_stage(stage_label):
                if machine.current_job is not None:
                    job = machine.current_job
                    # Remaining time at this stage (includes any running setup).
                    total += machine.remaining_time
                    # Processing times for all subsequent stages.
                    total += sum(
                        self.job_manager.get_stage_time_estimate(job, s)
                        for s in range(stage_k + 1, num_stages)
                    )

        return -total / self.max_time

    def _effective_remaining_time(self, job, stage_k, available_machines):
        """
        Compute the effective remaining time for a job at stage_k, mirroring the
        SetupAwareSRPT ranking criterion.

        Effective time = setup_cost(best_machine, job, stage_k)
                       + base_proc_time(job, stage_k)
                       + remaining_pipeline_time(job, stage_k + 1)

        The best machine is the available machine with the lowest setup cost for this
        job, consistent with the environment's auto-selection rule. When no machine is
        available (all busy), same-type setup cost is assumed (no penalty).

        Parameters
        ----------
        job : Job
        stage_k : int
            0-based stage index.
        available_machines : list of Machine
            Currently available machines for this stage.

        Returns
        -------
        float
            Effective remaining time used for setup-adjusted rank ordering.
        """
        jm = self.job_manager

        if available_machines:
            best_machine = min(
                available_machines,
                key=lambda m: jm._setup_time_matrix[
                    m.last_product_type if m.last_product_type is not None else job.product_id,
                    job.product_id, stage_k
                ],
            )
            from_p = (best_machine.last_product_type
                      if best_machine.last_product_type is not None
                      else job.product_id)
        else:
            from_p = job.product_id  # same-type assumption: no cross-type penalty

        setup = jm._setup_time_matrix[from_p, job.product_id, stage_k]

        # Base proc time at current stage (deterministic estimate on the inspected
        # condition, without setup), so the reward uses only information the agent has.
        base_proc, _ = jm._base_stage_time(job, stage_k, use_estimate=True)

        remaining = jm.get_remaining_pipeline_time(job, from_stage_k=stage_k + 1)

        return setup + base_proc + remaining

    def _sequence_effective_time(self, window, start_idx, stage_k, available_machines, horizon):
        """
        Cost of the greedy H-step continuation starting at ``window[start_idx]``,
        used as the sequence-rank training signal.

        Simulates the machine state (last product type per available machine)
        forward for up to ``horizon`` assignments: window[start_idx] is assigned
        first, then each subsequent step greedily picks whichever *other*
        remaining window candidate has the lowest effective remaining time
        against the simulated machine state, mirroring how the environment
        auto-assigns machines and how IteratedGreedyAgent scores an ordering
        (HDRSEnv/agents/IteratedGreedyAgent.py:_sequence_cost). This is a single greedy
        pass, not IG's destruction/reconstruction search, since it has to run
        once per window candidate per decision step to stay trainable.

        Parameters
        ----------
        window : list of Job
            Candidates currently visible in the action window at this stage.
        start_idx : int
            Index into ``window`` of the candidate being scored.
        stage_k : int
            0-based stage index.
        available_machines : list of Machine
            Currently available machines for this stage.
        horizon : int
            Number of assignments to accumulate cost over.

        Returns
        -------
        float
            Accumulated effective time over the greedy H-step sequence
            beginning with ``window[start_idx]``. Equals
            ``_effective_remaining_time(window[start_idx], ...)`` when
            horizon <= 1.
        """
        if horizon <= 1 or len(window) <= 1:
            return self._effective_remaining_time(window[start_idx], stage_k, available_machines)

        jm = self.job_manager
        # Simulated last-product-type per machine, updated as the greedy
        # continuation commits assignments; independent of the real machine
        # state, which must not be mutated while only scoring a candidate.
        sim_last_type = {
            i: m.last_product_type for i, m in enumerate(available_machines)
        }
        n_machines = len(sim_last_type)

        def sim_effective_time(job):
            if n_machines:
                best_i = min(
                    sim_last_type,
                    key=lambda i: jm._setup_time_matrix[
                        sim_last_type[i] if sim_last_type[i] is not None else job.product_id,
                        job.product_id, stage_k
                    ],
                )
                from_p = sim_last_type[best_i] if sim_last_type[best_i] is not None else job.product_id
            else:
                best_i, from_p = None, job.product_id
            setup = jm._setup_time_matrix[from_p, job.product_id, stage_k]
            base_proc, _ = jm._base_stage_time(job, stage_k, use_estimate=True)
            remaining = jm.get_remaining_pipeline_time(job, from_stage_k=stage_k + 1)
            return best_i, setup + base_proc + remaining

        remaining_idx = [i for i in range(len(window)) if i != start_idx]
        best_i, cost = sim_effective_time(window[start_idx])
        total = cost
        if best_i is not None:
            sim_last_type[best_i] = window[start_idx].product_id

        for _ in range(min(horizon, len(window)) - 1):
            if not remaining_idx:
                break
            costs = [(sim_effective_time(window[i]), i) for i in remaining_idx]
            (best_i, cost), chosen_idx = min(costs, key=lambda c: c[0][1])
            total += cost
            if best_i is not None:
                sim_last_type[best_i] = window[chosen_idx].product_id
            remaining_idx.remove(chosen_idx)

        return total

    def _get_observation(self):
        """
        Build the current observation dict from queue state, machine state, and global context.

        The set of features included depends on ``obs_features`` passed at construction time.

        Returns
        -------
        dict
            Keys as described in the class docstring and docs/environment.md:
            ``action_mask``, ``queue``, ``machine_rem_time`` and the optional
            arrays selected by ``obs_features``.
        """
        n_sched_stages = len(self._agent_stage_ids)

        # --- Queue: (n_sched_stages, action_window, F) — agent-controlled stages only ---
        queue_obs = np.zeros((n_sched_stages, self.action_window, self._n_queue_feats), dtype=np.float32)
        for row_idx, stage_id in enumerate(self._agent_stage_ids):
            stage_label = f"S{stage_id}"
            stage_k = stage_id - 1  # 0-indexed for get_stage_time
            jobs = self.job_manager.get_queue(stage_label)
            jobs_window = jobs[:self.action_window]

            # Precompute current-stage processing-time ranks (SPT-order, for proc_time_rank feature).
            # rank 0 = shortest job at current stage, rank 1 = longest.
            if 'proc_time_rank' in self._queue_feat_names and jobs_window:
                times = [self.job_manager.get_stage_time_estimate(j, stage_k) for j in jobs_window]
                n = len(times)
                if n > 1:
                    order = np.argsort(times, kind='stable')
                    raw_ranks = np.empty(n, dtype=float)
                    raw_ranks[order] = np.arange(n, dtype=float)
                    proc_time_ranks = raw_ranks / (n - 1)
                else:
                    proc_time_ranks = np.zeros(1)
            else:
                proc_time_ranks = None

            # Precompute the set of product types currently loaded on available machines at
            # this stage. Used by the 'same_type' queue feature: a job gets same_type=1 when
            # at least one available machine already has its product type loaded, meaning the
            # env's min-cost assignment will pick that machine (no cross-type setup penalty).
            # With multiple machines of different types, checking ANY available machine is
            # correct — the env selects the min-cost machine per job, so same_type=1 iff the
            # actual assignment will be same-type.
            if 'same_type' in self._queue_feat_names:
                machines = self.machine_Manager.get_machines_by_stage(stage_label)
                same_type_loaded = {
                    m.last_product_type
                    for m in machines
                    if m.is_available() and m.last_product_type is not None
                }
            else:
                same_type_loaded = None

            # Precompute remaining-pipeline-time ranks (SRPT-order, for remaining_pipeline_rank feature).
            # rank 0 = shortest remaining pipeline (current stage + all downstream), rank 1 = longest.
            if 'remaining_pipeline_rank' in self._queue_feat_names and jobs_window:
                rpt = [self.job_manager.get_remaining_pipeline_time(j, stage_k) for j in jobs_window]
                n = len(rpt)
                if n > 1:
                    order = np.argsort(rpt, kind='stable')
                    raw_ranks = np.empty(n, dtype=float)
                    raw_ranks[order] = np.arange(n, dtype=float)
                    pipeline_ranks = raw_ranks / (n - 1)
                else:
                    pipeline_ranks = np.zeros(1)
            else:
                pipeline_ranks = None

            for i, job in enumerate(jobs_window):
                feats = []
                for fname in self._queue_feat_names:
                    if fname == 'product_id':
                        # One-hot encoding: n_products features instead of 1 scalar.
                        # Avoids misleading ordinal distance between product types.
                        one_hot = np.zeros(self._n_products, dtype=np.float32)
                        one_hot[job.product_id] = 1.0
                        feats.extend(one_hot.tolist())
                        continue
                    elif fname == 'recycle_prob':
                        # The inspected condition, not the true one: under
                        # inspection_error > 0 the agent must schedule on the
                        # same imperfect information a real plant would have.
                        observed = getattr(job, 'recycle_prob_est', None)
                        if not isinstance(observed, np.ndarray):
                            observed = job.recycle_prob
                        feats.append(float(np.mean(observed)) if observed is not None else 0.0)
                    elif fname == 'wait_time':
                        feats.append(min((self.time - job.arrival_time) / self.max_time, 1.0))
                    elif fname == 'est_proc_time':
                        est = self.job_manager.get_stage_time_estimate(job, stage_k)
                        feats.append(min(est / self.max_time, 1.0))
                    elif fname == 'proc_time_rank':
                        feats.append(float(proc_time_ranks[i]) if proc_time_ranks is not None else 0.0)
                    elif fname == 'remaining_pipeline_rank':
                        feats.append(float(pipeline_ranks[i]) if pipeline_ranks is not None else 0.0)
                    elif fname == 'remaining_pipeline_time':
                        num_stages = self.machine_Manager.number_of_stages
                        remaining = sum(
                            self.job_manager.get_stage_time_estimate(job, s)
                            for s in range(stage_k + 1, num_stages)
                        )
                        feats.append(min(remaining / self.max_time, 1.0))
                    elif fname == 'same_type':
                        feats.append(
                            1.0 if (same_type_loaded is not None
                                    and job.product_id in same_type_loaded)
                            else 0.0
                        )
                queue_obs[row_idx, i] = feats

        # --- Machine remaining times: (n_sched_stages, max_machines), normalised to [0,1] ---
        max_machines = self.machine_Manager.max_machines_per_stage
        machine_rem_time = np.zeros((n_sched_stages, max_machines), dtype=np.float32)
        for row_idx, stage_id in enumerate(self._agent_stage_ids):
            stage_label = f"S{stage_id}"
            for i, machine in enumerate(self.machine_Manager.get_machines_by_stage(stage_label)):
                machine_rem_time[row_idx, i] = min(machine.remaining_time / self.max_time, 1.0)

        # action_mask is always included: RLlib's ActionMaskLSTMModel reads it to enforce
        # hard masking during training and inference. Heuristic agents ignore it.
        obs = {
            "action_mask": self.get_action_mask().astype(np.float32),
            "queue": queue_obs,
            "machine_rem_time": machine_rem_time,
        }

        # --- Machine last product: (n_sched_stages, max_machines, n_products) — one-hot ---
        # Provides the product type last completed by each machine so the agent can infer
        # setup costs even at episode start when the LSTM hidden state is uninitialised.
        if self._include_machine_last_product:
            mlp = np.zeros((n_sched_stages, max_machines, self._n_products), dtype=np.float32)
            for row_idx, stage_id in enumerate(self._agent_stage_ids):
                stage_label = f"S{stage_id}"
                for i, machine in enumerate(self.machine_Manager.get_machines_by_stage(stage_label)):
                    if machine.last_product_type is not None:
                        mlp[row_idx, i, machine.last_product_type] = 1.0
            obs["machine_last_product"] = mlp

        # --- Machine failure state: (n_sched_stages, max_machines) — only when requested ---
        # Binary flag distinguishing failed machines (is_failed=True) from busy machines
        # (processing a job). machine_rem_time alone cannot make this distinction because
        # both states show a non-zero remaining time.
        if self._include_machine_is_failed:
            mif = np.zeros((n_sched_stages, max_machines), dtype=np.float32)
            for row_idx, stage_id in enumerate(self._agent_stage_ids):
                stage_label = f"S{stage_id}"
                for i, machine in enumerate(self.machine_Manager.get_machines_by_stage(stage_label)):
                    mif[row_idx, i] = 1.0 if machine.is_failed else 0.0
            obs["machine_is_failed"] = mif

        if self._include_machine_age:
            # Normalise age_since_repair by MAX_TIME → [0, 1].  Under the Weibull model
            # this gives the LSTM a direct wear-out signal: as the value rises toward the
            # characteristic life (eta/MAX_TIME) the failure hazard increases, enabling
            # proactive load redistribution before a breakdown occurs.
            ma = np.zeros((n_sched_stages, max_machines), dtype=np.float32)
            for row_idx, stage_id in enumerate(self._agent_stage_ids):
                stage_label = f"S{stage_id}"
                for i, machine in enumerate(self.machine_Manager.get_machines_by_stage(stage_label)):
                    ma[row_idx, i] = min(machine.age_since_repair / self.max_time, 1.0)
            obs["machine_age"] = ma

        # --- Queue composition: (n_sched_stages, n_products) — only when requested ---
        # Fraction of each product type in the full stage queue (not just action_window).
        # Gives the agent a summary of what batching opportunities exist beyond the window.
        if self._include_queue_composition:
            queue_comp = np.zeros((n_sched_stages, self._n_products), dtype=np.float32)
            for row_idx, stage_id in enumerate(self._agent_stage_ids):
                stage_label = f"S{stage_id}"
                all_jobs = self.job_manager.get_queue(stage_label)
                if all_jobs:
                    counts = np.zeros(self._n_products, dtype=np.float32)
                    for j in all_jobs:
                        counts[j.product_id] += 1
                    queue_comp[row_idx] = counts / len(all_jobs)
            obs["queue_composition"] = queue_comp

        # --- Global context: (4,) — only when requested (covers all stages) ---
        # [time/MAX_TIME, jobs_in_system/max_jobs, finished/max_jobs, failed/total_machines]
        # jobs_in_system gives the agent a real-time congestion signal.
        if self._include_global:
            num_stages = self.machine_Manager.number_of_stages
            stage_machines = [
                m for sid in range(1, num_stages + 1)
                for m in self.machine_Manager.get_machines_by_stage(f"S{sid}")
            ]
            n_failed = sum(1 for m in stage_machines if m.is_failed)
            total_stage = max(len(stage_machines), 1)
            max_jobs = max(self.job_manager.max_jobs, 1)
            n_finished = len(self.job_manager.get_finished_jobs())
            # next_job_id counts all arrived jobs; subtract finished to get active jobs.
            n_in_system = self.job_manager.next_job_id - n_finished
            obs["global"] = np.array([
                self.time / self.max_time,
                min(n_in_system / max_jobs, 1.0),
                n_finished / max_jobs,
                n_failed / total_stage,
            ], dtype=np.float32)

        return obs

    def render(self):
        """
        Render a Gantt-style chart of job processing across all machines.

        Displays completed stages as solid bars, currently running stages as
        hatched bars, machine failure periods as gray hatched bars, and job
        arrival markers on a virtual arrival row. Bar colours identify jobs.

        Returns
        -------
        matplotlib.figure.Figure
            The chart. It is not shown; call ``plt.show()`` or
            ``fig.savefig(path)`` as needed.
        """
        fig, ax = plt.subplots(figsize=(16, 8))

        machine_height = 0.8
        gap = 0.2

        colormap = plt.get_cmap('tab20')

        def job_color(job_id):
            return colormap(job_id % 20)

        # gather machine labels
        machine_labels = self.machine_Manager.get_all_machine_labels()

        machine_ypos = {label: idx * (machine_height + gap) for idx, label in enumerate(machine_labels)}
        arrival_y = machine_ypos["DA"] - (machine_height + gap)

        # To avoid duplicated arrival markers for the same job, track plotted ones
        plotted_arrivals = set()

        # 1) Plot jobs in process_log
        for job_id, arrival_time, product_id, recycle_prob, stages in self.job_manager.get_process_log():
            color = job_color(job_id)
            if job_id not in plotted_arrivals:
                ax.plot(arrival_time, arrival_y, marker='v', color=color, markersize=8)
                plotted_arrivals.add(job_id)
            self._plot_job_stages(ax, job_id, stages, color, machine_ypos, machine_height)

        # 2) Plot jobs in queues
        for queue_label, queue_jobs in self.job_manager.get_queues().items():
            for job in queue_jobs:
                if not hasattr(job, "stages"):
                    continue
                color = job_color(job.id)
                if job.id not in plotted_arrivals:
                    ax.plot(job.arrival_time, arrival_y, marker='v', color=color, markersize=8)
                    plotted_arrivals.add(job.id)
                self._plot_job_stages(ax, job.id, job.stages, color, machine_ypos, machine_height)

        # 3) Plot running jobs on machines
        for stage_label, machines in self.machine_Manager.get_all_machines_grouped_by_stage().items():
            for machine_idx, machine in enumerate(machines):
                if not machine.is_busy or not machine.current_job:
                    continue

                job = machine.current_job
                color = job_color(job.id)
                if job.id not in plotted_arrivals:
                    ax.plot(job.arrival_time, arrival_y, marker='v', color=color, markersize=8)
                    plotted_arrivals.add(job.id)
                self._plot_job_stages(ax, job.id, job.stages, color, machine_ypos, machine_height)

                # Progress bar for running stage
                start = machine.start_time
                elapsed = self.time - start

                if stage_label == "Insp" or stage_label == "DA":
                    label = stage_label
                else:
                    label = f"{stage_label}-M{machine_idx}"

                ypos = machine_ypos.get(label)
                if ypos is None:
                    continue

                ax.barh(
                    y=ypos + machine_height / 2,
                    width=elapsed,
                    left=start,
                    height=machine_height,
                    color=color,
                    edgecolor='red',
                    alpha=0.5,
                    hatch='//'
                )
                ax.text(
                    start + elapsed / 2, ypos + machine_height / 2,
                    str(job.id),
                    ha='center', va='center',
                    fontsize=8,
                    color='red'
                )

        # 4) Plot machine failures
        for stage_label, machines in self.machine_Manager.get_all_machines_grouped_by_stage().items():
            for machine in machines:
                ypos = machine_ypos.get(machine.label, None)
                if ypos is None:
                    continue
                for (fail_start, fail_end) in machine.failure_periods:
                    ax.barh(
                        y=ypos + machine_height / 2,
                        width=fail_end - fail_start,
                        left=fail_start,
                        height=machine_height,
                        color='gray',
                        alpha=0.5,
                        hatch='xx'
                    )

        # Axes
        y_ticks = [pos + machine_height / 2 for pos in machine_ypos.values()]
        ax.set_yticks(y_ticks)
        ax.set_yticklabels(machine_labels)
        ax.set_xlabel("Time")
        ax.set_xlim(xmin=0, xmax=self.max_time+20)
        ax.set_title("Job processing on machines over time")
        ax.grid(True, axis='x', linestyle='--', alpha=0.5)

        return fig

    def _plot_job_stages(self, ax, job_id, stages, color, machine_ypos, machine_height):
        """
        Draw a horizontal bar and job-ID label for each completed stage of a job.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes to draw on.
        job_id : int
            Job identifier used as the bar label.
        stages : list of tuple
            List of ``(stage_name, start_time, duration, machine_label)`` tuples.
        color : tuple
            RGBA color for the bars.
        machine_ypos : dict
            Mapping from machine label to y-position on the chart.
        machine_height : float
            Height of each bar in data units.
        """
        for (stage_name, start, duration, machine_label) in stages:
            ypos = machine_ypos.get(machine_label)
            if ypos is None:
                print(f"Unknown machine label: {machine_label}")
                continue
            ax.barh(
                y=ypos + machine_height / 2,
                width=duration,
                left=start,
                height=machine_height,
                color=color,
                edgecolor='black',
                alpha=0.7
            )
            ax.text(
                start + duration / 2, ypos + machine_height / 2,
                str(job_id),
                ha='center', va='center',
                fontsize=8, color='black'
            )

