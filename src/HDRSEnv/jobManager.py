import numpy as np
from .job import Job

class JobManager:
    """
        Manages the lifecycle of jobs in a multi-stage production plant.

        This class handles job arrivals, processing queues, stage timing,
        and records process logs and finished jobs. It models different product
        configurations and quality levels and maintains state over simulation time.

        Attributes
        ----------
        product_configs : dict
            Configuration data for each product type (proc_time_new, proc_time_recycled).
        product_ids : list
            List of all available product IDs.
        N : int
            Number of components.
        Q : int
            Number of production stages.
        machines_per_stage : list
            Number of machines per production stage.
        arrival_rate : float
            Job arrival rate (Poisson process).
        quality_mu : float
            Mean of the normally distributed quality score of arriving products.
        quality_std : float
            Standard deviation of the quality score of arriving products.
        disassembly_mu : float
            Mean disassembly time.
        disassembly_std : float
            Standard deviation of disassembly time.
        insp_slope : float
            Slope parameter for the logistic inspection time function.
        insp_inflection : float
            Inflection point of the logistic inspection time function.
        insp_time_min : float
            Minimum inspection time.
        insp_time_max : float
            Maximum inspection time.
    """
    def __init__(self, plant_data, config, seed=None):
        """
        Initialize the JobManager with plant structure and configuration parameters.

        Parameters
        ----------
        plant_data : dict
            Data describing the plant layout and product configurations.
        config : dict
            Simulation parameters such as arrival rates, timing constants, etc.
        seed : int, numpy.random.SeedSequence or None
            Seed for random number generator.
        """
        # own random number generator for reproducibility
        self.rng = np.random.default_rng(seed)

        self.product_configs = {}
        for m, cfg in plant_data["product_configs"].items():
            self.product_configs[int(m)] = {
                "proc_time_new":       np.array(cfg["proc_time_new"]),
                "proc_time_recycled":  np.array(cfg["proc_time_recycled"]),
            }

        # Sequence-dependent setup time matrix: shape (P, P, Q).
        # setup_time_matrix[from_product][to_product][stage] gives the changeover
        # cost when transitioning from from_product to to_product at a given stage.
        self._setup_time_matrix = np.array(plant_data["setup_time"])

        self.product_ids = list(self.product_configs.keys())

        # Optional product-type weights for the arrival process.
        # When provided in config as a list aligned with product_ids order,
        # arrivals are drawn from that distribution instead of uniformly.
        raw_weights = config.get('product_weights', None)
        if raw_weights is not None:
            w = np.array(raw_weights, dtype=float)
            self._product_weights = w / w.sum()  # normalise in case of rounding
        else:
            self._product_weights = None  # uniform

        self.N = plant_data['N']
        self.Q = plant_data['Q']
        self.machines_per_stage = plant_data['machines_per_stage']

        # Precompute the stage recovery effort matrix: shape (N, Q).
        # _stage_recov_matrix[j-1, k] = exp(-1/Q + exp(-j*k)) for j=1..N, k=0..Q-1.
        # These are processing-time multipliers, not probabilities -- see
        # _stage_recovery_prob() for why they exceed 1 at the first stage.
        # Avoids recreating np.arange and recomputing exp() on every get_stage_time call.
        j = np.arange(1, self.N + 1)
        self._stage_recov_matrix = np.stack([
            np.exp(-1 / self.Q + np.exp(-j * k)) for k in range(self.Q)
        ], axis=1)  # shape (N, Q)

        self.arrival_rate   = config['arrival_rate']
        self.max_jobs       = config['max_jobs']
        self.quality_mu     = config['quality_mu']
        self.quality_std    = config['quality_std']
        self.disassembly_mu = config['disassembly_mu']
        self.disassembly_std = config['disassembly_std']
        self.insp_slope      = config['insp_slope']
        self.insp_inflection = config['insp_inflection']
        self.insp_time_min   = config['insp_time_min']
        self.insp_time_max   = config['insp_time_max']

        # Stochastic processing times: coefficient of variation (CV = σ/μ).
        # When > 0, actual processing times are sampled from a lognormal distribution
        # at machine assignment. When 0, processing times are deterministic (default).
        self.proc_time_cv    = config.get('proc_time_cv', 0.0)

        # Partial observability of component condition. Post-disassembly inspection
        # establishes which recovered components are reusable, but that verdict is
        # itself uncertain: a part can look serviceable and fail on installation, or
        # be discarded although it would have worked. Each component's *observed*
        # reuse flag is therefore flipped with this probability, while the true flag
        # continues to drive the realised processing time.
        # 0.0 (default) reproduces the fully observable environment; 0.5 makes the
        # observation carry no information about the true condition.
        self.inspection_error = config.get('inspection_error', 0.0)

        # Rework after a failed installation. Probability that a completed
        # operation must be repeated, scaled by the job's recycled share; see
        # ``requires_rework``. 0.0 (default) disables rework entirely.
        self.rework_prob = config.get('rework_prob', 0.0)
        self.max_rework  = config.get('max_rework', 2)

        self.time = 0
        self.next_arrival = 0
        self.next_job_id = 0

        self._queues = None
        self.job_queue = []
        self._finished_jobs = []
        self._process_log = []

    def reset(self, seed=None):
        """
        Resets the job manager to its initial state for a new simulation episode.
        Clears queues, logs, and counters.

        Parameters
        ----------
        seed : int, numpy.random.SeedSequence or None
            If given, re-initializes the RNG; otherwise the stream continues.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.time = 0.0
        self.next_arrival = self._sample_next_arrival(0.0)
        self.next_job_id = 0
        self.job_queue = []
        self._finished_jobs = []
        self._process_log = []

        # waiting queues of each phase/ stage
        self._queues = {
            "DA": [],
            "Insp": [],
            **{f"S{q + 1}": [] for q in range(self.Q)}
        }

    def _sample_next_arrival(self, previous):
        """
        Samples the next job arrival time of the Poisson process.

        Parameters
        ----------
        previous : float
            Timestamp of the preceding arrival (0 at episode start).

        Returns
        -------
        float
            Timestamp for the next job arrival.
        """
        return previous + self.rng.exponential(1.0 / self.arrival_rate)

    def handle_job_arrivals(self, time):
        """
        Handles job arrivals up to the given simulation time.

        Every arrival due since the last call is released, none after
        ``max_jobs``. Jobs keep their exact arrival time and can be processed
        from the current step on.

        Parameters
        ----------
        time : float
            Current simulation time.
        """
        self.time = time
        while self.time >= self.next_arrival and self.next_job_id < self.max_jobs:
            m = self.rng.choice(self.product_ids, p=self._product_weights)
            sd = self.rng.normal(loc=self.quality_mu, scale=self.quality_std)
            job = Job(self.next_job_id, m, sd, self.next_arrival, self.product_configs[m],
                      self.quality_mu, self.quality_std)
            self.next_job_id += 1
            self.draw_operation_randomness(job)

            if job.is_high_quality():
                job.tta = 0
                self._process_log.append((job.id, job.arrival_time, job.product_id, np.ones(self.N), []))
                self._finished_jobs.append(job)
            elif job.is_scrap_quality():
                job.new_part_prob = np.full(self.N, 1.0)
                job.recycle_prob = np.zeros(self.N)
                # Scrap products carry no recovered components, so there is
                # nothing for the inspection to be wrong about.
                job.recycle_prob_est = job.recycle_prob.copy()
                job.advance_stage()
                self.job_queue.append(job)
                self._queues["S1"].append(job)
            else:
                job.recycle_prob = self.rng.binomial(1, .75 ** (m + 1), self.N)
                job.new_part_prob = 1 - job.recycle_prob
                job.recycle_prob_est = self._observed_recycle_prob(job.recycle_prob)
                dis_time = self.rng.normal(loc=self.disassembly_mu, scale=self.disassembly_std)
                job.stage_remaining = dis_time
                job.disassembly_start = self.time
                self.job_queue.append(job)
                self._queues["DA"].append(job)

            self.next_arrival = self._sample_next_arrival(self.next_arrival)

    def draw_operation_randomness(self, job):
        """
        Draw the processing-time noise and rework outcomes of a job's operations.

        Everything random about a job is drawn when it arrives, so that job ``n``
        is the same under every scheduler for a given seed. A job performs at
        most ``Q + max_rework`` operations; operation ``stage_k + rework_count``
        uses the entry at that index.

        Parameters
        ----------
        job : Job
            The job to equip with ``proc_noise`` and ``rework_draw``.
        """
        n_operations = self.Q + self.max_rework
        # Lognormal factors with mean 1 and CV = proc_time_cv (all 1 for CV = 0):
        # sigma^2 = ln(1 + CV^2), mu = -sigma^2 / 2
        sigma_ln = np.sqrt(np.log1p(self.proc_time_cv ** 2))
        job.proc_noise = self.rng.lognormal(-0.5 * sigma_ln ** 2, sigma_ln, n_operations)
        job.rework_draw = self.rng.random(n_operations)

    def requires_rework(self, job, stage_k):
        """
        Decide whether a completed operation has to be repeated.

        A recovered component that passed inspection can still fail when it is
        actually installed. The probability scales with how much of the product
        is reused, so jobs with more recycled content are more likely to need
        rework -- and no scheduler can predict which ones, because the fault is
        only observable after the operation. The underlying uniform draw is made
        at arrival (``draw_operation_randomness``).

        Returns False for every job when ``rework_prob`` is 0 (default), which
        leaves the environment's dynamics unchanged.
        """
        if self.rework_prob <= 0.0:
            return False
        if job.recycle_prob is None:
            return False
        # Cap the number of repeats so a pathological job cannot occupy a
        # bottleneck indefinitely.
        if getattr(job, "rework_count", 0) >= self.max_rework:
            return False
        recycled_share = float(np.mean(job.recycle_prob))
        draw = job.rework_draw[stage_k + job.rework_count]
        return bool(draw < self.rework_prob * recycled_share)

    def _observed_recycle_prob(self, true_recycle_prob):
        """
        Return the inspection's verdict on which components are reusable.

        Each component's flag is independently flipped with probability
        ``inspection_error``, so the observation is unbiased but individually
        unreliable. With ``inspection_error = 0`` the verdict is exact and the
        environment is fully observable, which is the default.
        """
        if self.inspection_error <= 0.0:
            return true_recycle_prob.copy()
        flip = self.rng.binomial(1, self.inspection_error, self.N)
        return np.abs(true_recycle_prob - flip)

    def _base_stage_time(self, job, k, last_product_type=None, use_estimate=False):
        """
        Compute the deterministic (expected) processing time for a job at stage k.

        This is the base calculation shared by both the stochastic sampler
        (``get_stage_time``) and the deterministic estimator
        (``get_stage_time_estimate``).

        Parameters
        ----------
        job : Job
            The job object.
        k : int
            The 0-based stage index.
        last_product_type : int or None
            Product type of the last job on the target machine (for setup cost).

        Returns
        -------
        base_proc : float
            Deterministic base processing time (raw + recycled components).
        setup : float
            Sequence-dependent setup time.
        """
        proc_time_new      = job.cfg["proc_time_new"]
        proc_time_recycled = job.cfg["proc_time_recycled"]
        stage_recov_prob   = np.array(self._stage_recovery_prob(np.arange(1, self.N + 1), k))

        from_p = last_product_type if last_product_type is not None else job.product_id
        setup = self._setup_time_matrix[from_p, job.product_id, k]

        # Scheduling decisions are made on the inspection's verdict; the realised
        # processing time follows the true component condition. The two coincide
        # unless inspection_error > 0.
        recycle = job.recycle_prob
        if use_estimate:
            est = getattr(job, "recycle_prob_est", None)
            if isinstance(est, np.ndarray):
                recycle = est
        new_part = 1 - recycle

        raw = np.sum(new_part * proc_time_new[k])
        rec = np.sum(recycle * stage_recov_prob * proc_time_recycled[k])
        return raw + rec, setup

    def get_stage_time(self, job, k, last_product_type=None):
        """
        Compute the actual processing time for a job at a given stage.

        When ``proc_time_cv > 0``, the base processing time is multiplied by the
        job's lognormal noise factor for this operation, so it is lognormal with
        the deterministic value as mean and ``proc_time_cv`` as coefficient of
        variation. Setup time is always deterministic. When ``proc_time_cv == 0``
        the result is fully deterministic.

        This is the realised time and belongs to **machine assignment**. For
        observations, rankings, and reward shaping use
        ``get_stage_time_estimate`` instead.

        Uses the *true* component condition. Under ``inspection_error > 0`` this
        differs from what any scheduler could have known beforehand, which is the
        point: the cost of a decision is revealed only once it is executed.

        Parameters
        ----------
        job : Job
            The job object.
        k : int
            The 0-based stage index.
        last_product_type : int or None
            Product type of the last job on the target machine (for setup cost).

        Returns
        -------
        float
            Total processing time at stage k, including sequence-dependent setup.
        """
        base_proc, setup = self._base_stage_time(job, k, last_product_type)

        if self.proc_time_cv > 0:
            base_proc *= job.proc_noise[k + job.rework_count]

        return base_proc + setup

    def get_stage_time_estimate(self, job, k, last_product_type=None):
        """
        Compute the deterministic (expected) processing time for a job at stage k.

        Use this for observations, SRPT rankings, reward shaping potentials, and
        anywhere else the agent or heuristic needs a stable, non-stochastic estimate.

        Built from the inspection's verdict on component condition, so every
        scheduler -- learned or heuristic -- plans on the same information. With
        ``inspection_error = 0`` and ``proc_time_cv = 0`` this equals the value
        ``get_stage_time`` returns; otherwise it is what a scheduler can know
        rather than what will actually happen.

        Parameters
        ----------
        job : Job
            The job object.
        k : int
            The 0-based stage index.
        last_product_type : int or None
            Product type of the last job on the target machine (for setup cost).

        Returns
        -------
        float
            Deterministic total processing time (base + setup).
        """
        base_proc, setup = self._base_stage_time(job, k, last_product_type,
                                                 use_estimate=True)
        return base_proc + setup

    def get_remaining_pipeline_time(self, job, from_stage_k):
        """
        Estimate the total remaining processing time for a job from a given stage onwards.

        Uses the deterministic ``get_stage_time_estimate`` so that the result is a
        stable, machine-independent estimate suitable for relative ranking across
        jobs in the same queue (SRPT-style).

        Parameters
        ----------
        job : Job
            The job to evaluate.
        from_stage_k : int
            0-based stage index from which to start accumulating remaining time.

        Returns
        -------
        float
            Sum of estimated processing times for stages ``from_stage_k`` through ``Q-1``.
        """
        return sum(self.get_stage_time_estimate(job, k) for k in range(from_stage_k, self.Q))

    def _stage_recovery_prob(self, j, k):
        """
        Returns the precomputed recovery effort factors for all N components at stage k.

        Despite the historical name, these are multipliers on recycled-component
        processing time, not probabilities: they are not bounded by 1. At the first
        stage (k=0) the factor is exp(1 - 1/Q) for every component -- 2.12 for Q=4 --
        because incoming recovered parts of unknown condition need cleaning,
        decontamination and assessment. From k=1 onwards it falls to roughly 0.78-1.13
        and decays with both component index and stage, as downstream work becomes more
        targeted.

        Parameters
        ----------
        j : ndarray
            Array of component indices (ignored; kept for API compatibility).
        k : int
            Stage index.

        Returns
        -------
        ndarray
            Recovery effort factor per component at stage k, shape (N,).
        """
        return self._stage_recov_matrix[:, k]

    def get_inspection_time(self, job):
        """
        Computes inspection time for a job based on its recoverability.

        Parameters
        ----------
        job : Job
            The job to be inspected.

        Returns
        -------
        float
            Inspection time.
        """
        return self.insp_time_min + (self.insp_time_max - self.insp_time_min) / (
            1 + np.exp(-self.insp_slope * (np.mean(job.recycle_prob) - self.insp_inflection))
        )

    def get_queue(self, stage):
        """
        Returns the queue of jobs waiting at a specific stage.

        Parameters
        ----------
        stage : str
            Stage identifier.

        Returns
        -------
        list
            List of jobs at the given stage.
        """
        return self._queues.get(stage, [])

    def get_queues(self):
        """
        Returns a shallow copy of all queues in the system.

        Returns
        -------
        dict
            Dictionary of stage queues.
        """
        return {stage: list(q) for stage, q in self._queues.items()}

    def get_queue_length(self, stage):
        """
        Returns the number of jobs in the queue for a given stage.

        Parameters
        ----------
        stage : str
            Stage identifier.

        Returns
        -------
        int
            Number of jobs in the stage queue.
        """
        return len(self._queues.get(stage, []))

    def enqueue_job(self, stage, job):
        """
        Adds a job to the end of the queue for the given stage.

        Parameters
        ----------
        stage : str
            Stage identifier.
        job : Job
            The job to enqueue.
        """
        self._queues[stage].append(job)

    def pop_next_job(self, stage):
        """
        Removes and returns the first job from the queue at the given stage.

        Used for auto-assigned stages (DA, Inspection) where FIFO ordering
        is always correct and there is no agent choice.

        Parameters
        ----------
        stage : str
            Stage identifier.

        Returns
        -------
        Job or None
            The next job, or None if the queue is empty.
        """
        if self._queues[stage]:
            return self._queues[stage].pop(0)
        return None

    def push_job_front(self, stage, job):
        """
        Re-insert a job at the front of the queue.

        Used as a safety fallback when a machine became unavailable between
        the action mask being computed and the step being executed.

        Parameters
        ----------
        stage : str
            Stage identifier.
        job : Job
            The job to re-insert.
        """
        self._queues[stage].insert(0, job)

    def pop_job_at(self, stage, idx):
        """
        Removes and returns the job at position ``idx`` from the queue.

        Used in agent-controlled stages (S1..SQ) so that the agent's
        job_idx selection is actually respected during execution.

        Parameters
        ----------
        stage : str
            Stage identifier.
        idx : int
            Zero-based position of the job to remove.

        Returns
        -------
        Job or None
            The job at the given position, or None if the index is out of range.
        """
        queue = self._queues[stage]
        if 0 <= idx < len(queue):
            return queue.pop(idx)
        return None

    def record_finished_job(self, job):
        """
        Records a finished job for later analysis.

        Parameters
        ----------
        job : Job
            The completed job.
        """
        self._finished_jobs.append(job)

    def get_finished_jobs(self):
        """
        Returns a list of all finished jobs.

        Returns
        -------
        list of Job
            Finished jobs.
        """
        return self._finished_jobs

    def log_process_entry(self, job):
        """
        Logs a job's entry into the process for tracking and analysis.

        Parameters
        ----------
        job : Job
            The job to log.
        """
        self._process_log.append((
            job.id,
            job.arrival_time,
            job.product_id,
            job.recycle_prob.copy(),    # defensive copy
            job.stages.copy(),          # defensive copy
        ))

    def calc_avg_lead_time(self):
        """
        Calculate the average lead time of the processed jobs in the process log.

        Lead time is defined as the time from job arrival to the end of the last
        recorded stage. High-quality jobs leave the plant without processing; they
        have no stages and are excluded, since no scheduling decision affects them.
        Jobs still in the plant are not in the log and hence not included.

        Returns
        -------
        float
            Average lead time, or 0.0 if no processed job has been logged.
        """
        lead_times = []
        for (job_id, arrival_time, product_id, recycle_prob, stages) in self.get_process_log():
            if not stages:
                continue
            last_stage = stages[-1]
            finish_time = last_stage[1] + last_stage[2]  # start_time + duration
            lead_times.append(finish_time - arrival_time)

        if not lead_times:
            return 0.0
        return sum(lead_times) / len(lead_times)

    def calc_windowed_throughput(self, current_time, time_step, window_steps=10):
        """
        Calculate throughput (jobs completed per unit time) over a given step window.

        Parameters
        ----------
        current_time : float
            Current simulation time.
        time_step : float
            Duration of one simulation step.
        window_steps : int, optional
            Number of time steps in the sliding window.

        Returns
        -------
        float
            Jobs completed per unit time in the given window.
        """
        if not self.get_process_log():
            return 0.0

        window_duration = window_steps * time_step
        window_start_time = max(0.0, current_time - window_duration)
        completed_in_window = 0

        for (_, _, _, _, stages) in self.get_process_log():
            if not stages:
                continue
            last_stage_start, last_stage_duration = stages[-1][1], stages[-1][2]
            completion_time = last_stage_start + last_stage_duration

            if window_start_time <= completion_time <= current_time:
                completed_in_window += 1

        return completed_in_window / window_duration

    def get_process_log(self):
        """
        Returns the process log of all jobs that entered the system.

        Returns
        -------
        list of tuple
            Each entry contains job ID, arrival time, product ID, recycle_prob, and stages.
        """
        return self._process_log
