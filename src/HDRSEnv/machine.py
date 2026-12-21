import numpy as np

class Machine:
    """
    A class representing a machine in a manufacturing system with stochastic failure and repair behavior.

    This class models the assignment and execution of jobs on a machine that can randomly fail
    and recover over time. Two failure models are supported:

    - **Exponential (Poisson process)**: memoryless constant hazard rate, parameterised by
      ``failure_rate`` (failures per unit time). Used when ``weibull_beta`` is None.
    - **Weibull degradation**: increasing hazard rate models wear-out behaviour. The time to
      next failure is sampled from Weibull(shape=``weibull_beta``, scale=``weibull_eta``).
      With ``weibull_beta`` > 1 the failure rate rises with machine age, giving the LSTM agent
      a learnable signal (``age_since_repair``) to anticipate and mitigate upcoming failures.

    Repair times are normally distributed in both models.

    Attributes
    ----------
    label : str
        Unique identifier for the machine, e.g., "S1-M0".

    current_job : Job or None
        The job currently being processed by the machine, or None if idle.

    remaining_time : float
        Remaining processing time for the current job.

    start_time : float or None
        The simulation time when the current job started processing.

    failure_start_time : float or None
        The simulation time when the most recent failure began.

    repair_time_remaining : float
        Time remaining until the current repair is complete.

    busy_periods : list of tuple
        List of (start_time, end_time, job_id) tuples for all job processing intervals.

    idle_periods : list of tuple
        List of (start_time, end_time) tuples when the machine was idle.

    failure_periods : list of tuple
        List of (start_time, end_time) tuples representing failure durations.

    failure_rate : float
        Exponential failure rate λ (failures per unit time). Used only when weibull_beta is None.

    weibull_beta : float or None
        Weibull shape parameter β > 1 for wear-out behaviour. None → exponential model.

    weibull_eta : float or None
        Weibull scale parameter η (characteristic life in simulation time units).

    age_since_repair : float
        Elapsed simulation time since the last repair (or episode start). Resets to 0 after
        each repair. Observable by the agent to anticipate wear-out failures.

    repair_mu : float
        Mean repair time for the machine after failure (used as μ in the normal distribution).

    repair_sigma : float
        Standard deviation of the normally distributed repair time.

    next_failure_time : float
        Scheduled time for the next failure event.

    last_state_change : float
        Last timestamp when the machine changed state (e.g., became idle, failed, or completed a job).

    is_busy : bool
        Indicates whether the machine is currently processing a job.

    is_failed : bool
        Indicates whether the machine is currently under repair.

    last_product_type : int or None
        Product type of the most recently completed job, or None if no job has
        finished on this machine yet (cold start). Used to look up the
        sequence-dependent setup time for the next assignment.
    """

    def __init__(self, label, failure_prob, repair_time_mu, repair_time_sig, seed,
                 weibull_beta=None, weibull_eta=None):
        """
        Initialize a Machine object representing a processing unit in a manufacturing system.

        Parameters
        ----------
        label : str
            Unique identifier for the machine, e.g., "S1-M0" or "DA".

        failure_prob : float
            Exponential failure rate λ per unit time. Used only when weibull_beta is None.
            Set to 0.0 to disable failures entirely.

        repair_time_mu : float
            Mean repair time after a failure (normal distribution mean).

        repair_time_sig : float
            Standard deviation of the normally distributed repair time.

        seed : int
            Seed for the machine's private RNG for reproducibility.

        weibull_beta : float or None
            Weibull shape parameter β. When provided (with weibull_eta), the Weibull
            degradation model is used instead of the exponential model. β > 1 produces
            an increasing hazard rate (wear-out), making failures predictable from
            machine age and learnable by an LSTM agent.

        weibull_eta : float or None
            Weibull scale parameter η (characteristic life). E[T] = η × Γ(1 + 1/β).
        """
        # own random number generator for reproducibility
        self.rng = np.random.default_rng(seed)
        self.label = label
        self.current_job = None
        self.remaining_time = 0
        self.start_time = None
        self.failure_start_time = None
        self.repair_time_remaining = 0

        self.busy_periods = []   # List of (start_time, end_time, job_id)
        self.idle_periods = []   # List of (start_time, end_time)
        self.failure_periods = []   # List of (start_time, end_time)

        self.failure_rate = failure_prob
        self.weibull_beta = weibull_beta
        self.weibull_eta = weibull_eta
        self.repair_mu = repair_time_mu
        self.repair_sigma = repair_time_sig
        self.age_since_repair = 0.0   # elapsed time since last repair; resets after each repair
        self.schedule_next_failure(0.0)

        self.last_state_change = 0
        self.is_busy = False
        self.is_failed = False
        self.last_product_type = None  # set when a job completes; drives setup-time lookup

    def assign_job(self, job, current_time):
        """
        Assign a job to the machine and update idle time if previously idle.

        Parameters
        ----------
        job : Job
            The job to be assigned.
        current_time : float
            The current simulation time.
        """
        if not self.is_busy:
            self.idle_periods.append((self.last_state_change, current_time))
        self.current_job = job
        self.remaining_time = job.stage_remaining
        self.start_time = current_time
        self.last_state_change = current_time
        self.is_busy = True

    def maybe_fail(self, current_time, time_step):
        """
        Update the machine's failure status based on the current simulation time.

        This method handles both failure occurrence and recovery:

        - If the machine is currently failed, it decrements the remaining repair time.
          When the repair is complete, the machine is marked as operational again, and
          the next failure time is scheduled.
        - If the machine is not failed and the current time exceeds the next scheduled
          failure time (based on an exponential distribution), a failure is triggered.
          The repair duration is sampled from a normal distribution.

        If the machine is processing a job when a failure occurs, the job remains attached
        but is paused. The current busy period is truncated and recorded up to the failure time.

        Parameters
        ----------
        current_time : float
            The current simulation time.

        time_step : float
            The time increment for this simulation step, used to decrement ongoing repair time.

        Notes
        -----
        - The next failure time is sampled using an exponential distribution after each recovery.
        - Repair times are normally distributed but clamped to a minimum of 0.1 time units.
        - Call this method at every simulation step to ensure accurate failure modeling.
        """
        if self.is_failed:
            return  # Repair in progress — update() handles decrement and recovery

        if current_time >= self.next_failure_time:
            self.is_failed = True
            self.failure_start_time = current_time
            self.repair_time_remaining = max(0.1, self.rng.normal(self.repair_mu, self.repair_sigma))
            self.last_state_change = current_time

            if self.is_busy:
                # Pause job (do not clear it)
                self.busy_periods.append((self.start_time, current_time, self.current_job.id))

    def update(self, current_time, time_step):
        """
        Advance the machine's internal state by one simulation time step.

        This method handles:
        - The progression of job processing if the machine is operational.
        - The decrement of repair time if the machine is currently failed.
        - The detection and handling of job completion.
        - Recording of busy periods and state transitions.

        Parameters
        ----------
        current_time : float
            The current simulation time.

        time_step : float
            The time increment to advance the simulation by.

        Returns
        -------
        Job or None
            The finished job if it completed during this time step, otherwise None.

        Notes
        -----
        - If the machine is under repair, no processing is done.
        - If a job finishes during this step, it is removed from the machine and recorded.
        - This method does not handle failure initiation; `maybe_fail` should be called separately.
        """
        if self.is_failed:
            self.repair_time_remaining -= time_step
            if self.repair_time_remaining <= 0:
                self.is_failed = False
                self.failure_periods.append((self.failure_start_time, current_time))
                self.last_state_change = current_time
                self.schedule_next_failure(current_time)  # also resets age_since_repair
            return None

        self.age_since_repair += time_step

        if self.current_job:
            self.remaining_time -= time_step
            if self.remaining_time <= 0:
                end_time = current_time
                self.busy_periods.append((self.start_time, end_time, self.current_job.id))
                finished_job = self.current_job
                self.last_product_type = finished_job.product_id
                self.current_job = None
                self.remaining_time = 0
                self.last_state_change = current_time
                self.is_busy = False
                return finished_job
        return None

    def is_available(self):
        """
        Check whether the machine is available to process a new job.

        Returns
        -------
        bool
            True if the machine is neither busy nor failed, otherwise False.
        """
        return not self.is_busy and not self.is_failed

    def schedule_next_failure(self, current_time):
        """
        Schedule the next machine failure and reset age_since_repair to zero.

        Two failure models are supported:

        - **Weibull** (when ``weibull_beta`` and ``weibull_eta`` are set):
          time-to-failure ~ Weibull(shape=beta, scale=eta).  With beta > 1 the hazard
          rate increases with age, creating a learnable wear-out pattern.
        - **Exponential** (fallback): time-to-failure ~ Exp(rate=failure_rate), the
          memoryless Poisson-process model.

        Parameters
        ----------
        current_time : float
            The current simulation time; next_failure_time is set relative to this.
        """
        self.age_since_repair = 0.0  # new life cycle begins

        if self.weibull_beta is not None and self.weibull_eta is not None:
            # Weibull degradation model: rng.weibull(beta) ~ Weibull(shape=beta, scale=1)
            inter_failure_time = self.rng.weibull(self.weibull_beta) * self.weibull_eta
        elif self.failure_rate > 0.0:
            # Exponential (Poisson process) — backward-compatible model
            inter_failure_time = self.rng.exponential(1.0 / self.failure_rate)
        else:
            # No failures
            self.next_failure_time = float("inf")
            return

        self.next_failure_time = current_time + inter_failure_time

    def force_idle(self, current_time):
        """
        Force the machine to stop processing and record it as idle.

        This is typically called at the end of a simulation to finalize tracking.

        Parameters
        ----------
        current_time : float
            The current simulation time.
        """
        if self.is_busy:
            self.busy_periods.append((self.start_time, current_time, self.current_job.id))
            self.current_job = None
            self.remaining_time = 0
            self.start_time = None
            self.is_busy = False
            self.last_state_change = current_time
