from .machine import Machine
import numpy as np

class MachineManager:
    """
    Manages machines involved in the manufacturing process, including disassembly,
    processing stages, and inspection, handling failures, job assignment, and progress tracking.

    Attributes
    ----------
    failure_prob : float
        Probability that a machine fails during a given time step.
    repair_time_mu : float
        Mean repair time for a machine failure.
    repair_time_sig : float
        Standard deviation of the repair time.
    Q : int
        Number of processing stages in the plant.
    machines_per_stage : list of int
        Number of machines allocated per production stage.
    job_manager : JobManager
        Reference to the job manager handling job queues and scheduling.
    machines : dict
        Dictionary mapping stage labels (e.g., 'DA', 'S1', 'Insp') to lists of Machine objects.
    """

    def __init__(self, plant_data, config, job_manager, seed=None):
        """
        Initialize the MachineManager with plant data, configuration, and job manager.

        Parameters
        ----------
        plant_data : dict
            Dictionary containing plant configuration, including 'Q' and 'machines_per_stage'.
        config : dict
            Configuration parameters such as failure probabilities and repair times.
        jobManager : JobManager
            Instance managing job queues and scheduling.
        seed : int, numpy.random.SeedSequence or None
            Seed of the generator that seeds the individual machines.
        """
        self.main_rng = np.random.default_rng(seed)

        self.failure_prob = config['failure_prob']
        self.repair_time_mu = config['repair_time_mu']
        self.repair_time_sig = config['repair_time_sig']
        # Weibull degradation model parameters (optional; override exponential model when set).
        self.weibull_beta = config.get('weibull_beta', None)
        self.weibull_eta  = config.get('weibull_eta',  None)

        # handling of machines in the manufacturing process
        self.Q = plant_data['Q']
        self.machines_per_stage = plant_data['machines_per_stage']

        self.job_manager = job_manager
        self._create_machines()

    def _create_machines(self):
        """
        Instantiate and initialize Machine objects for all stages including Disassembly (DA)
        and Inspection (Insp), plus all production stages.
        """

        def new_seed():
            return self.main_rng.integers(0, 2 ** 32 - 1)

        def make_machine(label):
            return Machine(
                label, self.failure_prob, self.repair_time_mu, self.repair_time_sig,
                new_seed(), weibull_beta=self.weibull_beta, weibull_eta=self.weibull_eta,
            )

        self.machines = {
            "DA":   [make_machine("DA")],
            "Insp": [make_machine("Insp")],
        }
        for stage_id in range(self.Q):
            stage_label = f"S{stage_id + 1}"
            self.machines[stage_label] = [
                make_machine(f"{stage_label}-M{i}")
                for i in range(self.machines_per_stage[stage_id])
            ]

    def reset(self, seed=None):
        """
        Reset the machine setup by re-creating all machines.

        Parameters
        ----------
        seed : int or numpy.random.SeedSequence, optional
            If provided, re-initializes the RNG for reproducible resets.
        """
        if seed is not None:
            self.main_rng = np.random.default_rng(seed)
        self._create_machines()

    def handle_failures(self, current_time, time_step):
        """
        Check and handle potential machine failures across all stages.

        Parameters
        ----------
        current_time : float
            Current simulation time.
        time_step : float
            Time step increment used for failure probability calculation.
        """
        for stage_machines in self.machines.values():
            for machine in stage_machines:
                machine.maybe_fail(current_time, time_step)

    def process_disassembly(self, time, time_step):
        """
        Process jobs on the Disassembly (DA) machine stage, assigning new jobs and advancing finished jobs.

        Parameters
        ----------
        time : float
            Current simulation time.
        time_step : float
            Time step increment for job progress.
        """
        da_machine = self.get_machines_by_stage("DA")[0]

        if da_machine.is_available() and self.job_manager.get_queue("DA"):
            job = self.job_manager.pop_next_job("DA")
            da_machine.assign_job(job, time)

        finished_job = da_machine.update(time, time_step)
        if finished_job:
            duration = time - da_machine.start_time
            finished_job.add_stage("DA", da_machine.start_time, duration, "DA")
            finished_job.advance_stage()
            finished_job.current_time = time
            self.job_manager.enqueue_job("S1", finished_job)

    def advance_stage_machines(self, time, time_step):
        """
        Update and advance jobs on all production stage machines, handling job completion and progression.

        Parameters
        ----------
        time : float
            Current simulation time.
        time_step : float
            Time step increment for job progress.

        Returns
        -------
        stage_completions : dict[str, int]
            Mapping of stage label (e.g. ``"S3"``) to the number of job completions
            at that stage this step.  Only stages with at least one completion appear.
        stage_completed_jobs : dict[str, list[Job]]
            Mapping of stage label to the list of jobs that finished this step,
            in the same order as they completed.  Provided so the environment can
            read per-job attributes (e.g. ``assigned_rank_norm``) before jobs are
            routed onward.
        """
        stage_completions: dict[str, int] = {}
        stage_completed_jobs: dict[str, list] = {}
        # Advance jobs on machines
        for stage_id in range(self.Q):
            stage_label = f"S{stage_id + 1}"
            for i, machine in enumerate(self.get_machines_by_stage(stage_label)):
                finished_job = machine.update(time, time_step)
                if finished_job:
                    stage_completions[stage_label] = stage_completions.get(stage_label, 0) + 1
                    stage_completed_jobs.setdefault(stage_label, []).append(finished_job)
                    duration = time - machine.start_time
                    finished_job.add_stage(stage_label, machine.start_time, duration, machine.label)
                    finished_job.current_time = time

                    # Rework: a recovered component that the inspection passed can
                    # still fail on installation, and the fault only shows once the
                    # operation has been performed. The job then re-enters the same
                    # stage. Unlike processing-time noise this is discrete and
                    # unforeseeable, so it invalidates a multi-step plan rather than
                    # merely perturbing its durations.
                    if self.job_manager.requires_rework(finished_job, stage_id):
                        finished_job.rework_count = getattr(finished_job, "rework_count", 0) + 1
                        self.job_manager.enqueue_job(stage_label, finished_job)
                        continue

                    finished_job.advance_stage()
                    if finished_job.stage_index == self.Q:
                        finished_job.stage_remaining = self.job_manager.get_inspection_time(finished_job)
                        finished_job.inspection_start = time
                        self.job_manager.enqueue_job("Insp", finished_job)
                    else:
                        next_stage = f"S{finished_job.stage_index + 1}"
                        self.job_manager.enqueue_job(next_stage, finished_job)
        return stage_completions, stage_completed_jobs

    def process_inspection(self, time, time_step):
        """
        Process jobs on the Inspection (Insp) machine stage, assigning new jobs and finalizing completed jobs.

        Parameters
        ----------
        time : float
            Current simulation time.
        time_step : float
            Time step increment for job progress.
        """
        # Advance Insp machine
        insp_machine = self.get_machines_by_stage("Insp")[0]

        if insp_machine.is_available() and self.job_manager.get_queue("Insp"):
            job = self.job_manager.pop_next_job("Insp")
            insp_machine.assign_job(job, time)

        finished_job = insp_machine.update(time, time_step)
        if finished_job:
            duration = time - insp_machine.start_time
            finished_job.add_stage("Insp", insp_machine.start_time, duration, "Insp")
            finished_job.finish_time = time
            self.job_manager.log_process_entry(finished_job)
            self.job_manager.record_finished_job(finished_job)

    def calc_total_machine_idle_time(self):
        """
        Calculate total idle time accumulated by all machines.

        Returns
        -------
        float
            Sum of idle durations across all machines.
        """
        total_idle_time = 0.0
        for machine in self.get_all_machines():
            for start, end in machine.idle_periods:
                total_idle_time += end - start
        return total_idle_time

    def calc_windowed_machine_idle_ratio(self, time, time_step, window = 3):
        """
        Calculate the ratio of machine idle time over a given sliding time window.

        Parameters
        ----------
        time : float
            Current simulation time.
        time_step : float
            Duration of one simulation step.
        window : int
            Number of steps in the window.

        Returns
        -------
        float
            Idle ratio in [0, 1], averaged over all machines in the given window.
        """
        window_start = max(0.0, time - window * time_step)
        total_idle_in_window = 0.0
        total_machine_time_available = 0.0

        for machine in self.get_all_machines():
            # Total possible time this machine could have been working in this window
            total_machine_time_available += (time - window_start)

            # Sum idle time overlapping with the window
            for start, end in machine.idle_periods:
                overlap_start = max(start, window_start)
                overlap_end = min(end, time)
                if overlap_end > overlap_start:
                    total_idle_in_window += overlap_end - overlap_start

        if total_machine_time_available == 0:
            return 0.0  # Avoid division by zero

        return total_idle_in_window / total_machine_time_available

    @property
    def max_machines_per_stage(self):
        """Return the maximum number of machines assigned to any single production stage."""
        return max(self.machines_per_stage)

    @property
    def number_of_stages(self):
        """Return the total number of production stages (excluding DA and Insp)."""
        return self.Q

    def get_machine_by_stage_and_index(self, stage, idx):
        """
        Retrieve a machine by its production stage and index within that stage.

        Parameters
        ----------
        stage : str
            Label of the stage (e.g., "S1", "DA", "Insp").
        idx : int
            Index of the machine within the stage's machine list.

        Returns
        -------
        Machine
            The Machine object at the specified stage and index.

        Raises
        ------
        KeyError
            If the stage does not exist.
        IndexError
            If the index is out of bounds for the stage's machine list.
        """
        if stage not in self.machines:
            raise KeyError(f"Stage '{stage}' does not exist.")

        stage_machines = self.machines[stage]

        if not (0 <= idx < len(stage_machines)):
            raise IndexError(f"Index {idx} is out of bounds for stage '{stage}'.")

        return stage_machines[idx]

    def get_machines_by_stage(self, stage):
        """
        Get a list of machines for a specific production stage.

        Parameters
        ----------
        stage : str
            Label of the stage (e.g., "S1", "DA", "Insp").

        Returns
        -------
        list of Machine
            List of Machine objects in the specified stage.

        Raises
        ------
        KeyError
            If the stage is not found.
        """
        if stage not in self.machines:
            raise KeyError(f"Stage '{stage}' not found in machines.")
        return self.machines[stage]

    def get_all_machines_grouped_by_stage(self):
        """
        Get all machines grouped by their respective stages.

        Returns
        -------
        dict
            Dictionary mapping stage labels to lists of Machine objects.
        """
        return {stage: list(machines) for stage, machines in self.machines.items()}

    def get_all_machines(self):
        """
        Get a flat list of all machines across all stages.

        Returns
        -------
        list of Machine
            List containing all Machine objects.
        """
        return [machine for machines in self.machines.values() for machine in machines]

    def get_all_machine_labels(self):
        """
        Get a list of all machine labels across the plant stages, including Disassembly and Inspection.

        Returns
        -------
        list of str
            List of machine labels as strings.
        """
        machine_labels = ["DA"]
        for stage_id in range(self.number_of_stages):
            for machine_id in range(self.machines_per_stage[stage_id]):
                machine_labels.append(f"S{stage_id + 1}-M{machine_id}")
        machine_labels.append("Insp")
        return machine_labels
