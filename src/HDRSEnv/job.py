class Job:
    """
    Represents a single job in the production system, including both disassembly and assembly stages.

    Attributes:
        id (int): Unique identifier for the job.
        product_id (int): Identifier for the product type.
        sd (float): Quality score of the recycled product.
        high_quality (bool): True if the product's quality is considered high.
        scrap_quality (bool): True if the product's quality is considered scrap.
        arrival_time (float): Time at which the job arrives into the system.
        stages (list): Sequence of (stage_name, start_time, duration, machine_label) tuples.
        stage_index (int): Index of the current stage the job is in; -1 indicates disassembly.
        current_time (float or None): Timestamp of the job's current processing state.
        stage_remaining (float or None): Remaining processing time for the current stage.
        disassembly_start (float or None): Start time of the disassembly stage.
        inspection_start (float or None): Start time of the inspection stage.
        tta (float or None): Total throughput time estimate for the job.
        cfg (dict): Product configuration with keys proc_time_new, proc_time_recycled, setup_time.
        recycle_prob (np.ndarray or None): Per-component probability of being recycled.
        recycle_prob_est (np.ndarray or None): Post-inspection estimate of ``recycle_prob``.
            Equals ``recycle_prob`` unless ``inspection_error > 0``; this is what
            schedulers observe, while ``recycle_prob`` drives the realised time.
        new_part_prob (np.ndarray or None): Per-component probability of needing a new part.
        proc_noise (np.ndarray or None): Processing-time factor per operation,
            indexed by stage index + ``rework_count``.
        rework_draw (np.ndarray or None): Uniform draw per operation that decides
            rework, indexed like ``proc_noise``.
    """

    def __init__(self, job_id, product_id, sd, arrival_time, cfg, quality_mu, quality_std):
        """
        Initializes a Job object with product and quality metadata, as well as timing and config info.

        Args:
            job_id (int): Unique identifier for the job.
            product_id (int): Identifier for the product type.
            sd (float): Sampled quality of the recycled component.
            arrival_time (float): Time the job enters the system.
            cfg (dict): Product-specific configuration (proc_time_new, proc_time_recycled, setup_time).
            quality_mu (float): Mean quality score used to classify component quality.
            quality_std (float): Standard deviation of quality score used in classification.
        """

        # Identification
        self.id = job_id
        self.product_id = product_id

        # Quality evaluation
        self.sd = sd
        self.high_quality = sd > quality_mu + 2 * quality_std
        self.scrap_quality = sd < quality_mu - 2 * quality_std

        # Process tracking
        self.arrival_time = arrival_time
        self.stages = []
        self.stage_index = -1  # current stage index, start with -1 for disassembly
        self.current_time = None
        self.stage_remaining = None
        self.disassembly_start = None
        self.inspection_start = None
        self.tta = None

        # Process properties for time calculation
        self.cfg = cfg
        self.recycle_prob = None    # true condition
        self.recycle_prob_est = None  # inspected condition; what schedulers see
        self.rework_count = 0       # times this job had to repeat a stage
        self.new_part_prob = None
        self.proc_noise = None
        self.rework_draw = None

        # Rank-weighted deferred reward: normalised rank at assignment time (0=shortest).
        # Set by the environment when stage_reward_deferred=True; paid at stage completion.
        self.assigned_rank_norm = None

    def is_high_quality(self):
        """
        Check whether the job's recycled component is of high quality.

        Returns:
            bool: True if quality exceeds upper threshold, False otherwise.
        """
        return self.high_quality

    def is_scrap_quality(self):
        """
        Check whether the job's recycled component is of scrap (very low) quality.

        Returns:
            bool: True if quality falls below lower threshold, False otherwise.
        """
        return self.scrap_quality

    def advance_stage(self):
        """
        Move the job to the next stage in the production process.

        Increments the internal stage index by one. This should be called after a stage is completed.
        """
        self.stage_index += 1

    def add_stage(self, name, start_time, duration, machine_label):
        """
        Record the processing of a stage for this job.

        Args:
            name (str): The name of the processing stage (e.g., 'DA', 'S1', 'Insp').
            start_time (float): The time at which the stage started.
            duration (float): The duration the job spent in the stage.
            machine_label (str): Identifier of the machine/station used for this stage.
        """
        self.stages.append((name, start_time, duration, machine_label))
