import numpy as np

from HDRSEnv.agents.base_agent import BaseAgent


class SPTAgent(BaseAgent):
    """
    Deterministic baseline agent using Shortest Processing Time (SPT) scheduling.

    Among all currently valid actions, selects the (stage, job) pair whose
    estimated processing time at that stage is smallest. Ties are broken by
    job queue position (FIFO fallback). The machine is auto-selected by the
    environment (minimum setup cost).

    SPT is theoretically optimal for minimising mean completion time on a single
    machine and serves as a strong heuristic baseline in multi-stage settings.
    """

    def select_action(self, obs):
        """
        Select the valid action with the shortest estimated processing time.

        For each non-NOOP available action ``(stage_label, job_idx)``, retrieves
        the job at position ``job_idx`` in the stage queue and computes
        ``get_stage_time_estimate(job, stage_id)``. NOOP is only chosen when no other
        valid action exists.

        Parameters
        ----------
        obs : dict
            Current observation (not used directly; scheduling is based on
            queue and timing information retrieved from the environment).

        Returns
        -------
        int or None
            Index of the selected action in the action lookup table,
            or None if no valid actions are available.
        """
        available_actions = self.env.get_available_actions()
        if not available_actions:
            return None

        def sort_key(action):
            stage_label, job_idx = action
            if stage_label == "NOOP":
                return (np.inf, np.inf)
            stage_id = int(stage_label[1:]) - 1
            queue = self.env.job_manager.get_queue(stage_label)
            if job_idx >= len(queue):
                return (np.inf, job_idx)
            proc_time = self.env.job_manager.get_stage_time_estimate(queue[job_idx], stage_id)
            return (proc_time, job_idx)

        return self._find_action_index(min(available_actions, key=sort_key))
