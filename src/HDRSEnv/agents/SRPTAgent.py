import numpy as np

from HDRSEnv.agents.base_agent import BaseAgent


class SRPTAgent(BaseAgent):
    """
    Deterministic baseline agent using Shortest Remaining Processing Time (SRPT).

    Among all currently valid actions, selects the (stage, job) pair whose total
    estimated processing time across all remaining production stages (current stage
    included) is smallest. Ties are broken by job queue position. The machine is
    auto-selected by the environment (minimum setup cost).

    SRPT differs from SPT in that it considers the full remaining pipeline rather
    than only the current stage. For jobs waiting at S4 (the last agent-controlled
    stage) SRPT and SPT are equivalent. The difference arises at S1-S3, where
    SRPT can deprioritise a short-S1 job that has long S2-S4 work ahead.
    """

    def select_action(self, obs):
        """
        Select the valid action with the shortest remaining processing time.

        Parameters
        ----------
        obs : dict
            Current observation (not used directly).

        Returns
        -------
        int or None
            Index of the selected action in the action lookup table,
            or None if no valid actions are available.
        """
        available_actions = self.env.get_available_actions()
        if not available_actions:
            return None

        Q = self.env.machine_Manager.number_of_stages

        def sort_key(action):
            stage_label, job_idx = action
            if stage_label == "NOOP":
                return (np.inf, np.inf)
            stage_id = int(stage_label[1:]) - 1
            queue = self.env.job_manager.get_queue(stage_label)
            if job_idx >= len(queue):
                return (np.inf, job_idx)
            job = queue[job_idx]
            remaining = sum(
                self.env.job_manager.get_stage_time_estimate(job, s)
                for s in range(stage_id, Q)
            )
            return (remaining, job_idx)

        return self._find_action_index(min(available_actions, key=sort_key))
