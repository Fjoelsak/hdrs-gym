"""Setup-aware SRPT agent.

Extends SRPT by incorporating sequence-dependent setup costs into the ranking
key. Standard SRPT ignores changeover times and can schedule a cross-type job
that triggers a 25-minute setup penalty, even when a same-type job is waiting.

Ranking key for action (stage, job_idx):
    key = setup(best_machine -> job) + proc(job, stage) + remaining_pipeline(job, next_stage)

where:
- setup(best_machine -> job): actual setup cost on the machine that the
  environment would assign (minimum-setup machine), using the
  sequence-dependent setup matrix.
- proc(job, stage): base processing time at the current stage *without* setup
  (setup is already accounted for separately).
- remaining_pipeline(job, next_stage): sum of stage times from the *next*
  stage onward, using same-type setup as a neutral estimate (consistent with
  standard SRPT).

This reflects the true effective time-to-completion from the scheduling
decision point, penalising cross-type changeovers while retaining SRPT's
throughput orientation. NOOP is only chosen when no assignment is possible.
"""

import numpy as np

from HDRSEnv.agents.base_agent import BaseAgent


class SetupAwareSRPTAgent(BaseAgent):
    """
    Greedy heuristic that minimises effective remaining processing time,
    including sequence-dependent setup costs at the current stage.

    For each valid (stage, job) pair the agent identifies which machine the
    environment would assign (the one incurring the lowest setup cost), then
    computes:

        key = setup_cost(machine, job, stage)
              + base_proc_time(job, stage)
              + remaining_pipeline_time(job, stage + 1)

    The action with the smallest key is selected. Ties are broken by queue
    position (earlier = better).
    """

    def select_action(self, obs):
        """
        Select the valid action with the lowest effective remaining time.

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

        best_action = min(available_actions, key=self._sort_key)
        return self._find_action_index(best_action)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sort_key(self, action):
        """Return (effective_remaining_time, queue_position) for sorting."""
        stage_label, job_idx = action

        if stage_label == "NOOP":
            return (np.inf, np.inf)

        stage_id = int(stage_label[1:]) - 1   # 0-indexed stage
        queue = self.env.job_manager.get_queue(stage_label)

        if job_idx >= len(queue):
            return (np.inf, job_idx)

        job = queue[job_idx]
        machines = self.env.machine_manager.get_machines_by_stage(stage_label)

        available = [m for m in machines if m.is_available()]
        if not available:
            return (np.inf, job_idx)

        jm = self.env.job_manager
        machine = jm.pick_machine(job, stage_id, available)  # as the env assigns it
        key = jm.get_effective_remaining_time(job, stage_id, machine.last_product_type)
        return (key, job_idx)
