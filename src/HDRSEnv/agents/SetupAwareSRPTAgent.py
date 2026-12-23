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
        machines = self.env.machine_Manager.get_machines_by_stage(stage_label)

        # Identify the machine the env would assign: lowest setup cost.
        best_machine = min(
            (m for m in machines if m.is_available()),
            key=lambda m: self._setup_cost(m, job, stage_id),
            default=None,
        )

        if best_machine is None:
            return (np.inf, job_idx)

        setup = self._setup_cost(best_machine, job, stage_id)
        base_proc = self._base_proc_time(job, stage_id)
        remaining = self.env.job_manager.get_remaining_pipeline_time(
            job, from_stage_k=stage_id + 1
        )

        return (setup + base_proc + remaining, job_idx)

    def _setup_cost(self, machine, job, stage_id):
        """Sequence-dependent setup cost for assigning job to machine at stage_id."""
        from_p = (
            machine.last_product_type
            if machine.last_product_type is not None
            else job.product_id   # cold start: assume same-type (no penalty)
        )
        return self.env.job_manager._setup_time_matrix[from_p, job.product_id, stage_id]

    def _base_proc_time(self, job, stage_id):
        """Base processing time at stage_id (without setup, same-type assumption)."""
        jm = self.env.job_manager
        proc_time_new      = job.cfg["proc_time_new"]
        proc_time_recycled = job.cfg["proc_time_recycled"]
        stage_recov_prob   = np.array(
            jm._stage_recovery_prob(np.arange(1, jm.N + 1), stage_id)
        )
        # Plan on the inspected condition, matching what the environment exposes
        # to the learned policy. Reading job.recycle_prob here would give the
        # heuristic information no scheduler can have when inspection_error > 0.
        recycle = getattr(job, "recycle_prob_est", None)
        if not isinstance(recycle, np.ndarray):
            recycle = job.recycle_prob
        new_part = 1 - recycle

        raw = np.sum(new_part * proc_time_new[stage_id])
        rec = np.sum(recycle * stage_recov_prob * proc_time_recycled[stage_id])
        return raw + rec
