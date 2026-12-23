"""Iterated greedy scheduling agent with sequence-dependent setup awareness.

Iterated greedy (IG) is the reference metaheuristic for flow shop scheduling
with sequence-dependent setup times: Pan et al. (2017) find IG and its hybrids
among the best-performing methods for hybrid flow shops with SDST. It is
included here so the learned policy is compared against the class of method
that the scheduling literature actually recommends for this problem, not only
against single-pass priority rules.

Why the classical formulation does not transfer directly
--------------------------------------------------------
Textbook IG optimises a *complete permutation* of a known job set: it removes
``d`` jobs from an incumbent sequence, greedily reinserts them at their best
positions, and accepts the result if it improves the objective. That assumes
the job set is fixed and the schedule can be evaluated offline.

Here neither holds. Jobs arrive stochastically, processing times are realised
only at assignment, machines fail, and the agent is queried one decision at a
time. IG is therefore applied as a *rolling-horizon* procedure over the action
window: at each decision point it searches for a good ordering of the jobs
currently visible and commits only the first assignment of that ordering, then
re-plans at the next step. This is the standard way of transferring a
permutation metaheuristic to an online dispatching setting.

Objective
---------
A candidate ordering is scored by simulating the setup costs it would incur on
the bottleneck machines, plus the effective remaining time of the jobs it
schedules -- the same quantity SetupAwareSRPT minimises greedily, but summed
over a sequence rather than a single assignment. Lower is better.

Like SetupAwareSRPT, the search plans with a deterministic model of the plant:
current queues, the last product type of each machine, the setup-time matrix of
the plant file, and expected processing times based on the inspected component
condition. It never reads sampled processing times, future arrivals or failure
times. The learned policy observes queue and machine features but not the
setup-time matrix, so it has to learn the effect of setups from experience. IG
differs from SetupAwareSRPT only in looking ahead over an ordering instead of
committing per step.
"""

import numpy as np

from HDRSEnv.agents.base_agent import BaseAgent


class IteratedGreedyAgent(BaseAgent):
    """
    Rolling-horizon iterated greedy over the action window.

    Parameters
    ----------
    env : TTAEnvironment
        Environment to act in.
    horizon : int
        Number of assignments to plan ahead. Longer horizons search a larger
        space at proportionally higher cost per decision.
    iterations : int
        Destruction/reconstruction rounds per decision.
    destruction_size : int
        Number of jobs removed and reinserted per round.
    rng : numpy.random.Generator or None
        Source of randomness for the destruction step.
    """

    def __init__(self, env, horizon=6, iterations=20, destruction_size=2, rng=None):
        super().__init__(env)
        self.horizon = horizon
        self.iterations = iterations
        self.destruction_size = destruction_size
        self.rng = rng if rng is not None else np.random.default_rng(0)

    # ------------------------------------------------------------------
    # Agent interface
    # ------------------------------------------------------------------

    def select_action(self, obs):
        """Plan a short assignment sequence and commit its first action."""
        available = self.env.get_available_actions()
        if not available:
            return None

        candidates = [a for a in available if a[0] != "NOOP"]
        if not candidates:
            return self._find_action_index(available[0])
        if len(candidates) == 1:
            return self._find_action_index(candidates[0])

        # Initial solution: the greedy setup-aware ordering (identical to the
        # SetupAwareSRPT ranking), which IG then tries to improve.
        incumbent = sorted(candidates, key=self._greedy_key)[:self.horizon]
        best = list(incumbent)
        best_cost = self._sequence_cost(best)

        pool = list(candidates)
        for _ in range(self.iterations):
            trial = self._destruct_and_rebuild(best, pool)
            cost = self._sequence_cost(trial)
            if cost < best_cost:
                best, best_cost = trial, cost

        return self._find_action_index(best[0])

    # ------------------------------------------------------------------
    # Search operators
    # ------------------------------------------------------------------

    def _destruct_and_rebuild(self, sequence, pool):
        """Remove d random elements, greedily reinsert them at the best position."""
        seq = list(sequence)
        d = min(self.destruction_size, len(seq))
        if d == 0:
            return seq

        removed_idx = self.rng.choice(len(seq), size=d, replace=False)
        removed = [seq[i] for i in sorted(removed_idx)]
        remaining = [a for i, a in enumerate(seq) if i not in set(removed_idx)]

        # Reinsertion may also draw an action that is not currently in the
        # sequence, which is what lets IG explore beyond the greedy prefix.
        unused = [a for a in pool if a not in seq]
        if unused:
            removed.append(unused[int(self.rng.integers(len(unused)))])

        for action in removed:
            best_pos, best_cost = 0, np.inf
            for pos in range(len(remaining) + 1):
                trial = remaining[:pos] + [action] + remaining[pos:]
                cost = self._sequence_cost(trial)
                if cost < best_cost:
                    best_pos, best_cost = pos, cost
            remaining = remaining[:best_pos] + [action] + remaining[best_pos:]

        return remaining[:self.horizon]

    # ------------------------------------------------------------------
    # Objective
    # ------------------------------------------------------------------

    def _sequence_cost(self, sequence):
        """
        Total effective time of an assignment ordering.

        Setup costs are accumulated against a per-stage model of which product
        type each machine last carried, so an ordering that groups same-type
        jobs is scored lower than one that alternates.
        """
        if not sequence:
            return np.inf

        # Snapshot of the last product type per (stage, machine).
        last_type = {}
        for stage_id in self.env._agent_stage_ids:
            label = f"S{stage_id}"
            for m_idx, machine in enumerate(
                self.env.machine_Manager.get_machines_by_stage(label)
            ):
                last_type[(label, m_idx)] = machine.last_product_type

        total = 0.0
        seen = set()
        for stage_label, job_idx in sequence:
            if (stage_label, job_idx) in seen:
                return np.inf          # an ordering cannot assign a job twice
            seen.add((stage_label, job_idx))

            stage_id = int(stage_label[1:]) - 1
            queue = self.env.job_manager.get_queue(stage_label)
            if job_idx >= len(queue):
                return np.inf
            job = queue[job_idx]

            machines = self.env.machine_Manager.get_machines_by_stage(stage_label)
            idxs = [i for i, m in enumerate(machines) if m.is_available()]
            if not idxs:
                return np.inf

            # Mirror the environment's machine choice: minimum setup cost.
            m_idx = min(
                idxs,
                key=lambda i: self._setup_from(last_type[(stage_label, i)], job, stage_id),
            )
            setup = self._setup_from(last_type[(stage_label, m_idx)], job, stage_id)
            base = self._base_proc_time(job, stage_id)
            remaining = self.env.job_manager.get_remaining_pipeline_time(
                job, from_stage_k=stage_id + 1
            )

            total += setup + base + remaining
            last_type[(stage_label, m_idx)] = job.product_id

        return total

    def _greedy_key(self, action):
        """SetupAwareSRPT ranking, used to seed the search."""
        return (self._sequence_cost([action]), action[1])

    # ------------------------------------------------------------------
    # Cost helpers (shared semantics with SetupAwareSRPTAgent)
    # ------------------------------------------------------------------

    def _setup_from(self, from_product, job, stage_id):
        """Sequence-dependent setup cost for a given predecessor product type."""
        from_p = from_product if from_product is not None else job.product_id
        return self.env.job_manager._setup_time_matrix[from_p, job.product_id, stage_id]

    def _base_proc_time(self, job, stage_id):
        """Base processing time at stage_id, excluding setup."""
        jm = self.env.job_manager
        proc_time_new = job.cfg["proc_time_new"]
        proc_time_recycled = job.cfg["proc_time_recycled"]
        stage_recov_prob = np.array(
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
