import numpy as np

from HDRSEnv.agents.base_agent import BaseAgent


class GreedyFIFOAgent(BaseAgent):
    """
    Deterministic baseline agent using a greedy FIFO scheduling policy.

    Prioritizes actions by lowest stage index, then earliest job in queue (FIFO).
    Always picks the first valid action under this ordering. The machine is
    auto-selected by the environment (minimum setup cost).
    """

    def select_action(self, obs):
        """
        Select the first valid action using FIFO ordering:
        stage number → job index.

        Returns the index of the selected action in the lookup table,
        or None if no valid actions are available.
        """
        available_actions = self.env.get_available_actions()
        if not available_actions:
            return None

        def sort_key(action):
            stage_label, job_idx = action
            stage_number = (
                np.iinfo(np.int32).max
                if stage_label == "NOOP"
                else int(stage_label[1:])
            )
            return (stage_number, job_idx)

        best = min(available_actions, key=sort_key)
        return self._find_action_index(best)
