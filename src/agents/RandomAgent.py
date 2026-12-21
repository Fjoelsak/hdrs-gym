import random

from agents.base_agent import BaseAgent


class RandomAgent(BaseAgent):
    """Agent that selects uniformly at random from the currently valid actions."""

    def select_action(self, obs):
        """
        Select a random valid action.

        Returns the index of the selected action in the lookup table,
        or None if no valid actions are available.
        """
        available_actions = self.env.get_available_actions()
        if not available_actions:
            return None
        return self._find_action_index(random.choice(available_actions))
