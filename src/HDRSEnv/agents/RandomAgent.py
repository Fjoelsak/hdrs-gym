import random

from HDRSEnv.agents.base_agent import BaseAgent


class RandomAgent(BaseAgent):
    """Agent that selects uniformly at random from the currently valid actions."""

    def __init__(self, env, seed=None):
        """
        Parameters
        ----------
        env : TTAEnvironment
            The environment instance to act in.
        seed : int, optional
            Seed of the agent's own random generator. With the same seed and
            environment seed, an episode is reproducible.
        """
        super().__init__(env)
        self.rng = random.Random(seed)

    def select_action(self, obs):
        """
        Select a random valid action.

        Returns the index of the selected action in the lookup table,
        or None if no valid actions are available.
        """
        available_actions = self.env.get_available_actions()
        if not available_actions:
            return None
        return self._find_action_index(self.rng.choice(available_actions))
