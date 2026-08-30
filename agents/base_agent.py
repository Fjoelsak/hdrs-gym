"""Base class for all scheduling agents."""


class BaseAgent:
    """
    Common base for heuristic and learned scheduling agents.

    Provides shared initialisation (env reference, action lookup table) and
    the ``_find_action_index`` helper so subclasses do not repeat the linear
    scan over the lookup table.

    Subclasses must override ``select_action``.
    """

    def __init__(self, env):
        """
        Parameters
        ----------
        env : TTAEnvironment
            The environment instance to act in.
        """
        self.env = env
        self.action_lookup = env.get_action_lookup()

    def _find_action_index(self, action: tuple):
        """Return the lookup-table index for *action*, or None if not found."""
        for idx, candidate in enumerate(self.action_lookup):
            if candidate == action:
                return idx
        return None  # should not happen unless action lookup is misaligned

    def select_action(self, obs):
        """Select and return an action index for the current observation."""
        raise NotImplementedError
