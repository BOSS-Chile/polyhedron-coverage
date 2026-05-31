class BaseDefender:
    """
    Abstract base for all defender strategies.

    Subclasses implement ``select_schedule(game)`` which returns a
    ``PatrolSchedule`` for today's patrol.  Optionally override
    ``on_day_end(game, result)`` to update internal state after each day.
    """

    def select_schedule(self, game):
        raise NotImplementedError

    def on_day_end(self, game, result):
        """Called after each simulated day (optional hook for learning agents)."""
        pass

    def reset(self):
        pass
