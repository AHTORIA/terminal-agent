"""Empty-profile control and private-pipe fixture. No model, storage or datasets."""
class Empty:
    def step(self, *, text, now, new_session):
        if type(text) is not str or type(now) is not str or type(new_session) is not bool:
            raise ValueError("wrong observation")
        return dict(active={}, base={}, timed={}, corrected=False)


def factory():
    return Empty()
