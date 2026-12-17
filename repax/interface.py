from .preserve import Preserved


class Repax:
    def __init__(self, Qanti, Zanti, Btime, Ctime):
        self.proposal = Preserved(Qanti, Zanti, Btime, Ctime)

    def correct(self, order, first, second):
        return self.proposal.correct(order, first, second)
