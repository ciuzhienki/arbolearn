"""Fresh public tasks. Every decision starts with an empty planning cache."""

from fractions import Fraction

from planner import Work


class Solver:
    def __init__(self, start):
        self.start = start
        self.work = Work()
        self.cache = {}

    def full(self):
        def value(state):
            self.work.lookups += 1
            if state is None:
                return 0
            if state not in self.cache:
                actions = self.costs(state, value)
                self.cache[state] = min(actions)
            return self.cache[state]

        return self.costs(self.start, value)

    def costs(self, state, score):
        result = []
        for label, cost, child in self.edges(state):
            self.work.steps += 1
            if state == self.start and label != len(result):
                raise ValueError("expected consecutive actions")
            result.append(cost + score(child))
        return result


class Jobs(Solver):
    def __init__(self, tasks):
        super().__init__(((1 << len(tasks)) - 1, 0))
        self.tasks = tasks
        self.bounds = {}
        self.order = None

    def edges(self, state):
        mask, elapsed = state
        while mask:
            bit = mask & -mask
            label = bit.bit_length() - 1
            p, weight, due = self.tasks[label]
            finish = elapsed + p
            mask -= bit
            rest = state[0] ^ bit
            yield label, weight * max(0, finish - due), (rest, finish) if rest else None

    def rank(self):
        if self.order is None:
            self.work.keys += len(self.tasks)
            self.order = sorted(
                range(len(self.tasks)),
                key=lambda a: Fraction(self.tasks[a][0], self.tasks[a][1]),
            )
        return self.order

    def interval(self, state):
        if state is None:
            return 0, 0
        if state not in self.bounds:
            mask, elapsed = state
            now = elapsed
            signed = feasible = earliest = 0
            for i in self.rank():
                if mask & (1 << i):
                    self.work.bounds += 1
                    p, weight, due = self.tasks[i]
                    now += p
                    signed += weight * (now - due)
                    earliest += weight * max(0, elapsed + p - due)
                    feasible += weight * max(0, now - due)
            self.bounds[state] = max(earliest, signed), feasible
        return self.bounds[state]

    def solve(self, state):
        self.work.lookups += 1
        if state is None:
            return 0
        if state in self.cache:
            return self.cache[state]
        lower, upper = self.interval(state)
        if lower < upper:
            options = []
            for label, cost, child in self.edges(state):
                self.work.steps += 1
                low, high = self.interval(child)
                upper = min(upper, cost + high)
                if cost + low < upper:
                    options.append((cost + low, label, cost, child))
            self.work.keys += len(options)
            for bound, _, cost, child in sorted(options):
                if bound >= upper:
                    break
                upper = min(upper, cost + self.solve(child))
        self.cache[state] = upper
        return upper

    def special(self):
        options, feasible = [], []
        for label, cost, child in self.edges(self.start):
            self.work.steps += 1
            low, high = self.interval(child)
            options.append((cost + low, label, cost, child))
            feasible.append((cost + high, label))
        best = min(feasible)
        self.work.keys += len(options)
        for low, label, cost, child in sorted(options):
            if (low, label) >= best:
                break
            best = min(best, (cost + self.solve(child), label))
        return best

    def direct(self, extra):
        if not extra:
            return self.rank()[0]
        scores = []
        for label, cost, _ in self.edges(self.start):
            self.work.steps += 1
            now = self.tasks[label][0]
            for i in self.rank():
                if i != label:
                    self.work.moves += 1
                    p, weight, due = self.tasks[i]
                    now += p
                    cost += weight * max(0, now - due)
            scores.append((cost, label))
        return min(scores)[1]


def distance(left, right):
    dy = abs(left // 8 - right // 8)
    dx = abs(left % 8 - right % 8)
    return min(dx, 8 - dx) + min(dy, 4 - dy)


DIST = [[distance(i, j) for j in range(32)] for i in range(32)]


class Stations(Solver):
    def __init__(self, fares, start):
        super().__init__((0, *divmod(start, 32)))
        self.fares = fares
        self.free = {}
        self.orders = {}

    def base(self, t, here, a):
        return 8 - self.fares[t * 32 + a] + 2 * DIST[here][a] + 4 * (here == a)

    @staticmethod
    def penalty(previous, a):
        return max(0, 6 - 2 * DIST[previous][a])

    @staticmethod
    def shift(t, here, a):
        return (t + 1, here, a) if t < 7 else None

    def edges(self, state):
        t, previous, here = state
        for a in range(32):
            cost = self.base(t, here, a) + self.penalty(previous, a)
            yield a, cost, self.shift(t, here, a)

    def relaxed(self, t, here):
        if t == 8:
            return 0, None
        key = (t, here)
        if key not in self.free:
            self.work.bounds += 32
            self.free[key] = min(
                (self.base(t, here, i) + self.relaxed(t + 1, i)[0], i)
                for i in range(32)
            )
        return self.free[key]

    def interval(self, state):
        low = self.relaxed(state[0], state[2])[0]
        upper = 0
        while state is not None:
            t, previous, here = state
            a = self.relaxed(t, here)[1]
            upper += self.base(t, here, a) + self.penalty(previous, a)
            self.work.moves += 1
            state = self.shift(t, here, a)
        return low, upper

    def solve(self, state):
        self.work.lookups += 1
        if state is None:
            return 0
        if state not in self.cache:
            t, previous, here = state
            key = t, here
            if key not in self.orders:
                self.work.steps += 32
                self.work.keys += 32
                self.orders[key] = sorted(
                    (self.base(t, here, a) + self.solve(self.shift(t, here, a)), a)
                    for a in range(32)
                )
            best = None
            for lower, a in self.orders[key]:
                if best is not None and lower >= best:
                    break
                self.work.penalty += 1
                value = lower + self.penalty(previous, a)
                if best is None or value < best:
                    best = value
            self.cache[state] = best
        return self.cache[state]

    def special(self):
        return min((v, a) for a, v in enumerate(self.costs(self.start, self.solve)))

    def direct(self, extra):
        def score(child):
            if extra:
                return min(self.costs(child, lambda _: 0))
            return 0

        return min((v, a) for a, v in enumerate(self.costs(self.start, score)))[1]
