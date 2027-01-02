"""Streaming compression of scalar ReLU scores on [0, 1]."""

from math import floor


class Sketch:
    """One pass over signed ridge terms. All incoming parameters may be streamed."""

    def __init__(self, width):
        self.width = width
        self.bias = 0.0
        self.changes = [0.0] * width
        self.residual = [0.0] * (width + 1)

    def add(self, a, b, v):
        """Add v max(a x + b, 0). Include the checkpoint weight in v."""
        k = self.width
        if a == 0:
            self.bias += v * max(0.0, b)
            return
        if a < 0:
            self.bias += v * b
            self.changes[0] += v * a / k
            a, b = -a, -b
        if b >= 0:
            self.bias += b * v
            self.changes[0] += a * v / k
            return
        if a + b <= 0:
            return
        c = -b / a * k
        i = min(k - 1, floor(c))
        r = c - i
        delta = v * a / k
        self.changes[i] += delta * (1 - r)
        if i + 1 < k:
            self.changes[i + 1] += delta * r
        gap = delta * r * (1 - r)
        self.residual[i] -= gap * (2 - r)
        self.residual[i + 1] -= gap * (1 + r)

    def nodes(self, project=True):
        y = [self.bias]
        difference = 0.0
        for inc in self.changes:
            difference += inc
            y.append(y[-1] + difference)
        if project:
            diag = [2.0] + [4.0] * (self.width - 1) + [2.0]
            b = self.residual.copy()
            for i in range(1, len(y)):
                diag[i] -= 1 / diag[i - 1]
                b[i] -= b[i - 1] / diag[i - 1]
            for i in reversed(range(len(y))):
                if i + 1 < len(y):
                    b[i] -= b[i + 1]
                b[i] /= diag[i]
                y[i] += b[i]
        return y

    def network(self, project=True):
        """Represent nodes as a bias and one weighted right hinge per cell."""
        y = self.nodes(project)
        terms = [(None, y[0])]
        prev = 0.0
        for i in range(self.width):
            slope = (y[i + 1] - y[i]) * self.width
            terms.append((i / self.width, slope - prev))
            prev = slope
        return terms
