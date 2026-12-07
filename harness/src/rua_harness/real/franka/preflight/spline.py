"""Quintic spline packet; Bernstein hulls bound entire polynomial intervals."""
import math
import numpy as np
from scipy.interpolate import make_interp_spline, PPoly

VELOCITY = .24
ACCELERATION = .5
JERK = 2.
MAX_DURATION = 120.


def bernstein_bounds(coefficients, derivative=0):
    """Ascending power coefficients, normalized interval [0,1], shape (6,7)."""
    c = np.asarray(coefficients, dtype=float)
    for _ in range(derivative):
        c = c[1:] * np.arange(1, len(c))[:, None]
    n = len(c)-1
    b = np.array([sum(c[j]*math.comb(k, j)/math.comb(n, j) for j in range(k+1)) for k in range(n+1)])
    return b.min(axis=0), b.max(axis=0)


def evaluate(c, u, derivative=0):
    c = np.asarray(c)
    for _ in range(derivative): c = c[1:] * np.arange(1, len(c))[:, None]
    result = np.zeros(7)
    for row in c[::-1]: result = result*u+row
    return result


class JointSpline:
    def __init__(self, times, coefficients):
        self.times = np.asarray(times, dtype=float)
        self.coefficients = np.asarray(coefficients, dtype=float)
        n = len(self.times)-1
        if (self.times.ndim != 1 or not 1 <= n <= 4096 or self.coefficients.shape != (n, 6, 7)
                or not np.isfinite(self.times).all() or not np.isfinite(self.coefficients).all()
                or self.times[0] != 0 or self.times[-1] > MAX_DURATION or np.any(np.diff(self.times) < 1e-5)):
            raise ValueError('Invalid bounded joint spline packet')
        self.duration = float(self.times[-1])

    @classmethod
    def through(cls, q, duration):
        q = np.asarray(q)
        # Clamped velocity AND acceleration: C2 with stationary holds outside.
        spline = make_interp_spline(np.linspace(0., 1., len(q)), q, k=5,
                                   bc_type=([(1, np.zeros(7)), (2, np.zeros(7))],
                                            [(1, np.zeros(7)), (2, np.zeros(7))]))
        pp = [PPoly.from_spline((spline.t, spline.c[:, j], 5)) for j in range(7)]
        coefficients, boundaries = [], [0.]
        for i, (a, b) in enumerate(zip(pp[0].x[:-1], pp[0].x[1:])):
            if b <= a: continue
            coefficients.append(np.stack([p.c[:, i][::-1] for p in pp], axis=1)*((b-a)**np.arange(6))[:, None])
            boundaries.append(float(b))
        return cls(np.asarray(boundaries)*duration, coefficients)

    def sample(self, t, derivative=0):
        t = float(np.clip(t, 0., self.duration))
        i = min(len(self.coefficients)-1, np.searchsorted(self.times, t, side='right')-1)
        dt = self.times[i+1]-self.times[i]
        return evaluate(self.coefficients[i], (t-self.times[i])/dt, derivative)/dt**derivative

    def peaks(self):
        return np.array([np.max([np.maximum(np.abs(lo), np.abs(hi))/dt**d
                                  for c, dt in zip(self.coefficients, np.diff(self.times))
                                  for lo, hi in [bernstein_bounds(c, d)]], axis=0) for d in (1, 2, 3)])

    def validate(self, low, high):
        for i, (c, dt) in enumerate(zip(self.coefficients, np.diff(self.times))):
            lo, hi = bernstein_bounds(c)
            if np.any(lo < low) or np.any(hi > high): raise ValueError('joint_limit: spline hull exceeds joint bounds')
            if i:
                for d, tol in [(0, 1e-8), (1, 1e-7), (2, 1e-6)]:
                    previous = evaluate(self.coefficients[i-1], 1., d)/(self.times[i]-self.times[i-1])**d
                    current = evaluate(c, 0., d)/dt**d
                    if np.max(np.abs(previous-current)) > tol: raise ValueError('Discontinuous joint spline')
        for d in (1, 2):
            if max(np.max(np.abs(self.sample(0., d))), np.max(np.abs(self.sample(self.duration, d)))) > 1e-6:
                raise ValueError('Joint spline must start and end with zero velocity and acceleration')
        if np.any(self.peaks() > np.array([VELOCITY, ACCELERATION, JERK])[:, None]+1e-8):
            raise ValueError('joint_dynamics: spline exceeds speed, acceleration or jerk limit')

    def packet(self):
        return dict(times=self.times.tolist(), coefficients=self.coefficients.tolist())
