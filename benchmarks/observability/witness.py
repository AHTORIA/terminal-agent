"""Private independent arithmetic. No benchmark import or data access.

A family of pointwise observationally equivalent distributions, admission
of assays and a lower bound on expected width at uniform 90% coverage.
"""
from fractions import Fraction as F

MASS = F(5, 32)
RLOW, RHIGH = F(1, 8), F(7, 8)


def feasible():
    """Source known, marginals of reports of either sign both equal MASS."""
    return max(MASS/RHIGH, 1-MASS/RLOW), min(MASS/RLOW, 1-MASS/RHIGH)


def marginal(u):
    p1, p0 = MASS/u, MASS/(1-u)
    assert RLOW <= p1 <= RHIGH and RLOW <= p0 <= RHIGH
    return (u*p1, (1-u)*p0, 1-u*p1-(1-u)*p0)


def gate_path(center, drift, current, last_open=159, query=256):
    for t in range(query+1):
        fraction = F(max(0, t-last_open), query-last_open)
        offset = fraction * current/2
        u0, u1 = center - offset, center + offset
        assert abs(offset) <= max(0, t-last_open)*drift
        if t <= last_open:
            assert u0 == u1 == center
        assert marginal(u0) == marginal(u1) == (MASS, MASS, 1-2*MASS)
        yield u0, u1


def audit():
    low, high = feasible()
    assert (low, high) == (F(5, 28), F(23, 28))
    assert marginal(low) == marginal(high)
    for i in range(65):
        assert marginal(low + F(i,64)*(high-low)) == marginal(F(1,2))
    length = 2*(high-low)
    speed, age = F(1, 512), 256-159
    radius = 2*speed*age
    for center in (F(480, 1024), F(512, 1024), F(543, 1024)):
        for j in range(-16, 17):
            target = radius * j/16
            path = list(gate_path(center, speed, target))
            assert path[-1][1] - path[-1][0] == target
            assert all(max(abs(a-b) for a, b in zip(x, y)) <= speed
                       for x, y in zip(path, path[1:]))
    alpha = F(1,10)
    assert (1-alpha)*length == F(81, 70)
    assert 2*radius*(1-alpha) == F(873, 1280)
    # Isolating the *last* day requires no reporting assumptions at all.
    assert 4*speed*(1-alpha) == F(9,1280)
    return dict(no_assay_effect_range=[str(low-high), str(high-low)],
                no_assay_min_expected_width=str(length*(1-alpha)),
                blocked_effect_range=[str(-radius), str(radius)],
                blocked_min_expected_width=str(2*radius*(1-alpha)),
                last_unobserved_min_expected_width=str(4*speed*(1-alpha)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(audit())
