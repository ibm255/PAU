"""Independent NumPy oracle. No zero-field threshold is used at finite field.

With y=phi+h_int/(3b), F=b*y**4/4+r*y**2/2-H*y+constant.
The stationary cubic is y**3+(r/b)*y-H/b=0. Its discriminant
Delta=(H/(2b))**2+(r/(3b))**3 classifies stationary-root multiplicity.
Coexistence requires H=0 AND r<0, not merely a nominal temperature.
"""
import numpy as np


def canonical(T, he, hi, a0=1., b=1., T0=1.):
    a = a0 * (np.asarray(T) - T0)
    hi, he = np.asarray(hi), np.asarray(he)
    r = a - hi ** 2 / (3 * b)
    H = he + a * hi / (3 * b) - 2 * hi ** 3 / (27 * b ** 2)
    delta = (H / (2 * b)) ** 2 + (r / (3 * b)) ** 3
    return r, H, delta


def solve_one(T, he, hi, a0=1., b=1., T0=1., tol=1e-8):
    a = a0 * (T - T0)
    roots = np.roots([b, hi, a, -he])
    real = sorted(float(x.real) for x in roots if abs(x.imag) < tol)
    real = np.array([x for i, x in enumerate(real)
                     if i == 0 or abs(x - real[i-1]) > tol])
    if not len(real):
        raise ArithmeticError("No real stationary point")
    E = -he * real + a * real ** 2 / 2 + hi * real ** 3 / 3 + b * real ** 4 / 4
    curv = a + 2 * hi * real + 3 * b * real ** 2
    minima = curv > tol
    j = int(np.argmin(E))
    r, H, delta = canonical(T, he, hi, a0, b, T0)
    label = ("coexisting_minima" if r < 0 and abs(H) < tol else
             "two_minima" if delta < -tol else
             "degenerate_stationary" if abs(delta) <= tol else "single_minimum")
    return dict(phi=float(real[j]), A=float(-E[j]), curvature=float(curv[j]),
                roots=real.tolist(), n_minima=int(minima.sum()),
                r=float(r), H=float(H), delta=float(delta), regime=label)
