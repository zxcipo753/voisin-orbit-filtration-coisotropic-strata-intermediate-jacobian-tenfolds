#!/usr/bin/env python3
"""Exact finite calculations for the manuscript. Python 3.8+, standard library."""

from collections import Counter
from fractions import Fraction as Q
from functools import reduce
from itertools import combinations, combinations_with_replacement, permutations, product
from math import factorial, gcd, prod


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def rank(rows):
    """Exact integer row reduction with primitive rows. No numerical tolerances."""
    pivots = {}
    for row in rows:
        r = list(row)
        for i in range(len(r)):
            if not r[i]:
                continue
            if i not in pivots:
                pivots[i] = r
                break
            s = pivots[i]
            r = [s[i] * x - r[i] * y for x, y in zip(r, s)]
            g = reduce(gcd, r, 0)
            if g > 1:
                r = [x // g for x in r]
    return len(pivots)


def add(*vectors):
    return tuple(map(sum, zip(*vectors)))


def scale(c, v):
    return tuple(c * x for x in v)


def sub(v, w):
    return add(v, scale(-1, w))


def symmetric(*vectors):
    """Product of linear forms in the standard monomial basis."""
    n = len(vectors[0])
    a = {(): 1}
    for v in vectors:
        b = Counter()
        for key, value in a.items():
            for i, x in enumerate(v):
                if value and x:
                    b[tuple(sorted(key + (i,)))] += value * x
        a = b
    return tuple(a[key] for key in combinations_with_replacement(range(n), len(vectors)))


def intersection(v, w):
    return v[0] * w[0] - sum(x * y for x, y in zip(v[1:], w[1:]))


def lines():
    # Picard basis h,e_1,...,e_6 of the blow-up of the plane.
    h, *e = [tuple(int(i == j) for j in range(7)) for i in range(7)]
    a = sub(scale(3, h), add(*e))
    ll = [sub(h, add(x, y)) for x, y in combinations(e, 2)]
    qq = [add(scale(2, h), x, scale(-1, add(*e))) for x in e]
    line = e + ll + qq
    require(len(set(line)) == 27 and intersection(a, a) == 3, "surface basis")
    require(all(intersection(x, x) == -1 and intersection(x, a) == 1
                for x in line), "line classes")
    require(add(*line) == scale(9, a), "sum of the 27 lines")
    # Three times the coordinates modulo the anticanonical class.
    def v(x):
        return tuple(x[0] + 3 * c for c in x[1:])

    require(v(a) == (0,) * 6 and rank(map(v, line)) == 6, "quotient rank")
    triangles, edges, skew = set(), [], []
    for x in line:
        neighbors = []
        for y in line:
            if x == y:
                continue
            d = intersection(x, y)
            require(d in (0, 1), "pair intersection")
            if not d:
                skew.append((x, y))
                continue
            z = sub(a, add(x, y))
            require(z in line and z not in (x, y), "residual line")
            require(add(v(x), v(y), v(z)) == (0,) * 6, "triangle sum")
            edges.append((x, y))
            neighbors.append(v(y))
            triangles.add(frozenset((x, y, z)))
        require(len(neighbors) == 10 and rank(neighbors) == 6,
                "every line's ten neighbors span the quotient")
    require((len(edges), len(skew), len(triangles)) == (270, 432, 45), "counts")
    square = lambda x: symmetric(v(x), v(x))
    require(scale(6, square(h)) ==
            sub(scale(4, add(*map(square, e))), add(*map(square, ll))), "h^2")
    for (i, j), z in zip(combinations(range(6), 2), ll):
        require(scale(2, symmetric(v(e[i]), v(e[j]))) ==
                sub(add(square(z), square(h)), add(square(qq[i]), square(qq[j]))),
                "mixed square identity")
    r2 = rank(map(square, line))
    pure = rank(symmetric(v(x), v(x), v(x)) for x in line)
    r3 = rank(symmetric(v(x), v(x), v(y)) for x, y in edges)
    diff = rank(symmetric(*([sub(v(x), v(y))] * 3)) for x, y in edges)
    require((r2, pure, r3, diff) == (21, 26, 56, 56), "symmetric powers")
    for x, y in edges:
        u, w = v(x), v(y)
        z = scale(-1, add(u, w))
        cube = lambda t: symmetric(t, t, t)
        # (u-w)^3 + 6 u^2 w = -z^3 - 2 w^3 before passing to the quotient.
        require(add(cube(sub(u, w)), scale(6, symmetric(u, u, w)), cube(z),
                    scale(2, cube(w))) == (0,) * 56, "triangle cubic identity")
    print("Cubic surface | 27 lines, 45 triangles, 270 ordered meeting pairs, "
          "432 ordered skew pairs")
    print("Exact ranks | squares {}, pure cubes {}, incident L^2 M {}, "
          "incident difference cubes {}".format(r2, pure, r3, diff))


def nodes():
    # Y = e_3 in P^4. Verify polynomial identities, not a finite-field sample.
    def deriv(f, i):
        return Counter({tuple(sorted(set(k) - {i})): c for k, c in f.items() if i in k})

    axes = range(5)
    f = Counter(combinations(axes, 3))
    e2 = Counter(combinations(axes, 2))
    grad = [deriv(f, i) for i in axes]
    require(sum(grad, Counter()) == Counter({k: 3 for k in e2}), "sum of derivatives")
    for i in axes:
        require(grad[i] + Counter(tuple(sorted((i, j))) for j in axes if i != j) == e2,
                "individual derivative")
    hessians = []
    for p in axes:
        other = [i for i in axes if i != p]
        hess = [[deriv(grad[i], j)[(p,)] for j in other] for i in other]
        require(rank(hess) == 4 and determinant(hess) == -3, "ordinary double point")
        hessians.append(hess)
    # In the chart x_p=1, differentiate the perturbation l * sum x_i^2.
    # The columns are the 4k motions of the centers and the five coefficients
    # of l. This tests the local deformation, not global smoothness.
    vertices = [tuple(int(i == p) for i in axes) for p in axes]
    evaluation = [[x[j] * sum(t*t for t in x) for j in axes] for x in vertices]
    require(rank(evaluation) == 5, "simultaneous smoothing")
    for k in (4, 5):
        matrix = []
        for p, x in enumerate(vertices[:k]):
            other = [i for i in axes if i != p]
            for row, i in zip(hessians[p], other):
                block = [0]*(4*p) + row + [0]*(4*(k-p-1))
                change = [int(i == j)*sum(t*t for t in x) + 2*x[i]*x[j] for j in axes]
                matrix.append(block + change)
            matrix.append([0]*(4*k) + evaluation[p])
        require(rank(matrix) == 5*k, "moving centers and critical values")
    # Possible decompositions (a,b)+(3-a,3-b) without ruling-line components.
    splits = {(i, j): i * (3 - j) + j * (3 - i) for i, j in product((1, 2), repeat=2)}
    require(splits == {(1, 1): 4, (1, 2): 5, (2, 1): 5, (2, 2): 4}, "node bound")
    require([4 - (k - 1) for k in (4, 5)] == [1, 0], "normalization genus")
    print("Nodal model | 5 full-rank Hessians, rank-5 smoothing, genera 1 and 0")


def polynomial_checks():
    # The evaluation of each degree-five Lagrange polynomial on the six
    # distinct eigenvalues determines it modulo the annihilating polynomial.
    roots = [2**j for j in range(6)]
    for i, u in enumerate(roots):
        for j, t in enumerate(roots):
            value = prod(Q(t-v, u-v) for v in roots if v != u)
            require(value == int(i == j), "spectral projector")
    # Interpolation for all six weights and the nonzero, unequal pair choices.
    for grid in (range(6), [1, -2, 4, -8, 16, -32]):
        require(rank([[t**j for j in range(6)] for t in grid]) == 6, "Vandermonde")
    for r in range(6):
        value = (-2)**r
        require(((value - 1) * (value + 2) * (value - 4) == 0) == (r <= 2),
                "residual-line polynomial")
    allowed = [(a, b) for a in range(1, 4) for b in range(4, 7)]
    monomials = list(product(range(3), repeat=2))
    require(rank([[a**i * b**j for i, j in monomials] for a, b in allowed]) == 9,
            "two-variable interpolation")
    require([(i, j) for i, j in monomials if i + j > 3] == [(2, 2)],
            "unique quartic term")
    # Check the exact coefficients in the truncated exponential.
    for k in range(6):
        coeff = sum(Q((-1)**j, factorial(j) * factorial(k - j)) for j in range(k + 1))
        require(coeff == int(k == 0), "exp(t)exp(-t)")
    # A triangle in P^2, represented by its three coordinate lines.
    # Variables for the tangent vectors on AB, BC, CA in cyclic order.
    for a, b in [(1, 1), (1, -1), (2, 1), (0, 1), (1, 0)]:
        columns = [(axis, weight) for line, weight in
                   zip(((0, 1), (1, 2), (2, 0)), (a, b, 0)) for axis in line]
        mat = [[int(i == j) for i, w in columns] for j in range(3)]
        mat += [[w * int(i == j) for i, w in columns] for j in range(3)]
        require((rank(mat) == 6) == (a * b * (a - b) != 0), "triangle tangent test")
    # Symbolic determinant of the sum map stacked over the weighted map.
    # A term is recorded by the exponents of the two weights a and c.
    cols = [(axis, line) for line, pair in enumerate(((0, 1), (1, 2), (2, 0)))
            for axis in pair]
    poly = Counter()
    for order in permutations(range(6)):
        if any(cols[j][0] != i % 3 for i, j in enumerate(order)):
            continue
        weights = [cols[j][1] for j in order[3:]]
        if 2 in weights:
            continue
        sign = (-1)**sum(order[i] > order[j] for i, j in combinations(range(6), 2))
        poly[weights.count(0), weights.count(1)] += sign
    require(dict(poly) == {(2, 1): 1, (1, 2): -1}, "triangle determinant")
    print("Weights | six projectors, bidegree (2,2) interpolation, "
          "triangle determinant ac(a-c)")


def determinant(a):
    n = len(a)
    total = 0
    for order in permutations(range(n)):
        sign = (-1)**sum(order[i] > order[j] for i, j in combinations(range(n), 2))
        total += sign * prod(a[i][order[i]] for i in range(n))
    return total


def periods():
    # Multiplication by sum_{s<t} x_s x_t modulo (x_0^2,...,x_4^2).
    triples = list(combinations(range(5), 3))
    jacobian = [[int(i in t) for i in range(5)] for t in triples]
    require(rank(jacobian) == 5, "Fermat infinitesimal variation")
    # Sample the leading coefficient in the complement argument by exact
    # finite differences. Multilinearity gives the general proof in the paper.
    a = [[(j + 1)**i for j in range(5)] for i in range(5)]
    require(determinant(a) != 0, "complementary sample")
    for r in range(1, 6):
        def betti_matrix(m):
            return [[(m * a[i][j] - (i+3)*(j+1) - int(i == j)) if j < r
                     else -a[i][j] for j in range(5)] for i in range(5)]
        values = [determinant(betti_matrix(m)) for m in range(1, r + 3)]
        require(any(values[:r+1]), "nonvanishing at one of 1,...,r+1")
        for _ in range(r):
            values = [y - x for x, y in zip(values, values[1:])]
        leading = (-1)**(5-r) * factorial(r) * determinant(a)
        require(values == [leading, leading], "finite difference of determinant")
    print("Variation | Fermat Jacobian rank 5, complement examples in ranks 1 through 5")


def dimensions():
    # (configuration dimension, free hyperplanes, extra motion per leaf).
    # The last two rows are the zero section and the optional surface.
    for i, p, h, r in [(1, 8, 1, 0), (2, 6, 2, 0), (3, 4, 3, 0),
                       (4, 3, 3, 1), (5, 0, 5, 0), (5, 2, 3, 2)]:
        require(p + h == 10 - i and h + r == i and p - r == 10 - 2*i,
                "stratum dimensions")
    print("Incidence counts | dimensions 9, 8, 7, 6, 5 and leaf dimensions 1 through 5")


if __name__ == "__main__":
    lines()
    nodes()
    polynomial_checks()
    periods()
    dimensions()
    print("PASS | finite exact checks only")
