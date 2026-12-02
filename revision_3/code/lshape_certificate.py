"""Certified fixed-dictionary corrections on a reentrant polygon.

Floating point proposes readouts and bilinear adjoints. The integration and
gain test use rational operations and integer-enclosed square roots.
"""

from argparse import ArgumentParser
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from math import inf, isqrt, nextafter
from pathlib import Path
from random import Random
from time import perf_counter
import json

import numpy as np
from scipy import linalg
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.stats import qmc


ROOT = Path(__file__).resolve().parents[1]
PATCHES = ((0, 0), (1, 0), (0, 1))
CONFIG = json.loads((ROOT / "data/lshape_protocol.json").read_text(encoding="utf-8"))
ORDER = CONFIG["maximum_total_legendre_degree"] + 6
STABILITY_SQ = F(1, 18)
STIFFNESS = np.array([[4, -1, -1, -2], [-1, 4, -2, -1],
                      [-1, -2, 4, -1], [-2, -1, -1, 4]])
MASS = np.array([[4, 2, 2, 1], [2, 4, 1, 2], [2, 1, 4, 2], [1, 2, 2, 4]])


def product(a, b):
    out = np.zeros((a.shape[0] + b.shape[0] - 1, a.shape[1] + b.shape[1] - 1), dtype=object)
    for (i, j), value in np.ndenumerate(a):
        if value:
            out[i:i + b.shape[0], j:j + b.shape[1]] += value * b
    return out


def polynomial(a):
    return np.array(a, dtype=object)


def add_polynomials(a, b):
    shape = tuple(max(i, j) for i, j in zip(a.shape, b.shape))
    out = np.zeros(shape, dtype=object)
    out[:a.shape[0], :a.shape[1]] += a
    out[:b.shape[0], :b.shape[1]] += b
    return out


def legendre(n, a):
    """Legendre(n, a+s) in local coordinate s."""
    x = polynomial([[a], [1]])
    prev, now = polynomial([[1]]), x
    if n == 0:
        return prev
    for k in range(1, n):
        prev, now = now, add_polynomials(F(2*k+1, k+1) * product(x, now), -F(k, k+1) * prev)
    return now


def pack(pieces):
    out = np.zeros((3, ORDER, ORDER), dtype=object)
    for i, p in enumerate(pieces):
        out[i, :p.shape[0], :p.shape[1]] = p
    return out


def wall(i, j):
    x, y = polynomial([[F(i, 2)], [F(1, 2)]]), polynomial([[F(j, 2), F(1, 2)]])
    one = polynomial([[1]])
    exterior = product(product(x, add_polynomials(one, -x)), product(y, add_polynomials(one, -y)))
    hinge = polynomial([[F(1, 4)], [-F(1, 2)], [F(1, 4)]])
    notch = add_polynomials(hinge if i == 0 else polynomial([[0]]),
                            hinge.T if j == 0 else polynomial([[0]]))
    return product(exterior, notch)


def manufactured_field(extension=None):
    pieces = []
    for i, j in PATCHES:
        x, y = polynomial([[F(i, 2)], [F(1, 2)]]), polynomial([[F(j, 2), F(1, 2)]])
        multiplier = add_polynomials(polynomial([[1]]), add_polynomials(F(1, 3)*x, -F(1, 5)*y))
        multiplier = add_polynomials(multiplier, F(1, 4)*product(x, y))
        if extension:
            extra = legendre(extension["legendre_degree"], i-1)
            multiplier = add_polynomials(multiplier, F(extension["amplitude"])*extra)
        pieces.append(product(wall(i, j), multiplier))
    return pack(pieces)


def features(config):
    degree = config["maximum_total_legendre_degree"]
    pool = [(i, k-i) for k in range(1, degree+1) for i in range(k+1)]
    pairs = [(0, 0)] + Random(config["seed"]).sample(pool, config["feature_count_including_constant"]-1)
    return pairs, [pack([product(wall(i, j), legendre(p, i-1) @ legendre(q, j-1).T)
                         for i, j in PATCHES]) for p, q in pairs]


def apply(p):
    out = np.zeros(p.shape, dtype=object)
    powers = np.array([4*i*(i-1) for i in range(2, p.shape[1])], dtype=object)
    out[:, :-2, :] -= p[:, 2:, :] * powers[:, None]
    out[:, :, :-2] -= p[:, :, 2:] * powers[None, :]
    return out


@lru_cache(maxsize=None)
def hilbert(size):
    return polynomial([[F(1, i+j+1) for j in range(size)] for i in range(size)])


def moment_transform(p):
    h = hilbert(p.shape[1])
    return [h @ patch @ h for patch in p]


def inner(a, b):
    return F(1, 4)*sum(np.sum(x*y) for x, y in zip(a, moment_transform(b)))


def functional(p):
    return sum(F(a, 4*(i+1)*(j+1)) for (k, i, j), a in np.ndenumerate(p) if a)


def evaluate(p, points):
    x, y = np.asarray(points).T
    result = np.full(len(x), np.nan)
    for k, (i, j) in enumerate(PATCHES):
        side_x = x <= .5 if i == 0 else x > .5
        side_y = y <= .5 if j == 0 else y > .5
        selected = side_x & side_y
        result[selected] = np.polynomial.polynomial.polyval2d(2*x[selected]-i, 2*y[selected]-j,
                                                             np.asarray(p[k], dtype=float))
    return result


def blend(basis, coefficients):
    return sum(F(float(c))*p for c, p in zip(coefficients, basis))


def train(f, basis, applied, stiffness, points):
    data = evaluate(f, points)
    design = np.column_stack([evaluate(g, points) for g in applied])
    diagonal = np.sqrt(np.diag(stiffness))
    strong = linalg.lstsq(design / diagonal, data, lapack_driver="gelsd")[0] / diagonal
    weak_rhs = np.array([float(inner(p, f)) for p in basis])
    weak = linalg.solve(stiffness/np.outer(diagonal, diagonal), weak_rhs/diagonal, assume_a="pos") / diagonal
    return strong, weak


def particular_flux(p):
    """Return the first component of the continuous-normal field (-integral_x p, 0)."""
    p = np.pad(p, ((0, 0), (0, 1), (0, 1)))
    out = np.zeros(p.shape, dtype=object)
    for k, patch in enumerate(p):
        for (i, j), a in np.ndenumerate(patch[:-1]):
            out[k, i+1, j] = -F(a, 2*(i+1))
    out[1, 0, :] = out[0].sum(axis=0)
    return out


@lru_cache(maxsize=None)
def shape_integrals(k, size):
    """Integrals of local monomials times broken Q1 shapes along one axis."""
    rows = []
    for i in range(k):
        lo, hi = F(i, k), F(i+1, k)
        means = [(hi**(n+1)-lo**(n+1))/2/(n+1) for n in range(size+1)]
        right = [k*(means[n+1]-lo*means[n]) for n in range(size)]
        rows.extend([[a-b for a, b in zip(means, right)], right])
    return polynomial(rows)


def local_loads(p, k):
    weights = shape_integrals(k, p.shape[1])
    return [tuple((m[2*i, 2*j], m[2*i+1, 2*j], m[2*i, 2*j+1], m[2*i+1, 2*j+1])
                  for i in range(k) for j in range(k)) for m in (weights @ z @ weights.T for z in p)]


@lru_cache(maxsize=None)
def lattice(n):
    k = n//2
    cell_coordinates = [((i*k+a, j*k+b), (i*k+a+1, j*k+b), (i*k+a, j*k+b+1), (i*k+a+1, j*k+b+1))
                        for i, j in PATCHES for a in range(k) for b in range(k)]
    vertices = {v: r for r, v in enumerate(sorted({v for cell in cell_coordinates for v in cell}))}
    cells = [tuple(vertices[v] for v in s) for s in cell_coordinates]
    free = [r for (x, y), r in vertices.items()
            if 0 < x < n and 0 < y < n and not (x == k and y >= k or y == k and x >= k)]
    indices = np.array(cells)
    sparse = coo_matrix((np.tile(STIFFNESS.ravel()/6, len(cells)),
                         (np.repeat(indices, 4, axis=1).ravel(), np.tile(indices, (1, 4)).ravel())),
                        shape=(len(vertices), len(vertices))).tocsr()
    return cells, indices, np.asarray(free), sparse, len(vertices)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def grid_data(p, n, values):
    cells = lattice(n)[0]
    return sum(dot(load, [values[i] for i in cell])
               for load, cell in zip((q for patch in local_loads(p, n//2) for q in patch), cells))


def grid_norms(values, n, cells):
    mass, stiffness = 0, 0
    for cell in cells:
        w = np.array([values[i] for i in cell], dtype=object)
        mass += w @ MASS @ w
        stiffness += w @ STIFFNESS @ w
    return F(mass, 36*n*n), F(stiffness, 6)


def adjoint(d, n):
    cells, indices, free, matrix, size = lattice(n)
    q0 = particular_flux(d)
    rhs = [np.array([q for patch in local_loads(p, n//2) for q in patch], dtype=object) for p in (d, q0)]
    loads, a = rhs
    ax, bx = a[:, 0]+a[:, 2], a[:, 1]+a[:, 3]
    ay, by = a[:, 0]+a[:, 1], a[:, 2]+a[:, 3]
    gx, gy = n*np.array([-ay, ay, -by, by]).T, n*np.array([-ax, -bx, ax, bx]).T
    assembled = []
    for load, boundary in ((loads, free), (-gy, np.arange(1, size))):
        target, x = np.zeros(size), np.zeros(size)
        np.add.at(target, indices.ravel(), np.asarray(load, dtype=float).ravel())
        x[boundary] = spsolve(matrix[boundary][:, boundary], target[boundary])
        assembled.append([F(float(a)) for a in x])
    y, potential = assembled
    norm, energy = grid_norms(y, n, cells)
    _, potential_energy = grid_norms(potential, n, cells)
    y_cross = sum(dot(a, [y[i] for i in cell]) for a, cell in zip(gx, cells))
    potential_cross = sum(dot(a, [potential[i] for i in cell]) for a, cell in zip(gy, cells))
    defect_sq = inner(q0, q0) + 2*(potential_cross-y_cross) + potential_energy + energy
    assert defect_sq >= 0
    return y, norm, defect_sq*STABILITY_SQ, potential


def sqrt_upper(x, bits):
    if x < 0:
        raise ValueError("Negative exact squared quantity")
    scale = 1 << bits
    rounded = F(isqrt((x.numerator << (2*bits)) // x.denominator), scale)
    return rounded if rounded*rounded == x else rounded + F(1, scale)


def downward(x):
    value = float(x)
    return value if F(value) <= x else nextafter(value, -inf)


def projected_grid(values, n, k):
    cells = lattice(n)[0]
    fine = n//2
    out = [F(0)]*(3*k*k)
    for p in range(3):
        for i in range(fine):
            for j in range(fine):
                cell = cells[(p*fine+i)*fine+j]
                out[(p*k+i*k//fine)*k+j*k//fine] += F(1, 4*n*n)*sum(values[node] for node in cell)
    return out


def setup(f, initial, proposal):
    direction = proposal-initial
    r = f-apply(initial)
    c = apply(direction)
    return direction, r, c, inner(direction, direction), (inner(r,r), inner(c,c), inner(r-c,r-c))


def audit(direction_sq, norms, r, c, y, y_sq, eta_sq, n, config):
    bits = config["square_root_dyadic_bits"]
    cy = grid_data(c, n, y)
    a_full, c_full, b_full = norms
    defect = sqrt_upper(a_full*eta_sq, bits)
    records = []
    for k in config["projection_cells_per_half_axis"]:
        if k > n//2:
            continue
        assert n % (2*k) == 0
        pr, pc = [[sum(q) for patch in local_loads(p, k) for q in patch] for p in (r, c)]
        py = projected_grid(y, n, k)
        inv_area = 4*k*k
        prb = [a-b for a, b in zip(pr, pc)]
        a = a_full-inv_area*dot(pr, pr)
        b = b_full-inv_area*dot(prb, prb)
        c_sq = c_full-inv_area*dot(pc, pc)
        z_sq = y_sq-inv_area*dot(py, py)
        mean = inv_area*dot(pr, py)
        cz = cy-inv_area*dot(pc, py)
        assert min(a, b, c_sq, z_sq) >= 0
        denominator = config["theta_denominator"]
        candidates = []
        for j in range(denominator+1):
            theta = F(j, denominator)
            S = (1-theta)*a+theta*b-theta*(1-theta)*c_sq
            bound = mean+theta*cz-sqrt_upper(S*z_sq, bits)-defect
            candidates.append(bound)
        picked = max(range(denominator+1), key=candidates.__getitem__)
        rho = candidates[picked]
        alpha = F(float(min(1, max(0, rho/direction_sq)))) if direction_sq else F(0)
        gain = 2*alpha*rho-alpha*alpha*direction_sq
        if gain <= 0 or downward(gain) <= 0:
            alpha, gain = F(0), F(0)
        records.append({"k":k,"rank":3*k*k,"theta":str(F(picked,denominator)),
                        "alpha_hex":float(alpha).hex(),"alpha":float(alpha),
                        "floor":downward(gain),"floor_rational":str(gain),
                        "correlation_floor":downward(rho),"one_tail_correlation_floor":downward(candidates[0]),
                        "direction_squared":float(direction_sq),
                        "adjoint_defect_l2_upper":float(sqrt_upper(eta_sq,bits)),
                        "retained_correlation":float(mean),"omitted_update_pairing":float(cz)})
    return records


def run(config, extension_path=None):
    pairs, basis = features(config)
    applied = [apply(p) for p in basis]
    transforms = [moment_transform(p) for p in applied]
    stiffness = np.array([[float(F(1, 4)*sum(np.sum(a*b) for a, b in zip(p,q)))
                          for q in transforms] for p in basis])
    assert np.array_equal(stiffness, stiffness.T)
    points = qmc.Sobol(2, scramble=True, seed=config["seed"]).random_base2(11)
    inside = ((points[:,0] < .5) | (points[:,1] < .5)) & np.all((points > 0) & (points != .5), axis=1)
    points = points[inside][:config["sobol_points"]]
    extension = json.loads(extension_path.read_text(encoding="utf-8")) if extension_path else None
    exact = manufactured_field(extension)
    cases = ({extension["case"]:apply(exact)} if extension else
             {"manufactured":apply(exact),"duct":pack([polynomial([[1]])]*3)})
    summary = {}
    for name, f in cases.items():
        start = perf_counter()
        incumbent, proposed = train(f, basis, applied, stiffness, points)
        v, b = blend(basis, incumbent), blend(basis, proposed)
        family = {}
        for label, endpoint in (("ritz",b),("reverse",2*v-b)):
            d, r, c, D, norms = setup(f,v,endpoint)
            trials=[]
            for n in config["adjoint_cell_intervals"]:
                z, y_sq, eta_sq, _ = adjoint(d,n)
                rec = audit(D,norms,r,c,z,y_sq,eta_sq,n,config)
                if name != "duct":
                    oracle = inner(exact-v,d)
                    for row in rec:
                        alpha = F(float.fromhex(row["alpha_hex"]))
                        gain = 2*alpha*oracle-alpha*alpha*D
                        assert F(row["floor_rational"]) <= gain
                        row["observed_exact_gain"] = float(gain)
                        row["endpoint_exact_gain"] = float(2*oracle-D)
                trials.append({"intervals":n,"cuts":rec})
            main = max(trials[-1]["cuts"],key=lambda row:F(row["floor_rational"]))
            step = F(float.fromhex(main["alpha_hex"]))
            field = v + step*d
            row = {"best":main,"by_grid":trials,"integral":float(functional(field)),
                   "endpoint_integral":float(functional(endpoint))}
            if name != "duct":
                row["relative_l2"] = {
                    label:float(sqrt_upper(inner(p-exact,p-exact)/inner(exact,exact),100))
                    for label,p in (("incumbent",v),("proposal",endpoint),("guarded",field))}
            family[label] = row
        summary[name] = {"initial_hex":[float(x).hex() for x in incumbent],
                         "proposal_hex":[float(x).hex() for x in proposed],
                         "incumbent_integral":float(functional(v)),"updates":family,"seconds":perf_counter()-start}
        print(name, json.dumps({label:item["best"] for label,item in family.items()}), flush=True)
    config_path = ROOT/"data/lshape_protocol.json"
    report = {"protocol_sha256":sha256(config_path.read_bytes()).hexdigest(),"basis_indices":pairs,"cases":summary}
    if extension:
        report["extension_sha256"] = sha256(extension_path.read_bytes()).hexdigest()
    output = ROOT/"results"/("lshape_manufactured_extension.json" if extension else "lshape_certificate.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path)
    run(CONFIG, parser.parse_args().extension)
