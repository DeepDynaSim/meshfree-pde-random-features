"""Independent P1 Galerkin and equilibrated-flux reference on the L-section."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from math import comb, inf, log2, nextafter, sqrt
from pathlib import Path
import json
import platform
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


ROOT = Path(__file__).resolve().parents[1]
# Vertex order is lower left / lower right / upper right, then lower left /
# upper right / upper left. The shape gradients below omit the factor n.
GRADIENTS = np.array([[[-1, 0], [1, -1], [0, 1]],
                      [[0, -1], [1, 0], [-1, 1]]], dtype=np.int64)
FRACTIONAL_BITS = 40
DENOMINATOR = 1 << FRACTIONAL_BITS
DEFAULT_LEVELS = (16, 32, 64, 128, 256)


@dataclass
class Mesh:
    intervals: int
    vertices: np.ndarray
    triangles: np.ndarray
    kind: np.ndarray
    active: np.ndarray
    interior: np.ndarray

    @property
    def area(self):
        return 0.5 / self.intervals ** 2


@dataclass
class GridSolution:
    intervals: int
    case: str
    grid: np.ndarray
    stats: dict
    flux_potential_grid: np.ndarray = None

    def sample(self, points):
        """Evaluate the piecewise-affine field at (..., 2) points in x,y order."""
        points = np.asarray(points, dtype=float)
        x, y = np.moveaxis(points, -1, 0)
        valid = ((0 <= x) & (x <= 1) & (0 <= y) & (y <= 1)
                 & ((x <= .5) | (y <= .5)))
        n = self.intervals
        xp, yp = n * x[valid], n * y[valid]
        i = np.minimum(xp.astype(np.int64), n - 1)
        j = np.minimum(yp.astype(np.int64), n - 1)
        i[(xp == n // 2) & (j >= n // 2)] -= 1
        j[(yp == n // 2) & (i >= n // 2)] -= 1
        a, b = xp - i, yp - j
        low_left = self.grid[j, i]
        upper_right = self.grid[j + 1, i + 1]
        result = np.full(x.shape, np.nan)
        result[valid] = np.where(
            a >= b,
            (1-a)*low_left + (a-b)*self.grid[j, i+1] + b*upper_right,
            (1-b)*low_left + (b-a)*self.grid[j+1, i] + a*upper_right,
        )
        return result


def mesh(n):
    if n < 4 or n % 2:
        raise ValueError("Use an even number of intervals at least four.")
    midpoint = n // 2
    iy, ix = np.indices((n + 1, n + 1))
    vertices = np.stack((ix.ravel(), iy.ravel()), axis=1)
    active = (ix <= midpoint) | (iy <= midpoint)
    boundary = ((ix == 0) | (ix == n) | (iy == 0) | (iy == n)
                | ((ix == midpoint) & (iy >= midpoint))
                | ((iy == midpoint) & (ix >= midpoint)))
    lower, left = np.indices((n, n))
    retained = (lower < midpoint) | (left < midpoint)
    low_left = lower[retained] * (n + 1) + left[retained]
    low_right = low_left + 1
    upper_left = low_left + n + 1
    upper_right = upper_left + 1
    first = np.stack((low_left, low_right, upper_right), axis=1)
    second = np.stack((low_left, upper_right, upper_left), axis=1)
    triangles = np.concatenate((first, second))
    kind = np.repeat([0, 1], len(first))
    return Mesh(n, vertices, triangles, kind, active.ravel(), (active & ~boundary).ravel())


def manufactured_parts(points):
    x, y = np.moveaxis(points, -1, 0)
    left, below = np.maximum(.5 - x, 0), np.maximum(.5 - y, 0)
    xwall, ywall = x*(1-x), y*(1-y)
    slope_x, slope_y = 1 - 2*x, 1 - 2*y
    s = left ** 2 + below ** 2
    g = xwall * ywall * s
    gx = ywall * (slope_x*s - 2*xwall*left)
    gy = xwall * (slope_y*s - 2*ywall*below)
    weight = 1 + x/3 - y/5 + x*y/4
    return x, y, left, below, xwall, ywall, slope_x, slope_y, s, g, gx, gy, weight


def manufactured(points):
    """Exact manufactured Dirichlet field, with piecewise polynomial branches."""
    *_, g, gx, gy, weight = manufactured_parts(points)
    return g * weight


def manufactured_gradient(points):
    x, y, *_, g, gx, gy, weight = manufactured_parts(points)
    return np.stack((gx*weight + g*(1/3 + y/4), gy*weight + g*(-1/5 + x/4)), axis=-1)


def manufactured_source(points):
    """Strong source -Delta u off the x=1/2 and y=1/2 seams."""
    x, y, left, below, xwall, ywall, sx, sy, s, g, gx, gy, weight = manufactured_parts(points)
    gxx = ywall * (-2*s - 4*sx*left + 2*xwall*(x < .5))
    gyy = xwall * (-2*s - 4*sy*below + 2*ywall*(y < .5))
    return -(gxx+gyy)*weight - 2*gx*(1/3+y/4) - 2*gy*(-1/5+x/4)


def triangle_rule(order):
    """Duffy-mapped tensor Gauss rule with weights summing to one."""
    nodes, weights = leggauss(order)
    nodes, weights = (nodes + 1) / 2, weights / 2
    for r, wr in zip(nodes, weights):
        for s, ws in zip(nodes, weights):
            yield np.array([(1-r)*(1-s), r, (1-r)*s]), 2*(1-r)*wr*ws


def assemble(l):
    local = 0.5 * (GRADIENTS @ GRADIENTS.transpose(0, 2, 1))
    nvert = len(l.vertices)
    rows = np.broadcast_to(l.triangles[:, :, None], (len(l.triangles), 3, 3))
    cols = rows.transpose(0, 2, 1)
    return coo_matrix((local[l.kind].ravel(), (rows.ravel(), cols.ravel())),
                      shape=(nvert, nvert)).tocsr()


def distribute(l, values):
    return l.area * np.bincount(
        l.triangles.ravel(), weights=values.ravel(), minlength=len(l.vertices)
    )


def manufactured_load(l):
    points = l.vertices[l.triangles].transpose(0, 2, 1) / l.intervals
    gradients = l.intervals * GRADIENTS[l.kind]
    strong, weak = np.zeros((len(points), 3)), np.zeros((len(points), 3))
    for basis, weight in triangle_rule(5):
        xy = points @ basis
        strong += (weight * manufactured_source(xy))[:, None] * basis
        weak += weight * np.einsum("tki,ti->tk", gradients, manufactured_gradient(xy))
    rhs = distribute(l, strong)
    weak_rhs = distribute(l, weak)
    difference = rhs[l.interior] - weak_rhs[l.interior]
    return rhs, float(np.linalg.norm(difference) / np.linalg.norm(rhs[l.interior]))


def manufactured_errors(l, values):
    points = l.vertices[l.triangles].transpose(0, 2, 1) / l.intervals
    elements = values[l.triangles]
    grad = l.intervals * np.einsum("tk,tki->ti", elements, GRADIENTS[l.kind])
    sums = np.zeros(4)
    for basis, weight in triangle_rule(9):
        xy = points @ basis
        exact = manufactured(xy)
        exact_grad = manufactured_gradient(xy)
        sums += weight * np.array([np.sum((elements @ basis - exact) ** 2), np.sum(exact ** 2),
                                  np.sum((grad - exact_grad) ** 2), np.sum(exact_grad ** 2)])
    at_nodes = manufactured(l.vertices[l.interior] / l.intervals)
    node_error = values[l.interior] - at_nodes
    return {
        "relative_l2_error": float(np.sqrt(sums[0] / sums[1])),
        "relative_h1_seminorm_error": float(np.sqrt(sums[2] / sums[3])),
        "relative_interior_nodal_l2_error": float(np.linalg.norm(node_error) / np.linalg.norm(at_nodes)),
    }


def solve_linear(matrix, rhs, free):
    active = matrix[free][:, free]
    values = np.zeros(len(rhs))
    values[free] = spsolve(active.tocsc(), rhs[free])
    relative_residual = np.linalg.norm(active @ values[free] - rhs[free]) / np.linalg.norm(rhs[free])
    return values, float(relative_residual)


def dual_potential(l, matrix):
    """Fit the equilibrated flux p0+curl(psi) with one vertex fixed for gauge."""
    centroid = l.vertices[l.triangles].mean(axis=1) / l.intervals
    p0 = -0.5 * (centroid - 0.5)
    rotation = GRADIENTS[l.kind][..., [1, 0]] * [1, -1]
    rhs = distribute(l, -l.intervals * np.einsum("tki,ti->tk", rotation, p0))
    free = l.active.copy()
    free[0] = False
    return solve_linear(matrix, rhs, free)


def dyadic_nodes(values):
    if not np.all(np.isfinite(values)) or np.max(np.abs(values)) >= 1:
        raise ValueError("The reference values are too large for the fixed dyadic encoding.")
    return np.rint(values * DENOMINATOR).astype(np.int64)


def exact_dual_bracket(l, primal, dual):
    """Integrate decoded dyadic P1 nodal values and affine flux exactly."""
    nt = l.intervals
    denominator = DENOMINATOR
    elem = l.triangles
    gradients = GRADIENTS[l.kind]
    dprimal = np.einsum("ti,tij->tj", primal[elem], gradients).tolist()
    ddual = np.einsum("ti,tij->tj", dual[elem], gradients).tolist()
    cent = (2*l.vertices[elem].sum(axis=1) - 3*nt).tolist()
    # Python integers avoid overflow when squaring fixed-point derivatives.
    qi = Fraction(int(primal[elem].sum()), 6*nt*nt*denominator)
    energy = Fraction(sum(x*x + y*y for x, y in dprimal), 2*denominator**2)
    cross = Fraction(sum(y*cx - x*cy for (x, y), (cx, cy) in zip(ddual, cent)),
                     12*nt*nt*denominator)
    upper = (Fraction(1, 32) - cross
             + Fraction(sum(x*x + y*y for x, y in ddual), 2*denominator**2))
    lower = 2*qi - energy
    if not 0 < lower <= upper:
        raise ValueError("The exact primal/flux bracket is inconsistent.")
    return qi, lower, upper


def check_bracket_integrals(l, primal, dual, expected):
    """Cross-check with triangle determinants and the affine P1 mass identity."""
    n = l.intervals
    unit = DENOMINATOR
    flux_unit = 4*n*unit
    primal_integral, primal_energy, flux_energy = 0, 0, 0
    vertices = l.vertices[l.triangles].tolist()
    for points, values, stream in zip(vertices, primal[l.triangles].tolist(), dual[l.triangles].tolist()):
        (i0,j0), (i1,j1), (i2,j2) = points
        a, b, c, d = i1-i0, j1-j0, i2-i0, j2-j0
        assert a*d-b*c == 1
        v1, v2 = values[1]-values[0], values[2]-values[0]
        primal_integral += sum(values)
        primal_energy += (d*v1-b*v2)**2 + (a*v2-c*v1)**2
        s1, s2 = stream[1]-stream[0], stream[2]-stream[0]
        cx, cy = a*s2-c*s1, b*s2-d*s1
        px = [(n-2*i)*unit + 4*n*n*cx for i, j in points]
        py = [(n-2*j)*unit + 4*n*n*cy for i, j in points]
        flux_energy += sum(px)**2 + sum(py)**2 + sum(x*x+y*y for x, y in zip(px, py))
    integral = Fraction(primal_integral, 6*n*n*unit)
    lower = 2*integral-Fraction(primal_energy, 2*unit*unit)
    upper = Fraction(flux_energy, 24*n*n*flux_unit*flux_unit)
    assert (integral, lower, upper) == expected


def outward(value, sign):
    rounded = float(value)
    if sign * (Fraction(rounded) - value) < 0:
        rounded = nextafter(rounded, sign * inf)
    return rounded


def outward_sqrt(value):
    rounded = sqrt(outward(value, 1))
    rounded = rounded if Fraction(rounded)**2 >= value else nextafter(rounded, inf)
    assert Fraction(rounded)**2 >= value
    return rounded


def flow_record(q, lower, upper, nodal_max):
    # l=2 mm, constant G=250 Pa/m, mu=1 mPa*s, rho=1000 kg/m^3, Lz=0.2 m.
    length, gradient, viscosity = Fraction(1, 500), Fraction(250), Fraction(1, 1000)
    density, duct_length = Fraction(1000), Fraction(1, 5)
    area, perimeter = 3 * length**2 / 4, 4 * length
    hydraulic_diameter = 4 * area / perimeter
    velocity_scale = gradient * length**2 / viscosity
    flow_scale = velocity_scale * length**2
    estimate = q * flow_scale
    speed = estimate / area
    re = density * speed * hydraulic_diameter / viscosity
    brackets = {"unit_flow": [outward(lower, -1), outward(upper, 1)],
                "flow_m3_per_s": [outward(lower*flow_scale, -1), outward(upper*flow_scale, 1)],
                "flow_mL_per_min": [outward(lower*flow_scale*60000000, -1),
                                    outward(upper*flow_scale*60000000, 1)]}
    return {
        "unit_flow": float(q), "unit_flow_exact_p1": str(q),
        "unit_flow_bracket_exact": [str(lower), str(upper)],
        "unit_flow_bracket_width": outward(upper-lower, 1),
        "brackets": brackets,
        "l2_reference_error_upper": outward_sqrt((upper-lower)/18),
        "relative_l2_reference_error_upper": outward_sqrt((upper-lower)/(24*lower**2)),
        "scale_length_m": float(length), "dynamic_viscosity_Pa_s": float(viscosity),
        "density_kg_per_m3": float(density), "axial_length_m": float(duct_length),
        "pressure_gradient_Pa_per_m": float(gradient),
        "pressure_drop_Pa": float(gradient*duct_length),
        "area_m2": float(area), "perimeter_m": float(perimeter),
        "hydraulic_diameter_m": float(hydraulic_diameter),
        "velocity_scale_m_per_s": float(velocity_scale),
        "maximum_p1_velocity_m_per_s": nodal_max*float(velocity_scale),
        "mean_velocity_m_per_s": float(speed), "flow_m3_per_s": float(estimate),
        "flow_mL_per_min": float(estimate*60000000), "reynolds_hydraulic": float(re),
        "mean_wall_shear_Pa_exact_balance": float(gradient*area/perimeter),
        "darcy_poiseuille_number": float(2*gradient*hydraulic_diameter**2/(viscosity*speed)),
    }


def solve(intervals, case="duct"):
    """Solve the normalized Dirichlet problem by conforming P1 elements."""
    start = perf_counter()
    l = mesh(intervals)
    matrix = assemble(l)
    if case == "manufactured":
        rhs, consistency = manufactured_load(l)
    elif case == "duct":
        rhs = distribute(l, np.full(l.triangles.shape, 1/3))
    else:
        raise ValueError(f"Unknown L-section load {case!r}.")
    values, residual = solve_linear(matrix, rhs, l.interior)
    boundary = l.active & ~l.interior
    stats = {"intervals": intervals, "interior_dofs": int(l.interior.sum()),
             "boundary_vertices": int(boundary.sum()), "elements": len(l.triangles),
             "domain_area": len(l.triangles)*l.area, "max_boundary_value": float(abs(values[boundary]).max()),
             "relative_linear_residual": residual}
    dual_grid = None
    if case == "manufactured":
        stats["strong_weak_load_relative_difference"] = consistency
        stats.update(manufactured_errors(l, values))
    else:
        potential, dual_residual = dual_potential(l, matrix)
        primal_codes, dual_codes = dyadic_nodes(values), dyadic_nodes(potential)
        q, lower, upper = exact_dual_bracket(l, primal_codes, dual_codes)
        check_bracket_integrals(l, primal_codes, dual_codes, (q, lower, upper))
        values = primal_codes.astype(float) / DENOMINATOR
        potential = dual_codes.astype(float) / DENOMINATOR
        potential[~l.active] = np.nan
        dual_grid = potential.reshape((intervals+1, intervals+1))
        stats["relative_dual_linear_residual"] = dual_residual
        stats["dyadic_fractional_bits"] = FRACTIONAL_BITS
        stats["exact_affine_mass_cross_check"] = True
        stats["flow"] = flow_record(q, lower, upper, float(values.max()))
    values[~l.active] = np.nan
    stats["seconds_including_diagnostics"] = perf_counter() - start
    return GridSolution(intervals, case, values.reshape((intervals+1, intervals+1)), stats, dual_grid)


def relative_grid_change(coarse, fine):
    l = mesh(fine.intervals)
    xy = l.vertices[l.active] / l.intervals
    difference = np.zeros(len(l.vertices))
    difference[l.active] = fine.grid.ravel()[l.active] - coarse.sample(xy)
    pairs = difference[l.triangles]
    fields = fine.grid.ravel()[l.triangles]
    # The same diagonal gives nested affine spaces. Integrate the two P1
    # fields with the exact local P1 mass formula, evaluated in binary64.
    mass_sum = lambda a: np.sum(a.sum(axis=1)**2) + np.sum(a**2)
    return float(np.sqrt(mass_sum(pairs) / mass_sum(fields)))


def feature_factor(degree, patch):
    """One-axis exterior factor times a shifted Legendre polynomial."""
    legendre = [sum(comb(degree,k)*comb(degree+k,k)*comb(k,r)
                    * Fraction(patch-2,2)**(k-r) / 2**r
                    for k in range(r,degree+1)) for r in range(degree+1)]
    exterior = np.convolve([Fraction(patch,2), Fraction(1,2)],
                           [1-Fraction(patch,2), -Fraction(1,2)])
    return np.convolve(legendre, exterior)


def decode_trial(descriptors, coefficients, patch):
    """Decode a patch into monomial coefficients using the binomial Legendre formula."""
    i, j = patch
    size = 5 + max(max(pair) for pair in descriptors)
    field = np.zeros((size,size), dtype=object)
    hinge = [Fraction(1,4), -Fraction(1,2), Fraction(1,4)]
    for (sx,sy), coefficient in zip(descriptors, coefficients):
        x, y = feature_factor(sx,i), feature_factor(sy,j)
        if i == 0:
            h = np.outer(np.convolve(x,hinge), y)
            field[:h.shape[0],:h.shape[1]] += coefficient*h
        if j == 0:
            h = np.outer(x, np.convolve(y,hinge))
            field[:h.shape[0],:h.shape[1]] += coefficient*h
    return field


def exact_patch_inner(a, b):
    """Exact inner product after an affine map from a half-size patch."""
    terms_a = [(i,j,c) for (i,j), c in np.ndenumerate(a) if c]
    terms_b = [(i,j,c) for (i,j), c in np.ndenumerate(b) if c]
    return sum(Fraction(c*d, 4*(i+k+1)*(j+l+1))
               for i,j,c in terms_a for k,l,d in terms_b)


def p1_patch_inner(coefficients, nodal_codes):
    """Integrate a patch polynomial against the dyadic P1 field precisely."""
    k = len(nodal_codes)-1
    base, right = nodal_codes[:-1,:-1].T, nodal_codes[:-1,1:].T
    top, diagonal = nodal_codes[1:,:-1].T, nodal_codes[1:,1:].T
    powers = np.array([[x**i for x in range(k)] for i in range(len(coefficients))], dtype=object)
    totals = [powers @ t @ powers.T for t in (base, right-base, diagonal-right, diagonal-top, top-base)]
    result = Fraction(0)
    for (p,q), coefficient in np.ndenumerate(coefficients):
        if not coefficient:
            continue
        term = Fraction(0)
        for a in range(p+1):
            for b in range(q+1):
                w0,w1,w2,w3,w4 = [v[p-a,q-b] for v in totals]
                # In each cell the two triangles are split by the local diagonal.
                # Integrate monomials on 0 <= y <= x <= 1, then on 0 <= x <= y <= 1.
                moment = (Fraction(w0,(a+1)*(b+1)) + Fraction(w1,(b+1)*(a+b+3))
                          + Fraction(w2,(b+2)*(a+b+3)) + Fraction(w3,(a+2)*(a+b+3))
                          + Fraction(w4,(a+1)*(a+b+3)))
                term += comb(p,a)*comb(q,b)*moment
        result += coefficient*term / (4*DENOMINATOR*k**(p+q+2))
    return result


def verify_duct_decisions(certificate, folder):
    certificate_bytes = certificate.read_bytes()
    numbered = json.loads(certificate_bytes)
    duct = numbered["cases"]["duct"]
    coefficients = [[Fraction(float.fromhex(value)) for value in duct[key]]
                    for key in ("initial_hex", "proposal_hex")]
    series = json.loads((folder/"lshape_reference.json").read_text(encoding="utf-8"))["levels"]
    measured = series[-1]["duct"]
    with np.load(folder/"lshape_reference_fields.npz") as data:
        full_mesh = mesh(measured["intervals"])
        primal = dyadic_nodes(np.nan_to_num(data["duct"]).ravel())
        dual = dyadic_nodes(np.nan_to_num(data["duct_flux_potential"]).ravel())
        q, lower, upper = exact_dual_bracket(full_mesh, primal, dual)
        assert (str(lower), str(upper)) == tuple(measured["flow"]["unit_flow_bracket_exact"])
        h = full_mesh.intervals // 2
        grid = primal.reshape((2*h+1,2*h+1)).astype(object)
    decoded = numbered["basis_indices"]
    moment, direction_norm_sq = Fraction(0), Fraction(0)
    for i,j in ((0,0),(1,0),(0,1)):
        v, b = [decode_trial(decoded, p, (i,j)) for p in coefficients]
        d = b-v
        tile = grid[j*h:(j+1)*h+1,i*h:(i+1)*h+1]
        moment += p1_patch_inner(d,tile) - exact_patch_inner(v,d)
        direction_norm_sq += exact_patch_inner(d,d)
    actual = duct["updates"]["ritz"]["best"]
    assert abs(float(direction_norm_sq)-actual["direction_squared"]) <= 1e-15
    radius_sq = (upper-lower)*direction_norm_sq/18
    radius = Fraction(outward_sqrt(radius_sq))
    report = {"reference_intervals": full_mesh.intervals,
              "production_certificate_sha256": sha256(certificate_bytes).hexdigest(),
              "direction_norm_sq_exact": str(direction_norm_sq), "p1_error_direction_pairing_exact": str(moment),
              "continuum_correlation_radius_sq_upper_exact": str(radius_sq), "decisions": {}}
    for key, step, sign in (("accepted_ritz",Fraction(float.fromhex(actual["alpha_hex"])),1),
                            ("ritz_endpoint",Fraction(1),1), ("reflected_endpoint",Fraction(1),-1)):
        center = 2*step*sign*moment - step**2*direction_norm_sq
        lo, hi = center - 2*step*radius, center + 2*step*radius
        report["decisions"][key] = {"alpha":float(step), "p1_reference_gain":float(center),
                                    "continuum_gain_outer_interval":[outward(lo,-1),outward(hi,1)]}
        if key == "accepted_ritz":
            assert step > 0 and lo > 0
            assert Fraction(actual["floor_rational"]) <= hi
            report["decisions"][key]["production_gain_floor"] = actual["floor"]
            report["decisions"][key]["production_floor_confirmed_by_independent_lower"] = (
                Fraction(actual["floor"]) <= Fraction(actual["floor_rational"]) <= lo
            )
        if key == "reflected_endpoint":
            assert hi < 0
    (folder/"lshape_reference_duct_gain.json").write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report["decisions"],indent=2))


def run(levels, folder):
    if any(fine != 2*coarse for coarse, fine in zip(levels[:-1], levels[1:])):
        raise ValueError("The reference run needs nested levels doubling the interval count.")
    folder.mkdir(parents=True, exist_ok=True)
    result = {"domain": "(0,1)^2 minus the upper-right quadrant",
              "triangulation": "Each retained cell is split southwest to northeast",
              "fields_order": "rows are y, columns are x, absent vertices are NaN",
              "manufactured_field": "g=(x-x^2)(y-y^2)((1/2-x)_+^2+(1/2-y)_+^2), u=g(1+x/3-y/5+xy/4)",
              "physical_model": "Steady incompressible Newtonian fully developed flow in an idealized straight L-shaped duct",
              "python_version": platform.python_version(), "numpy_version": np.__version__,
              "scipy_version": scipy.__version__, "levels": []}
    previous = None
    for n in levels:
        fields = {case: solve(n, case) for case in ("manufactured", "duct")}
        row = {"intervals": n, **{key: value.stats for key, value in fields.items()}}
        for case in fields:
            check = row[case]
            assert check["domain_area"] == .75 and check["boundary_vertices"] == 4*n
            assert check["max_boundary_value"] == 0 and check["relative_linear_residual"] < 1e-8
        assert row["manufactured"]["strong_weak_load_relative_difference"] < 2e-9
        np.testing.assert_allclose(fields["duct"].grid.T, fields["duct"].grid,
                                   atol=2/DENOMINATOR, rtol=0, equal_nan=True)
        if previous:
            for case in fields:
                row[case]["relative_l2_change_from_coarser"] = relative_grid_change(previous[case], fields[case])
            for metric in ("relative_l2_error", "relative_h1_seminorm_error", "relative_interior_nodal_l2_error"):
                row["manufactured"][metric + "_order"] = log2(previous["manufactured"].stats[metric]
                                                               / row["manufactured"][metric])
            lo, up = row["duct"]["flow"]["unit_flow_bracket_exact"]
            oldlo, oldup = previous["duct"].stats["flow"]["unit_flow_bracket_exact"]
            assert Fraction(oldlo) <= Fraction(lo) <= Fraction(up) <= Fraction(oldup)
        result["levels"].append(row)
        previous = fields
    last_n = levels[-1]
    coordinates = np.linspace(0, 1, last_n + 1)
    np.savez_compressed(folder/"lshape_reference_fields.npz", x=coordinates, y=coordinates,
                       manufactured=fields["manufactured"].grid, duct=fields["duct"].grid,
                       duct_flux_potential=fields["duct"].flux_potential_grid)
    (folder/"lshape_reference.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in result["levels"]:
        print(f"n={row['intervals']:3d} manufactured relative L2={row['manufactured']['relative_l2_error']:.6e}, "
              f"Q unit={row['duct']['flow']['unit_flow']:.10f}, "
              f"Q bracket={row['duct']['flow']['brackets']['unit_flow']}")


if __name__ == "__main__":
    argument = argparse.ArgumentParser(description=__doc__)
    argument.add_argument("--levels", nargs="+", type=int, default=DEFAULT_LEVELS)
    argument.add_argument("--output", type=Path, default=ROOT/"results")
    argument.add_argument("--check-certificate", type=Path,
                          help="Independently enclose duct gains using the saved P1 reference.")
    args = argument.parse_args()
    if args.check_certificate:
        verify_duct_decisions(args.check_certificate, args.output)
    else:
        run(args.levels, args.output)
