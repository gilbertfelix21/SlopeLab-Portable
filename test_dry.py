import csv
import math
import tempfile
import unittest
from pathlib import Path
import numpy as np
from geometry import Slope, discretize, intersections
from stability import METHODS, TOL, critical_slices, search, solve
from run_dry import export


class DryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.soil = Slope()
        cls.trials, cls.arcs, cls.results = search(cls.soil)
        cls.arc = cls.arcs[cls.results[METHODS[0]].best()]

    def test_acads_1a(self):
        self.assertAlmostEqual(self.soil.run, 20.)
        self.assertGreater(len(self.arcs), 4000)
        # Published values apply to slice methods only. Check friction circle
        # against the same 1.00 tolerance and independent force integration below.
        for method, reference in zip(METHODS, [0.987, None, 0.986]):
            with self.subTest(method=method):
                a = self.results[method]
                self.assertEqual(a.counts(), {'converged':len(self.arcs)})
                self.assertLessEqual(a.residual.max(), TOL)
                self.assertAlmostEqual(a.fos.min(), 1., delta=0.02)
                if reference is not None:
                    self.assertAlmostEqual(a.fos.min(), reference, delta=0.006)

    def test_published_bishop_circle(self):
        # Slide2 verification manual Fig 1.2, translated by (-30, -25) m.
        arc, = intersections(self.soil, -0.896, 30.527, 30.527)
        self.assertAlmostEqual(arc.left, 0.027, delta=0.002)
        self.assertAlmostEqual(arc.right, 21.700, delta=0.002)
        result = solve(discretize(self.soil, [arc], 80), self.soil)
        self.assertAlmostEqual(result['Bishop'].fos[0], 0.987, delta=0.001)

    def test_geometry(self):
        for a in self.arcs[::13]:
            x = np.linspace(a.left, a.right, 201)
            y = a.base(x)
            depths = self.soil.ground(x)-y
            np.testing.assert_allclose(depths[[0,-1]], 0., atol=1e-7)
            self.assertGreater(depths[1:-1].min(), 0.)
            self.assertGreaterEqual(y.min(), -self.soil.depth-1e-7)
        self.assertFalse(list(intersections(self.soil, 3, 30, 36)))

    def test_slice_equilibrium(self):
        for method, result in self.results.items():
            j = result.best()
            if method == 'Friction circle':
                with self.assertRaisesRegex(ValueError, 'whole-mass'):
                    critical_slices(self.soil, self.arcs[j], 80, result, j)
                continue
            s, n, t, right = critical_slices(self.soil, self.arcs[j], 80, result, j)
            sin, cos, w = s.sin[0], s.cos[0], s.weight[0]
            vertical = n*cos+t*sin-w
            horizontal = t*cos-n*sin
            if right is not None:
                e = np.r_[0, right]
                x = result.lam[j]*np.sin(np.pi*np.arange(81)/80)*e
                self.assertLess(abs(e[-1])/w.sum(), TOL)
                np.testing.assert_allclose(horizontal-np.diff(e), 0, atol=1e-9)
                vertical -= np.diff(x)
            np.testing.assert_allclose(vertical, 0., atol=1e-9)
            if method != 'Bishop':
                self.assertLess(abs(horizontal.sum())/w.sum(), 1e-8)
            self.assertLess(abs((t-w*sin).sum())/w.sum(), 1e-8)

    def test_friction_resultant(self):
        # Independent angular quadrature, using endpoints rather than sagitta.
        r = self.results['Friction circle']
        for i in [r.best(), *range(0, len(self.arcs), 127)]:
            arc = self.arcs[i]
            a = math.asin((arc.left-arc.xc)/arc.radius)
            b = math.asin((arc.right-arc.xc)/arc.radius)
            u = (np.arange(10000)+.5)/10000
            load = np.sin(np.pi*u)
            k = load.sum()/abs((load*np.exp(1j*(a+(b-a)*u))).sum())
            self.assertAlmostEqual(r.correction[i], k, places=8)
            f = r.fos[i]
            s = discretize(self.soil, [arc], 80)
            c = self.soil.cohesion*s.width/s.cos/f
            reaction = math.hypot((c*s.cos).sum(), (s.weight-c*s.sin).sum())
            phi_m = math.atan(math.tan(math.radians(self.soil.phi))/f)
            resistance = c.sum()+reaction*k*math.sin(phi_m)
            self.assertAlmostEqual(resistance/(s.weight*s.sin).sum(), 1., places=8)

    def test_friction_only(self):
        soil=Slope(cohesion=0.)
        s=discretize(soil,[self.arc],80)
        result=solve(s,soil)['Friction circle']
        x=(s.weight*s.sin).sum()/(result.correction[0]*s.weight.sum())
        expected=math.tan(math.radians(soil.phi))/math.tan(math.asin(x))
        self.assertAlmostEqual(result.fos[0],expected,places=8)

    def test_cohesion_only_moment_solution(self):
        soil = Slope(phi=0)
        s = discretize(soil, [self.arc], 80)
        target = soil.cohesion*(s.width/s.cos).sum()/(s.weight*s.sin).sum()
        r = solve(s, soil)
        for key in METHODS:
            self.assertAlmostEqual(r[key].fos[0], target, delta=1e-8)

    def test_mesh_sensitivity(self):
        _, _, fine = search(self.soil, slices=160)
        for key in METHODS:
            self.assertAlmostEqual(self.results[key].fos.min(), fine[key].fos.min(), delta=0.001)

    def test_strength_scaling(self):
        # Scaling both cohesion and unit weight preserves a dry FOS.
        soil = Slope(gamma=30, cohesion=4.5)
        r = solve(discretize(soil, [self.arc], 80), soil)
        for key in METHODS:
            self.assertAlmostEqual(r[key].fos[0], self.results[key].fos[self.arcs.index(self.arc)])

    def test_invalid_input(self):
        for kwargs in [dict(phi=-1),dict(angle=90),dict(depth=0),dict(gamma=float('nan')),
                       dict(height=float('inf')),dict(cohesion=0,phi=0)]:
            with self.assertRaises(ValueError):
                Slope(**kwargs)
        with self.assertRaises(ValueError):
            search(self.soil, centers=1)
        with self.assertRaises(ValueError):
            search(self.soil, bounds=(300, 350, 25, 40))

    def test_forced_iteration_limit_and_csv(self):
        failed = solve(discretize(self.soil,[self.arc],80), self.soil, max_steps=1,mp_steps=1)
        for a in failed.values():
            self.assertIsNone(a.best())
            self.assertTrue(np.isnan(a.fos[0]))
            self.assertEqual(a.status[0], 'iteration limit')
        with tempfile.TemporaryDirectory() as d:
            export(Path(d),[self.arc],failed,{})
            with (Path(d)/'circles.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),3)
            for row in rows:
                self.assertEqual(row['fos'],'')
                self.assertEqual(row['critical'],'False')


if __name__ == '__main__':
    unittest.main()
