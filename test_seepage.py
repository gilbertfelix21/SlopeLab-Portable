import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
from geometry import Slope
from seepage import (Hydraulic, Storm, Controls, ConvergenceError, simulate,
                     simulate_column, advance, tridiagonal, solve_banded)
from run_seepage import write_csv


class SeepageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.columns = simulate(controls=Controls(backend='numpy'))
        cls.toe = cls.columns[1]

    def test_hydraulic_limits_and_derivative(self):
        soil = Hydraulic()
        h = np.array([-30.,-2.,-.5,-.05,0.,1.])
        theta, capacity, k = soil.properties(h)
        self.assertTrue(np.all(np.diff(theta)>=0) and np.all(np.diff(k)>=0))
        self.assertEqual(k[-1],soil.ks/1000)
        self.assertEqual(theta[-1],soil.theta_s)
        self.assertEqual(capacity[-1],0.)
        d = 1e-6
        numerical = (soil.properties(h[:-2]+d)[0]-soil.properties(h[:-2]-d)[0])/(2*d)
        np.testing.assert_allclose(capacity[:-2],numerical,rtol=1e-6)
        # Closed-form check at alpha |h| = 1
        m = 1-1/soil.n
        self.assertAlmostEqual(soil.properties(-1/soil.alpha)[2],
                               soil.ks/1000*2**(-m/2)*(1-2**(-m))**2)

    def test_linear_solve(self):
        d = np.arange(1.,10.)+1
        lo, up = -np.arange(1.,9.)/5, -np.arange(1.,9.)/3
        b = np.sqrt(d)
        expected = np.linalg.solve(np.diag(d)+np.diag(lo,-1)+np.diag(up,1),b)
        for backend in (['numpy','scipy'] if solve_banded else ['numpy']):
            np.testing.assert_allclose(tridiagonal(d,lo,up,b,backend),expected,rtol=1e-12)

    def test_no_rain_hydrostatic_at_each_station(self):
        for c in simulate(storm=Storm(0,2,2,.45),controls=Controls(.05),columns=3):
            np.testing.assert_allclose(c.head-np.array([c.z-c.ground-2]),0.,atol=1e-10)
            np.testing.assert_allclose(c.runoff+c.infiltration,0.,atol=1e-12)
            self.assertLess(abs(c.balance).max(),1e-9)
            self.assertAlmostEqual(c.pressure[0,-1],9.81*3)

    def test_exact_saturated_darcy_flux(self):
        # h(z)=0.8z is a stationary saturated solution with q=Ks*(1-0.8).
        h = 0.8*np.linspace(0,1,21)
        s = advance(h,.05,.1,.030,Hydraulic(),Controls())
        np.testing.assert_allclose(h,s.head,atol=1e-12)
        self.assertAlmostEqual(s.infiltration,.010*.2*.1,places=13)
        self.assertAlmostEqual(s.drainage,s.infiltration,places=13)

    def test_water_table_at_surface(self):
        c = simulate_column(0,Slope(),0,Hydraulic(),Storm(30,2,1),Controls(.05))
        np.testing.assert_allclose(c.runoff,c.rain,atol=1e-9)
        np.testing.assert_allclose(c.storage,0,atol=1e-9)

    def test_light_rain_and_unaligned_storm_end(self):
        c = simulate_column(0,Slope(),2,Hydraulic(),Storm(1,1.3,.7,.5),Controls(.05))
        np.testing.assert_allclose(c.times,[0,.5,1,1.3,1.8,2])
        self.assertAlmostEqual(c.infiltration[-1],1.3)
        self.assertAlmostEqual(c.runoff[-1],0.)

    def test_capacity_switch_and_redistribution(self):
        c = self.toe
        j = np.searchsorted(c.times,6.)
        self.assertGreater(c.infiltration[j],60.)  # dry suction allows more than Ks*t
        self.assertGreater(c.runoff[j],0.)
        self.assertTrue(np.all(c.head[:,0] <= 0.))
        self.assertEqual(c.head[j,0],0.)
        self.assertLess(c.head[-1,0],0.)
        self.assertLess(c.head[-1,16],c.head[j,16])
        self.assertGreater(c.head[-1,96],c.head[j,96])
        np.testing.assert_allclose(c.infiltration[j:],c.infiltration[j],atol=1e-9)
        np.testing.assert_allclose(c.runoff[j:],c.runoff[j],atol=1e-9)

    def test_independent_integral_balance(self):
        self.assertEqual(len(self.columns),7)
        for c in self.columns:
            self.assertTrue(np.all(np.isfinite(c.pressure)))
            self.assertTrue(np.all(np.diff(c.runoff)>=-1e-11))
            self.assertTrue(np.all(np.diff(c.infiltration)>=-1e-11))
            self.assertTrue(np.all((c.theta>=.08)&(c.theta<=.43)))
            water = np.sum((c.theta[:,1:]+c.theta[:,:-1])*.5*np.diff(c.z),axis=1)
            delta = 1000*(water-water[0])
            rain = 30*np.minimum(c.times,6.)
            np.testing.assert_allclose(rain,c.infiltration+c.runoff,atol=1e-8,rtol=0)
            np.testing.assert_allclose(c.infiltration,c.drainage+delta,atol=1e-6,rtol=0)
            self.assertLessEqual(c.max_residual,1e-11)
        np.testing.assert_allclose(self.columns[0].head,self.toe.head)
        self.assertGreater(self.columns[-2].infiltration[-1],self.toe.infiltration[-1])

    def test_nonzero_base_drainage(self):
        c = simulate_column(0,Slope(),.2,Hydraulic(),Storm(100,5,1),Controls(.025))
        self.assertGreater(c.drainage[-1],1.)
        self.assertAlmostEqual(c.infiltration[-1],c.storage[-1]+c.drainage[-1],places=6)

    def test_refinement(self):
        c = simulate_column(0,Slope(),2,Hydraulic(),Storm(),Controls(.003125,.015625))
        self.assertLess(abs(c.infiltration[-1]/self.toe.infiltration[-1]-1),.01)
        self.assertLess(abs(c.pressure[24,32]-self.toe.pressure[24,16]),.02)

    def test_invalid_inputs(self):
        for args in [dict(theta_r=.5),dict(alpha=-1),dict(n=1),dict(ks=0),dict(n=np.nan)]:
            with self.assertRaises(ValueError):
                Hydraulic(**args)
        for args in [dict(intensity=-1),dict(duration=-1),dict(dt=0),dict(post=np.inf)]:
            with self.assertRaises(ValueError):
                Storm(**args)
        with self.assertRaises(ValueError):
            simulate(water_table=6)
        with self.assertRaises(ValueError):
            simulate(columns=1)
        with self.assertRaises(ValueError):
            Controls(dz=0)

    def test_failure_has_location_and_time(self):
        with self.assertRaisesRegex(ConvergenceError,'x=0 m, t=0 h.*iteration limit'):
            simulate_column(0,Slope(),2,Hydraulic(),Storm(),Controls(max_iter=1,min_step=.01))

    def test_csv_units_and_row_counts(self):
        c = simulate_column(0,Slope(),2,Hydraulic(),Storm(1,.5,.5),Controls(.1))
        with tempfile.TemporaryDirectory() as d:
            write_csv(Path(d),[c],{})
            with (Path(d)/'profiles.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),len(c.z)*len(c.times))
            self.assertAlmostEqual(float(rows[0]['pressure_kPa']),-19.62)
            with (Path(d)/'balance.csv').open() as f:
                self.assertAlmostEqual(float(list(csv.DictReader(f))[-1]['rain_mm']),.5)


if __name__ == '__main__':
    unittest.main()
