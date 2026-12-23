from dataclasses import replace
from math import tan, radians
import unittest
import numpy as np
from coupled import Case, Transfer, strength_intercept, analyze, study, study_values
from geometry import grid, discretize
from seepage import simulate, Storm, Controls
from stability import solve, METHODS, critical_slices


class CouplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case=Case(centers=5,radii=4,slices=24,columns=3,
                      controls=Controls(.05,.125),storm=Storm(30,2,2,.5))
        cls.model=analyze(cls.case)
        cls.arcs=grid(cls.case.slope,5,4,cls.case.box)[1]
        cls.s=discretize(cls.case.slope,cls.arcs,24)

    def test_hydrostatic_exact_and_column_nodes(self):
        cols=self.model.columns
        s=self.s
        d=s.weight/(self.case.slope.gamma*s.width)
        sampler=Transfer(s,self.case,cols)
        u=sampler.pressure(np.concatenate([c.head[0]-c.head[0] for c in cols]))
        np.testing.assert_allclose(u,9.81*(d-self.case.slope.ground(s.x)-2),atol=1e-10)
        x=np.array([[cols[1].x,cols[2].x,cols[3].x]])
        a=replace(s,x=x,width=np.ones((1,1)),weight=np.ones_like(x)*2.)
        sampler=Transfer(a,self.case,cols)
        u=sampler.pressure(np.concatenate([c.head[4]-c.head[0] for c in cols]))
        np.testing.assert_allclose(u[0],[c.head[4,2]*9.81 for c in cols[1:-1]],atol=1e-10)

    def test_pressure_and_suction_signs(self):
        sl=self.case.slope
        u=np.array([-10.,0.,10.])
        np.testing.assert_allclose(strength_intercept(u,sl,10),[3+10*tan(radians(10)),3,3-10*tan(radians(19.6))])
        self.assertEqual(strength_intercept(-50,sl,0),sl.cohesion)
        for phi in [-1,22,np.nan]:
            with self.assertRaises(ValueError):
                replace(self.case,phi_b=phi)

    def test_dry_reduction_and_monotonic_strength(self):
        sl=self.case.slope
        dry=solve(self.s,sl)
        wet=[]
        for v in [-2.,0.,2.]:
            ci=strength_intercept(np.full_like(self.s.x,v),sl,10)
            wet.append(solve(replace(self.s,intercept=ci),sl))
        for method in METHODS:
            np.testing.assert_allclose(wet[1][method].fos,dry[method].fos,equal_nan=True)
            self.assertGreater(wet[0][method].fos[wet[0][method].best()],np.nanmin(dry[method].fos))
            self.assertLess(np.nanmin(wet[2][method].fos),np.nanmin(dry[method].fos))

    def test_wet_mp_force_and_moment(self):
        sl=self.case.slope
        cols=self.model.columns
        u=Transfer(self.s,self.case,cols).pressure(np.concatenate([c.head[4]-c.head[0] for c in cols]))
        ci=strength_intercept(u,sl,10)
        m=solve(replace(self.s,intercept=ci),sl)[METHODS[-1]]
        i=m.best()
        s,n,t,e=critical_slices(sl,self.arcs[i],24,m,i,ci[i:i+1])
        e=np.r_[0,e]
        x=e*m.lam[i]*np.sin(np.linspace(0,np.pi,len(e)))
        np.testing.assert_allclose(t*s.cos[0]-n*s.sin[0],np.diff(e),atol=1e-8)
        np.testing.assert_allclose(n*s.cos[0]+t*s.sin[0]-s.weight[0],np.diff(x),atol=1e-8)
        self.assertLess(abs((t-s.weight*s.sin).sum())/s.weight.sum(),1e-9)
        self.assertLess(abs(e[-1])/s.weight.sum(),1e-9)
        np.testing.assert_allclose(t*m.fos[i],ci[i]*s.width[0]/s.cos[0]+n*tan(radians(sl.phi)),atol=1e-8)

    def test_zero_rain_reference(self):
        run=analyze(replace(self.case,storm=replace(self.case.storm,intensity=0)))
        for a,b in zip(self.model.comparison(),run.comparison()):
            self.assertAlmostEqual(a['no_rain'],b['no_rain'])
            self.assertAlmostEqual(b['no_rain'],b['minimum'])
            self.assertAlmostEqual(b['no_rain'],b['final'])
            self.assertLess(a['minimum'],b['minimum'])

    def test_no_solution_is_not_a_number(self):
        run=analyze(self.case,columns=self.model.columns,max_steps=1,mp_steps=1)
        for row in run.rows:
            self.assertIsNone(row['fos'])
            self.assertEqual(row['failed_arcs'],run.eligible)
            self.assertIn('iteration limit',row['failures'])
        for row in run.comparison():
            self.assertIsNone(row['minimum'])

    def test_study_reuse_and_failed_variant(self):
        rows=study(self.model,dict(angle=[30],duration=[-1],intensity=[30]))
        self.assertEqual(len(rows),9)
        independent=analyze(replace(self.case,slope=replace(self.case.slope,angle=30)))
        for row,cmp in zip(rows,independent.comparison()):
            self.assertAlmostEqual(row['minimum'],cmp['minimum'],places=7)
        self.assertTrue(all(r['error'] and r['minimum'] is None for r in rows[3:6]))
        self.assertEqual([r['minimum'] for r in rows[-3:]],[r['minimum'] for r in self.model.comparison()])
        for v in study_values(self.case).values():
            self.assertEqual(len(set(v)),3)
