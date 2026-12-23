"""Exercise the presentation layer and calculation endpoints without opening a port."""
import csv
import io
import json
import unittest
import zipfile
from pathlib import Path
from present import make_case, flat_inputs, DEFAULTS, ROOT, html
from coupled import Case
from launch import request_result

SMALL=dict(duration=.5,post=.25,columns=3,centers=4,radii=3,slices=20,dz=.1,max_step=.125)


def send(path, inputs, include=False):
    return request_result(path,json.dumps(dict(values=inputs,include=include)).encode())


class PresentationTests(unittest.TestCase):
    def test_endpoint_case(self):
        typ,body=send('/solve',SMALL)
        d=json.loads(body)
        self.assertEqual(typ,'application/json')
        self.assertEqual(d['times'],[0,.25,.5,.75])
        self.assertEqual(len(d['rows']),12)
        self.assertEqual(len(d['stations']),5)
        self.assertEqual(d['rain'][-1],15.)
        self.assertLess(d['maxerr'],.001)
        self.assertEqual(len(d['comparison']),3)

    def test_study_archive(self):
        values=dict(SMALL,intensity=10)
        typ,body=send('/archive',values,True)
        self.assertEqual(typ,'application/zip')
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(set(z.namelist()),{'solver.json','inputs.json','balance.csv',
                             'comparison.csv','fos.csv','study.csv','profiles.csv'})
            self.assertEqual(make_case(json.loads(z.read('inputs.json'))),make_case(values))
            records=list(csv.DictReader(io.StringIO(z.read('study.csv').decode())))
            self.assertEqual(len(records),27)
            self.assertTrue(all(r['minimum'] or r['error'] for r in records))

    def test_defaults(self):
        self.assertEqual(flat_inputs(Case()),DEFAULTS)
        self.assertEqual(make_case(DEFAULTS),Case())
        _,raw=send('/solve',SMALL)
        self.assertEqual([r['method'] for r in json.loads(raw)['comparison']],
                         ['Bishop','Friction circle','Morgenstern-Price'])

    def test_invalid_settings(self):
        for o in [{'columns':2.5},{'bad_parameter':1},{'theta_s':.05},
                  {'water_table':9},{'dt':0},{'alpha':float('nan')},{'n':None}]:
            with self.assertRaises(ValueError):
                send('/solve',o)

    def test_reports(self):
        for mode in (True,False):
            view=html(dict(title='</script>'),mode)
            self.assertEqual(view.count('</script>'),1)
            self.assertIn('live='+str(mode).lower(),view)
            self.assertNotIn('/*FIELDS*/',view)
            self.assertNotIn('/*DATA*/',view)
            self.assertNotIn('<script src=',view)
