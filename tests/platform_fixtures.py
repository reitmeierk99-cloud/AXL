"""Compare published Windows float fixtures on a second CPU math implementation."""
import math
import sys
from axl.dataset import load,read_json


def published(test,path,golden,kind=None):
    if sys.platform=="win32":
        test.assertEqual(path.read_bytes(),golden.read_bytes())
        return
    def compare(x,y):
        if isinstance(x,dict):
            test.assertEqual(x.keys(),y.keys())
            for key in x:
                compare(x[key],y[key])
        elif isinstance(x,list):
            test.assertEqual(len(x),len(y))
            for a,b in zip(x,y):
                compare(a,b)
        elif type(x) is float:
            test.assertIs(type(y),float)
            test.assertTrue(math.isclose(x,y,abs_tol=1e-12,rel_tol=1e-12),(x,y))
        else:
            test.assertEqual(x,y)
    # load verifies the complete payload's exact stored checksum before comparison.
    read = (lambda p:load(p,kind)) if kind else read_json
    compare(read(path),read(golden))
