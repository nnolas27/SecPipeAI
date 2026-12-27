import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from resilience_lab.engine import digest
from resilience_lab.testbed import check_measurement, measure

ROOT=Path(__file__).resolve().parents[1]

class LocalWorkerTestbed(unittest.TestCase):
    def test_mechanism_invariant_and_consistency(self):
        artifact=measure(2,40)
        self.assertTrue(check_measurement(artifact))
        self.assertEqual(artifact["summary"]["groups"]["shared"]["started_before_release"],0)
        self.assertEqual(artifact["summary"]["groups"]["bulkhead"]["trials"],2)
        self.assertTrue(all(row["confirmed_held_workers"]==2 for row in artifact["trials"]))
        # Do not assert a wall-clock speed threshold for a possibly loaded CI runner.

    def test_invalid_measurement_parameters(self):
        for args in [(0,100),(True,100),(1,19),(1,501),(20,500)]:
            with self.assertRaises(ValueError):
                measure(*args)

    def test_published_example_integrity_and_tamper(self):
        path=ROOT/"examples/resilience/evidence/local-worker-measurement.json"
        artifact=json.loads(path.read_text())
        self.assertTrue(check_measurement(artifact))
        artifact["trials"][0]["status_started_before_release"]=True
        artifact["measurement_sha256"]=digest({k:v for k,v in artifact.items() if k!="measurement_sha256"})
        self.assertFalse(check_measurement(artifact))
        self.assertFalse(check_measurement(None))

    def test_cli_integrity_separate_from_deterministic_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            report=Path(tmp)/"report.json"
            def invoke(*args):
                return subprocess.run([sys.executable,"-B","-m","resilience_lab",*map(str,args)],cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(invoke("testbed","--trials",1,"--observe-ms",40,"--json",report).returncode,0)
            self.assertEqual(invoke("check-measurement",report).returncode,0)
            self.assertEqual(invoke("verify",report).returncode,1)
            report.write_text("{}")
            self.assertEqual(invoke("check-measurement",report).returncode,1)
