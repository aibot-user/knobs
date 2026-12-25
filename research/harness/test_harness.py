"""Checks on the instruments themselves. No model calls. python3 -m unittest discover -s research/harness"""
import unittest, sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
import re, common as c, strategies as h1, drift as h2, length as h3, stale as h4
class T(unittest.TestCase):
    def test_history_answers_recomputed_from_text(self):
        """An independent reader (regex over the text) must reach every gold answer."""
        for seed in range(200):
            S, Q = c.history(seed); t = "\n".join(S); vals = {}
            for l in t.split("\n"):
                m = re.search(r"(?:the|The) (port|region|timeout|owner|retry limit) for (\w+) (?:is now|is|to) (\w+)\.", l)
                if m: vals.setdefault((m[2], m[1]), []).append(m[3])
            for kind, q, gold in Q:
                word = {"listen on": "port", "hosted": "region", "giving up": "timeout", "responsible for": "owner", "try again": "retry limit"}
                attr = next(v for k, v in word.items() if k in q.replace("currently responsible for", "")) if kind != "count" else None
                m = {1: attr, 2: next((x for x in c.SERVICES if x in q), None)}
                if kind == "count": name = re.search(r"outage on (\w+)", q)[1]; got = str(sum("outage on " + name in s for s in S))
                elif kind == "two-hop":
                    who = re.search(r"service that (\w+) is currently", q)[1]; own = [s for (s, a), v in vals.items() if a == "owner" and v[-1] == who]; self.assertEqual(len(own), 1); got = vals[own[0], attr][-1]
                elif kind == "absent": self.assertNotIn((m[2], m[1]), vals); got = "UNKNOWN"
                else: got = vals[m[2], m[1]][0 if kind == "previous" else -1]
                self.assertEqual(got, gold, (seed, kind, q))
    def test_budgets(self):
        for seed in range(20):
            S, Q = c.history(seed)
            for b in h1.BUDGETS:
                self.assertLessEqual(c.tokens(h1.tail(S, b)), b)
                for _, q, _ in Q: self.assertLessEqual(c.tokens(h1.bm25(S, q, b)), b * 1.02)
    def test_scoring(self):
        self.assertTrue(c.right("x\nANSWER: 45s.", "45s")); self.assertFalse(c.right("ANSWER: 145s", "45s")); self.assertFalse(c.right("ANSWER: UNKNOWN", "45s")); self.assertTrue(c.right("ANSWER: **Asha**", "Asha"))
    def test_drift_facts(self):
        for s in range(100):
            F = h2.facts(s); self.assertEqual(len(F), 24); self.assertEqual(len({f[2] for f in F}), 24)
            for _, t, _, g in F: self.assertIn(g, t)
    def test_length(self):
        for z in h3.SIZES[:2]:
            for n in ("plain", "lookalike"):
                t, qs = h3.make(1, z, n); self.assertAlmostEqual(c.tokens(t) / z, 1, delta=.05)
                for kind, q, g in qs:
                    b = re.search(r"badge (\d+)", q)[1]; self.assertEqual(re.findall("Badge " + b + r" was handed to (\w+)", t)[-1 if kind == "last" else 2], g)
    def test_stale(self):
        for s in range(50):
            _, _, g, old, new = h4.make(s, "stale", True); self.assertEqual(g, new); self.assertNotEqual(c.norm(old), c.norm(new))
    def test_boot(self):
        m, lo, hi = c.boot([[1, 0], [1, 1], [0, 0]]); self.assertTrue(lo <= m <= hi)
if __name__ == "__main__": unittest.main()
