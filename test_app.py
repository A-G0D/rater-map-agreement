import http.client
import json
import random
import threading
import unittest

import app


def P(csv_text):
    return app.parse_csv(csv_text)


class Core(unittest.TestCase):
    def test_kappa_known_value(self):
        a = ["y", "y", "n", "n"]
        b = ["y", "n", "n", "n"]
        self.assertAlmostEqual(app.kappa(list(zip(a, b))), 0.5)

    def test_kappa_perfect_and_undefined(self):
        self.assertAlmostEqual(app.kappa([("a", "a"), ("b", "b")]), 1.0)
        self.assertIsNone(app.kappa([("a", "a")]))
        self.assertIsNone(app.kappa([("a", "a"), ("a", "a")]))

    def test_entropy(self):
        self.assertAlmostEqual(app.entropy({"a": 2, "b": 2}), 1.0)
        self.assertEqual(app.entropy({"a": 5}), 0.0)

    def test_missing_and_overlap(self):
        p = P("item_id,r1,r2,r3\n1,a,b,\n2,a,NA,a\n3,b,b,?\n")
        K, O = app.kappa_matrix(p["labels"])
        self.assertEqual(O[0][1], 2)
        self.assertEqual(O[0][2], 1)
        self.assertIsNone(K[0][2])
        self.assertEqual(O[0][0], 3)

    def test_ranking_and_gold_separation(self):
        p = P("item_id,r1,r2,r3,gold\nx,a,a,b,a\ny,a,b,c,a\nz,a,a,a,a\n")
        a = app.analyze(p)
        self.assertEqual([d["id"] for d in a["disputes"]], ["y", "x"])
        self.assertEqual(len(a["raters"]), 3)
        self.assertNotIn("gold", a["raters"])
        self.assertIsNotNone(a["gold"])

    def test_adjudication_shift(self):
        p = P("item_id,r1,r2\n1,a,b\n2,a,a\n3,b,b\n4,a,b\n")
        a = app.analyze(p, {"1": "a", "4": "b"})
        self.assertEqual(a["shifts"]["n_decided"], 2)
        self.assertAlmostEqual(a["shifts"]["residual_kappa"], 1.0)
        self.assertLess(a["shifts"]["raw_kappa"], 1.0)

    def test_export_escapes_formulas(self):
        p = P("item_id,r1,r2\n=1,a,b\n")
        out = app.export_csv(p, {"=1": "a"})
        self.assertIn("'=1", out)


class Errors(unittest.TestCase):
    def test_bad_inputs(self):
        for bad in ["", "item_id,a\n1,x\n", "item_id,a,a\n1,x,y\n",
                    "item_id,a,b\n1,x\n", "item_id,a,b\n1,x,y\n1,x,y\n",
                    "item_id,a,b\n,x,y\n", None]:
            with self.assertRaises(app.DataError, msg=repr(bad)):
                P(bad)

    def test_too_many_raters(self):
        h = ",".join(["item_id"] + ["r%d" % i for i in range(13)])
        with self.assertRaises(app.DataError):
            P(h + "\n" + ",".join(["1"] * 14) + "\n")

    def test_bad_decisions(self):
        p = P("item_id,a,b\n1,x,y\n")
        for d in ({"nope": "x"}, {"1": ""}, {"1": 5}, [1]):
            with self.assertRaises(app.DataError):
                app.analyze(p, d)


class Baselines(unittest.TestCase):
    def test_synthetic_deterministic(self):
        self.assertEqual(app.synthetic_csv(3), app.synthetic_csv(3))
        self.assertNotEqual(app.synthetic_csv(3), app.synthetic_csv(4))

    def test_independent_random_raters_near_zero_kappa(self):
        rng = random.Random(1)
        pairs = [(rng.choice("abcd"), rng.choice("abcd")) for _ in range(4000)]
        self.assertLess(abs(app.kappa(pairs)), 0.06)

    def test_majority_baseline_above_chance_below_perfect(self):
        a = app.analyze(P(app.synthetic_csv(7)))
        m = a["gold"]["majority_accuracy"]
        self.assertGreater(m, 0.25)
        self.assertLess(m, 1.0)
        self.assertGreater(a["mean_kappa"], 0.0)
        self.assertGreaterEqual(a["ms"], 0.0)


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = app.make_server(0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def req(self, method, path, body=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.putrequest(method, path, skip_host=True)
        c.putheader("Host", host or "127.0.0.1:%d" % self.port)
        data = body if isinstance(body, bytes) else json.dumps(body).encode() if body is not None else b""
        c.putheader("Content-Length", str(len(data)))
        c.endheaders(data)
        r = c.getresponse()
        out = (r.status, r.read())
        c.close()
        return out

    def test_bind_loopback_only(self):
        self.assertEqual(self.srv.server_address[0], "127.0.0.1")

    def test_routes_and_errors(self):
        self.assertEqual(self.req("GET", "/")[0], 200)
        self.assertEqual(self.req("GET", "/etc/passwd")[0], 404)
        self.assertEqual(self.req("GET", "/api/demo?seed=x")[0], 400)
        self.assertEqual(self.req("GET", "/", host="evil.example")[0], 403)
        self.assertEqual(self.req("POST", "/api/analyze", b"not json")[0], 400)
        self.assertEqual(self.req("POST", "/api/analyze", {"csv": "bad"})[0], 400)
        s, b = self.req("GET", "/api/demo?seed=7")
        self.assertEqual(s, 200)
        self.assertIn("kappa", json.loads(b))


if __name__ == "__main__":
    unittest.main()
