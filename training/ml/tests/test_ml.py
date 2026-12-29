import tempfile, unittest
from pathlib import Path
import numpy as np
import pandas as pd
from retina.data import class_weights, deduplicate, preprocess, split
from retina.metrics import compute_metrics

class MLTests(unittest.TestCase):
    def test_split_is_stratified_disjoint_reproducible(self):
        df = pd.DataFrame({"id_code": range(500), "diagnosis": [i % 5 for i in range(500)]})
        a, b = split(df), split(df)
        ids = [set(p.id_code) for p in a.values()]
        self.assertEqual(sum(map(len, ids)), 500)
        self.assertEqual(len(set().union(*ids)), 500)
        self.assertEqual(list(a["test"].id_code), list(b["test"].id_code))
        self.assertEqual(a["val"].diagnosis.value_counts().nunique(), 1)

    def test_deduplicate(self):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i, content in enumerate([b"a", b"a", b"b", b"b", b"c"]):
                p = Path(d) / str(i); p.write_bytes(content); paths.append(str(p))
            out = deduplicate(pd.DataFrame({"path": paths, "diagnosis": [0, 0, 1, 2, 3]}))
            self.assertEqual(sorted(out.diagnosis), [0, 3])

    def test_weights_favour_rare_classes(self):
        w = class_weights([0] * 100 + [1] * 10 + [2] * 50 + [3] * 5 + [4] * 20)
        self.assertEqual(int(np.argmax(w)), 3)
        self.assertRaises(ValueError, class_weights, [0, 1])

    def test_preprocess_shape_including_black_image(self):
        for img in (np.zeros((300, 400, 3), np.uint8), np.full((100, 90, 3), 120, np.uint8)):
            self.assertEqual(preprocess(img).shape, (224, 224, 3))

    def test_metrics_perfect(self):
        m = compute_metrics([0, 1, 2, 3, 4], [0, 1, 2, 3, 4])
        self.assertEqual((m["accuracy"], m["quadratic_weighted_kappa"]), (1.0, 1.0))

if __name__ == "__main__":
    unittest.main()
