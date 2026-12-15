"""
Tests of scripts/make_synthetic_dataset.py, and of the tutorial docs/tutorials/01_train_on_synthetic_data.md
up to the training (Ultralytics replaced by the stand-in of test_pipeline.py).

    python3 -m unittest discover -s tests -v

Needs numpy and Pillow; skipped without them.
"""

import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))

try:
    import numpy  # noqa: F401
    import PIL  # noqa: F401
    HAVE_LIBS = True
except ImportError:
    HAVE_LIBS = False


@unittest.skipUnless(HAVE_LIBS, "numpy and Pillow are needed")
class SyntheticDatasetTest(unittest.TestCase):
    def setUp(self):
        self.data = tempfile.mkdtemp()
        os.environ["TRAINING_DATA_DIR"] = self.data
        for name in ("make_synthetic_dataset", "pipeline"):
            sys.modules.pop(name, None)
        import make_synthetic_dataset
        self.generator = make_synthetic_dataset
        self.dataset = os.path.join(self.data, "3_yolo_dataset", "synthetic_demo")

    def tearDown(self):
        shutil.rmtree(self.data)

    def test_labels_are_inside_the_image(self):
        self.generator.main(["synthetic_demo", "--count", "20"])
        labels = sorted(os.listdir(os.path.join(self.dataset, "labels")))
        self.assertEqual(len(labels), 20)
        self.assertEqual(len(os.listdir(os.path.join(self.dataset, "images"))), 20)
        for name in labels:
            values = open(os.path.join(self.dataset, "labels", name)).read().split()
            self.assertEqual(values[0], "0")
            corners = [float(v) for v in values[1:]]
            self.assertEqual(len(corners), 8)
            self.assertTrue(all(0 <= v <= 1 for v in corners), name)

    def test_same_seed_same_images(self):
        self.generator.main(["synthetic_demo", "--count", "3"])
        first = open(os.path.join(self.dataset, "labels", "synth_002.txt")).read()
        shutil.rmtree(self.dataset)
        self.generator.main(["synthetic_demo", "--count", "3"])
        self.assertEqual(open(os.path.join(self.dataset, "labels", "synth_002.txt")).read(), first)

    def test_existing_folder_is_never_overwritten(self):
        os.makedirs(self.dataset)
        with self.assertRaises(SystemExit):
            self.generator.main(["synthetic_demo"])

    def test_tutorial_commands(self):
        """The two commands of the tutorial, in the same order, with the same options."""
        from test_pipeline import install_fake_ultralytics
        install_fake_ultralytics([])
        import pipeline

        self.assertEqual(self.generator.main(["synthetic_demo"]), 0)
        self.assertEqual(pipeline.main(["synthetic_demo", "--epochs", "2", "--imgsz", "320", "--tflite"]), 0)
        split = json.load(open(os.path.join(self.dataset, "split.json")))
        self.assertEqual((len(split["train"]), len(split["val"])), (48, 12))  # numbers shown in the tutorial
        card = os.path.join(self.data, "5_exported_models", "synthetic_demo", "model_card.json")
        self.assertEqual(json.load(open(card))["dataset"]["version"], "synthetic_demo")


if __name__ == "__main__":
    unittest.main()
