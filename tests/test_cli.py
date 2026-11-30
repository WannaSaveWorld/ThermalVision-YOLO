import subprocess
import sys
import unittest


class CLITests(unittest.TestCase):
    def test_help_exposes_train_export_and_tracking_commands(self):
        result = subprocess.run(
            [sys.executable, "-m", "thermalvision", "--help"], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ["train", "export-onnx", "export-trt", "benchmark", "track"]:
            self.assertIn(command, result.stdout)


if __name__ == "__main__":
    unittest.main()
