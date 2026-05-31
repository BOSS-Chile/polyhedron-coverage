import os
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

from polyhedron_coverage.coverage2d.santiago import load_santiago_graph


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class PublicExamplesTest(unittest.TestCase):
    def run_example(self, args):
        env = os.environ.copy()
        src_path = os.path.join(REPO_ROOT, "src")
        env["PYTHONPATH"] = src_path + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.check_call(
            [sys.executable] + args,
            cwd=REPO_ROOT,
            env=env,
        )

    def test_santiago_loader_smoke(self):
        graph = load_santiago_graph()
        self.assertEqual(graph.number_of_nodes(), 11720)
        self.assertEqual(graph.number_of_edges(), 15087)

    def test_santiago_cli_smoke(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.run_example([
                "examples/santiago_2d.py",
                "--targets", "20",
                "--drones", "2",
                "--no-gif",
                "--output-dir", tmpdir,
            ])
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "santiago_hex_20.json")))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "santiago_hex_20.png")))

    def test_cube_cli_smoke(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.run_example([
                "examples/cube_3d.py",
                "--divisions", "3", "3", "2",
                "--drones", "3",
                "--no-gif",
                "--output-dir", tmpdir,
            ])
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "cube_3d_tessellation.json")))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "cube_3d_tessellation.png")))

    def test_security3d_cli_smoke(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.run_example([
                "-m", "polyhedron_coverage.cli.security_3d",
                "--divisions", "2", "2", "1",
                "--days", "4",
                "--rl-episodes", "2",
                "--no-gif",
                "--output-dir", tmpdir,
            ])
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "security3d_world.png")))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "security3d_profit.png")))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "security3d_heatmap.png")))

    def test_logistics3d_cli_smoke(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.run_example([
                "-m", "polyhedron_coverage.cli.logistics_3d",
                "--targets", "2",
                "--divisions", "2", "2", "1",
                "--strategy", "greedy",
                "--max-ticks", "120",
                "--no-gif",
                "--output-dir", tmpdir,
            ])
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "logistics_3d_greedy.png")))

    def test_package_module_cli_smoke(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.run_example([
                "-m", "polyhedron_coverage.cli.santiago_2d",
                "--targets", "20",
                "--drones", "2",
                "--no-gif",
                "--output-dir", os.path.join(tmpdir, "santiago"),
            ])
            self.run_example([
                "-m", "polyhedron_coverage.cli.cube_3d",
                "--divisions", "2", "2", "1",
                "--drones", "2",
                "--no-gif",
                "--output-dir", os.path.join(tmpdir, "cube"),
            ])
            self.run_example([
                "-m", "polyhedron_coverage.cli.security_3d",
                "--divisions", "2", "2", "1",
                "--days", "4",
                "--rl-episodes", "2",
                "--no-gif",
                "--output-dir", os.path.join(tmpdir, "security"),
            ])
            self.run_example([
                "-m", "polyhedron_coverage.cli.logistics_3d",
                "--targets", "2",
                "--divisions", "2", "2", "1",
                "--strategy", "greedy",
                "--max-ticks", "120",
                "--no-gif",
                "--output-dir", os.path.join(tmpdir, "logistics"),
            ])
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "santiago", "santiago_hex_20.png")))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "cube", "cube_3d_tessellation.png")))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "security", "security3d_world.png")))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "logistics", "logistics_3d_greedy.png")))

    def test_readme_assets_exist_and_are_nonblank(self):
        asset_paths = [
            "docs/assets/santiago/santiago_tessellation_sizes.png",
            "docs/assets/santiago/santiago_patrol_100.gif",
            "docs/assets/cube3d/cube_3d_tessellation.png",
            "docs/assets/cube3d/cube_3d_patrol.gif",
            "docs/assets/security3d/security3d_world.png",
            "docs/assets/security3d/security3d_patrol.gif",
            "docs/assets/logistics3d/logistics_3d_greedy.png",
            "docs/assets/logistics3d/logistics_3d_greedy.gif",
        ]
        for relative_path in asset_paths:
            path = os.path.join(REPO_ROOT, relative_path)
            self.assertTrue(os.path.exists(path), relative_path)
            with Image.open(path) as image:
                self.assertGreater(image.size[0], 10)
                self.assertGreater(image.size[1], 10)
                extrema = image.convert("L").getextrema()
            self.assertNotEqual(extrema[0], extrema[1], relative_path)


if __name__ == "__main__":
    unittest.main()
