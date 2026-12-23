"""Integration checks inside the seeded Edge demo with /app/src on PYTHONPATH.

Use temporary copies of the shipped TFLite bundle at different cadences.
These checks validate time grids and routing, not predictive accuracy.
"""
import asyncio
import json
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import app_state
import edge_preview_worker as worker
import routes_models as routes
from model_registry import discover_model_bundles


class BundleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        models = root / "models"
        fixture = Path("/data/models/online_v1/washing_machine.npy")
        for name, step in (("fast", 4), ("slow", 10)):
            dest = root / "bundles" / name
            shutil.copytree("/app/inference/bundles/online_v1", dest)
            for file, updates in (("bundle_manifest.json", {"bundle_id": name}),
                                  ("model_settings.json", {"frequency": step})):
                path = dest / file
                path.write_text(json.dumps({**json.loads(path.read_text()), **updates}))
            (models / name).mkdir(parents=True)
            shutil.copyfile(fixture, models / name / "same.npy")
        shutil.copyfile(fixture, models / "fast" / "second.npy")
        self.bundles = discover_model_bundles(str(root))
        overrides = patch.multiple(app_state, model_bundles=self.bundles, MODELS_ROOT=str(models),
                                   get_mains_entry=lambda key: {"sensor_id": "main"},
                                   get_model_mains_assignment=lambda key: {"sensor_id": "main"})
        overrides.start()
        self.addCleanup(overrides.stop)

    def test_native_window_mask_and_mismatched_cadence(self):
        folder = next(b.inference_dir for b in self.bundles if b.bundle_id == "fast")
        points = [(1700000000 + i * 4, 100.) for i in range(1201) if i != 600]
        context = worker.build_offline_preview_context(points, folder, step_ms=4000)
        self.assertEqual(worker.count_preview_points(context), 603)
        with self.assertRaises(ValueError):
            worker.build_offline_preview_context(points, folder, step_ms=10000)

    def test_dashboard_short_gaps_and_outage_boundary(self):
        folder = "/app/inference/bundles/online_v1"
        for missing, watts in [(1, 374.1), (37, 0.), (38, 100.)]:
            with self.subTest(missing=missing):
                points = [(1700000000 + i * 8, watts if i < 600 else 475.)
                          for i in range(1200 + missing) if not 600 <= i < 600 + missing]
                context = worker.build_offline_preview_context(points, folder, step_ms=8000,
                                                               max_hold_s=None)
                gap = slice(600, 600 + missing)
                self.assertEqual(context["y_grid"][gap.stop], 475.)
                if missing * 8 <= 300:
                    self.assertTrue((context["y_grid"][gap] == watts).all())
                    self.assertEqual(worker.count_preview_points(context), len(points) + missing - 598)
                else:
                    self.assertFalse(context["mains_valid_mask"][gap].any())
                    self.assertEqual(worker.count_preview_points(context), 4)

    async def test_dashboard_endpoints_select_only_the_requested_bundle(self):
        app = web.Application()
        routes.register_model_routes(app, "/")
        async with TestClient(TestServer(app)) as client:
            for url, bundle, step, expected in [
                ("slow%3Asame/preview", "slow", 10, {"slow:same"}),
                ("preview-all", "fast", 4, {"fast:same", "fast:second"}),
            ]:
                start = 1700000000
                data = {
                    "bundle_id": bundle, "main_sensor_id": "main", "step_ms": step * 1000,
                    "start": datetime.fromtimestamp(start, timezone.utc).isoformat(),
                    "end": datetime.fromtimestamp(start+602*step, timezone.utc).isoformat(),
                    "mains_points": [{"x": (start+i*step)*1000, "y": 120+i%200}
                                     for i in range(603) if i != 599],
                }
                response = await client.post("/embeddings/" + url, json=data)
                job = await response.json()
                self.assertEqual(job["status"], "accepted", job)
                seen = set()
                for _ in range(300):
                    result = await client.get("/preview-jobs/" + job["job_id"])
                    payload = await result.json()
                    self.assertNotEqual(payload["status"], "error", payload.get("message"))
                    for prediction in payload.get("chunk", {}).get("predictions", []):
                        seen.add(prediction["model_key"])
                        self.assertEqual([p["x"] for p in prediction["power_series"]],
                                         [(start+i*step)*1000 for i in range(598,603)])
                    if payload["status"] == "done":
                        break
                    await asyncio.sleep(0.05)
                self.assertEqual(payload["status"], "done")
                self.assertEqual(seen, expected)

    async def test_real_workers_and_same_name_in_two_bundles(self):
        response = await routes.get_embeddings_handler(None)
        models = json.loads(response.text)["embeddings"]
        self.assertEqual({m["model_key"]: m["preview_step_ms"] for m in models},
                         {"fast:same": 4000, "fast:second": 4000, "slow:same": 10000})
        app = {"preview_jobs_lock": asyncio.Lock(), "preview_jobs": {}}
        start = 1700000000
        # A legacy call without a bundle filter must also use distinct extractors.
        points = [{"x": (start+i)*1000, "y": 120 + i % 200} for i in range(0, 6041, 4)]
        entries = [dict(m, appliance_name=m["name"]) for m in models]
        await routes._run_preview_all_job(
            app, "job", entries, datetime.fromtimestamp(start, timezone.utc),
            datetime.fromtimestamp(start+6040, timezone.utc), provided_points=points, entity_id="main")
        job = app["preview_jobs"]["job"]
        self.assertEqual(job["status"], "done", job.get("message"))
        results = {}
        for item in job["chunk_queue"]:
            path = Path(item["path"])
            self.addCleanup(path.unlink, missing_ok=True)
            predictions = json.loads(path.read_text())["predictions"]
            self.assertEqual(len({p["model_key"].split(":")[0] for p in predictions}), 1)
            for p in predictions:
                results.setdefault(p["model_key"], []).extend(point["x"] for point in p["power_series"])
        self.assertEqual(set(results), {m["model_key"] for m in models})
        for m in models:
            self.assertEqual(results[m["model_key"]], list(range(start*1000 + m["preview_context_ms"],
                                                                (start+6040)*1000+1, m["preview_step_ms"])))


if __name__ == "__main__":
    unittest.main()
