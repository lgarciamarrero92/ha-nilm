"""Regression cases for aligned power subtraction and its dashboard transport."""
import sys
import unittest
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from power_subtraction import subtract_power, TransitionPolicy
from routes_subtraction import dashboard_residual


def grid(size):
    return list(range(0, size * 8000, 8000))


class SubtractionTests(unittest.TestCase):
    def test_leading_trailing_and_split_transitions(self):
        mains = [90, 90, 590, 1090, 1090, 1090, 1090, 90, 90, 90]
        for plug in ([0, 0, 0, 0, 1000, 1000, 0, 0, 0, 0],
                     [0, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 0]):
            original = (mains.copy(), plug.copy())
            result = subtract_power(grid(10), mains, [plug])
            self.assertEqual(result.signed_w, [90] * 10)
            self.assertEqual(len(result.corrected_ranges), 2)
            self.assertEqual((mains, plug), original)

    def test_missing_meter_missing_mains_and_negative_excess(self):
        mains = [200, 700, None, 200, 200, 200]
        result = subtract_power(grid(6), mains, [[150, 150, 150, None, 250, 250], [10] * 6])
        self.assertEqual(result.signed_w, [40, 540, None, 190, -60, -60])
        self.assertEqual(result.inference_w, [40, 540, None, 190, 0, 0])
        self.assertEqual(result.corrected_ranges, [])

    def test_independent_pulse_near_delayed_step(self):
        mains = [100] * 4 + [400, 100] + [1100] * 10
        result = subtract_power(grid(16), mains, [[0] * 8 + [980] * 8])
        self.assertEqual(result.signed_w[4:6], [400, 100])
        self.assertLess(result.signed_w[6], 120)
        self.assertEqual(result.signed_w[8], 120)
        self.assertEqual(result.corrected_ranges, [(6, 7)])

    def test_bounds_and_gaps_block_interpolation(self):
        mains = [50, 550, 550]
        plug = [0, 0, 500]
        for times, meter, policy in [
            ([0, 8000, 40001], plug, TransitionPolicy()),
            (grid(3), [0, None, 500], TransitionPolicy()),
            (grid(3), plug, TransitionPolicy(max_intervals=1)),
        ]:
            result = subtract_power(times, mains, [meter], policy)
            self.assertEqual(result.signed_w, [50, 550, 50])
        self.assertEqual(subtract_power([0, 8000, 40000], mains, [plug]).signed_w, [50] * 3)

    def test_invalid_inputs(self):
        for times, mains, meters in [
            ([1, 1], [1, 2], []), ([2, 1], [1, 2], []), ([1], [1], [[]]),
            ([1], [True], []), ([1], [1], [[-1]]), ([1], [float("inf")], []),
            ([1], [float("nan")], []), ([1], [], []),
        ]:
            with self.subTest(times=times, mains=mains, meters=meters), self.assertRaises(ValueError):
                subtract_power(times, mains, meters)


class DashboardRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_seven_days_with_model_context(self):
        app = web.Application(client_max_size=50 * 1024**2)
        app.router.add_post("/dashboard/residual", dashboard_residual)
        size = 7 * 86400 // 8 + 1 + 598
        data = dict(timestamps_ms=grid(size), mains_w=[120] * size, meters_w=[[20] * size])
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/dashboard/residual", json=data)
            self.assertEqual(response.status, 200)
            self.assertEqual((await response.json())["inference_w"], [100] * size)

    async def test_result_and_rejected_payload(self):
        app = web.Application()
        app.router.add_post("/dashboard/residual", dashboard_residual)
        async with TestClient(TestServer(app)) as client:
            data = dict(timestamps_ms=grid(5), mains_w=[50, 550, 550, None, 10],
                        meters_w=[[0, 0, 500, None, 20]])
            response = await client.post("/dashboard/residual", json=data)
            self.assertEqual(response.status, 200)
            self.assertEqual(await response.json(), dict(signed_w=[50, 50, 50, None, -10],
                                                         inference_w=[50, 50, 50, None, 0]))
            for invalid in [None, {}, dict(data, meters_w=[[1]]), dict(data, meters_w=[])]:
                response = await client.post("/dashboard/residual", json=invalid)
                self.assertEqual(response.status, 400)
