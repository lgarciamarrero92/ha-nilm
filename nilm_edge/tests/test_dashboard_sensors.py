from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dashboard_sensors import restore_power_sensors, stale_links, validate_power_sensors


class DashboardSensorTests(unittest.TestCase):
    feeds = [{"sensor_id": "sensor.a"}, {"sensor_id": "sensor.b"}]
    plug = dict(sensor_id="sensor.plug", main_sensor_id="sensor.a", label="Plug", unit="W")

    def test_duplicates_are_global_and_independent_of_label(self):
        for feed in self.feeds:
            duplicate = dict(self.plug, main_sensor_id=feed["sensor_id"], label="Renamed")
            with self.assertRaises(ValueError):
                validate_power_sensors([self.plug, duplicate], self.feeds)

    def test_subtraction_is_an_optional_boolean(self):
        for value in (True, False):
            link = dict(self.plug, subtract=value)
            self.assertEqual(restore_power_sensors([link], self.feeds), [link])
        for value in (1, "false", None):
            with self.assertRaises(ValueError):
                validate_power_sensors([dict(self.plug, subtract=value)], self.feeds)

    def test_invalid_assignments(self):
        for fields in ({"sensor_id": "sensor.b"}, {"sensor_id": "sensor.nilm_output"},
                       {"main_sensor_id": "sensor.missing"}, {"unit": "kWh"}, {"label": " "}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                validate_power_sensors([dict(self.plug, **fields)], self.feeds)

    def test_recover_valid_links_once(self):
        items = [None, self.plug, dict(self.plug, label="Duplicate"), {}, dict(self.plug, unit="Wh")]
        self.assertEqual(restore_power_sensors(items, self.feeds), [self.plug])
        self.assertEqual(restore_power_sensors(None, self.feeds), [])

    def test_stale_writes_and_legacy_requests(self):
        config = dict(mains=self.feeds, power_sensors=[self.plug])
        self.assertTrue(stale_links({"expected_power_sensors": []}, config))
        self.assertTrue(stale_links({"expected_mains": self.feeds[:1]}, config))
        self.assertFalse(stale_links({"expected_power_sensors": [self.plug]}, config))
        self.assertFalse(stale_links({}, config))
