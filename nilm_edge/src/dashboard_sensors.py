"""Validate physical sensor links independently of Home Assistant availability."""
import re


def validate_power_sensors(items, mains):
    if not isinstance(items, list):
        raise ValueError("Power sensors must be a list.")
    feeds = {item["sensor_id"] for item in mains}
    used = set(feeds)
    result = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Invalid power sensor.")
        entity = item.get("sensor_id")
        feed = item.get("main_sensor_id")
        label = item.get("label")
        if not isinstance(feed, str) or feed not in feeds:
            raise ValueError("Unknown mains feed.")
        if not isinstance(entity, str) or not re.fullmatch(r"sensor\.[a-z0-9_]+", entity) or entity.startswith("sensor.nilm_"):
            raise ValueError("Invalid power sensor entity.")
        if entity in used:
            raise ValueError("This sensor is already linked or used as mains.")
        if not isinstance(label, str) or not 1 <= len(label.strip()) <= 100:
            raise ValueError("Enter a display name of up to 100 characters.")
        if item.get("unit") not in ("W", "kW"):
            raise ValueError("Power sensors must use W or kW.")
        link = dict(sensor_id=entity, main_sensor_id=feed, label=label.strip(), unit=item["unit"])
        if "subtract" in item:
            if not isinstance(item["subtract"], bool):
                raise ValueError("Invalid subtraction setting.")
            link["subtract"] = item["subtract"]
        used.add(entity)
        result.append(link)
    return result


def restore_power_sensors(items, mains):
    """Keep the first valid link per entity when reading older or damaged files."""
    if not isinstance(items, list):
        return []
    result = {}
    for item in items:
        try:
            sensor = validate_power_sensors([item], mains)[0]
        except ValueError:
            continue
        result.setdefault(sensor["sensor_id"], sensor)
    return list(result.values())


def stale_links(data, config):
    # Older clients omit the snapshot. Dashboard writes compare it just before
    # saving so a second browser cannot silently replace a newer set of links.
    return ("expected_power_sensors" in data and
            data["expected_power_sensors"] != config.get("power_sensors", [])) or (
        "expected_mains" in data and data["expected_mains"] != config.get("mains", [])
    )
