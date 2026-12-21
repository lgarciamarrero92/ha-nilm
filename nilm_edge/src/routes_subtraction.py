"""Dashboard transport for the shared, stateless power subtraction algorithm."""
import asyncio
import json

from aiohttp import web

from power_subtraction import subtract_power


def _calculate(body):
    data = json.loads(body)
    if not isinstance(data, dict):
        raise ValueError("Expected an object.")
    times = data.get("timestamps_ms")
    meters = data.get("meters_w")
    # Up to eight days including context, bounded independently of display cadence.
    if not isinstance(times, list) or not 1 <= len(times) <= 8 * 86400 + 1:
        raise ValueError("Invalid dashboard timeline length.")
    if not isinstance(meters, list) or not meters:
        raise ValueError("Expected sensor readings.")
    result = subtract_power(times, data.get("mains_w"), meters)
    return json.dumps({"signed_w": result.signed_w, "inference_w": result.inference_w},
                      separators=(",", ":"), allow_nan=False)


async def dashboard_residual(request):
    body = await request.read()
    try:
        # Keep parsing, correction and serialization off the HA event loop.
        payload = await asyncio.to_thread(_calculate, body)
    except (ValueError, OverflowError, RecursionError):
        return web.json_response({"message": "Invalid or misaligned dashboard power series."}, status=400)
    return web.Response(text=payload, content_type="application/json")
