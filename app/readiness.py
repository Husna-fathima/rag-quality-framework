"""Bounded Qdrant startup probe; never calls the LLM."""
import time
from urllib.request import Request, urlopen


def wait_for_qdrant(url, api_key="", *, timeout=45, interval=1):
    deadline = time.monotonic() + timeout
    request = Request(url.rstrip("/") + "/readyz")
    if api_key:
        request.add_header("api-key", api_key)
    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            with urlopen(request, timeout=min(3, remaining)) as response:
                if response.status == 200:
                    return
        except (OSError, ValueError):
            pass
        time.sleep(min(interval, max(0, deadline - time.monotonic())))
    raise RuntimeError("Qdrant did not become ready before the startup deadline")
