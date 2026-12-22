"""Local test client. Keep credentials out of command lines and redirects."""

import json
import os
import urllib.request
from pathlib import Path

BASE = os.environ.get("NANO_BASE_URL", "http://127.0.0.1:8888/v1").rstrip("/")
KEY_FILE = os.environ.get("NANO_API_KEY_FILE")
KEY = Path(KEY_FILE).read_text().rstrip("\r\n") if KEY_FILE else None
CLIENT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def send(url, body=None, *, timeout=180, key=KEY):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    if key is not None:
        req.add_unredirected_header("Authorization", f"Bearer {key}")
    return CLIENT.open(req, timeout=timeout)
