"""HTTP smoke checks that exercise a packaged or deployed API."""
import argparse
import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(base, path, *, question=None, api_key="", timeout=90):
    data = None if question is None else json.dumps({"question": question}).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["x-api-key"] = api_key
    req = Request(base.rstrip("/") + path, data=data, headers=headers)
    try:
        with urlopen(req, timeout=timeout) as res:
            return res.status, json.load(res)
    except HTTPError as exc:
        # Do not echo response body or headers on auth/upstream errors.
        exc.close()
        return exc.code, {}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def smoke(base, mode, revision=None, api_key=""):
    status, health = request(base, "/health")
    require(status == 200 and health.get("mode") == mode, "Liveness or mode mismatch")
    status, ready = request(base, "/ready")
    require(status == 200 and ready.get("status") == "ready" and ready.get("mode") == mode,
            "Readiness failed")
    if revision is not None:
        status, result = request(base, "/version")
        require(status == 200 and result.get("revision") == revision, "Image revision mismatch")

    question = "What is the annual vacation leave entitlement?"
    if api_key:
        status, _ = request(base, "/ask", question=question)
        require(status == 401, "API must reject unauthenticated queries")
    status, result = request(base, "/ask", question=question, api_key=api_key)
    require(status == 200 and result.get("mode") == mode, "Answer request failed")
    require(result.get("abstained") is False and "hr-leave" in result.get("citations", []),
            "Expected policy citation not returned")
    require("21" in result.get("answer", ""), "Expected leave entitlement missing")
    require("contexts" not in result and "tools" not in result, "Internal state leaked")

    status, result = request(base, "/ask", question="cafeteria lunch menu", api_key=api_key)
    require(status == 200 and result.get("mode") == mode and result.get("abstained") is True
            and result.get("citations") == [], "Unsupported question did not abstain")
    print(f"SMOKE PASSED: {mode}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--mode", choices=("offline", "local", "live"), required=True)
    parser.add_argument("--revision")
    args = parser.parse_args()
    smoke(args.url, args.mode, args.revision, os.getenv("APP_API_KEY", ""))


if __name__ == "__main__":
    main()
