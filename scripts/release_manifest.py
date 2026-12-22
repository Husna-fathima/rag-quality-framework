"""Build and validate a deployment manifest bound to a successful live report."""
import argparse
import hashlib
import json
import re
from pathlib import Path

IMAGE = re.compile(r"ghcr\.io/[a-z0-9][a-z0-9._-]*(?:/[a-z0-9][a-z0-9._-]*)+@sha256:[0-9a-f]{64}\Z")
REVISION = re.compile(r"[0-9a-f]{40}\Z")
MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,99}\Z")


def deployment_values(manifest):
    image, revision = manifest["image"], manifest["revision"]
    config = manifest["config"]
    if not isinstance(image, str) or not IMAGE.fullmatch(image):
        raise ValueError("An immutable GHCR image digest is required")
    if not isinstance(revision, str) or not REVISION.fullmatch(revision):
        raise ValueError("Invalid revision")
    if config["mode"] != "live":
        raise ValueError("Only a live-approved release is deployable")
    top_k, min_score = config["top_k"], config["min_score"]
    if type(top_k) is not int or not 1 <= top_k <= 10:
        raise ValueError("Invalid top_k")
    if type(min_score) not in (int, float) or not 0 <= min_score <= 1:
        raise ValueError("Invalid min_score")
    for field in ("model", "embedding"):
        if not isinstance(config[field], str) or not MODEL.fullmatch(config[field]):
            raise ValueError(f"Invalid {field}")
    report_hash = manifest["live_report_sha256"]
    if not isinstance(report_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", report_hash):
        raise ValueError("Invalid report hash")
    return [image, revision, str(top_k), str(min_score), config["model"], config["embedding"]]


def create_manifest(image, revision, report_bytes):
    report = json.loads(report_bytes)
    if report["mode"] != "live" or report["judges_run"] is not True:
        raise ValueError("A live judged evaluation report is required")
    conf = report["config"]
    manifest = {
        "image": image, "revision": revision,
        "live_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "config": {"mode": "live", "top_k": conf["top_k"], "min_score": conf["min_score"],
                   "model": conf["model"], "embedding": conf["embedding"]},
    }
    deployment_values(manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    make = sub.add_parser("create")
    make.add_argument("--image", required=True)
    make.add_argument("--revision", required=True)
    make.add_argument("--report", required=True)
    make.add_argument("--output", required=True)
    read = sub.add_parser("read")
    read.add_argument("manifest")
    args = parser.parse_args()
    if args.mode == "create":
        manifest = create_manifest(args.image, args.revision, Path(args.report).read_bytes())
        Path(args.output).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    else:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        print("\n".join(deployment_values(manifest)))


if __name__ == "__main__":
    main()
