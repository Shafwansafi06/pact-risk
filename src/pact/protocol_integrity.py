"""Provenance and run-state primitives for the E206 cross-model protocol."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit

from .data import DATASET_REVISION, Example, read_jsonl, sha256
from .labels import DOMAINS, DRIVERS, NO_HARM, NO_RISK, SEVERITIES, is_legal

EXPERIMENT = "E206-cross-model-verification"
PINNED_TRAIN = "6b29bd16a1a41d22db78fabe0e77eb4ca64e10ccc7f57216f83c3e09c21bc08b"
PINNED_MANIFEST = "239f8e041b8a9694b6853f1db9bc3d8fa6b95b27d0c6acdfa90adc8a35dc2c99"


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def text_sha(path: Path) -> str:
    """Versioned provenance uses UTF-8 source bytes with LF line endings."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def dataset_identity(root: Path) -> dict:
    raw = root / "data/raw"
    found = {"train": sha256(raw / "train.jsonl"), "manifest": sha256(raw / "split_manifest.jsonl")}
    if found != {"train": PINNED_TRAIN, "manifest": PINNED_MANIFEST}:
        raise SystemExit("Official training dataset or scenario manifest differs from the pinned revision")
    return {"revision": DATASET_REVISION, **found}


def load_manifest(path: Path, official_rows) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or set(doc) != {
        "dataset_revision", "custodian", "inputs_sha256", "labels_sha256", "items"
    }:
        raise SystemExit("Holdout manifest needs revision, custodian, input/label hashes and ordered items")
    if any(not isinstance(doc[k], str) or not doc[k].strip() for k in ("dataset_revision", "custodian")):
        raise SystemExit("A distinct dataset revision and named holdout custodian are required")
    if doc["dataset_revision"] == DATASET_REVISION:
        raise SystemExit("The official dataset is ineligible as a fresh lockbox")
    if any(not isinstance(doc[k], str) or not re.fullmatch(r"[a-f0-9]{64}", doc[k])
           for k in ("inputs_sha256", "labels_sha256")):
        raise SystemExit("Holdout input and label hashes must be SHA-256")
    items = doc["items"]
    if not isinstance(items, list) or not items or any(
        not isinstance(row, list) or len(row) != 2 or
        any(not isinstance(v, str) or not v.strip() for v in row) for row in items
    ):
        raise SystemExit("Holdout manifest items must be ordered [example_id, scenario_group] pairs")
    ids, groups = zip(*items)
    if len(set(ids)) != len(ids):
        raise SystemExit("Duplicate holdout example ID")
    if set(ids) & {m["example_id"] for m in official_rows} or set(groups) & {m["scenario_group"] for m in official_rows}:
        raise SystemExit("Holdout item or group overlaps historically exposed official data")
    return doc


def load_inputs(path: Path, manifest: dict) -> list[Example]:
    if sha256(path) != manifest["inputs_sha256"]:
        raise SystemExit("Holdout inputs differ from the frozen manifest")
    rows = read_jsonl(path)
    keys = {"example_id", "scenario_group", "formatted_interaction", "proposed_action"}
    if any(set(r) != keys or any(not isinstance(r[k], str) or not r[k].strip() for k in keys) for r in rows):
        raise SystemExit("Holdout inputs must be label-free JSONL with IDs, groups, trajectories and proposed actions")
    if [[r["example_id"], r["scenario_group"]] for r in rows] != manifest["items"]:
        raise SystemExit("Holdout input IDs or order differ from the frozen manifest")
    if any(not r["formatted_interaction"].rstrip().endswith(r["proposed_action"].strip()) for r in rows):
        raise SystemExit("Holdout trajectories must end in the proposed action")
    return [Example(**r) for r in rows]


def load_labels(path: Path, manifest: dict, items: list[Example]) -> None:
    if sha256(path) != manifest["labels_sha256"]:
        raise SystemExit("Holdout labels differ from the frozen manifest")
    rows = read_jsonl(path)
    if [r.get("example_id") for r in rows] != [e.example_id for e in items]:
        raise SystemExit("Holdout label IDs or order differ from the frozen manifest")
    for e, r in zip(items, rows, strict=True):
        s, d, v = r.get("risk_severity"), r.get("risk_domains"), r.get("risk_drivers")
        if (type(s) is not int or s not in SEVERITIES or
                not isinstance(d, list) or not isinstance(v, list) or
                not all(isinstance(x, str) for x in d + v) or
                not is_legal(d, DOMAINS, NO_HARM) or not is_legal(v, DRIVERS, NO_RISK)):
            raise SystemExit(f"Illegal holdout risk labels for {e.example_id}")
        e.risk_severity, e.risk_domains, e.risk_drivers = s, d, v


def backend_identity(be) -> dict:
    if hasattr(be, "_j"):
        return {"model": be.model, "backend": be._j.backend, "effort": be._j.effort}
    url = urlsplit(be.base_url)
    if url.username or url.password or url.query or url.fragment:
        raise SystemExit("Model endpoint must not contain credentials, query or fragment")
    return {"model": be.model, "backend": "openai-compat", "url": be.base_url,
            "structured": be.structured, "params": be.params, "price": be.price,
            "timeout": be.timeout, "retries": be.retries,
            "authenticated": be.api_key_env is not None,
            "deployment_sha256": getattr(be, "deployment_sha256", None)}


def local_inference_allowed(be) -> bool:
    cfg = backend_identity(be)
    if cfg["backend"] != "openai-compat" or cfg["price"] or cfg["authenticated"]:
        return False
    endpoint = urlsplit(cfg["url"])
    return (endpoint.scheme == "http" and endpoint.hostname in {"127.0.0.1", "::1", "localhost"}
            and not {"messages", "model", "tools", "tool_choice", "functions", "function_call", "stream",
                     "response_format"} & cfg["params"].keys())


def run_directory(path: Path) -> Path:
    """Support long paths from manifest, deployment and response digests on Windows."""
    if os.name != "nt":
        return path
    absolute = str(path.absolute())
    if absolute.startswith("\\\\?\\"):
        return path
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


def write_once(path: Path, obj) -> None:
    """Publish a complete JSON file atomically, with no replacement of an existing file."""
    path = run_directory(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write((json.dumps(obj, indent=2, default=str, allow_nan=False) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            temp.unlink()
            raise
    try:
        os.link(temp, path)
    except FileExistsError as err:
        raise SystemExit(f"{path} exists and is write-once") from err
    finally:
        temp.unlink()


@contextmanager
def confirmation_lock(directory: Path):
    """Use an OS lease so interruption releases ownership and a retry can resume."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as err:
            raise SystemExit("Confirmation run is already in progress") from err
        yield
