"""Bounded private E206 cache custody using OpenSSL CMS AuthEnvelopedData.

This module does not run models, generate keys, publish files, or select a research
result. The caller supplies the exact 249 registered request hashes, an authorized
model directory, and a public RSA certificate pinned by its *exact PEM file*
SHA-256. OpenSSL provides AES-256-GCM and RSA-OAEP with SHA-256/MGF1-SHA-256.
No ``openssl enc`` construction or custom cryptographic primitive is used.

Only published cache JSON, persistent attempt reservations, collection.json and
complete.json enter the archive. Their original UTF-8 bytes are base64 encoded,
never normalized. Progress/failure logs and unpublished .pending-* files are not
archived. Task-schema validation still belongs to the normal cache-only evaluator.

An encrypted archive is confidential and authenticated against corruption; it is
not a signature of its producer. Retain the trusted CI run/source binding and the
ciphertext digest. A public certificate lets anyone create a new valid envelope.
The caller may emit at most one archive for each of the two registered models.
Private keys belong outside the checkout and must never be passed to CI.
"""
from __future__ import annotations

import base64
import binascii
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Mapping, TextIO
import zlib


MODELS = frozenset({"qwen", "ministral"})
EXPECTED_RESPONSES = 249
MAX_ARCHIVES = 2
MAX_ENVELOPE_BYTES = 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 16 * 1024 * 1024
MAX_FILES = 800
MAX_FILE_BYTES = 128 * 1024
MAX_PROVENANCE_BYTES = 16 * 1024
MAX_CERTIFICATE_BYTES = 16 * 1024
MAX_SNAPSHOT_BYTES = MAX_ENVELOPE_BYTES - 16 * 1024
CHUNK_CHARS = 3072
PREFIX = "E206_PRIVATE_CACHE_V1"
SNAPSHOT_SCHEMA = "e206-private-cache-snapshot-v1"
LOG_SCHEMA = "e206-private-cache-log-v1"
MAGIC = b"E206-PRIVATE-CACHE-CMS-V1\x00"
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_CACHE = re.compile(r"cache/([0-9a-f]{64})\.json\Z")
_ATTEMPT = re.compile(r"cache/\.attempts/([0-9a-f]{64})-([12])\.json\Z")


class CustodyError(ValueError):
    """A bounded custody contract failed; messages never contain private data."""


@dataclass(frozen=True)
class VerifiedSnapshot:
    model: str
    complete: bool
    provenance: dict = field(repr=False)
    expected_cache_keys: tuple[str, ...] = field(repr=False)
    files: Mapping[str, bytes] = field(repr=False)
    compressed: bytes = field(repr=False)
    uncompressed_bytes: int
    n_responses: int
    n_attempts: int


@dataclass(frozen=True)
class EncryptedArchive:
    model: str
    recipient_certificate_sha256: str
    ciphertext: bytes = field(repr=False)

    @property
    def sha256(self) -> str:
        return _sha(self.ciphertext)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, UnicodeError, RecursionError):
        raise CustodyError("invalid canonical JSON") from None


def _json(data: bytes):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise CustodyError("duplicate JSON field")
            result[key] = value
        return result

    def nonfinite(_):
        raise CustodyError("nonfinite JSON value")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise CustodyError("nonfinite JSON number")
        return number

    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=pairs,
                          parse_constant=nonfinite, parse_float=finite_float)
    except (ValueError, UnicodeError, RecursionError):
        raise CustodyError("invalid strict UTF-8 JSON") from None


def _hex(value, description="digest") -> str:
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise CustodyError(f"invalid {description}")
    return value


def _model(value):
    if not isinstance(value, str) or value not in MODELS:
        raise CustodyError("model is not registered for private custody")
    return value


def _keys(values) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple, set, frozenset)) or len(values) != EXPECTED_RESPONSES:
        raise CustodyError("exactly 249 registered cache keys are required")
    keys = [_hex(v[:-5] if isinstance(v, str) and v.endswith(".json") else v,
                 "registered cache key") for v in values]
    if len(set(keys)) != EXPECTED_RESPONSES:
        raise CustodyError("registered cache keys must be unique")
    return tuple(sorted(keys))


def _provenance(value) -> dict:
    if not isinstance(value, dict):
        raise CustodyError("provenance must be an object")
    packed = _canonical(value)
    if len(packed) > MAX_PROVENANCE_BYTES:
        raise CustodyError("provenance exceeds its size limit")
    for name in ("preregistration_sha256", "deployment_sha256"):
        _hex(value.get(name), "required provenance hash")
    return _json(packed)


def _read(path: Path, cap: int) -> bytes:
    """Read a regular file without following a final-component symlink."""
    try:
        if path.is_symlink():
            raise CustodyError("private custody files must not be symlinks")
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > cap:
                raise CustodyError("file type or size violates custody limits")
            data = stream.read(cap + 1)
        if len(data) > cap:
            raise CustodyError("file exceeds custody size limit")
        return data
    except OSError:
        raise CustodyError("required private custody file is unavailable") from None


def _private_write(path: Path, data: bytes):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)


def _directory(path: Path):
    if path.is_symlink() or not path.is_dir():
        raise CustodyError("authorized custody directory is missing or a symlink")


def _valid_path(path: str, keys: set[str]):
    if not isinstance(path, str) or "\\" in path or PurePosixPath(path).as_posix() != path:
        raise CustodyError("invalid custody file path")
    if path in {"collection.json", "complete.json"}:
        return
    match = _CACHE.fullmatch(path) or _ATTEMPT.fullmatch(path)
    if not match or match.group(1) not in keys:
        raise CustodyError("file path is outside the explicit custody allowlist")


def _validate_files(files: Mapping[str, bytes], *, model: str, keys: tuple[str, ...],
                    provenance: dict, complete: bool) -> tuple[int, int]:
    """Check provenance and inventory without rewriting original cache bytes."""
    if not isinstance(files, Mapping) or not 1 <= len(files) <= MAX_FILES:
        raise CustodyError("custody file count exceeds its limit")
    keyset, documents, total = set(keys), {}, 0
    for path, raw in files.items():
        _valid_path(path, keyset)
        if not isinstance(raw, bytes) or len(raw) > MAX_FILE_BYTES:
            raise CustodyError("private file exceeds its size limit")
        total += len(raw)
        if total > MAX_UNCOMPRESSED_BYTES:
            raise CustodyError("private file bytes exceed the archive limit")
        doc = _json(raw)
        if not isinstance(doc, dict):
            raise CustodyError("private custody files must contain JSON objects")
        documents[path] = doc
    collection = documents.get("collection.json", {})
    if (collection.get("name") != model or
            collection.get("preregistration_sha256") != provenance["preregistration_sha256"] or
            _sha(_canonical(collection.get("deployment"))) != provenance["deployment_sha256"]):
        raise CustodyError("collection provenance does not match the registered snapshot")
    ids, verify_ids = collection.get("item_ids"), collection.get("verification_ids")
    for values, count in ((ids, 150), (verify_ids, 99)):
        if (not isinstance(values, list) or len(values) != count or
                any(not isinstance(v, str) or not v for v in values) or len(set(values)) != count):
            raise CustodyError("collection membership does not have the registered 150/99 shape")
    if not set(verify_ids).issubset(ids):
        raise CustodyError("verification IDs are outside the collection")
    deployment = collection["deployment"]
    model_id = deployment.get("model_id") if isinstance(deployment, dict) else None
    if not isinstance(model_id, str) or not model_id:
        raise CustodyError("collection deployment has no model identity")
    cache_hashes, attempts = {}, {}
    for path, doc in documents.items():
        cache_match, attempt_match = _CACHE.fullmatch(path), _ATTEMPT.fullmatch(path)
        if cache_match:
            key = cache_match.group(1)
            result = doc.get("result")
            if (doc.get("request_sha256") != key or doc.get("deployment") != deployment or
                    not isinstance(result, dict) or
                    doc.get("result_sha256") != _sha(_canonical(result)) or
                    result.get("model") != model_id or result.get("backend") != "llama.cpp-local"):
                raise CustodyError("cache identity, deployment, or result digest mismatch")
            extra = result.get("extra")
            if (not isinstance(extra, dict) or
                    extra.get("deployment_sha256") != provenance["deployment_sha256"] or
                    type(extra.get("attempts")) is not int or extra["attempts"] not in (1, 2)):
                raise CustodyError("cache attempt/deployment metadata mismatch")
            cache_hashes[f"{key}.json"] = _sha(files[path])
        elif attempt_match:
            key, number = attempt_match.group(1), int(attempt_match.group(2))
            if (doc.get("request_sha256") != key or type(doc.get("attempt")) is not int or
                    doc["attempt"] != number or doc.get("model") != model_id):
                raise CustodyError("persistent attempt reservation identity mismatch")
            attempts.setdefault(key, set()).add(number)
    for key, numbers in attempts.items():
        if 2 in numbers and 1 not in numbers:
            raise CustodyError("second attempt is missing its first reservation")
    for filename in cache_hashes:
        key = filename[:-5]
        used = documents[f"cache/{filename}"]["result"]["extra"]["attempts"]
        if attempts.get(key) != set(range(1, used + 1)):
            raise CustodyError("cached response is missing its exact attempt reservations")
    if type(complete) is not bool:
        raise CustodyError("snapshot completeness must be explicit")
    if complete:
        receipt = documents.get("complete.json", {})
        if len(cache_hashes) != EXPECTED_RESPONSES:
            raise CustodyError("complete snapshot requires exactly 249 responses")
        if (receipt.get("status") != "complete" or receipt.get("name") != model or
                receipt.get("n_risk") != 150 or receipt.get("n_verify") != 99 or
                receipt.get("preregistration_sha256") != provenance["preregistration_sha256"] or
                receipt.get("cache_sha256") != cache_hashes):
            raise CustodyError("complete snapshot receipt does not match its original bytes")
    elif "complete.json" in files:
        raise CustodyError("partial snapshot cannot contain a finalized completion receipt")
    return len(cache_hashes), sum(map(len, attempts.values()))


def _gzip(data: bytes) -> bytes:
    result = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=result, mtime=0) as stream:
        stream.write(data)
    return result.getvalue()


def _gunzip(data: bytes) -> bytes:
    if not isinstance(data, bytes) or len(data) > MAX_SNAPSHOT_BYTES:
        raise CustodyError("compressed snapshot exceeds its size limit")
    try:
        decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        raw = decoder.decompress(data, MAX_UNCOMPRESSED_BYTES + 1)
        if (len(raw) > MAX_UNCOMPRESSED_BYTES or not decoder.eof or
                decoder.unused_data or decoder.unconsumed_tail):
            raise CustodyError("snapshot decompression limit or stream boundary failed")
        return raw
    except zlib.error:
        raise CustodyError("invalid compressed private snapshot") from None


def validate_snapshot(compressed: bytes, *, expected_model: str, expected_provenance: dict,
                      expected_cache_keys) -> VerifiedSnapshot:
    """Validate a bounded snapshot. This alone does not authenticate its producer."""
    model = _model(expected_model)
    keys = _keys(expected_cache_keys)
    provenance = _provenance(expected_provenance)
    raw = _gunzip(compressed)
    document = _json(raw)
    fields = {"schema_version", "model", "complete", "expected_cache_keys", "provenance",
              "n_responses", "n_attempts", "total_file_bytes", "files"}
    if not isinstance(document, dict) or set(document) != fields:
        raise CustodyError("invalid private snapshot manifest")
    if (document["schema_version"] != SNAPSHOT_SCHEMA or document["model"] != model or
            document["expected_cache_keys"] != list(keys) or
            _canonical(document["provenance"]) != _canonical(provenance)):
        raise CustodyError("private snapshot provenance or registered inventory mismatch")
    entries = document["files"]
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_FILES:
        raise CustodyError("private snapshot file count exceeds its limit")
    files = {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"path", "bytes", "sha256", "data_b64"}:
            raise CustodyError("invalid private snapshot file entry")
        path, data = entry["path"], entry["data_b64"]
        _valid_path(path, set(keys))
        if path in files:
            raise CustodyError("duplicate private snapshot file path")
        if (type(entry["bytes"]) is not int or not 0 <= entry["bytes"] <= MAX_FILE_BYTES or
                not isinstance(data, str) or len(data) > 4 * ((MAX_FILE_BYTES + 2) // 3)):
            raise CustodyError("private snapshot file exceeds its size limit")
        try:
            decoded = base64.b64decode(data, validate=True)
        except (ValueError, binascii.Error):
            raise CustodyError("invalid private snapshot base64") from None
        if len(decoded) != entry["bytes"] or _sha(decoded) != _hex(entry["sha256"]):
            raise CustodyError("private snapshot original-byte checksum mismatch")
        files[path] = decoded
    counts = _validate_files(files, model=model, keys=keys, provenance=provenance,
                             complete=document["complete"])
    expected_counts = (document["n_responses"], document["n_attempts"], document["total_file_bytes"])
    if (any(type(v) is not int for v in expected_counts) or
            expected_counts != (*counts, sum(map(len, files.values())))):
        raise CustodyError("private snapshot inventory counts mismatch")
    return VerifiedSnapshot(model, document["complete"], provenance, keys, files, compressed,
                            len(raw), *counts)


def package_model_cache(model_root: Path, *, model: str, expected_cache_keys,
                        provenance: dict, complete: bool) -> VerifiedSnapshot:
    """Package only registered paths beneath one explicitly authorized model root.

    Call after the collector has stopped. No general recursive glob or walk is
    performed. Incomplete .pending-* publications are ignored and never restored.
    The caller must retain its frozen expected keys/provenance independently.
    """
    model, keys, provenance = _model(model), _keys(expected_cache_keys), _provenance(provenance)
    root = Path(model_root)
    _directory(root)
    root = root.resolve()
    files = {"collection.json": _read(root / "collection.json", MAX_FILE_BYTES)}
    completion = root / "complete.json"
    if completion.exists() or completion.is_symlink():
        files["complete.json"] = _read(completion, MAX_FILE_BYTES)
    cache = root / "cache"
    if cache.exists() or cache.is_symlink():
        _directory(cache)
        allowed_cache = {f"{key}.json" for key in keys}
        for directory, allowed in ((cache, allowed_cache),
                                   (cache / ".attempts", {f"{key}-{i}.json" for key in keys for i in (1, 2)})):
            if not directory.exists() and not directory.is_symlink():
                continue
            _directory(directory)
            pending = 0
            with os.scandir(directory) as entries:
                for entry in entries:
                    if directory == cache and entry.name == ".attempts":
                        _directory(Path(entry.path))
                        continue
                    if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                        raise CustodyError("cache inventory contains a symlink or unexpected directory")
                    if entry.name.startswith(".pending-"):
                        pending += 1
                        if pending > 32:
                            raise CustodyError("too many unpublished atomic cache files")
                        continue
                    if entry.name not in allowed:
                        raise CustodyError("cache inventory contains an unregistered file")
                    relative = Path(entry.path).relative_to(root).as_posix()
                    files[relative] = _read(Path(entry.path), MAX_FILE_BYTES)
                    if len(files) > MAX_FILES:
                        raise CustodyError("private snapshot file count exceeds its limit")
    counts = _validate_files(files, model=model, keys=keys, provenance=provenance, complete=complete)
    manifest = {"schema_version": SNAPSHOT_SCHEMA, "model": model, "complete": complete,
                "expected_cache_keys": list(keys), "provenance": provenance,
                "n_responses": counts[0], "n_attempts": counts[1],
                "total_file_bytes": sum(map(len, files.values())),
                "files": [{"path": path, "bytes": len(data), "sha256": _sha(data),
                           "data_b64": base64.b64encode(data).decode("ascii")}
                          for path, data in sorted(files.items())]}
    raw = _canonical(manifest)
    if len(raw) > MAX_UNCOMPRESSED_BYTES:
        raise CustodyError("serialized private snapshot exceeds its size limit")
    return validate_snapshot(_gzip(raw), expected_model=model, expected_provenance=provenance,
                             expected_cache_keys=keys)


def _openssl(arguments: list[str], *, stdin: bytes = b"\n") -> bytes:
    """Never propagate OpenSSL diagnostics or secret inputs to public output."""
    try:
        result = subprocess.run(["openssl", *arguments], input=stdin, capture_output=True,
                                timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        raise CustodyError("OpenSSL custody operation could not complete") from None
    if result.returncode != 0:
        raise CustodyError("OpenSSL custody operation failed authentication or validation")
    if len(result.stdout) > 10 * 1024 * 1024:
        raise CustodyError("OpenSSL custody output exceeds its bound")
    return result.stdout


def _certificate(path: Path, expected: str) -> tuple[bytes, dict]:
    expected = _hex(expected, "recipient PEM file SHA-256")
    data = _read(Path(path), MAX_CERTIFICATE_BYTES)
    if _sha(data) != expected:
        raise CustodyError("recipient PEM file SHA-256 does not match its pin")
    if (data.count(b"-----BEGIN CERTIFICATE-----") != 1 or
            data.count(b"-----END CERTIFICATE-----") != 1 or b"PRIVATE KEY" in data):
        raise CustodyError("recipient file must contain exactly one public certificate")
    with tempfile.TemporaryDirectory(prefix="e206-custody-cert-") as directory:
        cert = Path(directory) / "recipient.pem"
        _private_write(cert, data)
        der = _openssl(["x509", "-in", str(cert), "-outform", "DER"])
        public = _openssl(["x509", "-in", str(cert), "-pubkey", "-noout"])
        public_path = Path(directory) / "public.pem"
        _private_write(public_path, public)
        spki = _openssl(["pkey", "-pubin", "-in", str(public_path), "-outform", "DER"])
        description = _openssl(["rsa", "-pubin", "-in", str(public_path), "-text", "-noout"])
        match = re.search(rb"Public-Key: \((\d+) bit\)", description)
        if not match or int(match.group(1)) < 3072:
            raise CustodyError("recipient certificate requires an RSA key of at least 3072 bits")
    return data, {"recipient_certificate_sha256": expected,
                  "recipient_certificate_der_sha256": _sha(der),
                  "recipient_spki_sha256": _sha(spki), "rsa_bits": int(match.group(1))}


def certificate_info(recipient_cert: Path, expected_cert_sha256: str) -> dict:
    """Return only public metadata. The primary pin hashes exact PEM file bytes."""
    return _certificate(recipient_cert, expected_cert_sha256)[1]


def _check_cms(path: Path):
    printed = _openssl(["cms", "-cmsout", "-print", "-inform", "DER", "-in", str(path)])
    text = printed.decode("utf-8", errors="replace")
    algorithms = re.findall(r"^\s+algorithm: ([^\r\n]+)", text, re.MULTILINE)
    content_types = re.findall(r"^\s+contentType: ([^\r\n]+)", text, re.MULTILINE)
    objects = re.findall(r"OBJECT\s+:([^\r\n]+)", text)
    if (content_types != ["id-smime-ct-authEnvelopedData (1.2.840.113549.1.9.16.1.23)",
                         "pkcs7-data (1.2.840.113549.1.7.1)"] or
            algorithms != ["rsaesOaep (1.2.840.113549.1.1.7)",
                           "aes-256-gcm (2.16.840.1.101.3.4.1.46)"] or
            objects != ["sha256", "mgf1", "sha256"] or text.count("d.ktri:") != 1 or
            not re.search(r"l=\s*12 prim:\s+OCTET STRING", text) or
            not re.search(r"l=\s*1 prim:\s+INTEGER\s+:10(?:\r?\n)", text)):
        raise CustodyError("CMS envelope does not use the fixed authenticated encryption contract")


def encrypt_snapshot(snapshot: VerifiedSnapshot, recipient_cert: Path, *,
                     expected_cert_sha256: str) -> EncryptedArchive:
    """Seal one validated model snapshot; the private key is never needed here."""
    if not isinstance(snapshot, VerifiedSnapshot):
        raise CustodyError("encryption requires a validated private snapshot")
    snapshot = validate_snapshot(snapshot.compressed, expected_model=snapshot.model,
                                 expected_provenance=snapshot.provenance,
                                 expected_cache_keys=snapshot.expected_cache_keys)
    certificate, info = _certificate(recipient_cert, expected_cert_sha256)
    header = _canonical({"schema_version": SNAPSHOT_SCHEMA, "model": snapshot.model,
                         "recipient_certificate_sha256": expected_cert_sha256,
                         "snapshot_sha256": _sha(snapshot.compressed),
                         "snapshot_bytes": len(snapshot.compressed),
                         "uncompressed_bytes": snapshot.uncompressed_bytes})
    payload = MAGIC + struct.pack(">I", len(header)) + header + snapshot.compressed
    with tempfile.TemporaryDirectory(prefix="e206-custody-encrypt-") as directory:
        root = Path(directory)
        _private_write(root / "recipient.pem", certificate)
        _private_write(root / "payload.bin", payload)
        _openssl(["cms", "-encrypt", "-binary", "-aes-256-gcm", "-outform", "DER",
                  "-in", str(root / "payload.bin"), "-out", str(root / "sealed.cms"),
                  "-recip", str(root / "recipient.pem"), "-keyopt", "rsa_padding_mode:oaep",
                  "-keyopt", "rsa_oaep_md:sha256", "-keyopt", "rsa_mgf1_md:sha256"])
        ciphertext = _read(root / "sealed.cms", MAX_ENVELOPE_BYTES)
        _check_cms(root / "sealed.cms")
    return EncryptedArchive(snapshot.model, info["recipient_certificate_sha256"], ciphertext)


def _archive(archive: EncryptedArchive):
    if not isinstance(archive, EncryptedArchive):
        raise CustodyError("expected a bounded encrypted archive")
    _model(archive.model)
    _hex(archive.recipient_certificate_sha256, "recipient PEM file SHA-256")
    if not isinstance(archive.ciphertext, bytes) or not 1 <= len(archive.ciphertext) <= MAX_ENVELOPE_BYTES:
        raise CustodyError("encrypted model archive exceeds its size limit")


def emit_log_chunks(archive: EncryptedArchive, stream: TextIO | None = None) -> dict:
    """Emit ciphertext and a fixed public hash/size allowlist, never free-form data.

    The caller must enforce at most one archive per model and two total archives.
    No attempt is made to erase or replace an already published log archive.
    """
    _archive(archive)
    # Constructor-loaded DER must be checked too: this API must not turn an
    # accidentally supplied plaintext byte string into publicly logged base64.
    with tempfile.TemporaryDirectory(prefix="e206-custody-export-") as directory:
        path = Path(directory) / "sealed.cms"
        _private_write(path, archive.ciphertext)
        _check_cms(path)
    encoded = base64.b64encode(archive.ciphertext).decode("ascii")
    chunks = [encoded[i:i + CHUNK_CHARS] for i in range(0, len(encoded), CHUNK_CHARS)]
    receipt = {"schema_version": LOG_SCHEMA, "model": archive.model,
               "recipient_certificate_sha256": archive.recipient_certificate_sha256,
               "ciphertext_sha256": archive.sha256, "ciphertext_bytes": len(archive.ciphertext),
               "chunks": len(chunks)}
    stream = sys.stdout if stream is None else stream
    print(f"{PREFIX} BEGIN " + _canonical(receipt).decode("ascii"), file=stream)
    for number, chunk in enumerate(chunks, 1):
        print(f"{PREFIX} CHUNK {archive.model} {number:04d}/{len(chunks):04d} {chunk}", file=stream)
    print(f"{PREFIX} END {archive.model} {archive.sha256}", file=stream, flush=True)
    return receipt


def reassemble_log_chunks(log_text: str, *, expected_model: str, expected_cert_sha256: str,
                          expected_cipher_sha256: str | None = None) -> EncryptedArchive:
    """Recover one envelope from complete CI logs, accepting timestamp prefixes."""
    model, cert_sha = _model(expected_model), _hex(expected_cert_sha256)
    if expected_cipher_sha256 is not None:
        _hex(expected_cipher_sha256)
    if not isinstance(log_text, str) or len(log_text) > 16 * MAX_ENVELOPE_BYTES:
        raise CustodyError("private custody log input exceeds its size limit")
    metadata, chunks, ended, begins = None, [], False, set()
    for original_line in log_text.splitlines():
        index = original_line.find(PREFIX + " ")
        if index < 0:
            continue
        line = original_line[index + len(PREFIX) + 1:]
        if line.startswith("BEGIN "):
            if len(line) > 2048:
                raise CustodyError("private custody log header exceeds its size limit")
            header = _json(line[6:].encode("utf-8"))
            fields = {"schema_version", "model", "recipient_certificate_sha256",
                      "ciphertext_sha256", "ciphertext_bytes", "chunks"}
            if not isinstance(header, dict) or set(header) != fields:
                raise CustodyError("invalid private custody log header")
            name = _model(header["model"])
            if name in begins or len(begins) >= MAX_ARCHIVES:
                raise CustodyError("duplicate or excessive private model log archives")
            begins.add(name)
            if name != model:
                continue
            if (header["schema_version"] != LOG_SCHEMA or
                    header["recipient_certificate_sha256"] != cert_sha or
                    type(header["ciphertext_bytes"]) is not int or
                    not 1 <= header["ciphertext_bytes"] <= MAX_ENVELOPE_BYTES or
                    type(header["chunks"]) is not int or
                    header["chunks"] != (4 * ((header["ciphertext_bytes"] + 2) // 3) + CHUNK_CHARS - 1) // CHUNK_CHARS):
                raise CustodyError("private custody log metadata mismatch")
            _hex(header["ciphertext_sha256"])
            metadata = header
        elif line.startswith(f"CHUNK {model} "):
            match = re.fullmatch(r"CHUNK (qwen|ministral) (\d{4})/(\d{4}) ([A-Za-z0-9+/=]+)", line)
            if not metadata or ended or not match:
                raise CustodyError("private custody chunks are malformed or out of order")
            number, total, chunk = int(match.group(2)), int(match.group(3)), match.group(4)
            if (number != len(chunks) + 1 or total != metadata["chunks"] or number > total or
                    len(chunk) > CHUNK_CHARS or (number < total and len(chunk) != CHUNK_CHARS)):
                raise CustodyError("private custody chunks are missing, duplicated, or out of order")
            chunks.append(chunk)
        elif line.startswith(f"END {model} "):
            if (not metadata or ended or len(chunks) != metadata["chunks"] or
                    line != f"END {model} {metadata['ciphertext_sha256']}"):
                raise CustodyError("private custody log archive is incomplete")
            ended = True
    if not metadata or not ended:
        raise CustodyError("complete private custody log archive was not found")
    try:
        ciphertext = base64.b64decode("".join(chunks), validate=True)
    except (ValueError, binascii.Error):
        raise CustodyError("private custody ciphertext is not strict base64") from None
    if (len(ciphertext) != metadata["ciphertext_bytes"] or
            _sha(ciphertext) != metadata["ciphertext_sha256"] or
            (expected_cipher_sha256 is not None and _sha(ciphertext) != expected_cipher_sha256)):
        raise CustodyError("private custody ciphertext checksum mismatch")
    return EncryptedArchive(model, cert_sha, ciphertext)


def decrypt_snapshot(archive: EncryptedArchive, recipient_cert: Path, private_key: Path, *,
                     expected_cert_sha256: str, expected_provenance: dict, expected_model: str,
                     expected_cache_keys, private_key_password: bytes | None = None) -> VerifiedSnapshot:
    """Authenticate in a private temporary directory, then validate before return.

    OpenSSL can write tentative plaintext before checking a GCM tag. Its output
    stays private and is never read or restored unless the process exits zero.
    Optional key passwords travel through stdin, never argv or public diagnostics.
    """
    _archive(archive)
    model = _model(expected_model)
    if archive.model != model or archive.recipient_certificate_sha256 != expected_cert_sha256:
        raise CustodyError("encrypted archive recipient or model binding mismatch")
    certificate, _ = _certificate(recipient_cert, expected_cert_sha256)
    key = _read(Path(private_key), MAX_CERTIFICATE_BYTES)
    password = b"" if private_key_password is None else private_key_password
    if not isinstance(password, bytes) or len(password) > 4096 or b"\n" in password or b"\r" in password:
        raise CustodyError("invalid private key password transport")
    with tempfile.TemporaryDirectory(prefix="e206-custody-decrypt-") as directory:
        root = Path(directory)
        _private_write(root / "recipient.pem", certificate)
        _private_write(root / "private.pem", key)
        _private_write(root / "sealed.cms", archive.ciphertext)
        _check_cms(root / "sealed.cms")
        _openssl(["cms", "-decrypt", "-binary", "-inform", "DER", "-in", str(root / "sealed.cms"),
                  "-out", str(root / "payload.bin"), "-recip", str(root / "recipient.pem"),
                  "-inkey", str(root / "private.pem"), "-passin", "stdin"], stdin=password + b"\n")
        payload = _read(root / "payload.bin", MAX_ENVELOPE_BYTES)
    if not payload.startswith(MAGIC) or len(payload) < len(MAGIC) + 4:
        raise CustodyError("authenticated private payload has the wrong format")
    length = struct.unpack(">I", payload[len(MAGIC):len(MAGIC) + 4])[0]
    if not 1 <= length <= 2048 or len(payload) < len(MAGIC) + 4 + length:
        raise CustodyError("authenticated private payload header is invalid")
    start = len(MAGIC) + 4
    header = _json(payload[start:start + length])
    compressed = payload[start + length:]
    expected_header = {"schema_version": SNAPSHOT_SCHEMA, "model": model,
                       "recipient_certificate_sha256": expected_cert_sha256,
                       "snapshot_sha256": _sha(compressed), "snapshot_bytes": len(compressed)}
    if (not isinstance(header, dict) or set(header) != {*expected_header, "uncompressed_bytes"} or
            any(header.get(k) != v for k, v in expected_header.items())):
        raise CustodyError("authenticated private payload binding mismatch")
    result = validate_snapshot(compressed, expected_model=model,
                               expected_provenance=expected_provenance,
                               expected_cache_keys=expected_cache_keys)
    if type(header["uncompressed_bytes"]) is not int or header["uncompressed_bytes"] != result.uncompressed_bytes:
        raise CustodyError("authenticated private payload size mismatch")
    return result


def restore_snapshot(snapshot: VerifiedSnapshot, new_destination: Path) -> dict:
    """Restore verified original bytes to a new private directory without overwrite."""
    if not isinstance(snapshot, VerifiedSnapshot):
        raise CustodyError("restoration requires a verified private snapshot")
    verified = validate_snapshot(snapshot.compressed, expected_model=snapshot.model,
                                 expected_provenance=snapshot.provenance,
                                 expected_cache_keys=snapshot.expected_cache_keys)
    destination = Path(new_destination)
    created = False
    try:
        destination.mkdir(mode=0o700, parents=False, exist_ok=False)
        created = True
        for relative, data in sorted(verified.files.items()):
            path = destination / relative
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            _private_write(path, data)
            if _sha(_read(path, MAX_FILE_BYTES)) != _sha(data):
                raise CustodyError("restored original-byte checksum mismatch")
    except (OSError, CustodyError):
        if created:
            shutil.rmtree(destination)
        raise CustodyError("private snapshot restoration failed; destination must be new") from None
    return {"model": verified.model, "complete": verified.complete,
            "n_responses": verified.n_responses, "n_attempts": verified.n_attempts,
            "files": len(verified.files), "snapshot_sha256": _sha(verified.compressed)}
