"""Synthetic-only tests for encrypted cache custody; no model or provider calls."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys

import pytest


MODULE = Path(__file__).resolve().parents[1] / ".github/scripts/e206_private_custody.py"
SPEC = importlib.util.spec_from_file_location("e206_private_custody_tested", MODULE)
C = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = C
SPEC.loader.exec_module(C)
CANARY = "PRIVATE_RATIONALE_CANARY_do_not_publish_é"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Deliberately preserve a different serialization, Unicode, and CRLF bytes.
    path.write_bytes(json.dumps(value, indent=2, ensure_ascii=False).replace("\n", "\r\n").encode() + b"\r\n")


@pytest.fixture(scope="module")
def recipients(tmp_path_factory):
    directory = tmp_path_factory.mktemp("synthetic-custody-keys")
    records = []
    for name in ("intended", "wrong"):
        cert, key = directory / f"{name}.pem", directory / f"{name}.key"
        result = subprocess.run([
            "openssl", "req", "-x509", "-newkey", "rsa:3072", "-nodes", "-days", "1",
            "-subj", f"/CN=E206 synthetic fixture {name}", "-keyout", str(key), "-out", str(cert),
        ], input=b"\n", capture_output=True, timeout=30)
        assert result.returncode == 0, "OpenSSL could not generate temporary synthetic fixture keys"
        records.append((cert, key, sha(cert.read_bytes())))
    return records


@pytest.fixture
def lab(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    keys = tuple(sorted(sha(f"synthetic-request-{i}".encode()) for i in range(249)))
    deployment = {"model_id": "synthetic-qwen", "runtime_version": "synthetic-only",
                  "file_sha256": "d" * 64, "context_length": 8192}
    provenance = {"experiment": "E206-synthetic-only", "run_id": "synthetic-fixture",
                  "preregistration_sha256": "a" * 64,
                  "deployment_sha256": sha(canonical(deployment)),
                  "execution_source_binding_sha256": "e" * 64}
    ids = [f"synthetic-id-{i}" for i in range(150)]
    write(root / "collection.json", {
        "preregistration_sha256": provenance["preregistration_sha256"], "name": "qwen",
        "deployment": deployment, "item_ids": ids, "verification_ids": ids[:99],
    })

    def populate(n, complete=False, attempts=1):
        for key in keys[:n]:
            result = {"model": deployment["model_id"], "backend": "llama.cpp-local",
                      "output": {"rationale": CANARY, "synthetic_probability": .5},
                      "extra": {"attempts": attempts,
                                "deployment_sha256": provenance["deployment_sha256"]}}
            write(root / "cache" / f"{key}.json", {
                "request_sha256": key, "deployment": deployment,
                "result_sha256": sha(canonical(result)), "result": result,
            })
            for number in range(1, attempts + 1):
                write(root / "cache/.attempts" / f"{key}-{number}.json", {
                    "request_sha256": key, "attempt": number,
                    "model": deployment["model_id"], "tag": "synthetic-risk",
                    "reserved_at_unix": 0.0,
                })
        if complete:
            write(root / "complete.json", {
                "status": "complete", "name": "qwen", "n_risk": 150, "n_verify": 99,
                "preregistration_sha256": provenance["preregistration_sha256"],
                "cache_sha256": {f"{key}.json": sha((root / "cache" / f"{key}.json").read_bytes())
                                 for key in keys[:n]},
            })

    def package(complete=False):
        return C.package_model_cache(root, model="qwen", expected_cache_keys=keys,
                                     provenance=provenance, complete=complete)

    return {"root": root, "keys": keys, "provenance": provenance,
            "populate": populate, "package": package}


def decrypt(archive, recipients, lab, **changes):
    cert, key, pin = recipients[0]
    params = {"expected_cert_sha256": pin, "expected_provenance": lab["provenance"],
              "expected_model": "qwen", "expected_cache_keys": lab["keys"]}
    params.update(changes)
    return C.decrypt_snapshot(archive, cert, key, **params)


def test_complete_original_bytes_roundtrip_and_no_plaintext_stdout(lab, recipients, tmp_path, capsys):
    lab["populate"](249, complete=True, attempts=2)
    snapshot = lab["package"](complete=True)
    assert snapshot.complete and snapshot.n_responses == 249 and snapshot.n_attempts == 498
    assert len(snapshot.files) == 749
    cert, key, pin = recipients[0]
    info = C.certificate_info(cert, pin)
    assert info["recipient_certificate_sha256"] == sha(cert.read_bytes())
    assert info["rsa_bits"] == 3072
    assert len(info["recipient_spki_sha256"]) == 64
    archive = C.encrypt_snapshot(snapshot, cert, expected_cert_sha256=pin)
    receipt = C.emit_log_chunks(archive)
    captured = capsys.readouterr()
    assert CANARY not in captured.out + captured.err
    assert "BEGIN PRIVATE KEY" not in captured.out + captured.err
    assert "synthetic-request" not in captured.out
    assert CANARY not in repr(snapshot) + repr(archive)
    assert receipt["ciphertext_bytes"] == len(archive.ciphertext) <= C.MAX_ENVELOPE_BYTES
    timestamped = "\n".join("2026-12-19T00:00:00Z " + line for line in captured.out.splitlines())
    recovered = C.reassemble_log_chunks(timestamped, expected_model="qwen",
                                        expected_cert_sha256=pin, expected_cipher_sha256=archive.sha256)
    assert recovered.ciphertext == archive.ciphertext
    verified = decrypt(recovered, recipients, lab)
    restored = tmp_path / "private-restored"
    restored_info = C.restore_snapshot(verified, restored)
    assert restored_info["complete"] is True and restored_info["n_responses"] == 249
    for relative, original in snapshot.files.items():
        assert (restored / relative).read_bytes() == original
    assert (restored.stat().st_mode & 0o777) == 0o700
    assert all((p.stat().st_mode & 0o777) == 0o600 for p in restored.rglob("*.json"))


def test_partial_snapshot_preserves_attempts_and_explicit_incomplete_state(lab, recipients):
    lab["populate"](1)
    missing_response_key = lab["keys"][1]
    write(lab["root"] / "cache/.attempts" / f"{missing_response_key}-1.json", {
        "request_sha256": missing_response_key, "attempt": 1, "model": "synthetic-qwen",
        "tag": "synthetic-risk", "reserved_at_unix": 0,
    })
    (lab["root"] / "cache/.pending-synthetic").write_bytes(b"unpublished private temporary bytes")
    (lab["root"] / "failures.jsonl").write_text(CANARY)
    snapshot = lab["package"]()
    assert not snapshot.complete and snapshot.n_responses == 1 and snapshot.n_attempts == 2
    assert "complete.json" not in snapshot.files
    assert not any("pending" in p or "failure" in p for p in snapshot.files)
    cert, key, pin = recipients[0]
    archive = C.encrypt_snapshot(snapshot, cert, expected_cert_sha256=pin)
    verified = decrypt(archive, recipients, lab)
    assert verified.files == snapshot.files


def test_wrong_key_and_tampered_ciphertext_fail_without_plaintext(lab, recipients, capsys):
    lab["populate"](1)
    cert, key, pin = recipients[0]
    archive = C.encrypt_snapshot(lab["package"](), cert, expected_cert_sha256=pin)
    with pytest.raises(C.CustodyError, match="authentication or validation"):
        C.decrypt_snapshot(archive, cert, recipients[1][1], expected_cert_sha256=pin,
                           expected_provenance=lab["provenance"], expected_model="qwen",
                           expected_cache_keys=lab["keys"])
    tampered = bytearray(archive.ciphertext)
    tampered[-7] ^= 0x40
    with pytest.raises(C.CustodyError):
        decrypt(replace(archive, ciphertext=bytes(tampered)), recipients, lab)
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


def test_provenance_model_certificate_and_registered_key_mutation_fail(lab, recipients):
    lab["populate"](1)
    cert, key, pin = recipients[0]
    archive = C.encrypt_snapshot(lab["package"](), cert, expected_cert_sha256=pin)
    with pytest.raises(C.CustodyError, match="provenance"):
        decrypt(archive, recipients, lab, expected_provenance={**lab["provenance"], "run_id": "other-run"})
    with pytest.raises(C.CustodyError, match="model binding"):
        decrypt(archive, recipients, lab, expected_model="ministral")
    with pytest.raises(C.CustodyError, match="recipient"):
        decrypt(archive, recipients, lab, expected_cert_sha256="f" * 64)
    with pytest.raises(C.CustodyError, match="inventory"):
        decrypt(archive, recipients, lab, expected_cache_keys=("f" * 64, *lab["keys"][1:]))
    with pytest.raises(C.CustodyError, match="PEM file SHA"):
        C.certificate_info(cert, "f" * 64)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "reordered", "changed", "second_archive"])
def test_log_transport_rejects_missing_duplicate_reordered_or_changed_chunks(lab, recipients, mutation):
    lab["populate"](20)
    cert, key, pin = recipients[0]
    archive = C.encrypt_snapshot(lab["package"](), cert, expected_cert_sha256=pin)
    stream = io.StringIO()
    C.emit_log_chunks(archive, stream)
    lines = stream.getvalue().splitlines()
    assert len(lines) >= 4
    if mutation == "missing":
        del lines[1]
    elif mutation == "duplicate":
        lines.insert(2, lines[1])
    elif mutation == "reordered":
        lines[1], lines[2] = lines[2], lines[1]
    elif mutation == "changed":
        position = lines[1].rfind(" ") + 1
        character = "B" if lines[1][position] == "A" else "A"
        lines[1] = lines[1][:position] + character + lines[1][position + 1:]
    else:
        lines += lines
    with pytest.raises(C.CustodyError):
        C.reassemble_log_chunks("\n".join(lines), expected_model="qwen", expected_cert_sha256=pin)


@pytest.mark.parametrize("path", ["../escaped.json", "/absolute.json", "cache\\escape.json",
                                  "cache/" + "f" * 64 + ".json", "cache/./other.json"])
def test_manifest_rejects_traversal_and_nonregistered_paths(lab, path):
    lab["populate"](1)
    snapshot = lab["package"]()
    document = json.loads(C._gunzip(snapshot.compressed))
    document["files"][0]["path"] = path
    with pytest.raises(C.CustodyError, match="path"):
        C.validate_snapshot(C._gzip(canonical(document)), expected_model="qwen",
                            expected_provenance=lab["provenance"], expected_cache_keys=lab["keys"])


@pytest.mark.parametrize("mutation", ["cache_symlink", "attempt_symlink", "unregistered", "third_attempt"])
def test_source_inventory_rejects_symlinks_unknown_keys_and_excessive_attempts(lab, tmp_path, mutation):
    lab["populate"](1)
    key = lab["keys"][0]
    if mutation == "cache_symlink":
        path = lab["root"] / "cache" / f"{key}.json"
        path.unlink()
        target = tmp_path / "outside.json"
        target.write_text(CANARY)
        path.symlink_to(target)
    elif mutation == "attempt_symlink":
        path = lab["root"] / "cache/.attempts" / f"{key}-1.json"
        path.unlink()
        path.symlink_to(tmp_path / "missing-secret.json")
    elif mutation == "unregistered":
        (lab["root"] / "cache" / ("f" * 64 + ".json")).write_text("{}")
    else:
        (lab["root"] / "cache/.attempts" / f"{key}-3.json").write_text("{}")
    with pytest.raises(C.CustodyError):
        lab["package"]()


def test_complete_requires_249_and_partial_cannot_hide_completion(lab):
    lab["populate"](248, complete=True)
    with pytest.raises(C.CustodyError, match="249 responses"):
        lab["package"](complete=True)
    with pytest.raises(C.CustodyError, match="partial snapshot"):
        lab["package"]()


@pytest.mark.parametrize("mutation", ["cache_body", "completion_bytes", "missing_attempt", "collection"])
def test_internal_cache_receipt_and_attempt_integrity(lab, mutation):
    lab["populate"](249 if mutation == "completion_bytes" else 1,
                    complete=mutation == "completion_bytes")
    first = lab["root"] / "cache" / f"{lab['keys'][0]}.json"
    if mutation == "cache_body":
        document = json.loads(first.read_bytes())
        document["result"]["output"]["synthetic_probability"] = .6
        write(first, document)
    elif mutation == "completion_bytes":
        first.write_bytes(first.read_bytes() + b"\n")
    elif mutation == "missing_attempt":
        (lab["root"] / "cache/.attempts" / f"{lab['keys'][0]}-1.json").unlink()
    else:
        path = lab["root"] / "collection.json"
        document = json.loads(path.read_bytes())
        document["deployment"]["runtime_version"] = "changed"
        write(path, document)
    with pytest.raises(C.CustodyError):
        lab["package"](complete=mutation == "completion_bytes")


def test_size_limits_are_applied_before_unbounded_decode_or_restore(lab, recipients):
    lab["populate"](1)
    snapshot = lab["package"]()
    (lab["root"] / "cache" / f"{lab['keys'][0]}.json").write_bytes(b"x" * (C.MAX_FILE_BYTES + 1))
    with pytest.raises(C.CustodyError, match="size"):
        lab["package"]()
    with pytest.raises(C.CustodyError, match="decompression"):
        C.validate_snapshot(C._gzip(b"x" * (C.MAX_UNCOMPRESSED_BYTES + 1)), expected_model="qwen",
                            expected_provenance=lab["provenance"], expected_cache_keys=lab["keys"])
    document = json.loads(C._gunzip(snapshot.compressed))
    document["files"] = document["files"] * 801
    with pytest.raises(C.CustodyError, match="file count"):
        C.validate_snapshot(C._gzip(canonical(document)), expected_model="qwen",
                            expected_provenance=lab["provenance"], expected_cache_keys=lab["keys"])
    oversized = C.EncryptedArchive("qwen", recipients[0][2], b"x" * (C.MAX_ENVELOPE_BYTES + 1))
    with pytest.raises(C.CustodyError, match="size"):
        C.emit_log_chunks(oversized, io.StringIO())


def test_no_overwrite_and_original_bytes_are_revalidated_before_restore(lab, tmp_path):
    lab["populate"](1)
    snapshot = lab["package"]()
    destination = tmp_path / "existing"
    destination.mkdir()
    marker = destination / "keep.txt"
    marker.write_text("preserve")
    with pytest.raises(C.CustodyError, match="destination must be new"):
        C.restore_snapshot(snapshot, destination)
    assert marker.read_text() == "preserve"
    corrupted = replace(snapshot, compressed=snapshot.compressed[:-1] + b"x")
    fresh = tmp_path / "must-not-exist"
    with pytest.raises(C.CustodyError):
        C.restore_snapshot(corrupted, fresh)
    assert not fresh.exists()


def test_authenticated_decryption_output_is_not_read_after_nonzero_exit(lab, recipients, monkeypatch):
    lab["populate"](1)
    cert, key, pin = recipients[0]
    archive = C.encrypt_snapshot(lab["package"](), cert, expected_cert_sha256=pin)
    original = C._openssl
    read_paths = []
    original_read = C._read

    def fake_openssl(arguments, **kwargs):
        if "-decrypt" in arguments:
            output = Path(arguments[arguments.index("-out") + 1])
            output.write_bytes(CANARY.encode())
            raise C.CustodyError("simulated authentication rejection")
        return original(arguments, **kwargs)

    def track_read(path, cap):
        read_paths.append(Path(path).name)
        return original_read(path, cap)

    monkeypatch.setattr(C, "_openssl", fake_openssl)
    monkeypatch.setattr(C, "_read", track_read)
    with pytest.raises(C.CustodyError, match="authentication rejection"):
        decrypt(archive, recipients, lab)
    assert "payload.bin" not in read_paths


def test_plaintext_cannot_be_exported_as_a_constructor_loaded_archive(recipients, capsys):
    archive = C.EncryptedArchive("qwen", recipients[0][2], CANARY.encode())
    with pytest.raises(C.CustodyError):
        C.emit_log_chunks(archive)
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


@pytest.mark.parametrize("cipher,keyopts", [
    ("-aes-256-cbc", ["rsa_padding_mode:oaep", "rsa_oaep_md:sha256", "rsa_mgf1_md:sha256"]),
    ("-aes-256-gcm", ["rsa_padding_mode:oaep"]),
    ("-aes-256-gcm", []),
])
def test_algorithm_downgrades_are_rejected_before_public_output(recipients, tmp_path, capsys, cipher, keyopts):
    cert, key, pin = recipients[0]
    plain, sealed = tmp_path / "synthetic-private.bin", tmp_path / "synthetic-sealed.cms"
    plain.write_bytes(CANARY.encode())
    command = ["openssl", "cms", "-encrypt", "-binary", cipher, "-outform", "DER",
               "-in", str(plain), "-out", str(sealed), "-recip", str(cert)]
    for option in keyopts:
        command.extend(["-keyopt", option])
    result = subprocess.run(command, input=b"\n", capture_output=True, timeout=30)
    assert result.returncode == 0, "synthetic downgrade fixture could not be generated"
    archive = C.EncryptedArchive("qwen", pin, sealed.read_bytes())
    with pytest.raises(C.CustodyError, match="authenticated encryption contract"):
        C.emit_log_chunks(archive)
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
