"""Tests for scripts/check_ca_distrust.py, the build-time CA distrust guard (issue #12)."""

import datetime
import os
import sys

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import check_ca_distrust  # noqa: E402


def _self_signed_pem(common_name: str | None) -> bytes:
    key = ec.generate_private_key(ec.SECP256R1())
    attrs = [x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Test Org")]
    if common_name is not None:
        attrs.append(x509.NameAttribute(NameOID.COMMON_NAME, common_name))
    name = x509.Name(attrs)
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.PEM)


def _bundle(tmp_path, name: str, *cns: str | None) -> str:
    path = tmp_path / name
    path.write_bytes(b"".join(_self_signed_pem(cn) for cn in cns))
    return str(path)


def test_clean_bundles_pass(tmp_path, monkeypatch, capsys):
    bundle = _bundle(tmp_path, "ok.pem", "Some Root CA", "Another Root CA")
    monkeypatch.setattr(check_ca_distrust, "BUNDLES", [bundle])

    assert check_ca_distrust.main() == 0
    out = capsys.readouterr().out
    assert out.startswith("ok")
    assert "2 certs" in out
    assert "FAIL" not in out


def test_distrusted_root_fails(tmp_path, monkeypatch, capsys):
    clean = _bundle(tmp_path, "clean.pem", "Some Root CA")
    bad = _bundle(tmp_path, "bad.pem", "Some Root CA", "emSign ECC Root CA - G3")
    monkeypatch.setattr(check_ca_distrust, "BUNDLES", [clean, bad])

    assert check_ca_distrust.main() == 1
    out = capsys.readouterr().out
    assert "FAIL" in out
    assert "distrusted: CN=emSign ECC Root CA - G3" in out


def test_emsign_g1_is_not_flagged(tmp_path, monkeypatch):
    # Mozilla kept emSign Root CA - G1; only the exact distrusted CN may match.
    bundle = _bundle(tmp_path, "g1.pem", "emSign Root CA - G1", None)
    monkeypatch.setattr(check_ca_distrust, "BUNDLES", [bundle])

    assert check_ca_distrust.main() == 0


def test_missing_bundle_is_skipped(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path, "ok.pem", "Some Root CA")
    monkeypatch.setattr(check_ca_distrust, "BUNDLES", [str(tmp_path / "absent.pem"), bundle])

    assert check_ca_distrust.main() == 0


@pytest.mark.parametrize("cn,expected", [("emSign ECC Root CA - G3", "emSign ECC Root CA - G3"), (None, "")])
def test_cn_extraction(cn, expected):
    cert = x509.load_pem_x509_certificate(_self_signed_pem(cn))
    assert check_ca_distrust._cn(cert) == expected
