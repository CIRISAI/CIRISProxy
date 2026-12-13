"""Build-time guard: fail if any CA bundle in the image trusts a distrusted root.

Run during `docker build` (see Dockerfile). Issue #12: eMudhra intermediate CAs
were issued with predictable private keys (disclosed 2026-10-20), so anyone can
forge a certificate for any domain that chains to them. Mozilla, and with it
certifi and the Wolfi CA bundle, removed emSign ECC Root CA - G3. This keeps a base
image bump or a dependency resolution from quietly bringing them back.
"""

import glob
import ssl
import sys

from cryptography import x509

# Exact common names. Mozilla removed the roots tied to the compromise but kept
# emSign Root CA - G1, so matching every emSign certificate would be wrong.
DISTRUSTED_CNS = frozenset({"emSign ECC Root CA - G3"})


def _cn(cert: x509.Certificate) -> str:
    attrs = cert.subject.get_attributes_for_oid(x509.NameOID.COMMON_NAME)
    return str(attrs[0].value) if attrs else ""

BUNDLES = [
    ssl.get_default_verify_paths().cafile or "/etc/ssl/certs/ca-certificates.crt",
    *glob.glob("/app/.venv/lib/python*/site-packages/**/cacert.pem", recursive=True),
]


def main() -> int:
    failed = False
    for path in sorted(set(BUNDLES)):
        try:
            with open(path, "rb") as fh:
                certs = x509.load_pem_x509_certificates(fh.read())
        except FileNotFoundError:
            continue
        bad = [c.subject.rfc4514_string() for c in certs if _cn(c) in DISTRUSTED_CNS]
        status = "FAIL" if bad else "ok"
        print(f"{status}  {len(certs):4d} certs  {path}")
        for subject in bad:
            print(f"      distrusted: {subject}")
        failed = failed or bool(bad)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
