# CIRISProxy - LiteLLM with Google ID Token Auth + CIRISBilling
# Self-contained image with all hooks and SDK baked in

# SECURITY: Pin to verified safe version after March 2026 supply chain attack
# v1.82.7 and v1.82.8 were compromised. v1.83.0+ are post-incident verified clean.
# See: https://docs.litellm.ai/blog/security-update-march-2026
# CVE-2026-42208 (SQLi) affects 1.81.16 - 1.83.6 — must be >= 1.83.7
# CVE-2026-49468 (auth bypass via Host Header Injection) affects < 1.84.0 — must be >= 1.84.0
# CVE-2026-84377 / GHSA-3cv6-jpf6-8222 (provider-key exfiltration via request-body
#   `fallbacks` / `model_list`) affects 1.90.0 - 1.90.6 — must be >= 1.90.7.
#   Any signed-in app user could reach it through /v1/chat/completions.
# Do NOT move into 1.91.0 - 1.100.3 without reading GHSA-7hp6-4w63-5g45 (salt-key
#   privilege escalation), and never use 1.107.0 (credential stealer, 2026-10-21).
# Pinned by DIGEST, not just tag: upstream's floating tags pointed at the 1.107.0
# stealer image for hours on 2026-10-21, and a tag can be re-pointed. This digest
# was inspected offline on 2026-11-12 (image built 2026-08-09; no injected .pth /
# sitecustomize / cook.py; no stealer IOC strings). Re-inspect when bumping.
# Note: -stable channel topped out at v1.83.14; v1.84+ are published without the suffix
FROM ghcr.io/berriai/litellm:v1.90.7@sha256:917d480b7e4a7e61822e54f70be5c7cf753fb0b7328cbf6467612652ca748075

# SECURITY (issue #12): eMudhra intermediate-CA key compromise, disclosed 2026-10-20.
# Both trust stores in the base image still carried emSign ECC Root CA - G3, and a
# client in the image accepted a forged certificate chaining to it. The base pins
# ca-certificates-bundle=20260413, so a plain `apk upgrade` does not move it;
# request the patched version explicitly. SSL_CERT_FILE in the base points Python
# (httpx, urllib) at this OS bundle, so it is the one that carries provider traffic.
# certifi is pinned too, for anything that loads certifi.where() directly.
RUN apk add --no-cache "ca-certificates-bundle>=20261118"

# Install dependencies
RUN python -m ensurepip && python -m pip install --no-cache-dir \
    google-auth>=2.0.0 httpx>=0.24.0 "certifi>=2026.11.20" "pip>=26.3"

# Fail the build if any trust store in the image (OS bundle, certifi, pip's
# vendored certifi) still holds the distrusted emSign ECC Root CA - G3.
COPY scripts/check_ca_distrust.py /tmp/check_ca_distrust.py
RUN python /tmp/check_ca_distrust.py && rm /tmp/check_ca_distrust.py

# Create directories
RUN mkdir -p /app/libs /app/hooks /app/logs

# Copy SDK (from git submodule)
COPY libs/ /app/libs/

# Copy hooks (billing callback, custom auth, search handler, and status handler)
COPY hooks/billing_callback.py /app/billing_callback.py
COPY hooks/custom_auth.py /app/custom_auth.py
COPY hooks/search_handler.py /app/search_handler.py
COPY hooks/status_handler.py /app/status_handler.py
COPY hooks/model_audit.py /app/model_audit.py

# Copy custom server wrapper
COPY server.py /app/server.py

# Copy config
COPY litellm_config.yaml /app/config.yaml

# Copy scripts
# hooks/verify_models.py is deliberately NOT shipped: it is a CI and developer
# tool, and the model audit it performs runs inside the image anyway, off the
# health probe's /models response (see hooks/model_audit.py).
COPY scripts/healthcheck.py /app/healthcheck.py
COPY scripts/entrypoint.sh /app/entrypoint.sh
COPY scripts/preprocess_config.py /app/preprocess_config.py
RUN chmod +x /app/healthcheck.py /app/entrypoint.sh /app/preprocess_config.py

# Set working directory
WORKDIR /app

# Ensure Python can find modules in /app
ENV PYTHONPATH=/app

# Use our entrypoint that pre-loads the callback
ENTRYPOINT ["/app/entrypoint.sh"]

# Default command
CMD ["--config", "/app/config.yaml", "--port", "4000"]
