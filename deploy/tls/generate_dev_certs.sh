#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CERT_DIR="${SCRIPT_DIR}/certs"
mkdir -p "${CERT_DIR}"

if command -v mkcert >/dev/null 2>&1; then
  echo "Generating trusted local certificates via mkcert..."
  mkcert -cert-file "${CERT_DIR}/luminapv.crt" -key-file "${CERT_DIR}/luminapv.key" \
    localhost 127.0.0.1 ::1 gateway.luminapv.local
else
  echo "mkcert not found; generating self-signed SAN certificate via OpenSSL..."
  openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
    -keyout "${CERT_DIR}/luminapv.key" \
    -out "${CERT_DIR}/luminapv.crt" \
    -subj "/CN=gateway.luminapv.local/O=LuminaPV/C=BR" \
    -addext "subjectAltName=DNS:localhost,DNS:gateway.luminapv.local,IP:127.0.0.1"
fi

echo "Certificates generated in ${CERT_DIR}"
