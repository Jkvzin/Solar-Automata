#!/bin/sh
set -eu

CERT_DIR="/etc/nginx/certs"
CERT_FILE="${CERT_DIR}/luminapv.crt"
KEY_FILE="${CERT_DIR}/luminapv.key"

mkdir -p "${CERT_DIR}"

if [ ! -f "${CERT_FILE}" ] || [ ! -f "${KEY_FILE}" ]; then
  echo "[luminapv-tls-proxy] Generating development self-signed TLS certificate (SAN: localhost, 127.0.0.1, gateway.luminapv.local)..."
  openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
    -keyout "${KEY_FILE}" \
    -out "${CERT_FILE}" \
    -subj "/CN=gateway.luminapv.local/O=LuminaPV/C=BR" \
    -addext "subjectAltName=DNS:localhost,DNS:gateway.luminapv.local,IP:127.0.0.1"
  chmod 600 "${KEY_FILE}"
  chmod 644 "${CERT_FILE}"
fi

exec nginx -g "daemon off;"
