$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$CertDir = Join-Path $ScriptDir "certs"
New-Item -ItemType Directory -Force -Path $CertDir | Out-Null

$CertPath = Join-Path $CertDir "luminapv.crt"
$KeyPath = Join-Path $CertDir "luminapv.key"

if (Get-Command mkcert -ErrorAction SilentlyContinue) {
    Write-Host "Generating trusted local certificates via mkcert..."
    mkcert -cert-file $CertPath -key-file $KeyPath localhost 127.0.0.1 ::1 gateway.luminapv.local
} elseif (Get-Command openssl -ErrorAction SilentlyContinue) {
    Write-Host "mkcert not found; generating self-signed SAN certificate via OpenSSL..."
    openssl req -x509 -nodes -days 365 -newkey rsa:2048 `
        -keyout $KeyPath `
        -out $CertPath `
        -subj "/CN=gateway.luminapv.local/O=LuminaPV/C=BR" `
        -addext "subjectAltName=DNS:localhost,DNS:gateway.luminapv.local,IP:127.0.0.1"
} else {
    Write-Host "OpenSSL/mkcert not found; falling back to Python cryptography certificate generator..."
    python (Join-Path $ScriptDir "generate_dev_certs.py")
}

Write-Host "Certificates ready in $CertDir"
