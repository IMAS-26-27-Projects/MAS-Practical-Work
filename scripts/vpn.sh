#!/usr/bin/env bash
# Connect to the URV student VPN (needed to reach the department LLM at ia.deim.urv.cat:4000).
#
# Usage:  ./scripts/vpn.sh          (asks for sudo and your URV password; Ctrl+C disconnects)
# Needs:  openfortivpn  ->  sudo apt install openfortivpn
#         VPN_USER=<your URV user, XXXXXXXX-Y> in .env (gitignored; never commit it)
set -euo pipefail

cd "$(dirname "$0")/.."

VPN_USER="${VPN_USER:-$(grep -E '^VPN_USER=' .env 2>/dev/null | cut -d= -f2- | tr -d '"' || true)}"
if [[ -z "$VPN_USER" ]]; then
    echo "Set VPN_USER=<your URV user> in .env" >&2
    exit 1
fi

# sha256 of the accesremot.urv.cat certificate (CN=accesremot.urv.cat, issuer GEANT TLS RSA 1,
# valid until 2027-05-14). Update it when the university renews the certificate.
TRUSTED_CERT=ccb4e2251a50d8d3d985cee39d8ed5679d65b465bf3b538c0a93a1965d0e35ae

sudo openfortivpn accesremot.urv.cat:443 --realm=ESTUDIANTS -u "$VPN_USER" --trusted-cert "$TRUSTED_CERT"
