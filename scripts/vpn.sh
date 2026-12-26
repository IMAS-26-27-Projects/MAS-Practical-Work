#!/usr/bin/env bash
# Connect to the URV student VPN (needed to reach the department LLM at ia.deim.urv.cat:4000).
# Only the traffic to that server uses the VPN, so the rest of your internet keeps working.
#
# Usage:  ./scripts/vpn.sh          (asks for sudo and your URV password; Ctrl+C disconnects)
# Needs:  Linux and openfortivpn  ->  sudo apt install openfortivpn
#         VPN_USER=<your URV user, XXXXXXXX-Y> in .env (gitignored; never commit it)
set -euo pipefail

cd "$(dirname "$0")/.."

LLM_HOST=ia.deim.urv.cat
INTERFACE=ppp0

VPN_USER="${VPN_USER:-$(grep -E '^VPN_USER=' .env 2>/dev/null | cut -d= -f2- | tr -d '"' || true)}"
if [[ -z "$VPN_USER" ]]; then
    echo "Set VPN_USER=<your URV user> in .env" >&2
    exit 1
fi

if ip link show "$INTERFACE" &>/dev/null; then
    echo "$INTERFACE already exists: is a VPN already connected? Close it first." >&2
    exit 1
fi

LLM_IP="$(getent ahostsv4 "$LLM_HOST" | awk 'NR == 1 { print $1 }' || true)"
if [[ -z "$LLM_IP" ]]; then
    echo "Cannot resolve $LLM_HOST: check your internet connection" >&2
    exit 1
fi

# sha256 of the accesremot.urv.cat certificate (CN=accesremot.urv.cat, issuer GEANT TLS RSA 1,
# valid until 2027-05-14). Update it when the university renews the certificate.
TRUSTED_CERT=ccb4e2251a50d8d3d985cee39d8ed5679d65b465bf3b538c0a93a1965d0e35ae

# Waits for the tunnel and sends only the LLM server through it. The system removes the route
# when the VPN disconnects.
add_llm_route() {
    until ip -4 addr show dev "$INTERFACE" 2>/dev/null | grep -q inet; do
        sleep 1
    done
    if sudo -n ip route replace "$LLM_IP" dev "$INTERFACE"; then
        echo "Ready: $LLM_HOST goes through the VPN, everything else does not."
    else
        echo "Run in another terminal: sudo ip route replace $LLM_IP dev $INTERFACE" >&2
    fi
}

sudo -v
add_llm_route &
trap 'kill $! 2>/dev/null || true' EXIT

# No routes and no DNS from the VPN: by default it takes all the traffic of the computer.
sudo openfortivpn accesremot.urv.cat:443 --realm=ESTUDIANTS -u "$VPN_USER" \
    --no-routes --no-dns --pppd-use-peerdns=0 --trusted-cert "$TRUSTED_CERT"
