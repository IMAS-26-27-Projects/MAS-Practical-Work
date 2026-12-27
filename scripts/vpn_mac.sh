#!/bin/bash
# Connect a Mac to the URV student VPN (needed to reach the department LLM, ia.deim.urv.cat:4000).
# Only that server and the URV DNS use the VPN, so the rest of your internet keeps working.
#
# Usage:  ./scripts/vpn_mac.sh      (asks for your Mac password, then your URV password)
#         Keep the terminal open; Ctrl+C disconnects and undoes every change.
# Needs:  brew install openfortivpn
#         VPN_USER=<your URV user, XXXXXXXX-Y> in .env (gitignored; never commit it)
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

LLM_HOST=ia.deim.urv.cat
RESOLVER="/etc/resolver/$LLM_HOST"
# sha256 of the accesremot.urv.cat certificate (valid until 2027-05-14), same as in vpn.sh.
TRUSTED_CERT=ccb4e2251a50d8d3d985cee39d8ed5679d65b465bf3b538c0a93a1965d0e35ae

VPN_USER="${VPN_USER:-$(grep -E '^VPN_USER=' .env 2>/dev/null | cut -d= -f2- | tr -d '"')}"
if [[ -z "$VPN_USER" ]]; then
    echo "Set VPN_USER=<your URV user> in .env" >&2
    exit 1
fi
OPENFORTIVPN="$(command -v openfortivpn || true)"
if [[ -z "$OPENFORTIVPN" ]]; then
    echo "openfortivpn is missing: brew install openfortivpn" >&2
    exit 1
fi

# The tunnel, the routes and the DNS entry need root during the whole session.
if [[ $EUID -ne 0 ]]; then
    exec sudo VPN_USER="$VPN_USER" PATH="$PATH" /bin/bash "$PWD/scripts/vpn_mac.sh"
fi

if ifconfig ppp0 &>/dev/null; then
    echo "ppp0 already exists: is a VPN already connected? Close it first." >&2
    exit 1
fi

LOG="$(mktemp -t urv-vpn)"

# The name of the LLM server only exists in the URV DNS, whose addresses arrive with the tunnel.
set_up_llm() {
    until grep -q "Tunnel is up and running" "$LOG"; do sleep 1; done
    local servers ip="" dns
    servers="$(sed -n 's/.*ns \[\([^]]*\)\].*/\1/p' "$LOG" | tail -1 | tr ',' ' ')"
    for dns in $servers; do
        [[ "$dns" == "0.0.0.0" ]] && continue
        route -q -n add -host "$dns" -interface ppp0 >/dev/null
        ip="$(dig +short +time=3 +tries=2 "$LLM_HOST" A "@$dns" | grep -E '^[0-9.]+$' | head -1)"
        [[ -n "$ip" ]] && break
    done
    if [[ -z "$ip" ]]; then
        echo "Connected, but the URV DNS ($servers) does not know $LLM_HOST." >&2
        return
    fi
    route -q -n add -host "$ip" -interface ppp0 >/dev/null
    mkdir -p /etc/resolver
    echo "nameserver $dns" >"$RESOLVER"
    if nc -z -G 5 "$ip" 4000 &>/dev/null; then
        echo "Ready: $LLM_HOST ($ip) goes through the VPN, everything else does not."
    else
        echo "Connected, but $LLM_HOST ($ip) does not answer on port 4000." >&2
    fi
}

clean_up() {
    kill "$SETUP_PID" 2>/dev/null
    rm -f "$RESOLVER" "$LOG" # the routes disappear with ppp0
}

set_up_llm &
SETUP_PID=$!
trap clean_up EXIT
trap : INT TERM # Ctrl+C stops openfortivpn; this script then cleans up

"$OPENFORTIVPN" accesremot.urv.cat:443 --realm=ESTUDIANTS -u "$VPN_USER" \
    --no-routes --no-dns --pppd-use-peerdns=0 --trusted-cert "$TRUSTED_CERT" | tee -i "$LOG"
