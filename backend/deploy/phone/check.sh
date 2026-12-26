#!/usr/bin/env bash
# Run on the server: sudo bash /opt/krishi-phone/check.sh
url="$(sed -n 's/^PHONE_PUBLIC_URL=//p' /opt/krishi-phone/.env)"
echo "Waiting for the farming guide to load..."
for _ in $(seq 60); do curl -fsS -m 5 http://127.0.0.1:8100/health 2>/dev/null | grep -q '"guide_ready":true' && break; sleep 2; done
echo "Inside:  $(curl -sS -m 5 http://127.0.0.1:8100/health 2>&1)"
echo "Outside: $(curl -sS -m 15 "$url/health" 2>&1)"
free -h | head -2
echo "The private address for Exotel: sudo -u krishi /opt/krishi-phone/.venv/bin/python /opt/krishi-phone/scripts/exotel_urls.py $url"
