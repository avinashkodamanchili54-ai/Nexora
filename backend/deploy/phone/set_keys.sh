#!/usr/bin/env bash
# Run on the server: sudo bash /opt/krishi-phone/set_keys.sh
# Asks for each key. What you type stays hidden and is saved only on this server. Press Enter to keep the old value.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "Run it with sudo."; exit 1; }
env=/opt/krishi-phone/.env; umask 077
for name in SARVAM_API_KEY SUPABASE_DB_URL EXOTEL_ACCOUNT_SID EXOTEL_NUMBER EXOTEL_API_KEY EXOTEL_API_TOKEN; do
  IFS= read -rsp "$name: " value; echo
  [ -n "$value" ] || continue
  grep -v "^$name=" "$env" > "$env.new" || true
  printf "%s='%s'\n" "$name" "$value" >> "$env.new"; mv "$env.new" "$env"
done
chown krishi:krishi "$env"; chmod 600 "$env"
systemctl restart krishi-phone; bash /opt/krishi-phone/check.sh
