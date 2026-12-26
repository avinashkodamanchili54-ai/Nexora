#!/usr/bin/env bash
# Run on the new server (Ubuntu 24.04, 2 GB memory or more), from the unpacked folder:
#   sudo bash install.sh            uses a free name made from the public address, like 1-2-3-4.sslip.io
#   sudo bash install.sh my.name    uses your own name
# Safe to run again: that is also how to update. Ports 22, 80 and 443 must be open. Port 8100 must not be.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "Run it with sudo."; exit 1; }
here="$(cd "$(dirname "$0")" && pwd)"; app=/opt/krishi-phone
ip="$(curl -4 -fsS -m 10 https://checkip.amazonaws.com)"
host="${1:-${ip//./-}.sslip.io}"
[[ "$host" =~ ^[A-Za-z0-9.-]+$ ]] || { echo "That is not a server name: $host"; exit 1; }

if [ ! -f /swapfile ]; then   # room for the start, when the language model loads
  fallocate -l 2G /swapfile; chmod 600 /swapfile; mkswap /swapfile >/dev/null; swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
export DEBIAN_FRONTEND=noninteractive
apt-get update -q; apt-get install -yq python3-venv caddy unattended-upgrades

id krishi >/dev/null 2>&1 || useradd --system --home "$app" --shell /usr/sbin/nologin krishi
mkdir -p "$app"
if [ "$here" != "$app" ]; then
  systemctl stop krishi-phone 2>/dev/null || true
  rm -rf "$app/app"; cp -r "$here/." "$app/"
fi
[ -x "$app/.venv/bin/python" ] || python3 -m venv "$app/.venv"
"$app/.venv/bin/pip" install -q --no-cache-dir -r "$app/requirements.txt" --extra-index-url https://download.pytorch.org/whl/cpu
[ -f "$app/.env" ] || printf 'PHONE_TOOL_SECRET=%s\nALERT_CALLS=off\n' "$(openssl rand -hex 32)" > "$app/.env"
sed -i '/^PHONE_PUBLIC_URL=/d' "$app/.env"; echo "PHONE_PUBLIC_URL=https://$host" >> "$app/.env"
mkdir -p "$app/uploads" "$app/hf"
chown -R krishi:krishi "$app"; chmod 700 "$app"; chmod 600 "$app/.env"
sudo -u krishi HF_HOME="$app/hf" "$app/.venv/bin/python" -c "from sentence_transformers import SentenceTransformer as S; S('intfloat/multilingual-e5-small', device='cpu')"

# No web addresses in the logs: the Exotel address contains the secret.
cat > /etc/systemd/system/krishi-phone.service <<UNIT
[Unit]
Description=Krishi Sakhi phone server
After=network-online.target
Wants=network-online.target
[Service]
User=krishi
WorkingDirectory=$app
Environment=HF_HOME=$app/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
ExecStart=$app/.venv/bin/python -m uvicorn app.phone_main:app --host 127.0.0.1 --port 8100 --log-level warning --no-access-log
Restart=always
RestartSec=3
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=$app
[Install]
WantedBy=multi-user.target
UNIT
# Only Exotel's own path and the health check are reachable. Caddy gets and renews the https certificate.
cat > /etc/caddy/Caddyfile <<CADDY
$host {
	@open path /exotel/* /health
	handle @open {
		reverse_proxy 127.0.0.1:8100
	}
	handle {
		respond 404
	}
}
CADDY
systemctl daemon-reload; systemctl enable -q krishi-phone caddy; systemctl restart caddy
if grep -q '^SARVAM_API_KEY=.' "$app/.env"; then systemctl restart krishi-phone; bash "$app/check.sh"
else echo; echo "Installed at https://$host. Now type the keys: sudo bash $app/set_keys.sh"; fi
