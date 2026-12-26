#!/usr/bin/env bash
# Run on the Mac. Makes dist/phone-server.tgz: code and the farming guide, never .env, chats, scans or farmer files.
set -euo pipefail
export COPYFILE_DISABLE=1
cd "$(dirname "$0")/../.."
out=deploy/phone/dist; rm -rf "$out"; mkdir -p "$out/phone-server/local_data" "$out/phone-server/scripts"
rsync -a --exclude __pycache__ --exclude .DS_Store --exclude '*.db' app "$out/phone-server/"
cp scripts/exotel_urls.py "$out/phone-server/scripts/"
# A clean copy, so a database open on the Mac is never copied half written.
sqlite3 "file:local_data/knowledge.db?mode=ro" ".backup '$out/phone-server/local_data/knowledge.db'"
cp deploy/phone/{requirements.txt,install.sh,set_keys.sh,check.sh} "$out/phone-server/"
if find "$out/phone-server" -name '.env*' | grep -q .; then echo "A settings file got in. Stopping."; exit 1; fi
tar -czf "$out/phone-server.tgz" -C "$out" phone-server
rm -rf "$out/phone-server"
ls -lh "$out/phone-server.tgz"
