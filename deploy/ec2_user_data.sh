#!/bin/bash
# EC2 user data for the Ad Targeting app (Amazon Linux 2023 or Ubuntu 22.04/24.04).
# Paste into "Advanced details -> User data" when launching the instance, or run
# it as root on an existing instance:  sudo bash deploy/ec2_user_data.sh
#
# Installs Python + git, clones the repo to /opt/ad-targeting, installs only the
# app's light requirements and runs Streamlit as a systemd service on port 8501.
# Secrets (OpenSearch/Neptune) go in /opt/ad-targeting/.env, never in this file.
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/apeksha0463/Ad-Targeting.git}"
BRANCH="${BRANCH:-main}"
APP_DIR="${APP_DIR:-/opt/ad-targeting}"
APP_USER="${APP_USER:-adapp}"
PORT="${PORT:-8501}"

if command -v dnf >/dev/null; then
  dnf install -y python3.11 python3.11-pip git
  PY=python3.11
else
  apt-get update -y
  DEBIAN_FRONTEND=noninteractive apt-get install -y python3 python3-venv python3-pip git curl
  PY=python3
fi

# Day 10 hardening: 2 GB swap so a 4 GB t3.medium is not OOM-killed
if [ ! -f /swapfile ] && [ "${SKIP_SWAP:-0}" != "1" ]; then
  (fallocate -l 2G /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=2048) \
    && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile \
    && echo "/swapfile none swap sw 0 0" >> /etc/fstab || echo "swap not enabled (continuing)"
fi

id -u "$APP_USER" >/dev/null 2>&1 || useradd --system --create-home "$APP_USER"

if [ -d "$APP_DIR/.git" ]; then
  git -C "$APP_DIR" fetch --depth 1 origin "$BRANCH"
  git -C "$APP_DIR" reset --hard "origin/$BRANCH"
else
  git clone --depth 1 --branch "$BRANCH" "$REPO_URL" "$APP_DIR"
fi

$PY -m venv "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/pip" install --upgrade pip
"$APP_DIR/.venv/bin/pip" install -r "$APP_DIR/app/requirements.txt"
mkdir -p "$APP_DIR/logs"
[ -f "$APP_DIR/.env" ] || cp "$APP_DIR/.env.example" "$APP_DIR/.env"
chown -R "$APP_USER":"$APP_USER" "$APP_DIR"

sed -e "s#__APP_DIR__#$APP_DIR#g" -e "s#__APP_USER__#$APP_USER#g" -e "s#__PORT__#$PORT#g" \
  "$APP_DIR/deploy/ad-targeting.service" > /etc/systemd/system/ad-targeting.service
systemctl daemon-reload
systemctl enable --now ad-targeting
for _ in $(seq 1 30); do
  if curl -fsS "http://localhost:$PORT/_stcore/health" >/dev/null 2>&1; then
    echo "app healthy on port $PORT"; exit 0
  fi
  sleep 2
done
echo "app did not become healthy: check journalctl -u ad-targeting" >&2
exit 1
