#!/usr/bin/env bash
# Copy the project to a cloud GPU instance and (re)start both servers there, open to the
# internet through the provider's gateway (see "On a cloud GPU instance" in docs/deployment.md).
#
#   scripts/deploy_cloud.sh
#
# From scripts/local.env, which is not tracked (copy local.env.example); anything already
# set in the environment wins over the file:
#   CLOUD_HOST   SSH destination of the instance: an alias, or user@host
#   CLOUD_PORT   its SSH port (default 22)
#   CLOUD_DIR    the project folder there (default /root/autodl-tmp/darkroom)
#
# The first run also builds the Python environment there (scripts/setup_cloud.sh). The
# instance keeps its own scripts/local.env, which holds its access token.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f scripts/local.env ]; then
  while IFS='=' read -r key value; do
    case "$key" in ''|\#*) continue ;; esac
    value="${value%\"}"; value="${value#\"}"
    if [ -z "${!key:-}" ]; then export "$key=$value"; fi
  done < scripts/local.env
fi
if [ -z "${CLOUD_HOST:-}" ]; then
  echo "No cloud instance set. Put CLOUD_HOST (and CLOUD_PORT) in scripts/local.env" >&2
  exit 1
fi
dir="${CLOUD_DIR:-/root/autodl-tmp/darkroom}"
remote="ssh -o BatchMode=yes -p ${CLOUD_PORT:-22}"

$remote "$CLOUD_HOST" "mkdir -p $dir/logs"
rsync -az --delete -e "$remote" --exclude __pycache__ --exclude local.env \
  server viewer scripts "$CLOUD_HOST:$dir/"
$remote "$CLOUD_HOST" "bash -s" <<EOF
set -euo pipefail
cd $dir
[ -d venv ] || bash scripts/setup_cloud.sh
pkill -f "scripts/run_local.py" 2>/dev/null || true
pkill -f "scripts/dev_proxy.py" 2>/dev/null || true
pkill -f "server/live_server.py" 2>/dev/null || true
sleep 1
source venv/bin/activate
nohup setsid python scripts/run_local.py --public > logs/public.log 2>&1 < /dev/null &
for attempt in \$(seq 60); do
  if curl -s -o /dev/null -m 2 http://127.0.0.1:6006/; then break; fi
  sleep 2
done
tail -6 logs/public.log
code=\$(curl -s -o /dev/null -m 5 -w '%{http_code}' http://127.0.0.1:6006/api/status)
echo "Port 6006 answers \$code without a token (401 is right)."
echo "The access token is ACCESS_TOKEN in $dir/scripts/local.env on the instance."
EOF
