# One-time install on vp07: web-falcor @ e969701 + Playwright Chromium only (no torch: references come from mallsoft).
# Aborts as soon as / reaches 85%. Expects env_npr.sh, s100/, plugins_npr/, driver/ already in /var/tmp/wangxu-v2r-npr/.
set -e
cd /var/tmp/wangxu-v2r-npr && source ./env_npr.sh
chk() { local u; u=$(df --output=pcent / | tail -1 | tr -dc 0-9); echo "[df] after $1: ${u}% ($(df -h --output=avail / | tail -1)) staging $(du -sh /var/tmp/wangxu-v2r-npr | cut -f1)"; [ "$u" -lt 85 ] || { echo "STOP: / at ${u}%"; exit 3; }; }
chk start
[ -d web-falcor ] || git clone -q https://github.com/windingwind/web-falcor.git
cd web-falcor && git checkout -q e969701 && git log --oneline -1
chk clone
npm install --no-audit --no-fund 2>&1 | tail -3
rm -rf "$npm_config_cache"; mkdir -p "$npm_config_cache"
chk npm-install
npx playwright install chromium 2>&1 | tail -2
chk playwright
npm run setup:web 2>&1 | tail -3
rm -rf "$npm_config_cache"; mkdir -p "$npm_config_cache"
chk setup-web
mkdir -p v2r && cp ../driver/driver.mjs ../driver/app.ts ../driver/index.html ../driver/client.py v2r/
