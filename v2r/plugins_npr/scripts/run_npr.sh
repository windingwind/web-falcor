# Run parity batches, one driver (= one browser page) per batch so slang-wasm's heap is fresh every <= 7 passes.
# Usage: bash run_npr.sh B1 B2 ...  (refs/<B>/ must be present). Driver PIDs -> pids.txt; stopped by exact PID only.
cd /var/tmp/wangxu-v2r-npr && source ./env_npr.sh
mkdir -p out logs
for B in "$@"; do
  (cd web-falcor && exec node v2r/driver.mjs --api-port 8765 > ../logs/driver_$B.log 2>&1) &
  DP=$!; echo "$B driver $DP $(date -Is)" >> pids.txt
  for i in $(seq 1 150); do grep -q "V2R driver ready" logs/driver_$B.log && break; kill -0 $DP 2>/dev/null || break; sleep 2; done
  V2R_DRIVER=web-falcor/v2r python3 -I -B plugins_npr/parity_npr.py gpu plugins_npr s100 refs out $B > logs/parity_$B.log 2>&1
  echo "$B parity exit $? $(date -Is)" >> pids.txt
  kill $DP 2>/dev/null; wait $DP 2>/dev/null
done
echo ALLDONE >> pids.txt
