#!/usr/bin/env bash
set -euo pipefail
PORT=${PORT:-8080}
BASE="http://localhost:${PORT}"
PASS=0
FAIL=0
SERVER_PID=""

cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

cog serve -p "${PORT}" > /tmp/vibevoice-asr-cog-serve.log 2>&1 &
SERVER_PID=$!

echo "Waiting for cog serve on ${BASE}..."
for i in $(seq 1 1800); do
  status=$(curl -fsS "${BASE}/health-check" 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin).get("status",""))' 2>/dev/null || true)
  if [[ "${status}" == "READY" ]]; then
    break
  fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "cog serve exited early"
    tail -200 /tmp/vibevoice-asr-cog-serve.log || true
    exit 1
  fi
  sleep 2
done

schema_fields=$(curl -fsS "${BASE}/openapi.json" | python3 -c 'import json,sys; print(" ".join(json.load(sys.stdin)["components"]["schemas"]["Input"]["properties"].keys()))')
for field in audio prompt max_new_tokens tokenizer_chunk_size; do
  if [[ " ${schema_fields} " != *" ${field} "* ]]; then
    echo "FAIL schema missing ${field}: ${schema_fields}"
    exit 1
  fi
done

run_case() {
  local name="$1"
  local audio="$2"
  local prompt="$3"
  local expect="$4"
  local payload
  payload=$(python3 - <<PY
import json
print(json.dumps({"input": {"audio": "$audio", "prompt": "$prompt", "max_new_tokens": 512, "tokenizer_chunk_size": 64000}}))
PY
)
  echo "CASE ${name}"
  resp=$(curl -fsS -X POST "${BASE}/predictions" -H 'Content-Type: application/json' -d "$payload") || {
    echo "FAIL ${name}: request failed"
    FAIL=$((FAIL+1)); return
  }
  if RESP="$resp" python3 - "$expect" <<'PY'; then
import json, os, sys
expect=sys.argv[1].lower()
data=json.loads(os.environ['RESP'])
out=data.get('output') or {}
text=(out.get('transcription') or out.get('raw_output') or '').lower()
segments=out.get('segments') or []
assert text, 'empty transcription'
if expect:
    assert expect in text, f'missing expected substring {expect!r} in {text[:300]!r}'
print(json.dumps({'transcription': text[:180], 'segments': len(segments)}, ensure_ascii=False))
PY
    echo "PASS ${name}"
    PASS=$((PASS+1))
  else
    echo "FAIL ${name}: semantic check failed"
    echo "$resp" | python3 -m json.tool || echo "$resp"
    FAIL=$((FAIL+1))
  fi
}

run_case "german-context" "tests/vibevoice_tts_german.wav" "About VibeVoice" "vibevoice"

echo "PASS: ${PASS}    FAIL: ${FAIL}"
[[ "${FAIL}" == 0 ]]
