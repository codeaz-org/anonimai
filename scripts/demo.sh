#!/usr/bin/env bash
# AnonimAI demo: submit 5 sample documents to a running stack and poll results.
# Prereq: make up (API on localhost:8000). Uses the seeded dev operator key.
set -euo pipefail

API="${ANONIMAI_API:-http://localhost:8000}"
KEY="${ANONIMAI_KEY:-dev-operator-key}"
SAMPLES_DIR="$(cd "$(dirname "$0")/.." && pwd)/samples"

echo "== AnonimAI demo =="
echo "API: $API"

healthz=$(curl -sf "$API/healthz")
echo "healthz: $healthz"
echo

declare -a POLICIES=(legal legal medical hr legal)

for i in $(seq 1 5); do
  f=$(ls "$SAMPLES_DIR"/* | sed -n "${i}p")
  policy="${POLICIES[$((i-1))]}"
  name=$(basename "$f")
  echo "-- submitting $name (policy=$policy)"
  resp=$(curl -sf -X POST "$API/api/v1/jobs" \
    -H "X-API-Key: $KEY" \
    -F "file=@$f" -F "policy=$policy" -F "mode=irreversible")
  job_id=$(echo "$resp" | python3 -c "import sys,json;print(json.load(sys.stdin)['id'])")

  # Poll until terminal state
  for _ in $(seq 1 60); do
    status=$(curl -sf "$API/api/v1/jobs/$job_id" -H "X-API-Key: $KEY" \
      | python3 -c "import sys,json;print(json.load(sys.stdin)['status'])")
    case "$status" in
      done|review|failed) break ;;
    esac
    sleep 1
  done

  detail=$(curl -sf "$API/api/v1/jobs/$job_id" -H "X-API-Key: $KEY")
  echo "   status: $status"
  echo "$detail" | python3 -c "
import sys, json
d = json.load(sys.stdin)
print('   risk:', d.get('risk_score'), '% band:', d.get('risk_band'))
print('   entities:', d.get('entity_counts'))
"
done

echo
echo "== Token registry (namespace=default) =="
curl -sf "$API/api/v1/entities?namespace=default" -H "X-API-Key: $KEY" | python3 -m json.tool
echo
echo "Demo complete. Browse outputs under ./data/outbox/<job_id>/"