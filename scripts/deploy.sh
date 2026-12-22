#!/usr/bin/env bash
# Single-host deployment of a trusted release manifest. Run on the Linux VPS.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
umask 077
mkdir -p .deploy
exec 9>.deploy/deploy.lock
flock -n 9 || { echo "Another deployment is in progress" >&2; exit 1; }
[[ -f .env ]] || { echo "Create a private .env first" >&2; exit 1; }
[[ $# -eq 1 ]] || { echo "Usage: scripts/deploy.sh RELEASE_MANIFEST.json | --rollback" >&2; exit 1; }

if [[ "$1" == "--rollback" ]]; then
    source_manifest=.deploy/previous.json
else
    source_manifest="$1"
fi
[[ -f "$source_manifest" ]] || { echo "Release manifest not found" >&2; exit 1; }
candidate=$(mktemp .deploy/candidate.XXXXXX)
trap 'rm -f "$candidate"' EXIT
cp -- "$source_manifest" "$candidate"
python3 scripts/release_manifest.py read "$candidate" >/dev/null

compose=(docker compose --project-name rag-production --env-file .env)
apply_release() (
    # Subshell: an old release restores its original evaluated model configuration.
    local values
    values=$(python3 scripts/release_manifest.py read "$1") || return 1
    local fields
    mapfile -t fields <<< "$values"
    [[ ${#fields[@]} -eq 6 ]] || return 1
    export RAG_IMAGE="${fields[0]}" APP_REVISION="${fields[1]}" APP_MODE=live
    export TOP_K="${fields[2]}" MIN_SCORE="${fields[3]}"
    export OPENAI_MODEL="${fields[4]}" EMBEDDING_MODEL="${fields[5]}"
    "${compose[@]}" pull api || return 1
    "${compose[@]}" up --detach --no-build --wait --wait-timeout 180 || return 1
    "${compose[@]}" exec -T api python scripts/smoke.py --mode live --revision "$APP_REVISION" || return 1
)

if apply_release "$candidate"; then
    if [[ -f .deploy/current.json ]]; then
        cp .deploy/current.json .deploy/previous.tmp
        mv .deploy/previous.tmp .deploy/previous.json
    fi
    cp "$candidate" .deploy/current.tmp
    mv .deploy/current.tmp .deploy/current.json
    echo "Deployment healthy; current release recorded."
else
    echo "Deployment failed; attempting rollback." >&2
    if [[ -f .deploy/current.json ]]; then
        if apply_release .deploy/current.json; then
            echo "Previous healthy release restored." >&2
        else
            echo "ROLLBACK FAILED: operator intervention required." >&2
        fi
    else
        # First deployment has no known-good app; keep the Qdrant volume.
        "${compose[@]}" stop api || true
        echo "No previously approved deployment to restore." >&2
    fi
    exit 1
fi
