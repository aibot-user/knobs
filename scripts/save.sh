#!/bin/sh
# Test, commit and push one lab. Usage: scripts/save.sh <labId> "message" [extra files]
set -e
cd "$(dirname "$0")/.."
id=$1; msg=$2; shift 2
node --test "test/$id.test.js" >/dev/null || { echo "unit tests fail"; exit 1; }
node test/browser.mjs "$id"
until mkdir .git/save.lock 2>/dev/null; do sleep 0.5; done
trap 'rmdir .git/save.lock' EXIT
git add "src/labs/$id.js" "test/$id.test.js" "$@"
git commit -q -m "$msg" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>" -- "src/labs/$id.js" "test/$id.test.js" "$@"
git push -q origin HEAD:main
git log --oneline -1
