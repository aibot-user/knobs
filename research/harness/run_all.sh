#!/bin/sh
# Main runs. Finished calls are cached, so rerunning after a stop continues where it left off.
# usage: run_all.sh claude | local
cd "$(dirname "$0")"
if [ "$1" = local ]; then
  export CM_WORKERS=1
  python3 stale.py granite 0 10 h4-stale-granite; python3 drift.py granite 0 6 h2-drift-granite; python3 strategies.py granite 0 8 h1-strategies-granite
else
  ( python3 stale.py haiku,sonnet 0 25 h4-stale; python3 drift.py haiku,sonnet 0 8 h2-drift; python3 length.py haiku 0 5 h3-length-haiku 2000,16000,64000 ) &
  ( python3 strategies.py haiku 0 12 h1-strategies-haiku; python3 strategies.py sonnet 0 5 h1-strategies-sonnet ) &
  wait
fi
echo ALLDONE
