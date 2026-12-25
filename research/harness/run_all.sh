#!/bin/sh
# Main runs. Finished calls are cached, so rerunning after a stop continues where it left off.
cd "$(dirname "$0")"
( python3 stale.py haiku,sonnet 0 25 h4-stale; python3 drift.py haiku,sonnet 0 12 h2-drift; python3 length.py haiku 0 10 h3-length-haiku 2000,16000,64000 ) &
( python3 strategies.py haiku 0 20 h1-strategies-haiku; python3 strategies.py sonnet 0 10 h1-strategies-sonnet; python3 length.py sonnet 0 2 h3-length-sonnet 2000,16000,64000 ) &
wait; echo ALLDONE
