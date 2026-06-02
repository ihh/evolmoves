#!/usr/bin/env bash
# Kills the entire stat-suite process tree cleanly.
#
# Naively `pkill -KILL -f jest` only kills jest workers; the spawned
# tsx scripts (diag-db-report.ts, etc.) survive and consume CPU
# indefinitely.  This helper finds the jest parent PID, then
# `pkill -P` recursively kills all descendants.
#
# Usage:
#   bin/kill-stat-suite.sh

set -eu

jest_pids=$(pgrep -f "jest --testPathPattern=_stat_" || true)
if [ -z "$jest_pids" ]; then
    echo "No stat-suite jest parent found."
    exit 0
fi

for jest_pid in $jest_pids; do
    echo "Killing stat-suite tree rooted at PID $jest_pid..."
    # Recursively kill descendants first (-P matches by PPID), then the parent.
    # Repeat twice in case new grandchildren spawned mid-kill.
    pkill -KILL -P "$jest_pid" 2>/dev/null || true
    sleep 0.5
    pkill -KILL -P "$jest_pid" 2>/dev/null || true
    kill -KILL "$jest_pid" 2>/dev/null || true
done

# Sweep up any lingering tsx descendants from spawn() chains.
# The diag scripts watchParent() will catch themselves on the next
# event-loop yield, but for tight CPU loops we kill outright.
pkill -KILL -f "tsx.*ts/experiments/diag-db-report" 2>/dev/null || true
pkill -KILL -f "tsx.*ts/experiments/stat-alignsubtree-" 2>/dev/null || true

sleep 0.5
remaining=$(pgrep -f "jest|diag-db-report|stat-alignsubtree-" 2>/dev/null | wc -l | tr -d ' ')
echo "Done.  Remaining matching procs: $remaining"
