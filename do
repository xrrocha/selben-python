#!/bin/sh
script="$1"; shift
logfile="$(basename "$script" .py).log"
sh -c "time python \"$script\" $*" 2>&1 | tee "$logfile"
