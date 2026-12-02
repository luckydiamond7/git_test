#!/usr/bin/env bash
set -euo pipefail
cd /T2007001/lyp/Mymodel/D-FINE
exec bash D_FINE_N_UIE_Ours_Baseline_SAM_no_join/run.sh utdac2020 UTDAC2020 "$@"
