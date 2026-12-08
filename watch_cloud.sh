#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# watch_cloud.sh — run the star-formation simulation and watch it live.
#
#   ./watch_cloud.sh                 # run with the defaults below
#   ./watch_cloud.sh --n 200000 --tend 1.0     # any run_cloud.py flag overrides
#   ./watch_cloud.sh --no-window     # headless: writes runs/<name>/live.png
#   ./watch_cloud.sh --help
#
# The simulation runs in the background and the viewer re-renders the newest
# snapshot every REFRESH seconds into a live window.  Ctrl-C stops both.
# When the run finishes it assembles the full-resolution movie automatically.
# ---------------------------------------------------------------------------
set -uo pipefail

cd "$(dirname "$(readlink -f "$0")")"
PY=".venv/bin/python"
[ -x "$PY" ] || { echo "error: $PY not found (run from the repo root)"; exit 1; }

# ===== CONFIG — edit freely, or override on the command line ===============
NAME="${NAME:-live}"
N="${N:-500000}"           # particles
MASS="${MASS:-1000}"       # cloud mass [Msun]
RADIUS="${RADIUS:-1.8}"    # cloud radius [pc]  (Sigma = 100 Msun/pc^2)
MACH="${MACH:-6.4}"        # rms Mach number of the turbulence
TEND="${TEND:-2.0}"        # end time [Myr]  (t_ff = 1.27 Myr here)
RHO_SINK="${RHO_SINK:-1e4}" # sink density threshold [cm^-3]
RACC="${RACC:-3}"          # accretion radius / smoothing length
NSNAP="${NSNAP:-300}"      # snapshots to write (density of the movie)
NG="${NG:-176}"            # render grid for the live view (256 for the movie)
PANEL="${PANEL:-560}"      # live panel size [px]
REFRESH="${REFRESH:-1.5}"  # seconds between live renders
MOVIE=1                    # 0 = skip the final full-resolution encode
# ==========================================================================

WINDOW=1
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --no-window) WINDOW=0; shift ;;
    --no-movie)  MOVIE=0; shift ;;
    --help|-h)   sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)           EXTRA+=("$1"); shift ;;
  esac
done

OUT="runs/$NAME"
rm -rf "$OUT"; mkdir -p "$OUT"

RUN_ARGS=(--name "$NAME" --n "$N" --mass "$MASS" --radius "$RADIUS"
          --mach "$MACH" --tend "$TEND" --rho-sink "$RHO_SINK" --racc "$RACC"
          --nsnap "$NSNAP" --log-every 25 --levels 12 "${EXTRA[@]}")

echo "──────────────────────────────────────────────────────────────"
echo " output     ${OUT}"
echo " cloud      N=${N}  M=${MASS} Msun  R=${RADIUS} pc  Mach=${MACH}  t_end=${TEND} Myr"
echo " sinks      n_thr=${RHO_SINK} cm^-3   r_acc=${RACC} h"
if [ ${#EXTRA[@]} -gt 0 ]; then
  echo " overrides  ${EXTRA[*]}"
fi
echo "──────────────────────────────────────────────────────────────"

"$PY" -u run_cloud.py "${RUN_ARGS[@]}" > "$OUT/run.log" 2>&1 &
SIM=$!

VIEW_ARGS=(--run "$OUT" --ng "$NG" --panel "$PANEL" --refresh "$REFRESH"
            --exit-when-done)
[ "$WINDOW" -eq 0 ] && VIEW_ARGS+=(--headless)
"$PY" live_view.py "${VIEW_ARGS[@]}" > "$OUT/view.log" 2>&1 &
VIEW=$!

cleanup() {
  echo; echo "stopping…"
  kill "$SIM" "$VIEW" 2>/dev/null
  wait "$SIM" 2>/dev/null
  echo "checkpoint + snapshots kept in $OUT"
  exit 0
}
trap cleanup INT TERM

# show the actual initial conditions once the log has them
for _ in $(seq 1 40); do
  if grep -q "^       cs=" "$OUT/run.log" 2>/dev/null; then break; fi
  sleep 0.25
done
grep -E "^\[init\]|^       cs=" "$OUT/run.log" 2>/dev/null | sed 's/^/ /'
echo

# progress ticker (the viewer has the pretty part; this is the paper trail)
while kill -0 "$SIM" 2>/dev/null; do
  sleep 10
  line=$(grep -E '^t=' "$OUT/run.log" | tail -1)
  [ -n "$line" ] && echo "  $line" | cut -c1-110
done
wait "$SIM"; RC=$?

if [ $RC -ne 0 ]; then
  echo "simulation exited with $RC — last log lines:"
  tail -15 "$OUT/run.log"
  kill "$VIEW" 2>/dev/null
  exit $RC
fi

echo "run finished. rendering full-resolution frames…"
"$PY" -u make_frames.py "$OUT" --ng 224 | tail -3
if [ "$MOVIE" -eq 1 ]; then
  ffmpeg -y -framerate 24 -i "$OUT/frames/frame_%04d.png" \
         -c:v libx264 -pix_fmt yuv420p -crf 20 -vf "scale=1600:-2" \
         "$OUT/evolution.mp4" 2>/dev/null
  echo "movie: $OUT/evolution.mp4"
fi
kill "$VIEW" 2>/dev/null
echo "done."
