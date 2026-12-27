#!/bin/sh
# Pictures and tests of the clothes on Foreplay's people, with this folder's Savile. Run it in a Foreplay checkout:
#   SAVILE=../savile sh ../savile/tools/look.sh build        build the examples and tests (minutes)
#   ... look.sh shirt LABEL     Luca's fitted shirt three times; the solver varies, so judge three (about a minute)
#   ... look.sh people NAMES    game people front and back, e.g. Mateo,Leander,Selene (about a minute)
#   ... look.sh test            every clothes test
# Foreplay normally names one version of Savile in Cargo.toml; the patch below stands in for it while you work.
set -e
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}"
SAVILE=$(cd "${SAVILE:-../savile}" && pwd)
C="cargo --config patch.\"https://github.com/xirtus/savile\".savile.path=\"$SAVILE\""
B="$CARGO_TARGET_DIR/release/examples"
OUT="${OUT:-/tmp/clothes}"; mkdir -p "$OUT"
case "$1" in
build) $C build --release -p foreplay-persona --example dressed; $C build --release -p foreplay-showcase --example clothes_stills ;;
shirt) for k in 1 2 3; do "$B/dressed" "$OUT/$2$k.png" who=Luca wear=fitted_dress_shirt+fitted_dress_pants edge=0.018 fine=1 settle=6 frames=12 samples=1 size=300 at=1.18 tall=1.40 yaw=170 2>&1 | grep 'worn\|moved' & done; wait ;;
people) rm -f "$HOME"/.cache/foreplay/clothes-*   # old cuts are kept there
  for w in $(echo "$2" | tr , ' '); do "$B/clothes_stills" "$OUT/x$w.ppm" stand "$w" 0 15 60 >/dev/null & done; wait
  "$B/clothes_stills" "$OUT/front.ppm" stand "$2" 0.3 15 2000; "$B/clothes_stills" "$OUT/back.ppm" stand "$2" 0.3 195 2000 ;;
test) $C test --release -p foreplay-people --lib -- attire choices closet fitted hanger ready tailored wardrobe; $C test --release -p foreplay-showcase --lib -- play::cloth wardrobe ;;
esac
