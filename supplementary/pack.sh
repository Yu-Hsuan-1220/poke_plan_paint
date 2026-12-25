#!/bin/bash
# Pack the supplementary zip (< 50 MB): README, CREDITS, the PDF, the 22 comparison videos and an offline copy of
# the project page. Run the generators first (they need the renders and userstudy/data/manifest.json):
#   python supplementary/make_videos.py && python supplementary/make_figs.py && python supplementary/make_credits.py
# then:  bash supplementary/pack.sh        (PAGE=<checkout of the poke-plan-paint page repo>, default project_page/)
set -e
cd "$(dirname "$0")"
PAGE=${PAGE:-../project_page}
TECTONIC=${TECTONIC:-tectonic}
(cd tex && "$TECTONIC" supp.tex 2>&1 | grep -iE "error|overfull" || true)
rm -rf build/project_page && mkdir -p build/project_page
cp -r "$PAGE"/index.html "$PAGE"/app.js "$PAGE"/data.js "$PAGE"/style.css "$PAGE"/assets build/project_page/
sed -i -E 's/\.(css|js)\?v=[0-9]+"/.\1"/g' build/project_page/index.html   # no cache-busting query: works from file://
N=poke_plan_paint_supplementary
rm -rf stage && mkdir -p stage/$N/videos
cp zip_README.md stage/$N/README.md
cp build/CREDITS.md stage/$N/
cp tex/supp.pdf stage/$N/supplementary.pdf
cp build/videos/*.mp4 stage/$N/videos/
cp -r build/project_page stage/$N/
rm -f $N.zip && (cd stage && zip -qr -X ../$N.zip $N)
rm -rf stage
unzip -tq $N.zip
du -h $N.zip
