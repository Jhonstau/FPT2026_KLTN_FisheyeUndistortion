#!/usr/bin/env bash
# Every 5 min: push queued kernels whose account has a free GPU slot, then check all dataset-D kernels.
# Exits (one notification) when a push fails for a reason other than "no free slot", or when a kernel not
# listed in the arguments reaches a terminal state; COMPLETE ones are downloaded to models/kout/<slug>/ first.
# Usage: check_d_runs.sh [already-reported slugs ...]
export PYTHONUTF8=1
K="D:/Code Stuffs/FPT2026_KLTN/.venv/Scripts/kaggle.exe"
KOUT="D:/Code Stuffs/FPT2026_KLTN/FisheyeDistortion/models/kout"
UP="D:/Code Stuffs/FPT2026_KLTN/FisheyeDistortion/kaggle_upload"
DONE=" $* "
A2=D:/kltn_tmp/kaggle_acc2; A3=D:/kltn_tmp/kaggle_acc3
# ref|config dir|folder to push if the kernel does not exist yet ("-" = already pushed)
RUNS="elegantcatfish/fisheye-tinycnn-224-v3-d|$A2|-
elegantcatfish/fisheye-tinyvit-5m-v3-d|$A2|-
stayley/fisheye-polar-w1-v3d-seed1|$A3|-
stayley/fisheye-polar-w1-v3d-seed2|$A3|-
elegantcatfish/fisheye-tinyvit-5m-v3-d-seed1|$A2|kernel_tinyvit5m_v3D_seed1_acc2
elegantcatfish/fisheye-tinyvit-5m-v3-d-seed2|$A2|kernel_tinyvit5m_v3D_seed2_acc2
stayley/fisheye-tinycnn-224-v3-d-seed1|$A3|kernel_tinycnn224_v3D_seed1_acc3
stayley/fisheye-tinycnn-224-v3-d-seed2|$A3|kernel_tinycnn224_v3D_seed2_acc3"

status() { KAGGLE_CONFIG_DIR="$2" "$K" kernels status "$1" 2>&1 |
           grep -oE 'COMPLETE|ERROR|CANCEL[A-Z_]*|RUNNING|QUEUED|[0-9]{3} Client Error' | head -1; }

while true; do
  hit=0; summary=""
  while IFS='|' read -r ref cfg folder; do
    slug=${ref#*/}
    st=$(status "$ref" "$cfg")
    if [ "$folder" != "-" ] && [ "$st" = "404 Client Error" ]; then
      out=$(KAGGLE_CONFIG_DIR="$cfg" "$K" kernels push -p "$UP/$folder" 2>&1)
      case "$out" in
        *successfully*) echo "$(date '+%H:%M') pushed $slug"; st=PUSHED ;;
        *"session count"*) st=WAITING_SLOT ;;
        *) echo "$(date '+%H:%M') push $slug FAILED: $out"; hit=1; st=PUSH_FAILED ;;
      esac
    fi
    summary="$summary $slug=${st:-?}"
    case "$DONE" in *" $slug "*) continue ;; esac
    case "$st" in
      COMPLETE)
        mkdir -p "$KOUT/$slug"
        KAGGLE_CONFIG_DIR="$cfg" "$K" kernels output "$ref" -p "$KOUT/$slug" >/dev/null 2>&1 \
          && echo "$(date '+%H:%M') $slug COMPLETE, downloaded to models/kout/$slug" \
          || echo "$(date '+%H:%M') $slug COMPLETE, download FAILED"
        hit=1 ;;
      ERROR|CANCEL*)
        echo "$(date '+%H:%M') $slug $st"; hit=1 ;;
    esac
  done <<< "$RUNS"
  if [ $hit = 1 ]; then echo "status:$summary"; exit 0; fi
  sleep 300
done
