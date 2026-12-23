#!/usr/bin/env bash
# Évaluation 2026 complète (GPU NVIDIA) : Point Transformer V3 sans pré-entraînement (graine 0), puis
# deux graines de plus pour PTv3 + Utonia et pour PointNet++, sur les deux découpages.
# 10 entraînements à la suite, 9 à 10 h de L40S d'après les durées du README.
#
#   DATA=data/npm3d/training_10_classes RUNS=runs bash scripts/run_seeds.sh
#
# Relançable : un rapport déjà écrit n'est pas refait, un entraînement PTv3 interrompu reprend à son
# dernier point de sauvegarde. SMOKE=1 fait tourner toute la chaîne en 20 étapes, dans des dossiers
# séparés (les rapports obtenus ne valent rien). MODELS="pointnet2" limite la liste des modèles.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA=${DATA:-data/npm3d/training_10_classes}
RUNS=${RUNS:-runs}
REPORTS=${REPORTS:-reports/2026}
PYTHON=${PYTHON:-python}
DEVICE=${DEVICE:-cuda} # PointNet++ seulement ; PTv3 demande un GPU
MODELS=${MODELS:-scratch utonia pointnet2}
STEPS=8000
if [[ ${SMOKE:-0} == 1 ]]; then
    STEPS=${SMOKE_STEPS:-20}
    RUNS=$RUNS/smoke
    REPORTS=$RUNS/reports
fi
mkdir -p "$RUNS" "$REPORTS"

run() { # modèle, graine, rue de test, rues d'entraînement...
    local model=$1 seed=$2 street=$3
    shift 3
    local name=${model}_test-$street
    [[ $seed == 0 ]] || name=${name}_seed$seed
    local out=$RUNS/$name report=$REPORTS/$name.json raw=$RUNS/$name/eval_$street.json
    if [[ -s $report ]]; then
        echo "== $name : rapport déjà présent"
        return
    fi
    echo "== $name ($(date '+%F %T'))"
    if [[ $model == pointnet2 ]]; then
        "$PYTHON" -m segmentation3d.baseline_pointnet2 train --data "$DATA" --train "$@" --out "$out" \
            --seed "$seed" --steps "$STEPS" --device "$DEVICE"
        "$PYTHON" -m segmentation3d.baseline_pointnet2 evaluate "$DATA/$street.ply" --checkpoint "$out/last.pth" --report "$raw"
    else
        local extra=()
        [[ $model != scratch ]] || extra+=(--scratch)
        [[ ! -s $out/last.pth ]] || extra+=(--resume "$out/last.pth")
        "$PYTHON" -m segmentation3d.finetune --data "$DATA" --train "$@" --out "$out" \
            --seed "$seed" --steps "$STEPS" "${extra[@]}"
        "$PYTHON" -m segmentation3d.evaluate_npm3d "$DATA/$street.ply" --checkpoint "$out/last.pth" --report "$raw"
    fi
    # le rapport publié ne garde pas le chemin local du checkpoint
    "$PYTHON" - "$raw" "$report" "runs/$name/last.pth" <<'EOF'
import json, sys
from pathlib import Path

raw, out, checkpoint = sys.argv[1:]
report = json.loads(Path(raw).read_text(encoding="utf-8")) | {"checkpoint": checkpoint}
Path(out).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
EOF
}

for model in $MODELS; do
    if [[ $model == scratch ]]; then seeds="0"; else seeds="1 2"; fi
    for seed in $seeds; do
        run "$model" "$seed" Lille2 Lille1_1 Lille1_2 Paris
        run "$model" "$seed" Paris Lille1_1 Lille1_2 Lille2
    done
done

"$PYTHON" scripts/report_tables.py --reports "$REPORTS"
