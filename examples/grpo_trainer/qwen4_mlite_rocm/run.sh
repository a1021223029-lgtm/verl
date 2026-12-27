#!/usr/bin/env bash
# From a Linux checkout, run the mounted verl sources with the two pinned backends.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
image=${IMAGE:-verl-qwen4:rocm}
steps=${STEPS:-2}
[[ $steps =~ ^[1-9][0-9]*$ ]] || { echo "STEPS must be a positive integer" >&2; exit 2; }

mode=${1:-}
if [[ $mode == --check ]]; then
    shift
    devices=(--network none)
    args=(--cfg job)
else
    devices=(--device=/dev/kfd --device=/dev/dri --shm-size=360g)
    args=()
fi

mkdir -p "${OUTPUT_ROOT:-/tmp}"
out=$(mktemp -d "$(realpath "${OUTPUT_ROOT:-/tmp}")/qwen4.XXXXXXXX")
echo "Output: $out"
docker image inspect "$image" --format '{{.Id}} {{json .Config.Labels}}' > "$out/image.txt"
mounts=(-v "$repo:/work/verl:ro" -v "$out:/out" -v "$out/cache:/root/.cache")
mkdir -p "$out/data" "$out/cache"

if [[ $mode != --check || -n ${MODEL:-} || -n ${DATA:-} ]]; then
    model=$(realpath "${MODEL:?Set MODEL to the Qwen4-35B-A3B checkpoint}")
    data=$(realpath "${DATA:?Set DATA to the directory with train.parquet and test.parquet}")
    # vLLM 0.34 recognizes Qwen4 under its experimental name. Only change a copy.
    docker run --rm -i --network none --user "$(id -u):$(id -g)" \
        -v "$model:/model:ro" -v "$data:/data:ro" -v "$out:/out" "$image" python - "$steps" <<'PY'
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

cfg = json.loads(Path("/model/config.json").read_text())
if cfg["model_type"] not in {"qwen4_moe", "qwen4_exp"}:
    raise ValueError("Expected a Qwen4 MoE checkpoint")
for section in (cfg, cfg.get("text_config", {}), cfg.get("vision_config", {})):
    if "model_type" in section:
        section["model_type"] = section["model_type"].replace("qwen4_moe", "qwen4_exp")
cfg["architectures"] = [name.replace("Qwen4Moe", "Qwen4Exp") for name in cfg["architectures"]]
Path("/out/config.json").write_text(json.dumps(cfg, indent=2))

# Keep two spare batches for prefetch. Strip legacy HF metadata on the copies only.
for split, rows in [("train", 8 * (int(sys.argv[1]) + 2)), ("test", 8)]:
    table = pq.read_table(f"/data/{split}.parquet").slice(0, rows)
    if len(table) < rows:
        raise ValueError(f"{split}.parquet needs at least {rows} rows")
    pq.write_table(table.replace_schema_metadata(None), f"/out/data/{split}.parquet")
PY
    mounts+=(-v "$model:/weights:ro" -v "$out/config.json:/weights/config.json:ro" -v "$out/data:/data:ro")
fi

docker run --rm "${devices[@]}" "${mounts[@]}" -e STEPS="$steps" -w /out "$image" \
    bash /work/verl/examples/grpo_trainer/qwen4_mlite_rocm/train.sh "${args[@]}" "$@" \
    2>&1 | tee "$out/main_ppo.log"
