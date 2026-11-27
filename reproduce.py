"""Run the submitted agent against an unpacked official MP3 package, offline."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("split", choices=("validation", "test"))
parser.add_argument("destination", type=Path, help="Fresh output directory")
args = parser.parse_args()
source = Path(__file__).resolve().parent
official = Path(os.environ["MP3_PACKAGE"]).resolve()
adapter = Path(os.environ["MP3_ADAPTER_DIR"]).resolve()
base = Path(os.environ["MP3_BASE_MODEL"]).resolve()
def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected model file: {path.name}")
verify(base / "model.safetensors", "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b")
verify(adapter / "adapter_model.safetensors", "c3bc00afe37c73a41a4961e1ae03960389e96e2eafb6abc37a8649d4af5ff9ae")
dest = args.destination.resolve()
dest.mkdir(parents=True, exist_ok=False)
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
os.environ.update(PYTHONPATH=os.pathsep.join([str(source), str(official), os.environ.get("PYTHONPATH", "")]),
    CUDA_VISIBLE_DEVICES="", MP3_MODEL_DEVICE="cpu", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
    OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
    MP3_GENERATION_LOG=str(dest/"generations.jsonl"), REPAIR_LOG=str(dest/"repairs.jsonl"),
    MP3_BASE_MODEL=str(base), MP3_ADAPTER_DIR=str(adapter))
pred = dest / (args.split + ".json")
subprocess.run([sys.executable, "-m", "mp3_sql.predict", "--workers", "1", "--split", args.split,
    "--method", str(source/"submission.py"), "--output", str(pred)], check=True, cwd=official)
subprocess.run([sys.executable, "-m", "mp3_sql.score", "--workers", "4", "--split", args.split,
    "--predictions", str(pred), "--output", str(dest/(args.split+"-score.json"))], check=True, cwd=official)
