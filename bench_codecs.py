"""Encode/decode benchmark: CPU (libx264/libx265) vs GPU NVENC (H.264/HEVC/AV1) and NVDEC.

Re-encodes one camera stream of the dataset with each encoder, then measures
speed (frames/s), output size, and quality (SSIM vs. the source).

Usage: python3 bench_codecs.py /work/raw/.../file-000.mp4 /work/out/bench
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

ENCODERS = {
    "libx264 (CPU)": ["-c:v", "libx264", "-preset", "medium", "-crf", "23"],
    "libx265 (CPU)": ["-c:v", "libx265", "-preset", "medium", "-crf", "28", "-x265-params", "log-level=error"],
    "h264_nvenc (GPU)": ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "23", "-b:v", "0"],
    "hevc_nvenc (GPU)": ["-c:v", "hevc_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "28", "-b:v", "0"],
    "av1_nvenc (GPU)": ["-c:v", "av1_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "32", "-b:v", "0"],
}


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-800:])
    return time.time() - t, r.stderr


def frames(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
                        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True)
    return int(r.stdout.strip())


n = frames(src)
src_mb = src.stat().st_size / 1e6
results = []

# Decode: CPU vs NVDEC
for name, hw in [("decode CPU", []), ("decode NVDEC (GPU)", ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"])]:
    secs, _ = run(["ffmpeg", "-v", "error", *hw, "-i", str(src), "-f", "null", "-"])
    results.append({"job": name, "seconds": round(secs, 2), "fps": round(n / secs)})

# Encode
for name, args in ENCODERS.items():
    dst = out / (re.sub(r"\W+", "_", name).strip("_") + ".mp4")
    secs, _ = run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-an", *args, str(dst)])
    _, log = run(["ffmpeg", "-i", str(dst), "-i", str(src), "-lavfi", "ssim", "-f", "null", "-"])
    m = re.search(r"All:([0-9.]+)", log)
    results.append({
        "job": name, "seconds": round(secs, 2), "fps": round(n / secs),
        "size_mb": round(dst.stat().st_size / 1e6, 1),
        "vs_source": f"{dst.stat().st_size / 1e6 / src_mb:.0%}",
        "ssim": round(float(m.group(1)), 4) if m else None,
    })
    print(results[-1], flush=True)

summary = {"source": src.name, "frames": n, "source_mb": round(src_mb, 1), "results": results}
(out / "bench.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
