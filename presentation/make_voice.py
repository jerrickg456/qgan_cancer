"""Synthesize the narration for each scene with Kokoro (kokoro-onnx).

Usage:  <kokoro-venv-python> make_voice.py <model_dir> [out_dir]
Writes <out_dir>/<scene>.wav and <out_dir>/durations.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

HERE = Path(__file__).resolve().parent
model_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "build" / "audio"
out_dir.mkdir(parents=True, exist_ok=True)

script = json.loads((HERE / "script.json").read_text(encoding="utf-8"))
kokoro = Kokoro(str(model_dir / "kokoro-v1.0.onnx"), str(model_dir / "voices-v1.0.bin"))

durations = {}
for scene in script["scenes"]:
    samples, rate = kokoro.create(scene["text"], voice=script["voice"], speed=script["speed"], lang="en-us")
    # 0.35 s lead-in and 0.6 s tail so scenes breathe between narration lines.
    audio = np.concatenate([np.zeros(int(0.35 * rate)), samples, np.zeros(int(0.6 * rate))]).astype(np.float32)
    sf.write(out_dir / f"{scene['id']}.wav", audio, rate)
    durations[scene["id"]] = round(len(audio) / rate, 3)
    print(f"{scene['id']}: {durations[scene['id']]:.1f}s", flush=True)

(out_dir / "durations.json").write_text(json.dumps(durations, indent=2), encoding="utf-8")
print(f"total {sum(durations.values()):.1f}s")
