"""Combine recorded scenes and Kokoro narration into presentation/QDiff-GAN_walkthrough.mp4."""

import json
import subprocess
from pathlib import Path

import imageio_ffmpeg

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def run(args):
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *args], check=True)


def main():
    script = json.loads((HERE / "script.json").read_text(encoding="utf-8"))
    durations = json.loads((BUILD / "audio" / "durations.json").read_text(encoding="utf-8"))
    offsets = json.loads((BUILD / "video" / "offsets.json").read_text(encoding="utf-8"))
    parts = BUILD / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    listing = []
    for scene in script["scenes"]:
        sid = scene["id"]
        d = durations[sid]
        fade_out = max(0.0, d - 0.35)
        out = parts / f"{sid}.mp4"
        run([
            "-ss", str(offsets[sid]), "-t", str(d), "-i", str(BUILD / "video" / f"{sid}.webm"),
            "-i", str(BUILD / "audio" / f"{sid}.wav"),
            "-filter_complex",
            f"[0:v]fps=30,scale=1920:1080:flags=lanczos,format=yuv420p,tpad=stop_mode=clone:stop_duration=2,trim=duration={d},"
            f"fade=t=in:st=0:d=0.35,fade=t=out:st={fade_out}:d=0.35[v];"
            f"[1:a]aresample=48000,apad=whole_dur={d},atrim=duration={d}[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-r", "30",
            "-c:a", "aac", "-b:a", "192k", "-ac", "2", str(out),
        ])
        listing.append(f"file '{out.as_posix()}'")
        print(f"part {sid}: {d:.1f}s", flush=True)
    concat = parts / "list.txt"
    concat.write_text("\n".join(listing) + "\n", encoding="utf-8")
    final = HERE / "QDiff-GAN_walkthrough.mp4"
    run(["-f", "concat", "-safe", "0", "-i", str(concat), "-c", "copy", "-movflags", "+faststart", str(final)])
    print(f"wrote {final} ({sum(durations.values()):.1f}s)")


if __name__ == "__main__":
    main()
