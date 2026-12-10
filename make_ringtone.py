#!/usr/bin/env python3
"""유튜브 영상(또는 오디오 파일)에서 클라이맥스 구간을 찾아 벨소리로 만듭니다.

필요한 것: Python 3, ffmpeg, numpy  (유튜브 링크를 쓸 때는 yt-dlp 도)
    pip install numpy yt-dlp

사용 예:
    # 클라이맥스 자동 탐지 (30초)
    python make_ringtone.py "https://youtu.be/pJJ4BhIThdE"

    # 시작 시점을 직접 지정 (예: 2분 41초부터 30초)
    python make_ringtone.py "https://youtu.be/pJJ4BhIThdE" --start 2:41

    # 이미 받아둔 오디오 파일로
    python make_ringtone.py song.mp3 --length 25

결과물:
    ringtone.m4r  (아이폰: GarageBand 또는 Finder/iTunes로 넣기, 최대 40초)
    ringtone.mp3  (안드로이드: 설정 > 소리 > 벨소리 에서 선택)
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

SR = 22050  # 분석용 샘플레이트


def parse_time(s):
    parts = [float(p) for p in s.split(":")]
    t = 0.0
    for p in parts:
        t = t * 60 + p
    return t


def fmt(t):
    t = round(t, 1)
    return f"{int(t // 60)}:{t - 60 * int(t // 60):04.1f}"


def download(url, workdir):
    if not shutil.which("yt-dlp"):
        sys.exit("yt-dlp 가 필요합니다:  pip install yt-dlp")
    out = os.path.join(workdir, "source.%(ext)s")
    subprocess.run(
        ["yt-dlp", "--no-playlist", "-f", "bestaudio/best", "-o", out, url],
        check=True,
    )
    for f in os.listdir(workdir):
        if f.startswith("source."):
            return os.path.join(workdir, f)
    sys.exit("다운로드 실패")


def load_mono(path):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR),
         "-f", "f32le", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)


def find_climax(y, length):
    """가장 크고 에너지 넘치는 구간을 찾고, 박자/소절 시작에 가깝게 맞춥니다."""
    hop = 512
    n = len(y) // hop
    frames = y[: n * hop].reshape(n, hop)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)

    # 온셋 강도(타격감) — 스펙트럼 변화량
    win = np.hanning(1024)
    pad = np.pad(y, (512, 512))
    spec = np.abs(np.fft.rfft(
        np.lib.stride_tricks.sliding_window_view(pad, 1024)[::hop][:n] * win,
        axis=1))
    flux = np.maximum(np.diff(np.log1p(spec), axis=0), 0).sum(axis=1)
    flux = np.concatenate([[0], flux])

    def norm(a):
        return (a - a.min()) / (a.max() - a.min() + 1e-12)

    score = 0.7 * norm(rms) + 0.3 * norm(flux)
    w = int(length * SR / hop)
    if w >= n:
        return 0.0
    csum = np.concatenate([[0], np.cumsum(score)])
    window_score = csum[w:] - csum[:-w]

    # 곡의 맨 앞/맨 뒤 10%는 제외 (인트로/아웃트로 방지)
    lo, hi = int(0.1 * n), max(int(0.9 * n) - w, int(0.1 * n) + 1)
    best = lo + int(np.argmax(window_score[lo:hi]))

    # 클라이맥스는 보통 "터지는 순간" 에서 시작 → 직전 4초 안에서
    # 에너지가 가장 크게 뛰어오르는 지점으로 시작점을 당김
    look = int(4 * SR / hop)
    a = max(1, best - look)
    seg = rms[a: best + look // 2]
    if len(seg) > 2:
        jump = np.diff(np.convolve(seg, np.ones(8) / 8, mode="same"))
        best = a + int(np.argmax(jump))
    return best * hop / SR


def export(src, start, length, out_base):
    fade_in, fade_out = 0.3, 2.0
    af = (f"afade=t=in:st=0:d={fade_in},"
          f"afade=t=out:st={length - fade_out}:d={fade_out},"
          "loudnorm=I=-12:TP=-1:LRA=11")
    common = ["ffmpeg", "-y", "-v", "error", "-ss", str(start), "-t",
              str(length), "-i", src, "-af", af, "-ac", "2", "-ar", "44100"]
    subprocess.run(common + ["-c:a", "aac", "-b:a", "256k", "-f", "ipod",
                             out_base + ".m4r"], check=True)
    subprocess.run(common + ["-c:a", "libmp3lame", "-b:a", "256k",
                             out_base + ".mp3"], check=True)


def main():
    ap = argparse.ArgumentParser(description="클라이맥스 벨소리 만들기")
    ap.add_argument("source", help="유튜브 링크 또는 오디오/영상 파일 경로")
    ap.add_argument("--start", help="시작 시점 (예: 2:41). 없으면 자동 탐지")
    ap.add_argument("--length", type=float, default=30,
                    help="길이(초), 기본 30 / 아이폰은 최대 40")
    ap.add_argument("-o", "--out", default="ringtone", help="출력 파일 이름")
    args = ap.parse_args()

    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg 가 필요합니다 (https://ffmpeg.org)")

    with tempfile.TemporaryDirectory() as tmp:
        if args.source.startswith(("http://", "https://")):
            src = download(args.source, tmp)
        else:
            src = args.source

        if args.start:
            start = parse_time(args.start)
            print(f"지정한 시작점: {fmt(start)}")
        else:
            y = load_mono(src)
            start = find_climax(y, args.length)
            print(f"자동 탐지한 클라이맥스: {fmt(start)} ~ "
                  f"{fmt(start + args.length)}  (곡 길이 {fmt(len(y) / SR)})")
            print("마음에 안 들면 --start 로 직접 지정하세요.")

        export(src, start, args.length, args.out)
    print(f"완료: {args.out}.m4r (아이폰), {args.out}.mp3 (안드로이드)")


if __name__ == "__main__":
    main()
