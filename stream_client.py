"""
Real-time text-stream client (bonus) - owner: Hamza

Reads a stream of headlines / articles (one per line) from a file or from the keyboard (stdin)
and prints the prediction of the FastAPI backend instantly for each line.

Examples (API must be running: uvicorn api.app:app --port 8000):
    python realtime/stream_client.py                         # type lines, press Enter
    python realtime/stream_client.py --file realtime/sample_stream.txt --delay 1
    python realtime/stream_client.py --model electra_small
"""
import argparse
import sys
import time

import requests

GREEN, RED, GREY, RESET = "\033[92m", "\033[91m", "\033[90m", "\033[0m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None, help="model key (default = best model of the API)")
    ap.add_argument("--file", default=None, help="text file with one article/headline per line")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds between lines when reading a file")
    args = ap.parse_args()

    try:
        health = requests.get(f"{args.api}/health", timeout=3).json()
        print(f"{GREY}Connected - models: {health['models_loaded']} | default: {health['default_model']}{RESET}")
    except Exception:
        sys.exit(f"API not reachable at {args.api}. Start it with: uvicorn api.app:app --port 8000")

    stream = open(args.file, encoding="utf-8") if args.file else sys.stdin
    if not args.file:
        print("Type a headline / article and press Enter (Ctrl+C to quit):")
    try:
        for line in stream:
            text = line.strip()
            if len(text.split()) < 5:
                continue
            t0 = time.perf_counter()
            r = requests.post(f"{args.api}/predict", json={"text": text, "model": args.model}, timeout=30)
            rtt = (time.perf_counter() - t0) * 1000
            if r.status_code != 200:
                print(f"{GREY}error {r.status_code}: {r.json().get('detail')}{RESET}")
                continue
            res = r.json()
            color = RED if res["label"] == "FAKE" else GREEN
            print(f"{color}{res['label']:4s} {res['confidence'] * 100:5.1f}%{RESET} "
                  f"{GREY}[{res['model']}, {rtt:.0f} ms]{RESET}  {text[:90]}")
            if args.file and args.delay:
                time.sleep(args.delay)
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
