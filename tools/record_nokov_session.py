from __future__ import annotations
import argparse
from src.mocap.nokov_client import NokovClient
from src.mocap.recorder import MocapRecorder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=False)
    parser.add_argument("--sdk-path", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--duration", type=float, default=10.0)
    args = parser.parse_args()

    client = NokovClient(args.sdk_path)
    recorder = MocapRecorder(client, args.output, duration=args.duration)
    path = recorder.run()
    print(path)

if __name__ == "__main__":
    main()
