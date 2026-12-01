"""CLI to validate a 500-hour Japanese->Hindi/Hinglish anime dubbing dataset manifest."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys

from dubme_carbon.data.schema import validate_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate CARBON-1 500h Dubbing Dataset Manifest")
    parser.add_argument("manifest", type=str, help="Path to JSONL manifest file")
    parser.add_argument("--root", type=str, default=None, help="Optional dataset root directory")
    args = parser.parse_args()

    report = validate_manifest(args.manifest, dataset_root=args.root)
    print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
    if report.errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
