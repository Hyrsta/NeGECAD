"""Verify that a mesh latent cache is complete and write its manifest.

Run this after the cache build has finished. The check reads only ``index.json`` and the shard
files on disk:

* every shard file that the index refers to exists;
* every key points to a row inside its shard file;
* the index holds ``--expected-keys`` keys (if given).

The manifest is written only when all checks pass. The exit code is 1 otherwise.

Example:
    python scripts/finalize_latent_cache.py $DATA/latents/cad-recode-train --expected-keys 981865
"""

import argparse
import json
import sys

from negecad.tokenizer.latent_cache import finalize_latent_cache, verify_latent_cache


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("latent_cache_dir")
    parser.add_argument("--expected-keys", type=int, default=None, help="expected key count")
    parser.add_argument(
        "--no-row-check", action="store_true", help="check only that the shard files exist"
    )
    parser.add_argument("--dry-run", action="store_true", help="check, but write nothing")
    return parser.parse_args()


def main():
    args = parse_args()
    check = verify_latent_cache if args.dry_run else finalize_latent_cache
    ok, report = check(args.latent_cache_dir, args.expected_keys, check_rows=not args.no_row_check)
    print(json.dumps(report, indent=2, sort_keys=True))
    print("COMPLETE" if ok else "INCOMPLETE", file=sys.stdout if ok else sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
