"""Check and publish the Gemmstone workspace to crates.io.

    python3 scripts/publish.py                    # check and dry-run
    python3 scripts/publish.py --publish          # upload using Cargo's credentials
    python3 scripts/publish.py --resume           # preview the remaining crates
    python3 scripts/publish.py --resume --publish # finish the same release

Use --resume only for an interrupted release from the same source revision.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]


def published(name, version):
    """Check the exact version in the crates.io sparse index, including yanks."""
    # All Gemmstone crate names use the layout for names of four or more letters.
    url = f"https://index.crates.io/{name[:2]}/{name[2:4]}/{name}"
    request = Request(url, headers={
        "User-Agent": "gemmstone-release (https://github.com/witchcraft-eda/gemmstone)"
    })

    try:
        with urlopen(request, timeout=30) as response:
            for line in response:
                entry = json.loads(line)
                if entry["vers"] == version:
                    if entry["yanked"]:
                        raise RuntimeError(f"{name} {version} was yanked. Choose a new version.")
                    return True
    except HTTPError as error:
        if error.code != 404:
            raise

    return False


def cargo(*args, **kwargs):
    print("+ cargo", *args, flush=True)
    subprocess.run(["cargo", *args], cwd=ROOT, check=True, **kwargs)


def check_workspace():
    cargo("fmt", "--all", "--check")
    cargo("clippy", "--workspace", "--all-targets", "--all-features", "--", "-D", "warnings")
    cargo("test", "--workspace")
    cargo("test", "--workspace", "--all-features")
    cargo("test", "--examples")

    env = os.environ.copy()
    env["RUSTDOCFLAGS"] = env.get("RUSTDOCFLAGS", "") + " -D warnings -D missing-docs"
    cargo("doc", "--no-deps", "--workspace", "--all-features", env=env)


def release(*, publish, resume):
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=ROOT
    ))
    args = ["publish", "--workspace", "--registry", "crates-io", "--all-features"]
    if not publish:
        args.extend(["--dry-run", "--allow-dirty"])

    pending = []
    for package in metadata["packages"]:
        if package["publish"] == []:
            continue

        name, version = package["name"], package["version"]
        if resume and published(name, version):
            print(f"Skipping {name} {version} (already published)", flush=True)
            args.extend(["--exclude", name])
        else:
            pending.append(f"{name} {version}")

    if not pending:
        print("No packages left to publish.")
        return

    mode = "Publish" if publish else "Dry run"
    print(f"{mode} on crates.io", *pending, sep="\n  ", flush=True)
    check_workspace()

    # Cargo orders workspace packages and waits for dependencies to be indexed.
    try:
        cargo(*args)
    except (subprocess.CalledProcessError, KeyboardInterrupt):
        if publish:
            print(
                "If any crates were uploaded, run python3 scripts/publish.py --resume "
                "to preview the remaining crates before retrying with --resume --publish.",
                file=sys.stderr,
            )
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true", help="upload to crates.io")
    mode.add_argument("--dry-run", action="store_true", help="verify without uploading (default)")
    parser.add_argument("--resume", action="store_true", help="skip versions already on crates.io")
    args = parser.parse_args(argv)

    try:
        release(publish=args.publish, resume=args.resume)
    except subprocess.CalledProcessError as error:
        return error.returncode
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"Release stopped. {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
