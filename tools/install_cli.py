#!/usr/bin/env python3
"""Install the eon command for this checkout on POSIX systems."""

import argparse
import os
from pathlib import Path
import shlex
import tempfile


def install(target: Path) -> None:
    compiler = Path(__file__).resolve().parents[1] / "selfhost/out/eonc2_rel"
    # Keep the absolute compiler path in argv[0] for stdlib discovery.
    launcher = (
        "#!/bin/sh\n"
        f"default_eonc={shlex.quote(str(compiler))}\n"
        'exec "${EONC:-$default_eonc}" "$@"\n'
    ).encode()

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent) as tmp:
        tmp.write(launcher)
        tmp.flush()
        os.fchmod(tmp.fileno(), 0o755)
        # Publish the complete launcher without replacing any existing entry.
        try:
            os.link(tmp.name, target)
        except FileExistsError:
            if (target.is_symlink() or not target.is_file()
                    or target.stat().st_size != len(launcher) or target.read_bytes() != launcher):
                raise SystemExit(f"Refusing to overwrite {target}")
            if not os.access(target, os.X_OK):
                raise SystemExit(f"{target} exists but is not executable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, default=Path.home() / ".local/bin",
                        help="Installation directory (default: ~/.local/bin)")
    target = parser.parse_args().bin_dir.expanduser() / "eon"
    try:
        install(target)
    except OSError as exc:
        parser.exit(1, f"Cannot install {target}: {exc}\n")
    print(f"Installed {target}")


if __name__ == "__main__":
    main()
