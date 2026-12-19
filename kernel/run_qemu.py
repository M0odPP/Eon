#!/usr/bin/env python3
"""Build EonOS-Micro (`kernel/`) and boot it in QEMU with two processors.

Checks that
  1. `kernel/src` contains no unsafe code (`--audit-tcb`),
  2. no segment of the kernel is both writable and executable,
  3. the kernel reports on the serial port that all of its own checks passed,
  4. it leaves QEMU with exit code 33 (`isa-debug-exit`).
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_qemu() -> str:
    qemu = shutil.which("qemu-system-x86_64")
    if qemu is None:
        raise RuntimeError("qemu-system-x86_64 not found")
    return qemu


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eonc", default=str(ROOT / "selfhost/out/eonc2_rel"))
    ap.add_argument("--out", default=str(ROOT / "kernel/out/eonos.elf"))
    ap.add_argument("--timeout", type=float, default=20.0)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    build_cmd = [
        args.eonc,
        "build",
        "--freestanding",
        "--release",
        "--target-cpu=baseline",
        "--audit-tcb",
        "kernel/src",
        "kernel/arch/x86_64",
        "-o",
        str(out_path),
    ]
    print(f"[kernel] building: {' '.join(build_cmd)}")
    b = subprocess.run(build_cmd, cwd=ROOT, capture_output=True, text=True)
    sys.stdout.write(b.stdout)
    sys.stderr.write(b.stderr)
    if b.returncode != 0:
        print(f"[kernel] build failed (rc={b.returncode})", file=sys.stderr)
        return 1

    # The audit must not list a file of kernel/src
    combined_build = b.stdout + "\n" + b.stderr
    for line in combined_build.splitlines():
        if "kernel/src/" in line and ("@hal" in line or "raw" in line):
            print(f"[kernel] unsafe code in kernel/src: {line}", file=sys.stderr)
            return 1

    # No segment may be both writable and executable
    re_out = subprocess.check_output(["readelf", "-l", "-W", str(out_path)], text=True)
    load_flags = []
    for line in re_out.splitlines():
        s = line.strip()
        if s.startswith("LOAD "):
            parts = s.split()
            # readelf -l -W: Type Offset VirtAddr PhysAddr FileSiz MemSiz Flg Align
            # Note Flg can contain spaces like "R E"
            flg = " ".join(parts[6:-1])
            load_flags.append(flg)
            if "W" in flg and "E" in flg:
                print(f"[kernel] segment is writable and executable: {line}", file=sys.stderr)
                return 1
    if not load_flags or not any("E" in f and "W" not in f for f in load_flags):
        print(f"[kernel] no read-only code segment, got {load_flags}", file=sys.stderr)
        return 1
    print(f"[kernel] no segment is writable and executable (flags={load_flags})")

    qemu_cmd = [
        find_qemu(),
        "-nographic",
        "-smp", "2",
        "-m", "128M",
        "-no-reboot",
        "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
        "-kernel", str(out_path),
    ]
    print(f"[kernel] booting QEMU: {' '.join(qemu_cmd)}")
    r = subprocess.run(qemu_cmd, capture_output=True, text=True, timeout=args.timeout)
    print("--- QEMU serial output ---")
    sys.stdout.write(r.stdout)
    if r.stderr.strip():
        print("--- QEMU stderr ---")
        sys.stderr.write(r.stderr)
    print(f"--- QEMU exit code: {r.returncode} (expected 33 = (0x10 << 1) | 1) ---")

    required_markers = [
        "[EonOS-Micro] uart16550 MmioReg: ok",
        "[EonOS-Micro] gdt+tss+idt",
        "[EonOS-Micro] pmm (linear PhysPage + errdefer): ok",
        "[EonOS-Micro] vm 4-level paging",
        "[EonOS-Micro] smp cpus_online=2",
        "[EonOS-Micro] fibers: switches=30",
        "(>= 1000): ok",
        "[EonOS-Micro] all checks passed",
    ]
    missing = [m for m in required_markers if m not in r.stdout]
    if r.returncode != 33 or missing:
        print(f"[kernel] failed: rc={r.returncode}, missing={missing}", file=sys.stderr)
        return 1

    print(f"[kernel] passed (kernel: {out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
