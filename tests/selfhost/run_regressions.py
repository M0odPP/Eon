#!/usr/bin/env python3
"""Regression tests of the self-hosted compiler.

Each test writes small programs to a temporary directory, builds them with the given compiler, and
checks the diagnostics, the output of the programs and the produced files.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

REQUIRED_TOOLS = ("nm", "objdump", "qemu-aarch64", "qemu-riscv64", "readelf", "spirv-val")
# Checks that need one of these tools are skipped when it is missing.
OPTIONAL_TOOLS = (
    "cc", "gdb", "openssl", "qemu-system-aarch64", "qemu-system-riscv64", "qemu-system-x86_64",
    "qemu-x86_64", "wine",
)


def run_cmd(cmd, cwd=ROOT):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def test_ui_suites(eonc: str):
    r1 = run_cmd([eonc, "test", "tests/ui"])
    assert r1.returncode == 0, f"tests/ui failed:\n{r1.stdout}\n{r1.stderr}"
    r2 = run_cmd([eonc, "test", "tests/selfhost"])
    assert r2.returncode == 0, f"tests/selfhost failed:\n{r2.stdout}\n{r2.stderr}"
    print(f"[PASS] Diagnostics: {r1.stdout.strip()} | {r2.stdout.strip()}")


def test_emi_invalidation(eonc: str):
    """Changed sources, damaged or missing cache files and changed options must cause a rebuild."""
    with tempfile.TemporaryDirectory(prefix="eon_emi_reg_") as td:
        td_p = Path(td)
        # A project with its own copy of core/ and std/, so that a core module can be changed
        shutil.copytree(ROOT / "core", td_p / "core")
        shutil.copytree(ROOT / "std", td_p / "std")
        # Add a tiny custom helper inside core/mem.eon to test stdlib transitive body mutation
        mem_path = td_p / "core" / "mem.eon"
        orig_mem = mem_path.read_text()
        helper_v1 = "\npub fn emi_sentinel_val() -> u64 { return 111_u64; }\n"
        helper_v2 = "\npub fn emi_sentinel_val() -> u64 { return 222_u64; }\n"
        mem_path.write_text(orig_mem + helper_v1)

        dep_path = td_p / "dep.eon"
        dep_path.write_text(
            "module app.dep;\n"
            "import core.mem;\n"
            "pub fn get_val() -> u64 { return mem.emi_sentinel_val() +% 1000_u64; }\n"
        )
        main_path = td_p / "main.eon"
        main_path.write_text(
            "module app.main;\n"
            "import app.dep;\n"
            "pub fn main() -> i32 {\n"
            "    let v = dep.get_val();\n"
            "    if v == 1111_u64 { return 11_i32; }\n"
            "    if v == 1222_u64 { return 22_i32; }\n"
            "    if v == 2222_u64 { return 33_i32; }\n"
            "    return 99_i32;\n"
            "}\n"
        )
        cache_dir = td_p / "cache"
        out_bin = td_p / "app"

        # 1. Clean cold build -> expect exit 11
        r = run_cmd([eonc, "build", "--release", "--emi-cache", str(cache_dir), str(dep_path), str(main_path), "-o", str(out_bin)], cwd=td_p)
        assert r.returncode == 0, f"emi cold build failed:\n{r.stderr}"
        rc1 = subprocess.run([str(out_bin)]).returncode
        assert rc1 == 11, f"expected rc=11 after cold build, got {rc1}"

        # 2. Rebuild unchanged -> expect exit 11
        r = run_cmd([eonc, "build", "--release", "--emi-cache", str(cache_dir), str(dep_path), str(main_path), "-o", str(out_bin)], cwd=td_p)
        assert r.returncode == 0, f"emi no-change build failed:\n{r.stderr}"
        assert subprocess.run([str(out_bin)]).returncode == 11

        # 3. Change a function body in `core/mem.eon`, which is imported indirectly -> the cache is
        #    invalid
        mem_path.write_text(orig_mem + helper_v2)
        r = run_cmd([eonc, "build", "--release", "--emi-cache", str(cache_dir), str(dep_path), str(main_path), "-o", str(out_bin)], cwd=td_p)
        assert r.returncode == 0, f"emi stdlib-edit build failed:\n{r.stderr}"
        rc2 = subprocess.run([str(out_bin)]).returncode
        assert rc2 == 22, f"STALE .emi CACHE BUG: core/mem.eon changed body (111->222), expected rc=22, got {rc2}!"

        # 4. Change a function body in `dep.eon` -> the program changes
        dep_path.write_text(
            "module app.dep;\n"
            "import core.mem;\n"
            "pub fn get_val() -> u64 { return mem.emi_sentinel_val() +% 2000_u64; }\n"
        )
        r = run_cmd([eonc, "build", "--release", "--emi-cache", str(cache_dir), str(dep_path), str(main_path), "-o", str(out_bin)], cwd=td_p)
        assert r.returncode == 0, f"emi user-edit build failed:\n{r.stderr}"
        rc3 = subprocess.run([str(out_bin)]).returncode
        assert rc3 == 33, f"STALE .emi CACHE BUG: dep.eon changed body, expected rc=33, got {rc3}!"

        # 4b. Change the interface (new pub fn in dep.eon, called in main.eon) -> the dependent
        #     modules are rebuilt
        dep_path.write_text(
            "module app.dep;\n"
            "import core.mem;\n"
            "pub fn get_val() -> u64 { return mem.emi_sentinel_val() +% 2000_u64; }\n"
            "pub fn get_extra(x: u64) -> u64 { return x +% 11_u64; }\n"
        )
        main_path.write_text(
            "module app.main;\n"
            "import app.dep;\n"
            "pub fn main() -> i32 {\n"
            "    let v = dep.get_val();\n"
            "    let e = dep.get_extra(v);\n"
            "    if e == 2233_u64 { return 44_i32; }\n"
            "    return 99_i32;\n"
            "}\n"
        )
        r = run_cmd([eonc, "build", "--release", "--emi-cache", str(cache_dir), str(dep_path), str(main_path), "-o", str(out_bin)], cwd=td_p)
        assert r.returncode == 0, f"emi interface-add build failed:\n{r.stderr}"
        rc4b = subprocess.run([str(out_bin)]).returncode
        assert rc4b == 44, f"expected rc=44 after interface add, got {rc4b}"

        # 4c. Change the signature of dep.get_val() but not its call in main.eon -> error
        dep_path.write_text(
            "module app.dep;\n"
            "import core.mem;\n"
            "pub fn get_val(need_arg: u64) -> u64 { return mem.emi_sentinel_val() +% need_arg; }\n"
            "pub fn get_extra(x: u64) -> u64 { return x +% 11_u64; }\n"
        )
        r = run_cmd([eonc, "build", "--release", "--emi-cache", str(cache_dir), str(dep_path), str(main_path), "-o", str(out_bin)], cwd=td_p)
        assert r.returncode != 0, f"STALE .emi CACHE BUG: breaking interface change in dep.eon MUST fail main.eon build!"

        # Restore dep.eon and main.eon -> the program returns 33 again
        dep_path.write_text(
            "module app.dep;\n"
            "import core.mem;\n"
            "pub fn get_val() -> u64 { return mem.emi_sentinel_val() +% 2000_u64; }\n"
        )
        main_path.write_text(
            "module app.main;\n"
            "import app.dep;\n"
            "pub fn main() -> i32 {\n"
            "    let v = dep.get_val();\n"
            "    if v == 1111_u64 { return 11_i32; }\n"
            "    if v == 1222_u64 { return 22_i32; }\n"
            "    if v == 2222_u64 { return 33_i32; }\n"
            "    return 99_i32;\n"
            "}\n"
        )
        r = run_cmd([eonc, "build", "--release", "--emi-cache", str(cache_dir), str(dep_path), str(main_path), "-o", str(out_bin)], cwd=td_p)
        assert r.returncode == 0, f"emi recover after breaking interface edit failed:\n{r.stderr}"
        assert subprocess.run([str(out_bin)]).returncode == 33

        # 5. Truncate the cache manifest, like after an interrupted write -> full build
        man_file = cache_dir / "_inc_prog.emi"
        assert man_file.exists(), "expected _inc_prog.emi in cache dir"
        raw = man_file.read_bytes()
        man_file.write_bytes(raw[:-17])  # truncated!
        r = run_cmd([eonc, "build", "--release", "--emi-cache", str(cache_dir), str(dep_path), str(main_path), "-o", str(out_bin)], cwd=td_p)
        assert r.returncode == 0, f"corrupted .emi fallback failed:\n{r.stderr}"
        assert subprocess.run([str(out_bin)]).returncode == 33

        # 6. Change one byte in a cached .emi file and remove the output -> the checksum does not
        #    match, full build
        mod_emis = [p for p in cache_dir.glob("*.emi") if p.name != "_inc_prog.emi"]
        assert mod_emis, "expected at least one module .emi file"
        out_bin.unlink()
        mraw = bytearray(mod_emis[0].read_bytes())
        mraw[len(mraw) // 2] ^= 0x5A
        mod_emis[0].write_bytes(bytes(mraw))
        r = run_cmd([eonc, "build", "--release", "--emi-cache", str(cache_dir), str(dep_path), str(main_path), "-o", str(out_bin)], cwd=td_p)
        assert r.returncode == 0, f"bit-flipped .emi fallback failed:\n{r.stderr}"
        assert subprocess.run([str(out_bin)]).returncode == 33

        # 6b. Change one byte of the output file -> its checksum does not match, the program is
        #     linked again
        oraw = bytearray(out_bin.read_bytes())
        oraw[len(oraw) // 2] ^= 0xA5
        out_bin.write_bytes(bytes(oraw))
        r = run_cmd([eonc, "build", "--release", "--emi-cache", str(cache_dir), str(dep_path), str(main_path), "-o", str(out_bin)], cwd=td_p)
        assert r.returncode == 0, f"corrupted out_bin relink failed:\n{r.stderr}"
        assert subprocess.run([str(out_bin)]).returncode == 33

        # 7. Another profile (--dev) with the same --emi-cache -> the cache of --release is not used
        r = run_cmd([eonc, "build", "--dev", "--emi-cache", str(cache_dir), str(dep_path), str(main_path), "-o", str(out_bin)], cwd=td_p)
        assert r.returncode == 0, f"dev rebuild with shared .emi cache failed:\n{r.stderr}"
        assert subprocess.run([str(out_bin)]).returncode == 33

    print("[PASS] Rebuilds after changed sources, damaged cache files and changed options")


def test_emi_user_error_tags_stable(eonc: str):
    """Error tags must not change when new definitions or files shift the definition ids."""
    with tempfile.TemporaryDirectory(prefix="eon_emi_errtag_") as td:
        td_p = Path(td)
        a_pad = td_p / "a_pad.eon"
        b_err = td_p / "b_err.eon"
        c_main = td_p / "c_main.eon"
        a_extra = td_p / "a_extra.eon"

        a_pad.write_text(
            "module app.a_pad;\n"
            "pub error PadErr { Fail, OtherPad }\n"
            "pub fn pad0() -> u32 ! PadErr { return .Fail; }\n",
            encoding="utf-8",
        )
        b_err.write_text(
            "module app.b_err;\n"
            "pub error ProtoErr { Fail, Disconnected, BadPacket }\n"
            "pub fn emit_err(which: u32) -> u32 ! ProtoErr {\n"
            "    if which == 0_u32 { return .Fail; }\n"
            "    if which == 1_u32 { return .Disconnected; }\n"
            "    return .BadPacket;\n"
            "}\n",
            encoding="utf-8",
        )

        def write_main(ok_code: int):
            c_main.write_text(
                "module app.c_main;\n"
                "import app.a_pad;\n"
                "import app.b_err;\n"
                "fn forward_proto(which: u32) -> u32 ! b_err.ProtoErr {\n"
                "    return try b_err.emit_err(which);\n"
                "}\n"
                "pub fn main() -> i32 {\n"
                "    let c0: u32 = b_err.emit_err(0_u32) catch |e| match e {\n"
                "        .Fail => 1_u32,\n"
                "        .Disconnected => 10_u32,\n"
                "        .BadPacket => 20_u32,\n"
                "    };\n"
                "    let c1: u32 = forward_proto(1_u32) catch |e| match e {\n"
                "        .Fail => 2_u32,\n"
                "        .Disconnected => 3_u32,\n"
                "        .BadPacket => 4_u32,\n"
                "    };\n"
                "    let c2: u32 = b_err.emit_err(2_u32) catch |e| match e {\n"
                "        .Fail => 5_u32,\n"
                "        .Disconnected => 6_u32,\n"
                "        .BadPacket => 7_u32,\n"
                "    };\n"
                "    let p0: u32 = a_pad.pad0() catch |e| match e {\n"
                "        .Fail => 11_u32,\n"
                "        .OtherPad => 12_u32,\n"
                "    };\n"
                "    if c0 == 1_u32 && c1 == 3_u32 && c2 == 7_u32 && p0 == 11_u32 {\n"
                f"        return {ok_code}_i32;\n"
                "    }\n"
                "    return 99_i32;\n"
                "}\n",
                encoding="utf-8",
            )

        for mode_name, flags in [("release", ["--release"]), ("dev", ["--dev"])]:
            cache_dir = td_p / f"cache_{mode_name}"
            out_bin = td_p / f"app_{mode_name}"
            a_pad.write_text(
                "module app.a_pad;\n"
                "pub error PadErr { Fail, OtherPad }\n"
                "pub fn pad0() -> u32 ! PadErr { return .Fail; }\n",
                encoding="utf-8",
            )
            write_main(42)

            # 1. Cold build populates cached app.b_err.emi
            r1 = run_cmd(
                [eonc, "build", *flags, "--emi-cache", str(cache_dir), str(a_pad), str(b_err), str(c_main), "-o", str(out_bin)],
                cwd=td_p,
            )
            assert r1.returncode == 0, f"cold {mode_name} build failed:\n{r1.stdout}\n{r1.stderr}"
            rc1 = subprocess.run([str(out_bin)]).returncode
            assert rc1 == 42, f"cold {mode_name}: expected rc=42, got {rc1}"
            b_emi = cache_dir / "app.b_err.emi"
            assert b_emi.is_file(), f"expected cached {b_emi}"
            b_mtime_1 = b_emi.stat().st_mtime_ns

            # 2a. Shift DefIds by adding extra defs to earlier unrelated module a_pad,
            #     and edit c_main (fresh caller) while leaving b_err untouched (cached callee)
            a_pad.write_text(
                "module app.a_pad;\n"
                "pub error ExtraErrA { E0, E1, E2 }\n"
                "pub error ExtraErrB { E3, E4, E5 }\n"
                "pub error PadErr { Fail, OtherPad }\n"
                "pub fn pad0() -> u32 ! PadErr { return .Fail; }\n"
                + "".join(f"pub fn pad_shift_{k}() -> u32 {{ return {k}_u32; }}\n" for k in range(12)),
                encoding="utf-8",
            )
            write_main(57)

            r2 = run_cmd(
                [eonc, "build", *flags, "--emi-cache", str(cache_dir), str(a_pad), str(b_err), str(c_main), "-o", str(out_bin)],
                cwd=td_p,
            )
            assert r2.returncode == 0, f"shifted {mode_name} build failed:\n{r2.stdout}\n{r2.stderr}"
            assert b_emi.stat().st_mtime_ns == b_mtime_1, f"{mode_name}: expected b_err.emi to stay cached"
            rc2 = subprocess.run([str(out_bin)]).returncode
            assert rc2 == 57, f"{mode_name}: error tags changed when definition ids shifted (expected rc=57, got {rc2})"

            # 2b. Also add a brand-new earlier file to shift module_id + DefId further
            a_extra.write_text(
                "module app.a_extra;\n"
                "pub error ExtraFileErr { X0, X1 }\n"
                + "".join(f"pub fn extra_{k}() -> u32 {{ return {k}_u32; }}\n" for k in range(8)),
                encoding="utf-8",
            )
            write_main(63)
            r3 = run_cmd(
                [eonc, "build", *flags, "--emi-cache", str(cache_dir), str(a_extra), str(a_pad), str(b_err), str(c_main), "-o", str(out_bin)],
                cwd=td_p,
            )
            assert r3.returncode == 0, f"extra-file {mode_name} build failed:\n{r3.stdout}\n{r3.stderr}"
            rc3 = subprocess.run([str(out_bin)]).returncode
            assert rc3 == 63, f"extra-file {mode_name}: expected rc=63, got {rc3}"

    print("[PASS] Error tags stay the same across incremental builds")


def test_long_analysis(eonc: str):
    """The verifier only uses facts from an analysis that has settled.

    Facts about single bits grow by one bit in each pass, so these loops need many passes. An analysis that was cut
    off after 32 passes believed that the high bits stay zero, and the index was accepted without a check.
    """
    def program(registers: int, index: str) -> str:
        names = [f"r{i}" for i in range(registers)]
        steps = "".join(
            f"        {name} = ({name} << 1_u32) | {'1_u64' if i == 0 else f'(r{i - 1} >> 63_u32)'};\n"
            for i, name in reversed(list(enumerate(names)))
        )
        return (
            "module main;\n"
            "fn read(table: *[4]u64, n: u32) -> u64 {\n"
            + "".join(f"    var {name}: u64 = 0_u64;\n" for name in names)
            + "    var i: u32 = 0_u32;\n"
            "    while i < n {\n" + steps + "        i = i +% 1_u32;\n    }\n"
            f"    let at = ({names[-1]} >> 40_u32).widen.[usize]();\n"
            f"{index}"
            "}\n"
            "pub fn main() -> i32 {\n"
            "    let table: [4]u64 = [1_u64, 2_u64, 3_u64, 4_u64];\n"
            "    return (read(&table, 41_u32) *% 10_u64 +% read(&table, 44_u32)).trunc.[u32]().bitcast.[i32]();\n"
            "}\n"
        )

    unchecked = "    return table[at];\n"
    checked = "    if at < 4_usize { return table[at]; }\n    return 7_u64;\n"
    with tempfile.TemporaryDirectory() as td:
        src, out = Path(td) / "main.eon", Path(td) / "prog"

        def build(text: str):
            src.write_text(text)
            return subprocess.run([eonc, "build", "--release", str(src), "-o", str(out)], capture_output=True, text=True)

        for registers in (1, 3, 20):
            r = build(program(registers, unchecked))
            assert r.returncode != 0 and "E0107" in r.stdout + r.stderr, (registers, r.stdout + r.stderr)
        r = build(program(1, checked))
        assert r.returncode == 0, r.stdout + r.stderr
        r = subprocess.run([str(out)])
        assert r.returncode == 27, r.returncode


def test_incremental_contracts(eonc: str):
    """Calls into cached functions are checked against their `where` and `ensures` clauses."""
    dep = (
        "module app.dep;\n"
        "pub struct Limit { pub max: usize; }\n"
        "impl Limit {\n"
        "    pub fn clamp(self: *Self, n: usize, max: usize) -> usize\n"
        "        ensures return <= max\n"
        "    { return if self.max < max { if n < self.max { n } else { self.max } } else { max }; }\n"
        "}\n"
        "pub fn at_most(n: usize, max: usize) -> usize\n"
        "    ensures return <= max\n"
        "{ return if n <= max { n } else { max }; }\n"
        "pub fn pick(i: usize) -> u32\n"
        "    where i < 4_usize\n"
        "{\n"
        "    let t: [4]u32 = [10_u32, 11_u32, 12_u32, 13_u32];\n"
        "    return t[i];\n"
        "}\n"
    )

    def main_text(index: int, code: int) -> str:
        return (
            "module app.main;\n"
            "import app.dep;\n"
            "fn local_at_most(n: usize, max: usize) -> usize\n"
            "    ensures return <= max\n"
            "{ return if n <= max { n } else { max }; }\n"
            "fn local_pick(i: usize) -> u32\n"
            "    where i < 4_usize\n"
            "{ return dep.pick(i); }\n"
            "pub fn main() -> i32 {\n"
            "    let data: [5]u8 = [1_u8, 2_u8, 3_u8, 4_u8, 5_u8];\n"
            "    let lim = dep.Limit.{ max: 3_usize };\n"
            "    let a = data[0_usize..dep.at_most(9_usize, data.len)];\n"
            "    let b = data[0_usize..lim.clamp(4_usize, data.len)];\n"
            "    let c = data[0_usize..local_at_most(2_usize, data.len)];\n"
            "    if a.len != 5_usize || b.len != 3_usize || c.len != 2_usize { return 1_i32; }\n"
            f"    if dep.pick({index}_usize) != 13_u32 || local_pick({index}_usize) != 13_u32 {{ return 2_i32; }}\n"
            f"    return {code}_i32;\n"
            "}\n"
        )

    for flags in (["--dev"], ["--release"]):
        with tempfile.TemporaryDirectory(prefix="eon_inc_contracts_") as td:
            td_p = Path(td)
            dep_path, main_path, exe = td_p / "dep.eon", td_p / "main.eon", td_p / "app"
            cmd = [eonc, "build", *flags, "--emi-cache", str(td_p / "cache"), str(dep_path), str(main_path), "-o", str(exe)]
            dep_path.write_text(dep)
            for code in (40, 41):  # a full build, then only main.eon with dep.eon from the cache
                main_path.write_text(main_text(3, code))
                r = run_cmd(cmd)
                assert r.returncode == 0, f"{flags}: `ensures` of a cached function was lost:\n{r.stderr}"
                assert run_cmd([str(exe)]).returncode == code
            main_path.write_text(main_text(4, 42))
            r = run_cmd(cmd)
            assert r.returncode != 0, f"{flags}: a call that breaks `where` of a cached function was accepted"
            assert r.stderr.count("precondition") >= 2, r.stderr

    print("[PASS] Contracts of cached functions in incremental builds")


def test_incremental_methods(eonc: str):
    """Callers of a method are checked again when it changes, even if they do not import its module.

    `main` reaches `Point` only through a field of `Holder`. `area` and `scale` live outside the module of
    the type, and no file imports that module.
    """
    base = {
        "point": "module app.point;\npub struct Point { pub x: u32; }\n"
                 "impl Point {\n    pub fn add(self: *Self, k: u32) -> u32 { return self.x +% k; }\n}\n",
        "extra": "module app.extra;\nimport app.point.{ Point };\n"
                 "impl Point {\n    pub fn area(self: *Self) -> u32 { return self.x *% 10_u32; }\n}\n",
        "extra_alias": "module app.extra_alias;\nimport app.point as p;\n"
                       "impl p.Point {\n    pub fn scale(self: *Self) -> u32 { return self.x *% 100_u32; }\n}\n",
        "holder": "module app.holder;\nimport app.point.{ Point };\npub struct Holder { pub at: Point; }\n"
                  "impl Holder {\n    pub fn new() -> Holder { return Holder.{ at: Point.{ x: 1_u32 } }; }\n}\n",
        "main": "module app.main;\nimport app.holder;\npub fn main() -> i32 {\n    let h = holder.Holder.new();\n"
                "    return (h.at.add(2_u32) +% h.at.area() +% h.at.scale()).bitcast.[i32]();\n}\n",
    }
    steps = [  # file, old text, new text, exit code or None for an error
        ("main", "add(2_u32)", "add(3_u32)", 114),
        ("extra", "10_u32", "20_u32", 124),
        ("point", "x +% k", "x +% k +% 1_u32", 125),
        ("point", "k: u32) -> u32 {", "k: u32, _j: u32) -> u32 {", None),
        ("point", ", _j: u32", "", 125),
        ("extra", "self: *Self", "self: *Self, _k: u32", None),
        ("extra", ", _k: u32", "", 125),
        ("extra_alias", "scale", "scaled", None),
        ("extra_alias", "scaled", "scale", 125),
        ("point", "pub x: u32;", "pub pad: u32; pub x: u32;", None),
    ]
    for flags in (["--dev"], ["--release"]):
        with tempfile.TemporaryDirectory(prefix="eon_inc_methods_") as td:
            td_p = Path(td)
            text, exe = dict(base), td_p / "app"
            paths = {name: td_p / f"{name}.eon" for name in text}
            for name, path in paths.items():
                path.write_text(text[name])
            cmd = [eonc, "build", *flags, "--emi-cache", str(td_p / "cache"), *map(str, paths.values()), "-o", str(exe)]
            r = run_cmd(cmd)
            assert r.returncode == 0, f"Methods {flags}: the first build failed:\n{r.stdout}\n{r.stderr}"
            assert run_cmd([str(exe)]).returncode == 113
            for name, old, new, code in steps:
                assert old in text[name]
                text[name] = text[name].replace(old, new)
                paths[name].write_text(text[name])
                r = run_cmd(cmd)
                step = f"Methods {flags}: {name}: {old!r} -> {new!r}"
                assert (r.returncode == 0) == (code is not None), f"{step}:\n{r.stdout}\n{r.stderr}"
                if code is not None:
                    got = run_cmd([str(exe)]).returncode
                    assert got == code, f"{step}: exit code {got}, expected {code}"
    print("[PASS] Incremental methods: callers follow changed signatures and methods outside the module of the type")


def test_constants(eonc: str):
    """Constants keep their value in every form, and a value that has no bytes is an error instead of zeros."""
    theme = (
        "module app.theme;\n"
        "pub enum Kind { A, B, C, }\n"
        "pub struct Look { pub colour: f32x4; pub kind: Kind; pub width: f32; }\n"
        "pub const PAIR: [2]u32 = [7_u32, 42_u32];\n"
        "pub const LOOKS: [2]Look = [\n"
        "    Look.{ colour: f32x4.{ 1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32 }, kind: .B, width: 5.0_f32 },\n"
        "    Look.{ colour: RED, kind: .C, width: 6.0_f32 },\n"
        "];\n"
        "pub const RED: f32x4 = f32x4.{ 9.0_f32, 8.0_f32, 7.0_f32, 6.0_f32 };\n"
        "pub const BYTES: u8x16 = u8x16.{ 1_u8, 2_u8, 3_u8, 4_u8, 5_u8, 6_u8, 7_u8, 8_u8,\n"
        "    9_u8, 10_u8, 11_u8, 12_u8, 13_u8, 14_u8, 15_u8, 16_u8 };\n"
    )
    main = (
        "module app.main;\n"
        "import app.theme;\n"
        "const FIRST: [2]u32 = theme.PAIR;\n"
        "const LATER: [2]u32 = LAST;\n"
        "const LAST: [2]u32 = [3_u32, 4_u32];\n"
        "const KIND: theme.Kind = .C;\n"
        "const KINDS: [3]theme.Kind = [.C, .B, .A];\n"
        "const LANES: [2]f32x4 = [f32x4.{ 1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32 }; 2];\n"
        "fn number(kind: theme.Kind) -> u32 @noalloc {\n"
        "    match kind {\n"
        "        .A => { return 1_u32; }\n"
        "        .B => { return 2_u32; }\n"
        "        .C => { return 3_u32; }\n"
        "    }\n"
        "}\n"
        "fn sum(look: *theme.Look) -> f32 @noalloc {\n"
        "    return look.colour.x + look.colour.w + look.width;\n"
        "}\n"
        "pub fn main() -> i32 {\n"
        "    if FIRST[1_usize] != 42_u32 || LATER[1_usize] != 4_u32 { return 1_i32; }\n"
        "    if number(KIND) != 3_u32 || number(KINDS[1_usize]) != 2_u32 { return 2_i32; }\n"
        "    let lanes = LANES;\n"
        "    if lanes[1_usize].z != 3.0_f32 { return 3_i32; }\n"
        "    if sum(&theme.LOOKS[0_usize]) != 10.0_f32 || sum(&theme.LOOKS[1_usize]) != 21.0_f32 { return 4_i32; }\n"
        "    if number(theme.LOOKS[1_usize].kind) != 3_u32 { return 5_i32; }\n"
        "    var total = 0_u32;\n"
        "    for i in 0_usize..2_usize { total = total +% theme.PAIR[i]; }\n"
        "    if total != 49_u32 || theme.PAIR[1_usize..2_usize][0_usize] != 42_u32 { return 8_i32; }\n"
        "    let bytes = theme.BYTES;\n"
        "    if bytes.y != 2_u8 { return 6_i32; }\n"
        "    let kind: theme.Kind = comptime { let k: theme.Kind = .B; k };\n"
        "    if number(kind) != 2_u32 { return 7_i32; }\n"
        "    return 0_i32;\n"
        "}\n"
    )
    build = 'module app.build;\npub fn build(b: *mut BuildCap) { b.set_out_dir("out"); b.add_exe("app", "src"); }\n'
    refused = {
        "optional": ("const X: ?u32 = 42_u32;\n", "(X orelse 1_u32).trunc.[i32]()", "a constant cannot hold this value"),
        "function": (
            "fn same(x: i32) -> i32 { return x; }\nconst X: fn(i32) -> i32 = same;\n", "X(1_i32)",
            "a constant cannot hold this value",
        ),
        "itself": (
            "const X: [2]i32 = Y;\nconst Y: [2]i32 = X;\n", "X[0_usize]", "the value of this constant depends on itself",
        ),
    }
    with tempfile.TemporaryDirectory(prefix="eon-constants-") as td:
        root = Path(td)
        (root / "src").mkdir()
        (root / "build.eon").write_text(build)
        (root / "src/theme.eon").write_text(theme)
        # The second round takes the unchanged module from the cache.
        for extra in ("", "\nfn unused_before() -> i32 { return 0_i32; }\npub fn more() -> i32 { return unused_before(); }\n"):
            (root / "src/main.eon").write_text(main + extra)
            for mode in ("--dev", "--release"):
                exe = root / f"app{mode}"
                result = run_cmd([eonc, "build", mode, str(root), "-o", str(exe)])
                assert result.returncode == 0, (mode, result.stdout, result.stderr)
                result = run_cmd([str(exe)])
                assert result.returncode == 0, (mode, "wrong constant", result.returncode)
        result = run_cmd([eonc, "run", "--interp", "src"], cwd=root)
        assert result.returncode == 0, ("--interp", result.returncode, result.stdout, result.stderr)
        for name, (decls, value, message) in refused.items():
            case = root / f"{name}.eon"
            case.write_text(f"module app.{name};\n{decls}pub fn main() -> i32 {{ return {value}; }}\n")
            result = run_cmd([eonc, "check", str(case)])
            assert result.returncode != 0 and message in result.stdout + result.stderr, (name, result.stdout, result.stderr)
    print("[PASS] Constants with vectors, enums and values of other modules")


def test_incremental_shaders(eonc: str):
    """Shaders keep the helpers they call when the helpers come from the cache."""
    shaders = (
        "module app.shaders;\n"
        "import app.curve;\n"
        "fn half(x: f32) -> f32 {{ return x * {factor}_f32; }}\n"
        "fn quarter(x: f32) -> f32 {{ return half(half(x)); }}\n"
        "@gpu(.Fragment)\n"
        "pub fn fade_fs(@location(0) x: f32) -> f32x4 {{\n"
        "    return f32x4.{{ quarter(x), curve.ease(x), 0.0_f32, 1.0_f32 }};\n"
        "}}\n"
    )
    curve = "module app.curve;\npub fn ease(x: f32) -> f32 @noalloc @noblock {{ return x * x + {offset}_f32; }}\n"
    main = (
        "module app.main;\n"
        "{shader_import}"
        "import std.rt;\n"
        "pub fn main() -> i32 {{\n"
        "    let code = @embed_gpu_spirv({shader});\n"
        "    var i: usize = 0_usize;\n"
        "    while i < code.len {{ rt.print_u64(code[i].widen.[u64]()); rt.print_str(\" \"); i = i +% 1_usize; }}\n"
        "    return {code}_i32;\n"
        "}}\n"
    )
    # A shader can also be named by a string, without an import.
    for shader, shader_import in (("shaders.fade_fs", "import app.shaders;\n"), ('"fade_fs"', "")):
        with tempfile.TemporaryDirectory(prefix="eon_inc_shaders_") as td:
            td_p = Path(td)
            files = [td_p / name for name in ("curve.eon", "shaders.eon", "main.eon")]

            def build(factor: str, offset: str, code: int, cache: Path) -> bytes:
                texts = (
                    curve.format(offset=offset),
                    shaders.format(factor=factor),
                    main.format(code=code, shader=shader, shader_import=shader_import),
                )
                for path, text in zip(files, texts):
                    if not path.exists() or path.read_text() != text:
                        path.write_text(text)
                exe = cache.with_suffix(".exe")
                r = run_cmd([eonc, "build", "--dev", "--emi-cache", str(cache), *map(str, files), "-o", str(exe)])
                assert r.returncode == 0, r.stderr
                r = run_cmd([str(exe)])
                assert r.returncode == code, (r.returncode, r.stderr)
                return bytes(int(b) for b in r.stdout.split())

            steps = [("0.5", "1.0", 3), ("0.5", "1.0", 4), ("0.25", "1.0", 4), ("0.25", "2.0", 4)]
            for n, step in enumerate(steps):
                incremental = build(*step, td_p / "cache")
                clean = build(*step, td_p / f"clean{n}")
                assert incremental == clean, f"{shader}, step {n}: the shader differs from a clean build"
                module = td_p / "fade.spv"
                module.write_bytes(incremental)
                r = run_cmd(["spirv-val", "--target-env", "vulkan1.3", str(module)])
                assert r.returncode == 0, f"{shader}, step {n}: {r.stdout}{r.stderr}"

    print("[PASS] Shaders with cached helper functions")


def test_real_native_stack_budget(eonc: str):
    """@stack(N) must count the machine frame, the callees and the registers saved by @interrupt."""
    with tempfile.TemporaryDirectory(prefix="eon_stk_reg_") as td:
        td_p = Path(td)
        # Case A: @interrupt with @stack(128). The front end estimates 16 bytes, but an interrupt
        # handler on x86-64 needs at least 160 bytes (40 pushed by the processor, 112 for 14
        # registers, 8 for rbp) -> E0701
        f_isr = td_p / "bad_isr.eon"
        f_isr.write_text(
            "module test.bad_isr;\n"
            "pub fn tiny_isr() @interrupt @noalloc @stack(128) {\n"
            "    return;\n"
            "}\n"
            "pub fn main() -> i32 { return 0_i32; }\n"
        )
        r_isr = run_cmd([eonc, "build", "--release", str(f_isr), "-o", str(td_p / "bad_isr")])
        assert r_isr.returncode != 0 and "E0701" in (r_isr.stdout + r_isr.stderr), (
            f"Expected E0701 for @interrupt @stack(128), got rc={r_isr.returncode}:\n{r_isr.stdout}\n{r_isr.stderr}"
        )

        # Case B: @stack(400) is enough for the estimate (about 224 bytes), but the frame in the
        # machine code has 528 bytes after inlining -> E0701
        f_tight = td_p / "bad_callee_stack.eon"
        f_tight.write_text(
            "module test.bad_stack;\n"
            "fn leaf_with_buf(x: u64, i: usize) -> u64 {\n"
            "    var buf: [16]u64 = [x; 16];\n"
            "    let k = i & 15_usize;\n"
            "    buf[k] = x +% 1_u64;\n"
            "    return buf[k] +% buf[(k +% 1_usize) & 15_usize];\n"
            "}\n"
            "pub fn caller(x: u64, i: usize) -> u64 @stack(400) {\n"
            "    var a: [4]u64 = [x; 4];\n"
            "    let k = i & 3_usize;\n"
            "    a[k] = x +% 2_u64;\n"
            "    return leaf_with_buf(a[k], i) +% a[(k +% 1_usize) & 3_usize];\n"
            "}\n"
            "pub fn main() -> i32 {\n"
            "    let _ = caller(1_u64, 2_usize);\n"
            "    return 0_i32;\n"
            "}\n"
        )
        r_tight = run_cmd([eonc, "build", "--release", str(f_tight), "-o", str(td_p / "bad_callee")])
        assert r_tight.returncode != 0 and "E0701" in (r_tight.stdout + r_tight.stderr) and "final native stack usage" in (r_tight.stdout + r_tight.stderr), (
            f"Expected post-codegen E0701 for caller exceeding @stack(400), got rc={r_tight.returncode}:\n{r_tight.stdout}\n{r_tight.stderr}"
        )

        # Case C: @stack(1024) is enough for the same functions
        f_ok = td_p / "ok_callee_stack.eon"
        f_ok.write_text(
            "module test.ok_stack;\n"
            "fn leaf_with_buf(x: u64, i: usize) -> u64 {\n"
            "    var buf: [16]u64 = [x; 16];\n"
            "    let k = i & 15_usize;\n"
            "    buf[k] = x +% 1_u64;\n"
            "    return buf[k] +% buf[(k +% 1_usize) & 15_usize];\n"
            "}\n"
            "pub fn caller(x: u64, i: usize) -> u64 @stack(1024) {\n"
            "    var a: [4]u64 = [x; 4];\n"
            "    let k = i & 3_usize;\n"
            "    a[k] = x +% 2_u64;\n"
            "    return leaf_with_buf(a[k], i) +% a[(k +% 1_usize) & 3_usize];\n"
            "}\n"
            "pub fn main() -> i32 {\n"
            "    let v = caller(7_u64, 1_usize);\n"
            "    return if v == 26_u64 { 0_i32 } else { 1_i32 };\n"
            "}\n"
        )
        r_ok = run_cmd([eonc, "build", "--release", str(f_ok), "-o", str(td_p / "ok_callee")])
        assert r_ok.returncode == 0, f"Expected ok_callee_stack to build:\n{r_ok.stdout}\n{r_ok.stderr}"
        assert subprocess.run([str(td_p / "ok_callee")]).returncode == 0

    print("[PASS] @stack(N) counts the real machine frames")


def test_inline_stack_limit(eonc: str):
    """Functions with large frames must not be inlined into a recursive caller, which would overflow the stack."""
    with tempfile.TemporaryDirectory(prefix="eon_inl_stk_") as td:
        src = Path(td) / "main.eon"
        exe = Path(td) / "main"
        src.write_text(
            "module demo.inline_stack;\n"
            "\n"
            "fn fill(seed: u32) -> u32 {\n"
            "    var buf: [16384]u8 = [0_u8; 16384];\n"
            "    var i: usize = 0_usize;\n"
            "    while i < 16384_usize {\n"
            "        buf[i] = (seed +% i.trunc.[u32]()).trunc.[u8]();\n"
            "        i = i +% 1_usize;\n"
            "    }\n"
            "    return buf[(seed % 16384_u32).widen.[usize]()].widen.[u32]();\n"
            "}\n"
            "\n"
            "@recursive\n"
            "fn walk(depth: u32, seed: u32) -> u32 {\n"
            "    if depth == 0_u32 {\n"
            "        return fill(seed);\n"
            "    }\n"
            "    let below = walk(depth - 1_u32, seed +% 1_u32);\n"
            "    return below +% fill(seed);\n"
            "}\n"
            "\n"
            "pub fn main(env: *mut Env) -> i32 {\n"
            "    let n = env.args.len().trunc.[u32]();\n"
            "    return if walk(2000_u32, n) != 0_u32 { 0_i32 } else { 1_i32 };\n"
            "}\n",
            encoding="utf-8",
        )
        r = run_cmd([eonc, "build", "--release", str(src), "-o", str(exe)])
        assert r.returncode == 0, r.stderr
        rc = subprocess.run(["sh", "-c", 'ulimit -s 8192; exec "$0"', str(exe)]).returncode
        assert rc == 0, f"expected rc=0 with an 8 MiB stack, got {rc}"
    print("[PASS] Functions with large stack frames are not inlined into recursive callers")


def test_debug_info(eonc: str):
    """The debug information must describe functions, types, parameters and local variables."""
    with tempfile.TemporaryDirectory(prefix="eon_dwarf_reg_") as td:
        td_p = Path(td)
        src = td_p / "dbg_app.eon"
        src.write_text(
            "module demo.dbg;\n"
            "fn compute(a: i32, b: u64) -> i64 {\n"
            "    let base: i64 = a.widen.[i64]();\n"
            "    var total: i64 = base +% b.bitcast.[i64]();\n"
            "    if total > 10_i64 { total = total *% 2_i64; }\n"
            "    return total;\n"
            "}\n"
            "pub fn main() -> i32 {\n"
            "    let r = compute(7_i32, 35_u64);\n"
            "    return if r == 84_i64 { 0_i32 } else { 1_i32 };\n"
            "}\n"
        )
        out_bin = td_p / "dbg_app"
        r = run_cmd([eonc, "build", "--dev", str(src), "-o", str(out_bin)])
        assert r.returncode == 0, f"dwarf dev build failed:\n{r.stderr}"
        assert subprocess.run([str(out_bin)]).returncode == 0

        rd = run_cmd(["readelf", "--debug-dump=info", str(out_bin)])
        assert rd.returncode == 0, f"readelf failed:\n{rd.stderr}"
        info_txt = rd.stdout
        for tok in ("DW_TAG_compile_unit", "DW_TAG_base_type", "DW_TAG_subprogram",
                    "DW_TAG_formal_parameter", "DW_TAG_variable", "compute", "main"):
            assert tok in info_txt, f"Missing {tok} in DWARF5 .debug_info"

        if shutil.which("gdb"):
            g = run_cmd([
                "gdb", "-q", "--batch",
                "-ex", "set debuginfod enabled off",
                "-ex", "b compute",
                "-ex", "run",
                "-ex", "bt",
                "-ex", "info args",
                "-ex", "next",
                "-ex", "p base",
                "-ex", "continue",
                str(out_bin),
            ])
            assert g.returncode == 0, f"gdb failed:\n{g.stdout}\n{g.stderr}"
            assert "compute (a=7, b=35)" in g.stdout, f"gdb missed compute args:\n{g.stdout}"
            assert "$1 = 7" in g.stdout, f"gdb missed local base=7:\n{g.stdout}"

    print("[PASS] Debug information for functions, parameters and local variables")


def test_optimizer_and_bounds(eonc: str):
    """Optimized programs must keep their results, -Oz must fold duplicate functions, and the bounds
    prover must accept the usual loop forms."""
    with tempfile.TemporaryDirectory(prefix="eon_opt_") as td:
        td_p = Path(td)

        # 1. Auto-vec (scalar slice loop + @fma + 4-lane SLP) + SCEV-lite + GC + Safe ICF parity vs --interp
        src_opt = td_p / "optimizer.eon"
        src_opt.write_text(
            "module test.optimizer;\n"
            "pub fn dead_giant_fn(x: u64) -> u64 {\n"
            "    return (x *% 17_u64) ^ (x >> 3_u64) ^ 0x123456789ABCDEF_u64;\n"
            "}\n"
            "fn icf_dup_a(x: u64, y: u64) -> u64 {\n"
            "    var acc = x ^ 0x9E3779B97F4A7C15_u64;\n"
            "    var i: u64 = 0_u64;\n"
            "    while i < y {\n"
            "        acc = (acc *% 6364136223846793005_u64) +% 1442695040888963407_u64;\n"
            "        i = i +% 1_u64;\n"
            "    }\n"
            "    return acc;\n"
            "}\n"
            "fn icf_dup_b(a: u64, b: u64) -> u64 {\n"
            "    var acc = a ^ 0x9E3779B97F4A7C15_u64;\n"
            "    var i: u64 = 0_u64;\n"
            "    while i < b {\n"
            "        acc = (acc *% 6364136223846793005_u64) +% 1442695040888963407_u64;\n"
            "        i = i +% 1_u64;\n"
            "    }\n"
            "    return acc;\n"
            "}\n"
            "fn saxpy_loop(a: f32, x: *[f32], y: *mut [f32]) {\n"
            "    let n = if x.len < y.len { x.len } else { y.len };\n"
            "    var i: usize = 0_usize;\n"
            "    while i < n {\n"
            "        y[i] = @fma(a, x[i], y[i]);\n"
            "        i = i + 1_usize;\n"
            "    }\n"
            "}\n"
            "fn slp4_add(a: *[i32], b: *[i32], out: *mut [i32]) {\n"
            "    if a.len >= 4_usize && b.len >= 4_usize && out.len >= 4_usize {\n"
            "        let s0 = a[0_usize] +% b[0_usize];\n"
            "        let s1 = a[1_usize] +% b[1_usize];\n"
            "        let s2 = a[2_usize] +% b[2_usize];\n"
            "        let s3 = a[3_usize] +% b[3_usize];\n"
            "        out[0_usize] = s0;\n"
            "        out[1_usize] = s1;\n"
            "        out[2_usize] = s2;\n"
            "        out[3_usize] = s3;\n"
            "    }\n"
            "}\n"
            "fn scev_strided(buf: *[u32], rows: usize, stride: usize) -> u32 {\n"
            "    var sum: u32 = 0_u32;\n"
            "    var r: usize = 0_usize;\n"
            "    while r < rows {\n"
            "        let off = r *% stride;\n"
            "        if off < buf.len {\n"
            "            sum = sum +% buf[off];\n"
            "        }\n"
            "        r = r +% 1_usize;\n"
            "    }\n"
            "    return sum;\n"
            "}\n"
            "pub fn main() -> i32 {\n"
            "    var x: [19]f32 = [1.0_f32; 19];\n"
            "    var y: [19]f32 = [2.0_f32; 19];\n"
            "    x[18_usize] = 3.0_f32;\n"
            "    saxpy_loop(2.0_f32, &x, &mut y);\n"
            "    let a4: [4]i32 = [1_i32, 2_i32, 3_i32, 4_i32];\n"
            "    let b4: [4]i32 = [10_i32, 20_i32, 30_i32, 40_i32];\n"
            "    var o4: [4]i32 = [0_i32; 4];\n"
            "    slp4_add(&a4, &b4, &mut o4);\n"
            "    let ubuf: [8]u32 = [1_u32, 2_u32, 3_u32, 4_u32, 5_u32, 6_u32, 7_u32, 8_u32];\n"
            "    let sc = scev_strided(&ubuf, 4_usize, 2_usize);\n"
            "    let h = (icf_dup_a(7_u64, 5_u64) ^ icf_dup_b(7_u64, 5_u64)) | (icf_dup_a(9_u64, 3_u64) ^ icf_dup_b(9_u64, 3_u64));\n"
            "    let h2 = icf_dup_a(11_u64, 4_u64) ^ icf_dup_b(11_u64, 4_u64);\n"
            "    if y[0_usize] == 4.0_f32 && y[18_usize] == 8.0_f32 && o4[3_usize] == 44_i32 && sc == 16_u32 && h == 0_u64 && h2 == 0_u64 {\n"
            "        return 0_i32;\n"
            "    }\n"
            "    return 1_i32;\n"
            "}\n"
        )
        b_rel = td_p / "optimizer_rel"
        b_oz = td_p / "optimizer_oz"
        r_int = run_cmd([eonc, "run", "--interp", str(src_opt)])
        assert r_int.returncode == 0, f"optimizer interp failed:\n{r_int.stderr}"
        r_rel = run_cmd([eonc, "build", "--release", "--verify-opt", str(src_opt), "-o", str(b_rel)])
        assert r_rel.returncode == 0, f"optimizer --release failed:\n{r_rel.stderr}"
        assert subprocess.run([str(b_rel)]).returncode == 0
        r_oz = run_cmd([eonc, "build", "-Oz", "--verify-opt", str(src_opt), "-o", str(b_oz)])
        assert r_oz.returncode == 0, f"optimizer -Oz failed:\n{r_oz.stderr}"
        assert subprocess.run([str(b_oz)]).returncode == 0
        # Dead-strip check: `dead_giant_fn` must be absent from symbol table
        rd_sym = run_cmd(["objdump", "-t", str(b_rel)])
        assert rd_sym.returncode == 0
        assert "dead_giant_fn" not in rd_sym.stdout, "Linker GC failed to dead-strip unreachable `dead_giant_fn`!"
        # With -Oz, `icf_dup_a` and `icf_dup_b` are identical and must have the same address.
        rd_oz = run_cmd(["objdump", "-t", str(b_oz)])
        assert rd_oz.returncode == 0
        icf_addrs = {}
        for line in rd_oz.stdout.splitlines():
            for fn_nm in ("icf_dup_a", "icf_dup_b"):
                if line.endswith("__" + fn_nm):
                    icf_addrs[fn_nm] = line.split()[0]
        assert len(icf_addrs) == 2 and icf_addrs["icf_dup_a"] == icf_addrs["icf_dup_b"], (
            f"Safe ICF failed to fold identical functions in -Oz: {icf_addrs}"
        )
        # -Oz vs --release size check on a multi-function program (`05_ecs_physics`)
        ecs_rel = td_p / "ecs_rel"
        ecs_oz = td_p / "ecs_oz"
        r_er = run_cmd([eonc, "build", "--release", str(ROOT / "bench/05_ecs_physics/main.eon"), "-o", str(ecs_rel)])
        r_ez = run_cmd([eonc, "build", "-Oz", str(ROOT / "bench/05_ecs_physics/main.eon"), "-o", str(ecs_oz)])
        assert r_er.returncode == 0 and r_ez.returncode == 0, f"ecs build failed: {r_er.stderr}\n{r_ez.stderr}"
        assert ecs_oz.stat().st_size < ecs_rel.stat().st_size, (
            f"-Oz ({ecs_oz.stat().st_size}) not smaller than --release ({ecs_rel.stat().st_size})"
        )

        # 2. DBM Ergonomics: min(a.len, b.len), min(a.len, 16), base+k<len, base+%k<len, SliceSub, StrAsBytes, UnwrapOptional
        src_dbm = td_p / "bounds.eon"
        src_dbm.write_text(
            "module test.bounds;\n"
            "fn test_ergonomics(a: *[i32], b: *[i32], s: *str, base: usize, k: usize) -> i32 ! BoundsError {\n"
            "    var total: i32 = 0_i32;\n"
            "    let n = if a.len < b.len { a.len } else { b.len };\n"
            "    var i: usize = 0_usize;\n"
            "    while i < n {\n"
            "        total = total +% a[i] +% b[i];\n"
            "        i = i + 1_usize;\n"
            "    }\n"
            "    let cap16 = if a.len < 16_usize { a.len } else { 16_usize };\n"
            "    var j: usize = 0_usize;\n"
            "    while j < cap16 {\n"
            "        total = total +% a[j];\n"
            "        j = j + 1_usize;\n"
            "    }\n"
            "    if base <= a.len && base + 4_usize <= a.len {\n"
            "        total = total +% a[base + 3_usize];\n"
            "        let tile = try a.sub(base, base + 4_usize);\n"
            "        total = total +% tile[0_usize] +% tile[3_usize];\n"
            "    }\n"
            "    if base +% k < a.len {\n"
            "        total = total +% a[base +% k];\n"
            "    }\n"
            "    let sb = s.as_bytes();\n"
            "    if s.len > 0_usize {\n"
            "        total = total +% sb[0_usize].widen.[i32]();\n"
            "    }\n"
            "    let opt_a: ?*[i32] = a;\n"
            "    if a.len > 0_usize {\n"
            "        if let ua = opt_a {\n"
            "            total = total +% ua[0_usize];\n"
            "        }\n"
            "    }\n"
            "    return total;\n"
            "}\n"
            "pub fn main() -> i32 ! BoundsError {\n"
            "    let xs: [6]i32 = [1_i32, 2_i32, 3_i32, 4_i32, 5_i32, 6_i32];\n"
            "    let ys: [4]i32 = [10_i32, 20_i32, 30_i32, 40_i32];\n"
            "    let r = try test_ergonomics(&xs, &ys, \"A\", 1_usize, 2_usize);\n"
            "    return if r == 213_i32 { 0_i32 } else { 1_i32 };\n"
            "}\n"
        )
        b_dbm = td_p / "bounds"
        r_dbm = run_cmd([eonc, "build", "--release", str(src_dbm), "-o", str(b_dbm)])
        assert r_dbm.returncode == 0, f"bounds ergonomics failed:\n{r_dbm.stderr}"
        assert subprocess.run([str(b_dbm)]).returncode == 0

        # 3. Contextual ZM-07 off-by-one diagnostic check
        src_obo = td_p / "off_by_one.eon"
        src_obo.write_text(
            "module test.off_by_one;\n"
            "pub fn bad(a: *[i32], i: usize) -> i32 {\n"
            "    if i <= a.len {\n"
            "        return a[i];\n"
            "    }\n"
            "    return 0_i32;\n"
            "}\n"
            "pub fn main() -> i32 { return 0_i32; }\n"
        )
        r_obo = run_cmd([eonc, "check", str(src_obo)])
        assert r_obo.returncode != 0 and "off-by-one" in (r_obo.stdout + r_obo.stderr), (
            f"Expected contextual off-by-one ZM-07 help, got:\n{r_obo.stdout}\n{r_obo.stderr}"
        )

        # A signed-to-unsigned bitcast preserves the range only when it fits.
        cast = td_p / "index_cast.eon"
        for guard in ("n >= 0_i32 && ", ""):
            cast.write_text(
                "module test.index_cast;\n"
                "pub fn lookup(n: i32) -> u8 {\n"
                "    let a: [4]u8 = [0_u8; 4];\n"
                f"    if {guard}n < 4_i32 {{ return a[n.bitcast.[u32]().widen.[usize]()]; }}\n"
                "    return 0_u8;\n"
                "}\n"
            )
            result = run_cmd([eonc, "check", str(cast)])
            if guard:
                assert result.returncode == 0, result
            else:
                assert result.returncode != 0 and "E0107" in result.stderr, result

    print("[PASS] Optimizer, -Oz, removal of unused and duplicate functions, bounds proofs")


def test_cli_install(eonc: str):
    """Install to a private directory and preserve argv, cwd and other executables."""
    with tempfile.TemporaryDirectory(prefix="eon local ") as td:
        folder = Path(td)
        install = [sys.executable, str(ROOT / "tools/install_cli.py"), "--bin-dir", td]
        for _ in range(2):
            assert run_cmd(install).returncode == 0
        launcher = folder / "eon"
        (folder / "test case.eon").write_text("module demo; pub fn main() -> i32 { return 7_i32; }\n")
        child = subprocess.run([launcher, "run", "test case.eon"], cwd=folder,
                               env=dict(os.environ, EONC=eonc), capture_output=True, text=True)
        assert child.returncode == 7, child
        launcher.unlink()
        launcher.write_text("unrelated command")
        assert run_cmd(install).returncode != 0 and launcher.read_text() == "unrelated command"
        launcher.unlink()
        launcher.symlink_to(folder / "missing")
        assert run_cmd(install).returncode != 0 and launcher.is_symlink()
    print("[PASS] Installation of the eon command")


def test_project_cli(eonc: str):
    """Run the selected build.eon target with literal argv and propagate its exit status."""
    with tempfile.TemporaryDirectory(prefix="eon project ") as td:
        root = Path(td)
        for command in ("build", "run"):
            missing = run_cmd([eonc, command], cwd=root)
            assert missing.returncode == 1 and "build.eon" in missing.stderr, missing
            help_text = run_cmd([eonc, command, "--help"], cwd=root)
            assert help_text.returncode == 0 and "--bin" in help_text.stderr, help_text
        for args in (["--bin"], ["--bin="], ["--native", "--interp"]):
            error = run_cmd([eonc, "run", *args], cwd=root)
            assert error.returncode == 1 and error.stderr, error
        single = root / "file.eon"
        single.write_text("module single; pub fn main() -> i32 { return 12_i32; }\n")
        for flags in ([], ["--interp"]):
            result = run_cmd([eonc, "run", *flags, str(single)], cwd=root)
            assert result.returncode == 12, result

        app = root / "apps" / "demo"
        (app / "src").mkdir(parents=True)
        (app / "lib").mkdir()
        (app / "lib/helper.eon").write_text("module demo.helper; pub fn value() -> i32 { return 1_i32; }\n")
        manifest = app / "build.eon"
        plan = (
            'module demo.build; pub fn build(b: *mut BuildCap) {\n'
            '    b.set_out_dir("artifacts");\n'
            '    b.add_lib("helper", "lib");\n'
            '    b.add_exe("first", "src");\n'
        )
        manifest.write_text(plan + "}\n")
        source = app / "src/main.eon"
        source.write_text(
            'module demo.main; import std.rt;\n'
            'pub fn main(env: *mut Env) -> i32 {\n'
            '    if env.args.len() > 2_usize && !env.fs.is_dir("apps/demo") { return 73_i32; }\n'
            '    if env.args.len() == 2_usize {\n'
            '        var buf: [1]u8 = [0_u8; 1];\n'
            '        if rt.read_stdin(&mut buf) != 1_usize || buf[0_usize] != 88_u8 { return 7_i32; }\n'
            '    }\n'
            '    rt.print_str("child:");\n'
            '    var i: usize = 1_usize;\n'
            '    while i < env.args.len() {\n'
            '        if let arg = env.args.get(i) { rt.print_str(arg); rt.print_str("|"); }\n'
            '        i = i +% 1_usize;\n'
            '    }\n'
            '    rt.print_str("\\n"); return 37_i32;\n'
            '}\n'
        )
        out = app / "artifacts"
        built = run_cmd([eonc, "build"], cwd=root)
        assert built.returncode == 0 and (out / "first").is_file() and (out / "helper.emi").is_file(), built
        for flags, reason in ((["--interp"], "--interp"), (["--target=aarch64-linux"], "non-host"),
                              (["--bin", "helper"], "helper"), (["--bin=first", "--bin=first"], "--bin")):
            refused = run_cmd([eonc, "run", *flags], cwd=root)
            assert refused.returncode == 1 and reason in refused.stderr, refused
        argv = ["--bin", "two words", "", "$(touch injected)"]
        result = run_cmd([eonc, "run", "--release", "--", *argv], cwd=root)
        assert result.returncode == 37 and "child:" + "|".join(argv) + "|" in result.stdout.splitlines(), result
        assert not list(root.rglob("injected"))

        # Rebuilding must leave the running image intact, even across profiles.
        first = out / "first"
        with subprocess.Popen([str(first), "hold"], cwd=app, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as held:
            try:
                previous = first.stat().st_ino
                rebuilt = run_cmd([eonc, "run"], cwd=app)
                assert rebuilt.returncode == 37 and held.poll() is None, rebuilt
                assert first.stat().st_ino != previous
                held.communicate(b"X", timeout=5)
                assert held.returncode == 37
            finally:
                if held.poll() is None:
                    held.kill()
        # A failed publication must leave the destination untouched and clean up.
        first.unlink()
        first.mkdir()
        refused = run_cmd([eonc, "run"], cwd=app)
        assert refused.returncode == 1 and first.is_dir() and "child:" not in refused.stdout, refused
        assert not list(out.glob(".eon-tmp-*"))
        first.rmdir()
        compiled = run_cmd([eonc, "build", "--release", "--bin=first"], cwd=app)
        assert compiled.returncode == 0 and first.is_file(), compiled

        (app / "other").mkdir()
        (app / "other/main.eon").write_text("module demo.other; pub fn main() -> i32 { return 41_i32; }\n")
        manifest.write_text(plan + '    b.add_exe("second", "other");\n}\n')
        ambiguous = run_cmd([eonc, "run"], cwd=app)
        assert ambiguous.returncode == 1 and "--bin" in ambiguous.stdout + ambiguous.stderr, ambiguous
        missing = run_cmd([eonc, "run", "--bin", "missing"], cwd=app)
        assert missing.returncode == 1 and "missing" in missing.stdout + missing.stderr, missing
        (out / "first").unlink()
        selected = run_cmd([eonc, "build", "--bin", "second"], cwd=app)
        assert selected.returncode == 0 and (out / "second").is_file() and not (out / "first").exists(), selected
        shutil.copytree(app, root / "apps/another", ignore=shutil.ignore_patterns("artifacts"))
        for cmd in ("build", "run"):
            result = run_cmd([eonc, cmd], cwd=root)
            assert result.returncode == 1 and "apps" in result.stdout + result.stderr, result
        for path, name, rc in ((app, "second", 41), (manifest, "first", 37)):
            result = run_cmd([eonc, "run", "--bin", name, str(path)], cwd=root)
            assert result.returncode == rc, result

        # A failed rebuild must never execute the previous successful artifact.
        assert (out / "first").is_file()
        source.write_text("module demo.main; pub fn main(\n")
        failed = run_cmd([eonc, "run", "--bin", "first"], cwd=app)
        assert failed.returncode == 1 and "child:" not in failed.stdout, failed
        manifest.write_text('module demo.build; pub fn build(b: *mut BuildCap) { b.add_lib("helper", "lib"); }\n')
        only_lib = run_cmd([eonc, "run"], cwd=app)
        assert only_lib.returncode == 1 and "no executable" in only_lib.stderr, only_lib
        # A local manifest wins even with multiple child applications.
        (root / "build.eon").write_text(
            'module build; pub fn build(b: *mut BuildCap) { b.add_exe("local", "file.eon"); }\n'
        )
        result = run_cmd([eonc, "run", "--bin=local"], cwd=root)
        assert result.returncode == 12, result

    print("[PASS] Project discovery, --bin, program arguments and exit status")


def test_packages(eonc: str):
    """Dependencies, eon.lock, library archives, allow_hal, cycles and changes of single methods."""
    with tempfile.TemporaryDirectory(prefix="eon_packages_") as td:
        td_p = Path(td)

        # 1. Multi-package transitive graph: app -> mathlib -> coreutil + .emi library build
        (td_p / "coreutil" / "src").mkdir(parents=True)
        (td_p / "coreutil" / "build.eon").write_text(
            "module coreutil.build;\n"
            "pub fn build(b: *mut BuildCap) {\n"
            "    b.set_out_dir(\"out\");\n"
            "    b.add_lib(\"coreutil\", \"src\");\n"
            "}\n"
        )
        (td_p / "coreutil" / "src" / "util.eon").write_text(
            "module coreutil.util;\n"
            "pub fn base_val() -> i32 { return 10_i32; }\n"
        )

        (td_p / "mathlib" / "src").mkdir(parents=True)
        (td_p / "mathlib" / "build.eon").write_text(
            "module mathlib.build;\n"
            "pub fn build(b: *mut BuildCap) {\n"
            "    b.set_out_dir(\"out\");\n"
            "    b.add_dep(\"coreutil\", \"../coreutil\");\n"
            "    b.add_lib(\"mathlib\", \"src\");\n"
            "}\n"
        )
        (td_p / "mathlib" / "src" / "math.eon").write_text(
            "module mathlib.math;\n"
            "import coreutil.util;\n"
            "pub fn compute() -> i32 { return util.base_val() +% 32_i32; }\n"
        )

        (td_p / "app" / "src").mkdir(parents=True)
        (td_p / "app" / "build.eon").write_text(
            "module app.build;\n"
            "pub fn build(b: *mut BuildCap) {\n"
            "    b.set_out_dir(\"out\");\n"
            "    b.add_dep(\"mathlib\", \"../mathlib\");\n"
            "    b.add_exe(\"app\", \"src\");\n"
            "}\n"
        )
        (td_p / "app" / "src" / "main.eon").write_text(
            "module app.main;\n"
            "import mathlib.math;\n"
            "pub fn main() -> i32 {\n"
            "    return if math.compute() == 42_i32 { 0_i32 } else { 1_i32 };\n"
            "}\n"
        )

        # Build .emi library directly
        r_lib = run_cmd([eonc, "build", "--release", str(td_p / "mathlib")], cwd=td_p)
        assert r_lib.returncode == 0, f"mathlib .emi build failed:\n{r_lib.stdout}\n{r_lib.stderr}"
        emi_file = td_p / "mathlib" / "out" / "mathlib.emi"
        assert emi_file.exists(), "expected mathlib/out/mathlib.emi"
        assert emi_file.read_bytes()[:4] == b"EOMI", "mathlib.emi missing EOMI magic header"

        # Build app with transitive deps and deterministic eon.lock
        r_app1 = run_cmd([eonc, "build", "--release", str(td_p / "app")], cwd=td_p)
        assert r_app1.returncode == 0, f"app build failed:\n{r_app1.stdout}\n{r_app1.stderr}"
        assert subprocess.run([str(td_p / "app" / "out" / "app")]).returncode == 0
        lock_file = td_p / "app" / "eon.lock"
        assert lock_file.exists(), "expected app/eon.lock to be generated"
        lock1 = lock_file.read_text()
        assert 'name = "coreutil"' in lock1 and 'name = "mathlib"' in lock1, f"unexpected eon.lock:\n{lock1}"
        assert lock1.index('name = "coreutil"') < lock1.index('name = "mathlib"'), "eon.lock entries not sorted"

        r_app2 = run_cmd([eonc, "build", "--release", str(td_p / "app")], cwd=td_p)
        assert r_app2.returncode == 0, f"app rebuild failed:\n{r_app2.stderr}"
        lock2 = lock_file.read_text()
        assert lock1 == lock2, "eon.lock is not deterministic across repeated builds"
        r_run = run_cmd([eonc, "run"], cwd=td_p / "app")
        assert r_run.returncode == 0 and lock_file.read_text() == lock1, r_run
        r_no_exe = run_cmd([eonc, "run"], cwd=td_p / "mathlib")
        assert r_no_exe.returncode == 1 and r_no_exe.stdout + r_no_exe.stderr, r_no_exe

        # 2. Per-package allow_hal enforcement (cannot escalate @hal without root build.eon approval)
        (td_p / "haldep" / "src").mkdir(parents=True)
        (td_p / "haldep" / "build.eon").write_text(
            "module haldep.build;\n"
            "pub fn build(b: *mut BuildCap) {\n"
            "    b.allow_hal(\"haldep.hw\");\n"
            "    b.add_lib(\"haldep\", \"src\");\n"
            "}\n"
        )
        (td_p / "haldep" / "src" / "hw.hal.eon").write_text(
            "module haldep.hw @hal;\n"
            "pub fn ping() -> i32 { return 7_i32; }\n"
        )
        (td_p / "halroot" / "src").mkdir(parents=True)
        (td_p / "halroot" / "src" / "main.eon").write_text(
            "module halroot.main;\n"
            "import haldep.hw;\n"
            "pub fn main() -> i32 { return if hw.ping() == 7_i32 { 0_i32 } else { 1_i32 }; }\n"
        )
        (td_p / "halroot" / "build.eon").write_text(
            "module halroot.build;\n"
            "pub fn build(b: *mut BuildCap) {\n"
            "    b.add_dep(\"haldep\", \"../haldep\");\n"
            "    b.add_exe(\"halroot\", \"src\");\n"
            "}\n"
        )
        r_deny = run_cmd([eonc, "build", "--release", str(td_p / "halroot")], cwd=td_p)
        assert r_deny.returncode != 0 and "not authorized in root build.eon" in (r_deny.stdout + r_deny.stderr), (
            f"Expected allow_hal escalation rejection, got rc={r_deny.returncode}:\n{r_deny.stdout}\n{r_deny.stderr}"
        )

        # Allow it with allow_hal in the build.eon of the program -> success
        (td_p / "halroot" / "build.eon").write_text(
            "module halroot.build;\n"
            "pub fn build(b: *mut BuildCap) {\n"
            "    b.allow_hal(\"haldep.hw\");\n"
            "    b.add_dep(\"haldep\", \"../haldep\");\n"
            "    b.add_exe(\"halroot\", \"src\");\n"
            "}\n"
        )
        r_allow = run_cmd([eonc, "build", "--release", str(td_p / "halroot")], cwd=td_p)
        assert r_allow.returncode == 0, f"Authorized halroot build failed:\n{r_allow.stdout}\n{r_allow.stderr}"
        assert subprocess.run([str(td_p / "halroot" / "out" / "halroot")]).returncode == 0

        # 3. Dependency cycle detection
        (td_p / "cyca" / "src").mkdir(parents=True)
        (td_p / "cycb" / "src").mkdir(parents=True)
        (td_p / "cyca" / "build.eon").write_text(
            "module cyca.build;\n"
            "pub fn build(b: *mut BuildCap) { b.add_dep(\"cycb\", \"../cycb\"); b.add_exe(\"cyca\", \"src\"); }\n"
        )
        (td_p / "cycb" / "build.eon").write_text(
            "module cycb.build;\n"
            "pub fn build(b: *mut BuildCap) { b.add_dep(\"cyca\", \"../cyca\"); b.add_lib(\"cycb\", \"src\"); }\n"
        )
        (td_p / "cyca" / "src" / "main.eon").write_text("module cyca.main;\npub fn main() -> i32 { return 0_i32; }\n")
        (td_p / "cycb" / "src" / "lib.eon").write_text("module cycb.lib;\npub fn f() -> i32 { return 1_i32; }\n")
        r_cyc = run_cmd([eonc, "build", "--release", str(td_p / "cyca")], cwd=td_p)
        assert r_cyc.returncode != 0 and "dependency cycle" in (r_cyc.stdout + r_cyc.stderr), (
            f"Expected dependency cycle error, got rc={r_cyc.returncode}:\n{r_cyc.stdout}\n{r_cyc.stderr}"
        )

        # 4. Item-level impl method .emi stub diff
        impl_dir = td_p / "impl_inc"
        impl_dir.mkdir()
        ctr_path = impl_dir / "ctr.eon"
        main_path = impl_dir / "main.eon"
        cache_dir = impl_dir / "cache"
        out_bin = impl_dir / "ctr_app"
        ctr_path.write_text(
            "module inc.ctr;\n"
            "pub struct Counter { pub v: i32; }\n"
            "impl Counter {\n"
            "    fn step(self: *Self) -> i32 { return if self.v >= 0_i32 { 1_i32 } else { 0_i32 }; }\n"
            "    pub fn inc(self: *mut Self) -> i32 {\n"
            "        self.v = self.v +% self.step();\n"
            "        return self.v;\n"
            "    }\n"
            "}\n"
        )
        main_path.write_text(
            "module inc.main;\n"
            "import inc.ctr;\n"
            "pub fn main() -> i32 {\n"
            "    var c = ctr.Counter.{ v: 10_i32 };\n"
            "    return c.inc();\n"
            "}\n"
        )
        r_i1 = run_cmd([eonc, "build", "--release", "--emi-cache", str(cache_dir), str(ctr_path), str(main_path), "-o", str(out_bin)], cwd=impl_dir)
        assert r_i1.returncode == 0, f"impl cold build failed:\n{r_i1.stderr}"
        assert subprocess.run([str(out_bin)]).returncode == 11

        # Add a new pub method + mutate private impl method
        ctr_path.write_text(
            "module inc.ctr;\n"
            "pub struct Counter { pub v: i32; }\n"
            "impl Counter {\n"
            "    fn step(self: *Self) -> i32 { return if self.v >= 0_i32 { 12_i32 } else { 0_i32 }; }\n"
            "    pub fn inc(self: *mut Self) -> i32 {\n"
            "        self.v = self.v +% self.step();\n"
            "        return self.v;\n"
            "    }\n"
            "    pub fn bonus(self: *Self) -> i32 { return self.v +% 5_i32; }\n"
            "}\n"
        )
        r_i2 = run_cmd([eonc, "build", "--release", "--emi-cache", str(cache_dir), str(ctr_path), str(main_path), "-o", str(out_bin)], cwd=impl_dir)
        assert r_i2.returncode == 0, f"impl additive/private rebuild failed:\n{r_i2.stderr}"
        assert subprocess.run([str(out_bin)]).returncode == 22

        # Change the signature of a public method but not its calls -> error
        ctr_path.write_text(
            "module inc.ctr;\n"
            "pub struct Counter { pub v: i32; }\n"
            "impl Counter {\n"
            "    fn step(self: *Self) -> i32 { return if self.v >= 0_i32 { 12_i32 } else { 0_i32 }; }\n"
            "    pub fn inc(self: *mut Self, delta: i32) -> i32 {\n"
            "        self.v = self.v +% delta +% self.step();\n"
            "        return self.v;\n"
            "    }\n"
            "}\n"
        )
        r_i3 = run_cmd([eonc, "build", "--release", "--emi-cache", str(cache_dir), str(ctr_path), str(main_path), "-o", str(out_bin)], cwd=impl_dir)
        assert r_i3.returncode != 0, "Expected breaking impl method signature edit to fail build!"

    print("[PASS] Packages: dependencies, eon.lock, library archives, allow_hal, cycles, changed methods")


def test_core_and_std(eonc: str):
    """Parts of core and std, in release and sanitizer builds."""
    with tempfile.TemporaryDirectory(prefix="eon_std_") as td:
        td_p = Path(td)

        # 1. Pure freestanding core/ test (0 @hal, 0 raw, 0 heap)
        core_src = td_p / "core_test.eon"
        core_src.write_text(
            "module test.core_test;\n"
            "import core.math;\n"
            "import core.math_vec;\n"
            "import core.color;\n"
            "import core.fmt;\n"
            "import core.str;\n"
            "fn check_eq(buf: *[u8], n: usize, expected: *str) -> bool {\n"
            "    let sl = buf.sub(0_usize, n) catch { return false; };\n"
            "    return str.bytes_eq(sl, expected.as_bytes());\n"
            "}\n"
            "pub fn main() -> i32 {\n"
            "    // Vec2/Vec3/Vec4 + Bounds + Mat4\n"
            "    let a = math_vec.Vec2.new(3.0_f32, 4.0_f32);\n"
            "    if math.abs_f32(a.len() - 5.0_f32) > 1.0e-5_f32 { return 1_i32; }\n"
            "    let n2 = a.normalize();\n"
            "    if math.abs_f32(n2.len() - 1.0_f32) > 1.0e-5_f32 { return 2_i32; }\n"
            "    let c3 = math_vec.Vec3.new(1.0_f32, 0.0_f32, 0.0_f32).cross(math_vec.Vec3.new(0.0_f32, 1.0_f32, 0.0_f32));\n"
            "    if math.abs_f32(c3.z - 1.0_f32) > 1.0e-5_f32 { return 3_i32; }\n"
            "    let v4 = math_vec.Vec4.from_f32x4(math_vec.Vec4.new(1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32).to_f32x4());\n"
            "    if math.abs_f32(v4.dot(math_vec.Vec4.splat(1.0_f32)) - 10.0_f32) > 1.0e-5_f32 { return 4_i32; }\n"
            "    let b1 = math_vec.Bounds.from_xywh(10.0_f32, 20.0_f32, 100.0_f32, 50.0_f32);\n"
            "    let b2 = math_vec.Bounds.from_xywh(50.0_f32, 30.0_f32, 100.0_f32, 50.0_f32);\n"
            "    if !b1.contains(math_vec.Point.new(25.0_f32, 25.0_f32)) { return 5_i32; }\n"
            "    let bi = b1.intersect(b2);\n"
            "    if math.abs_f32(bi.size.width - 60.0_f32) > 1.0e-4_f32 || math.abs_f32(bi.size.height - 40.0_f32) > 1.0e-4_f32 { return 6_i32; }\n"
            "    let t = math_vec.Mat4.translate(10.0_f32, 20.0_f32, 0.0_f32);\n"
            "    let s = math_vec.Mat4.scale(2.0_f32, 3.0_f32, 1.0_f32);\n"
            "    let ts = t.mul(&s);\n"
            "    let pt = ts.mul_point2d(math_vec.Point.new(5.0_f32, 4.0_f32));\n"
            "    if math.abs_f32(pt.x - 20.0_f32) > 1.0e-4_f32 || math.abs_f32(pt.y - 32.0_f32) > 1.0e-4_f32 { return 7_i32; }\n"
            "    // Color conversions\n"
            "    let col = color.Rgba.from_hex_rgb(0x3366CC_u32);\n"
            "    let h = col.to_hsla();\n"
            "    let rt = h.to_rgba();\n"
            "    if math.abs_f32(rt.r - col.r) > 0.01_f32 || math.abs_f32(rt.g - col.g) > 0.01_f32 || math.abs_f32(rt.b - col.b) > 0.01_f32 { return 8_i32; }\n"
            "    let lin = col.to_linear().from_linear();\n"
            "    if math.abs_f32(lin.r - col.r) > 0.005_f32 || math.abs_f32(lin.b - col.b) > 0.005_f32 { return 9_i32; }\n"
            "    let over = color.Rgba.new(1.0_f32, 0.0_f32, 0.0_f32, 0.5_f32).blend_over(color.Rgba.new(0.0_f32, 0.0_f32, 1.0_f32, 1.0_f32));\n"
            "    if math.abs_f32(over.r - 0.5_f32) > 0.01_f32 || math.abs_f32(over.b - 0.5_f32) > 0.01_f32 { return 10_i32; }\n"
            "    if color.Rgba.from_u8(0x11_u8, 0x22_u8, 0x33_u8, 0xFF_u8).to_rgba8_u32() != 0xFF332211_u32 { return 11_i32; }\n"
            "    // Allocation-free fmt\n"
            "    var buf: [64]u8 = [0_u8; 64];\n"
            "    let n_i = fmt.format_i64(&mut buf, -9223372036854775807_i64 -% 1_i64);\n"
            "    if !check_eq(&buf, n_i, \"-9223372036854775808\") { return 12_i32; }\n"
            "    let n_h = fmt.format_hex_u64(&mut buf, 0xBEEF_u64, true, 8_usize);\n"
            "    if !check_eq(&buf, n_h, \"0000BEEF\") { return 13_i32; }\n"
            "    let n_b = fmt.format_bin_u64(&mut buf, 0xA5_u64, 8_usize, true);\n"
            "    if !check_eq(&buf, n_b, \"1010 0101\") { return 14_i32; }\n"
            "    let n_o = fmt.format_oct_u64(&mut buf, 493_u64, 4_usize);\n"
            "    if !check_eq(&buf, n_o, \"0755\") { return 15_i32; }\n"
            "    let n_f = fmt.format_f64_fixed(&mut buf, -3.14159_f64, 3_usize);\n"
            "    if !check_eq(&buf, n_f, \"-3.142\") { return 16_i32; }\n"
            "    let n_c1 = fmt.format_f64_compact(&mut buf, 42.5000_f64, 6_usize);\n"
            "    if !check_eq(&buf, n_c1, \"42.5\") { return 17_i32; }\n"
            "    let n_c2 = fmt.format_f64_compact(&mut buf, 100.0_f64, 6_usize);\n"
            "    if !check_eq(&buf, n_c2, \"100\") { return 18_i32; }\n"
            "    let n_c3 = fmt.format_f64_compact(&mut buf, 1.25e14_f64, 6_usize);\n"
            "    if !check_eq(&buf, n_c3, \"1.25e+14\") { return 19_i32; }\n"
            "    return 0_i32;\n"
            "}\n"
        )
        core_bin = td_p / "core_test"
        r_c = run_cmd([eonc, "build", "--release", "--audit-tcb", str(core_src), "-o", str(core_bin)])
        assert r_c.returncode == 0, f"core_test build failed:\n{r_c.stdout}\n{r_c.stderr}"
        assert "files: 0" in r_c.stdout and "raw_lines: 0" in r_c.stdout, f"core/ leaked HAL/raw:\n{r_c.stdout}"
        rc_c = subprocess.run([str(core_bin)]).returncode
        assert rc_c == 0, f"core_test exited {rc_c}"

        # 2. OS std/{time,fs,sync,net,dl} test under BOTH --release and --sanitize
        std_src = td_p / "std_test.eon"
        tmp_f1 = str(td_p / "io_a.txt")
        tmp_f2 = str(td_p / "io_b.txt")
        std_src.write_text(
            "module test.std_test;\n"
            "import core.str;\n"
            "import std.time;\n"
            "import std.fs;\n"
            "import std.sync;\n"
            "import std.net;\n"
            "import std.dl;\n"
            "fn check_time(clock: *ClockCap) -> i32 {\n"
            "    let t0 = time.Instant.now(clock);\n"
            "    let m0 = time.Instant.now_monotonic();\n"
            "    time.sleep_ms(5_u64);\n"
            "    if t0.elapsed(clock).as_millis() < 3_u64 { return 1_i32; }\n"
            "    if m0.elapsed_monotonic().as_millis() < 3_u64 { return 2_i32; }\n"
            "    if time.WallTime.now_utc().unix_secs() < 1700000000_i64 { return 3_i32; }\n"
            "    return 0_i32;\n"
            "}\n"
            "fn write_sample(fscap: *FsCap, p1: *str) -> !IoError {\n"
            "    var fw = try fs.File.create_write(fscap, p1);\n"
            "    errdefer fw.close();\n"
            "    try fw.write_all(\"hello-eon!\".as_bytes());\n"
            "    try fw.sync_all();\n"
            "    fw.close();\n"
            "    return;\n"
            "}\n"
            "fn read_tail(fscap: *FsCap, p1: *str) -> i32 ! IoError {\n"
            "    var fr = try fs.File.open_read(fscap, p1);\n"
            "    errdefer fr.close();\n"
            "    let _ = try fr.seek(6_i64, fs.SEEK_SET);\n"
            "    var rbuf: [16]u8 = [0_u8; 16];\n"
            "    let nr = try fr.read(&mut rbuf);\n"
            "    fr.close();\n"
            "    if nr != 4_usize { return 5_i32; }\n"
            "    let tail = rbuf.sub(0_usize, nr) catch { return 6_i32; };\n"
            "    if !str.bytes_eq(tail, \"eon!\".as_bytes()) { return 7_i32; }\n"
            "    return 0_i32;\n"
            "}\n"
            "fn check_fs(fscap: *FsCap, p1: *str, p2: *str) -> i32 ! IoError {\n"
            "    try write_sample(fscap, p1);\n"
            "    let st = try fs.stat_path(fscap, p1);\n"
            "    if !st.is_file || st.size != 10_u64 { return 4_i32; }\n"
            "    let rc = try read_tail(fscap, p1);\n"
            "    if rc != 0_i32 { return rc; }\n"
            "    try fs.rename_path(fscap, p1, p2);\n"
            "    if fs.exists(fscap, p1) || !fs.exists(fscap, p2) { return 8_i32; }\n"
            "    try fs.remove_file(fscap, p2);\n"
            "    if fs.exists(fscap, p2) { return 9_i32; }\n"
            "    return 0_i32;\n"
            "}\n"
            "fn check_sync(alloc: *mut AllocCap) -> i32 ! OutOfMemory {\n"
            "    var mu = sync.Mutex.new();\n"
            "    let g1 = mu.lock();\n"
            "    if let g2 = mu.try_lock() { g2.unlock(&mut mu); g1.unlock(&mut mu); return 10_i32; }\n"
            "    g1.unlock(&mut mu);\n"
            "    var rw = sync.RwLock.new();\n"
            "    let rg1 = rw.read_lock();\n"
            "    let rg2 = rw.read_lock();\n"
            "    if let wg = rw.try_write_lock() { wg.unlock(&mut rw); rg2.unlock(&mut rw); rg1.unlock(&mut rw); return 11_i32; }\n"
            "    rg2.unlock(&mut rw);\n"
            "    rg1.unlock(&mut rw);\n"
            "    let wg = rw.write_lock();\n"
            "    wg.unlock(&mut rw);\n"
            "    var ch = try sync.Channel.[u64].init(alloc, 4_usize, 0_u64);\n"
            "    if !ch.try_send(111_u64) || !ch.try_send(222_u64) { ch.destroy(alloc); return 12_i32; }\n"
            "    let v1 = ch.try_recv() orelse 0_u64;\n"
            "    let v2 = ch.recv() orelse 0_u64;\n"
            "    ch.close();\n"
            "    if v1 != 111_u64 || v2 != 222_u64 || ch.try_send(333_u64) { ch.destroy(alloc); return 13_i32; }\n"
            "    ch.destroy(alloc);\n"
            "    return 0_i32;\n"
            "}\n"
            "fn check_tcp(ncap: *NetCap) -> i32 ! IoError {\n"
            "    var lst = try net.TcpListener.bind(ncap, net.SocketAddrV4.new(net.Ipv4Addr.localhost(), 0_u16));\n"
            "    errdefer lst.close();\n"
            "    let laddr = try lst.local_addr();\n"
            "    var cli = try net.TcpStream.connect(ncap, laddr);\n"
            "    errdefer cli.close();\n"
            "    var srv = try lst.accept();\n"
            "    errdefer srv.close();\n"
            "    try cli.write_all(\"ping\".as_bytes());\n"
            "    var nbuf: [16]u8 = [0_u8; 16];\n"
            "    let rn = try srv.read(&mut nbuf);\n"
            "    try srv.write_all(\"pong\".as_bytes());\n"
            "    var cbuf: [16]u8 = [0_u8; 16];\n"
            "    let cn = try cli.read(&mut cbuf);\n"
            "    srv.close();\n"
            "    cli.close();\n"
            "    lst.close();\n"
            "    let s1 = nbuf.sub(0_usize, rn) catch { return 14_i32; };\n"
            "    let s2 = cbuf.sub(0_usize, cn) catch { return 15_i32; };\n"
            "    if !str.bytes_eq(s1, \"ping\".as_bytes()) || !str.bytes_eq(s2, \"pong\".as_bytes()) { return 16_i32; }\n"
            "    return 0_i32;\n"
            "}\n"
            "fn check_udp(ncap: *NetCap) -> i32 ! IoError {\n"
            "    var u1 = try net.UdpSocket.bind(ncap, net.SocketAddrV4.new(net.Ipv4Addr.localhost(), 0_u16));\n"
            "    errdefer u1.close();\n"
            "    var u2 = try net.UdpSocket.bind(ncap, net.SocketAddrV4.new(net.Ipv4Addr.localhost(), 0_u16));\n"
            "    errdefer u2.close();\n"
            "    let u2a = try u2.local_addr();\n"
            "    _ = try u1.send_to(\"udp42\".as_bytes(), u2a);\n"
            "    var ubuf: [16]u8 = [0_u8; 16];\n"
            "    let ur = try u2.recv_from(&mut ubuf);\n"
            "    u2.close();\n"
            "    u1.close();\n"
            "    let us = ubuf.sub(0_usize, ur.len) catch { return 17_i32; };\n"
            "    if !str.bytes_eq(us, \"udp42\".as_bytes()) { return 18_i32; }\n"
            "    return 0_i32;\n"
            "}\n"
            "fn check_dl() -> i32 ! IoError {\n"
            "    var missing_ok = false;\n"
            "    let mlib = dl.DynLib.open(\"libeon_does_not_exist_999.so\") catch {\n"
            "        missing_ok = true;\n"
            "        try dl.DynLib.open(\"libc.so.6\")\n"
            "    };\n"
            "    if !missing_ok { mlib.close(); return 19_i32; }\n"
            "    let abs_fp = mlib.sym(\"abs\") orelse 0_u64;\n"
            "    if abs_fp == 0_u64 { mlib.close(); return 20_i32; }\n"
            "    let abs_res = dl.call_c1(abs_fp, (-42_i64).bitcast.[u64]()).trunc.[i32]();\n"
            "    mlib.close();\n"
            "    if abs_res != 42_i32 { return 21_i32; }\n"
            "    return 0_i32;\n"
            "}\n"
            "pub fn main(env: *mut Env) -> i32 ! OutOfMemory | IoError {\n"
            "    let r1 = check_time(&env.clock);\n"
            "    if r1 != 0_i32 { return r1; }\n"
            f"    let r2 = try check_fs(&env.fs, \"{tmp_f1}\", \"{tmp_f2}\");\n"
            "    if r2 != 0_i32 { return r2; }\n"
            "    let r3 = try check_sync(&mut env.alloc);\n"
            "    if r3 != 0_i32 { return r3; }\n"
            "    let r4 = try check_tcp(&env.net);\n"
            "    if r4 != 0_i32 { return r4; }\n"
            "    let r5 = try check_udp(&env.net);\n"
            "    if r5 != 0_i32 { return r5; }\n"
            "    let r6 = try check_dl();\n"
            "    if r6 != 0_i32 { return r6; }\n"
            "    if env.alloc.live_allocs() != 0_usize { return 22_i32; }\n"
            "    return 0_i32;\n"
            "}\n"
        )
        for mode_flag, suffix in [("--release", "rel"), ("--sanitize", "san")]:
            out_b = td_p / f"std_test_{suffix}"
            r_s = run_cmd([eonc, "build", mode_flag, "-l", "c", str(std_src), "-o", str(out_b)])
            assert r_s.returncode == 0, f"std_test {mode_flag} build failed:\n{r_s.stdout}\n{r_s.stderr}"
            res_run = subprocess.run([str(out_b)], capture_output=True, text=True)
            assert res_run.returncode == 0, f"std_test {mode_flag} exited {res_run.returncode}:\n{res_run.stdout}\n{res_run.stderr}"

    print("[PASS] core (math_vec, color, fmt) and std (time, fs, sync, net, dl)")


def _lsp_send(proc: subprocess.Popen, obj: dict):
    import json
    body = json.dumps(obj).encode("utf-8")
    hdr = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    proc.stdin.write(hdr + body)
    proc.stdin.flush()


def _lsp_recv(proc: subprocess.Popen) -> dict:
    import json
    content_len = None
    while True:
        line = proc.stdout.readline()
        assert line, "LSP server closed stdout unexpectedly"
        s = line.decode("ascii", errors="replace").strip()
        if s == "":
            if content_len is not None:
                break
            continue
        if s.lower().startswith("content-length:"):
            content_len = int(s.split(":", 1)[1].strip())
    data = proc.stdout.read(content_len)
    assert len(data) == content_len, f"Short LSP read: {len(data)} != {content_len}"
    return json.loads(data.decode("utf-8"))


def test_fmt_and_lsp(eonc: str):
    """`eon fmt` and a whole session with the language server."""
    with tempfile.TemporaryDirectory(prefix="eon_fmt_") as td:
        td_p = Path(td)

        # 1. `eonc fmt` & `eonc fmt --check` idempotency + comment preservation + valid code
        messy = td_p / "messy.eon"
        messy.write_text(
            "module demo.fmt;\n"
            "/// Doc comment preserved\n"
            "pub fn add_pair( a:i32,b:i32 )->i32{\n"
            "\n\n\n"
            "  // line comment preserved\n"
            "  let s=a+%b;\n"
            "  /* block comment preserved */\n"
            "  return s;\n"
            "}\n"
            "pub fn main()->i32{\n"
            "    let r=add_pair(20_i32,22_i32);\n"
            "    if r==42_i32{return 0_i32;}\n"
            "    return 1_i32;\n"
            "}\n"
        )
        r_chk1 = run_cmd([eonc, "fmt", "--check", str(messy)])
        assert r_chk1.returncode != 0 and "would reformat" in r_chk1.stderr, (
            f"Expected fmt --check to flag messy.eon: rc={r_chk1.returncode}\n{r_chk1.stderr}"
        )
        r_fmt = run_cmd([eonc, "fmt", str(messy)])
        assert r_fmt.returncode == 0, f"eonc fmt failed:\n{r_fmt.stderr}"
        fmt_txt = messy.read_text()
        for keep in ("/// Doc comment preserved", "// line comment preserved", "/* block comment preserved */"):
            assert keep in fmt_txt, f"Formatter lost comment `{keep}`:\n{fmt_txt}"
        assert "let s = a +% b;" in fmt_txt, f"Expected canonical spacing in:\n{fmt_txt}"
        # A second pass must not change anything.
        r_chk2 = run_cmd([eonc, "fmt", "--check", str(messy)])
        assert r_chk2.returncode == 0, f"eonc fmt is not idempotent:\n{r_chk2.stderr}\n{fmt_txt}"
        # Formatted file must still compile and run
        fmt_bin = td_p / "messy_bin"
        r_b = run_cmd([eonc, "build", "--release", str(messy), "-o", str(fmt_bin)])
        assert r_b.returncode == 0, f"Formatted file failed to build:\n{r_b.stderr}\n{fmt_txt}"
        assert subprocess.run([str(fmt_bin)]).returncode == 0

        # Spacing and indentation rules. The second column is the canonical form of the first.
        cases = [
            # An enum literal after a keyword or an operator starts a value.
            ("return.Bad;", "return .Bad;"),
            ("if a==.Null||b!=.Zero{f();}", "if a == .Null || b != .Zero { f(); }"),
            ("g(.A,.B);", "g(.A, .B);"),
            ("let p=Point.{x:1_u32,y:2_u32};", "let p = Point.{ x: 1_u32, y: 2_u32 };"),
            ("h(.{});", "h(.{});"),
            ("x.y.z();", "x.y.z();"),
            # Unary and binary operators.
            ("if ! ok{return;}", "if !ok { return; }"),
            ("let d=a-b*-c;", "let d = a - b * -c;"),
            ("q(& mut v,&w,* p);", "q(&mut v, &w, *p);"),
            ("let m=1.5e-3_f64+0xE_u32;", "let m = 1.5e-3_f64 + 0xE_u32;"),
            ("let x=0x1.fp+3;let y=0xFF_u32.trunc.[u8]();", "let x = 0x1.fp+3; let y = 0xFF_u32.trunc.[u8]();"),
            # Characters, labels and nested comments.
            ("let c='\u00e9';let e='\\n';", "let c = '\u00e9'; let e = '\\n';"),
            ("if c=='\\''||d==b'\\''{f('\\\\');}", "if c == '\\'' || d == b'\\'' { f('\\\\'); }"),
            ("'outer:loop{break 'outer;}", "'outer: loop { break 'outer; }"),
            ("a=b;/* x /* y */ z=1 */c=d;", "a = b; /* x /* y */ z=1 */ c = d;"),
            # Types.
            ("var t:[4] u8=[0_u8;4];", "var t: [4]u8 = [0_u8; 4];"),
            ("var n:[2] [3] u8=z;", "var n: [2][3]u8 = z;"),
            ("let k=tab[0_usize] as u32;", "let k = tab[0_usize] as u32;"),
            # Closure parameters.
            ("v()catch| e |{w(e);};", "v() catch |e| { w(e); };"),
            ("let o=a|b;", "let o = a | b;"),
            # Alignment made with two or more spaces is kept.
            ("let a1   =  1_u32;  // one", "let a1   =  1_u32;  // one"),
        ]
        rules = td_p / "rules.eon"
        rules.write_text("module demo.rules;\nfn f() {\n" + "".join(f"{a}\n" for a, _ in cases) + "}\n")
        assert run_cmd([eonc, "fmt", str(rules)]).returncode == 0
        got = rules.read_text().splitlines()[2:-1]
        assert len(got) == len(cases), f"Formatter changed the number of lines:\n{rules.read_text()}"
        for (src_line, want), line in zip(cases, got):
            assert line == "    " + want, f"fmt: {src_line!r} gave {line!r}, expected {want!r}"

        layout = (
            "module demo.layout;\n"
            "\n"
            "pub enum Mode : u8 {\n"
            "    Fast = 0,\n"
            "    Safe = 1,\n"
            "}\n"
            "\n"
            "fn twice(x: u32) -> u32\n"
            "    where x > 5_u32\n"
            "    ensures return * 2_u32 > 10_u32\n"
            "{\n"
            "    return *half(x);\n"
            "}\n"
            "\n"
            "fn long_header(a: u32, b: u32) -> !BadInput {\n"
            "    if a == 0_u32\n"
            "        && b == 0_u32 {\n"
            "        return .BadInput;\n"
            "    }\n"
            "    let sum = a\n"
            "        +% b;\n"
            "    let diff = a\n"
            "        - b\n"
            "        - (if a > b { 1_u32 } else { 0_u32 });\n"
            "    if a > b {\n"
            "        f();\n"
            "    }\n"
            "    *p = -1_i32;\n"
            "    each(\n"
            "        items,\n"
            "        |item: *Item, k: u32| { item.k = k | 1_u32; },\n"
            "    );\n"
            "    push(.{\n"
            "        id: sum,\n"
            "        mode: .Fast,\n"
            "    });\n"
            "    let name = if sum == 1_u32 { 1_u32 }\n"
            "        else if sum == 2_u32 { 2_u32 }\n"
            "        else { 3_u32 };\n"
            "    element\n"
            "        .width(name)\n"
            "        .height(sum);\n"
            "    return;\n"
            "}\n"
        )
        lay = td_p / "layout.eon"
        lay.write_text(layout)
        r_lay = run_cmd([eonc, "fmt", "--check", str(lay)])
        assert r_lay.returncode == 0, "fmt --check rejected canonical layout"
        # The same file without any indentation must come back unchanged.
        lay.write_text("".join(line.lstrip() + "\n" for line in layout.splitlines()))
        assert run_cmd([eonc, "fmt", str(lay)]).returncode == 0
        assert lay.read_text() == layout, f"Formatter did not restore the layout:\n{lay.read_text()}"

        # Text inside raw strings and block comments is kept byte for byte, trailing spaces of a raw string included.
        verbatim = (
            "module demo.verbatim;\n"
            "\n"
            "pub const DOC: *str =\n"
            "    \\\\first  \"line\" \\n a=b  \n"
            "    \\\\second\n"
            ";\n"
            "\n"
            "/* text\n"
            "  x=1\n"
            "\n"
            "\n"
            "   /* inner */ y=2\n"
            "*/\n"
            "fn f() {\n"
            "    show(\n"
            "        \\\\one\n"
            "        \\\\two\n"
            "    );\n"
            "}\n"
        )
        verb = td_p / "verbatim.eon"
        verb.write_text(verbatim)
        assert run_cmd([eonc, "fmt", str(verb)]).returncode == 0
        assert verb.read_text() == verbatim, f"Formatter changed verbatim text:\n{verb.read_text()}"

        # Real-world idempotency check on copies of core/{math_vec,color,fmt}.eon
        core_copy = td_p / "core_fmt_test"
        core_copy.mkdir()
        for nm in ("math_vec.eon", "color.eon", "fmt.eon"):
            shutil.copy(ROOT / "core" / nm, core_copy / nm)
        assert run_cmd([eonc, "fmt", str(core_copy)]).returncode == 0
        r_core_chk = run_cmd([eonc, "fmt", "--check", str(core_copy)])
        assert r_core_chk.returncode == 0, f"core/ fmt not idempotent:\n{r_core_chk.stderr}"

        # 2. Live `eonc lsp` JSON-RPC 2.0 session
        lsp_file = td_p / "sample.eon"
        lsp_uri = lsp_file.as_uri()
        sample_src = (
            "module demo.lsp;\n"
            "\n"
            "pub fn clamp_inc(x: usize) -> usize {\n"
            "    if x < 10_usize {\n"
            "        let y = x + 1_usize;\n"
            "        return y;\n"
            "    }\n"
            "    return 10_usize;\n"
            "}\n"
            "\n"
            "pub fn main() -> i32 {\n"
            "    let r = clamp_inc(4_usize);\n"
            "    return if r == 5_usize { 0_i32 } else { 1_i32 };\n"
            "}\n"
        )
        lsp_file.write_text(sample_src)

        proc = subprocess.Popen(
            [eonc, "lsp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            # initialize
            _lsp_send(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"capabilities": {}}})
            init_resp = _lsp_recv(proc)
            assert init_resp["id"] == 1
            caps = init_resp["result"]["capabilities"]
            for cap_k in ("hoverProvider", "definitionProvider", "completionProvider", "documentFormattingProvider", "codeActionProvider"):
                assert caps.get(cap_k), f"Missing LSP capability {cap_k}: {caps}"

            _lsp_send(proc, {"jsonrpc": "2.0", "method": "initialized", "params": {}})

            # didOpen -> clean publishDiagnostics
            _lsp_send(proc, {
                "jsonrpc": "2.0",
                "method": "textDocument/didOpen",
                "params": {"textDocument": {"uri": lsp_uri, "languageId": "eon", "version": 1, "text": sample_src}},
            })
            diag1 = _lsp_recv(proc)
            assert diag1["method"] == "textDocument/publishDiagnostics"
            assert diag1["params"]["diagnostics"] == [], f"Expected 0 diagnostics on valid file, got {diag1}"

            # hover on function `clamp_inc` (line 2, col 8) -> must show @stack(...) & DBM checks
            _lsp_send(proc, {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "textDocument/hover",
                "params": {"textDocument": {"uri": lsp_uri}, "position": {"line": 2, "character": 8}},
            })
            hov_fn = _lsp_recv(proc)
            hv_fn = hov_fn["result"]["contents"]["value"]
            assert "@stack(" in hv_fn and "DBM checks:" in hv_fn and "clamp_inc" in hv_fn, f"Unexpected fn hover:\n{hv_fn}"

            # hover on local `y` (line 4, col 12) -> must show type AND proven DBM interval [1..=10]
            _lsp_send(proc, {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "textDocument/hover",
                "params": {"textDocument": {"uri": lsp_uri}, "position": {"line": 4, "character": 12}},
            })
            hov_var = _lsp_recv(proc)
            hv_var = hov_var["result"]["contents"]["value"]
            assert "let y: usize" in hv_var and "DBM proven interval:" in hv_var and "[1..=10]" in hv_var, (
                f"Expected DBM proven interval [1..=10] in var hover:\n{hv_var}"
            )

            # definition on call `clamp_inc` in main (line 11, col 15) -> points to line 2
            _lsp_send(proc, {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "textDocument/definition",
                "params": {"textDocument": {"uri": lsp_uri}, "position": {"line": 11, "character": 15}},
            })
            def_resp = _lsp_recv(proc)
            assert def_resp["result"]["range"]["start"]["line"] == 2, f"Unexpected definition: {def_resp}"

            # completion at `clamp_` (line 11, col 16) -> includes `clamp_inc`
            _lsp_send(proc, {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "textDocument/completion",
                "params": {"textDocument": {"uri": lsp_uri}, "position": {"line": 11, "character": 16}},
            })
            comp_resp = _lsp_recv(proc)
            labels = [it["label"] for it in comp_resp["result"]]
            assert "clamp_inc" in labels, f"Expected clamp_inc in completions: {labels}"

            # formatting
            _lsp_send(proc, {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "textDocument/formatting",
                "params": {"textDocument": {"uri": lsp_uri}, "options": {"tabSize": 4, "insertSpaces": True}},
            })
            fmt_resp = _lsp_recv(proc)
            assert len(fmt_resp["result"]) == 1 and "pub fn clamp_inc" in fmt_resp["result"][0]["newText"]

            # didChange with ZM-01 & ZM-02 errors -> publishDiagnostics + codeAction quick-fixes
            bad_src = (
                "module demo.lsp;\n"
                "pub fn helper() -> i32 { return 7_i32; }\n"
                "pub fn main() -> i32 {\n"
                "    let unused_v = 1_i32;\n"
                "    helper();\n"
                "    return 0_i32;\n"
                "}\n"
            )
            _lsp_send(proc, {
                "jsonrpc": "2.0",
                "method": "textDocument/didChange",
                "params": {
                    "textDocument": {"uri": lsp_uri, "version": 2},
                    "contentChanges": [{"text": bad_src}],
                },
            })
            diag2 = _lsp_recv(proc)
            codes = {d["code"] for d in diag2["params"]["diagnostics"]}
            assert "E0101" in codes and "E0102" in codes, f"Expected E0101 & E0102 in diagnostics: {diag2}"

            _lsp_send(proc, {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "textDocument/codeAction",
                "params": {
                    "textDocument": {"uri": lsp_uri},
                    "range": {"start": {"line": 3, "character": 0}, "end": {"line": 5, "character": 0}},
                    "context": {"diagnostics": diag2["params"]["diagnostics"]},
                },
            })
            ca_resp = _lsp_recv(proc)
            titles = [a["title"] for a in ca_resp["result"]]
            assert any("ZM-01" in t for t in titles) and any("ZM-02" in t for t in titles), (
                f"Expected ZM-01 and ZM-02 quick-fixes: {ca_resp}"
            )

            # shutdown + exit -> rc=0 (proving zero heap leaks!)
            _lsp_send(proc, {"jsonrpc": "2.0", "id": 8, "method": "shutdown"})
            sd_resp = _lsp_recv(proc)
            assert sd_resp["id"] == 8 and sd_resp["result"] is None
            _lsp_send(proc, {"jsonrpc": "2.0", "method": "exit"})
            rc_lsp = proc.wait(timeout=10)
            err_lsp = proc.stderr.read().decode("utf-8", errors="replace")
            assert rc_lsp == 0, f"eonc lsp exited {rc_lsp} (possible leak!):\n{err_lsp}"
        finally:
            if proc.poll() is None:
                proc.kill()

    print("[PASS] eon fmt and eon lsp")


def test_targets(eonc: str) -> None:
    with tempfile.TemporaryDirectory(prefix="eon_targets_") as td:
        p = Path(td)
        src = p / "target_matrix.eon"
        src.write_text(
            "module demo.target_matrix;\n"
            "\n"
            "fn arch_code() -> i32 {\n"
            "    comptime if @target_arch() == .X86_64 {\n"
            "        return 10_i32;\n"
            "    } else {\n"
            "        comptime if @target_arch() == .AArch64 {\n"
            "            return 20_i32;\n"
            "        } else {\n"
            "            comptime if @target_arch() == .RiscV64 {\n"
            "                return 30_i32;\n"
            "            } else {\n"
            "                @compile_error(\"unsupported arch\");\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "}\n"
            "\n"
            "fn os_code() -> i32 {\n"
            "    comptime if @target_os() == .Linux {\n"
            "        return 1_i32;\n"
            "    } else {\n"
            "        comptime if @target_os() == .Windows {\n"
            "            return 2_i32;\n"
            "        } else {\n"
            "            comptime if @target_os() == .MacOS {\n"
            "                return 3_i32;\n"
            "            } else {\n"
            "                comptime if @target_os() == .Android {\n"
            "                    return 4_i32;\n"
            "                } else {\n"
            "                    comptime if @target_os() == .IOS {\n"
            "                        return 5_i32;\n"
            "                    } else {\n"
            "                        comptime if @target_os() == .NoStd {\n"
            "                            return 6_i32;\n"
            "                        } else {\n"
            "                            return nonexistent_symbol_pruned();\n"
            "                        }\n"
            "                    }\n"
            "                }\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "}\n"
            "\n"
            "fn nostd_bonus(b: bool) -> i32 {\n"
            "    return if b { 100_i32 } else { 0_i32 };\n"
            "}\n"
            "\n"
            "pub fn main() -> i32 {\n"
            "    let a = arch_code();\n"
            "    let o = os_code();\n"
            "    let n: i32 = comptime if @target_is_nostd() { 100_i32 } else { 0_i32 };\n"
            "    let rt_n = nostd_bonus(@target_is_nostd());\n"
            "    if n != rt_n {\n"
            "        return 255_i32;\n"
            "    }\n"
            "    return a +% o +% n;\n"
            "}\n",
            encoding="utf-8",
        )

        # Verify dead-branch pruning with an explicit unresolved symbol in the non-taken arm
        prune_src = p / "prune.eon"
        prune_src.write_text(
            "module demo.prune;\n"
            "pub fn main() -> i32 {\n"
            "    comptime if @target_os() == .Windows {\n"
            "        return 7_i32;\n"
            "    } else {\n"
            "        return missing_windows_only_api();\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        cp_prune_ok = run_cmd([eonc, "check", "--no-stdlib", "--target=x86_64-windows", str(prune_src)])
        assert cp_prune_ok.returncode == 0, f"dead branch was not pruned:\n{cp_prune_ok.stderr}"
        cp_prune_err = run_cmd([eonc, "check", "--no-stdlib", "--target=x86_64-linux", str(prune_src)])
        assert cp_prune_err.returncode != 0, "expected unresolved symbol error on non-Windows target"

        # Verify all 10 triples through both `check` and `run --interp`
        matrix = [
            ("x86_64-linux", 11),
            ("aarch64-linux", 21),
            ("riscv64-linux", 31),
            ("x86_64-windows", 12),
            ("aarch64-macos", 23),
            ("aarch64-android", 24),
            ("aarch64-ios", 25),
            ("x86_64-nostd", 116),
            ("aarch64-nostd", 126),
            ("riscv64-nostd", 136),
        ]
        for triple, expected_rc in matrix:
            cp_c = run_cmd([eonc, "check", "--no-stdlib", f"--target={triple}", str(src)])
            assert cp_c.returncode == 0, f"check --target={triple} failed:\n{cp_c.stderr}"
            cp_r = run_cmd([eonc, "run", "--interp", f"--target={triple}", str(src)])
            assert cp_r.returncode == expected_rc, (
                f"run --interp --target={triple}: expected rc={expected_rc}, got {cp_r.returncode}:\n{cp_r.stderr}"
            )

        # Verify invalid target triple is cleanly rejected
        cp_bad = run_cmd([eonc, "check", "--no-stdlib", "--target=mips-plan9", str(src)])
        assert cp_bad.returncode != 0 and "unknown target triple" in cp_bad.stderr, (
            f"Expected clean unknown target triple error, got rc={cp_bad.returncode}:\n{cp_bad.stderr}"
        )

    print("[PASS] All 10 targets and the target functions of comptime")


def test_aarch64_backend(eonc: str) -> None:
    qemu = "qemu-aarch64"
    with tempfile.TemporaryDirectory(prefix="eon_a64_") as td:
        p = Path(td)
        f_tmp = str(p / "a64_io.txt")
        src = p / "a64_suite.eon"
        src.write_text(
            "module demo.a64_suite;\n"
            "import core.math_vec;\n"
            "import core.color;\n"
            "import core.fmt;\n"
            "import core.sync;\n"
            "import std.rt;\n"
            "import std.time;\n"
            "import std.fs;\n"
            "import std.sync as os_sync;\n"
            "import std.net;\n"
            "\n"
            "iface Compute { fn eval(self: *Self, x: i64) -> i64; }\n"
            "struct Affine { m: i64; b: i64; }\n"
            "impl Compute for Affine {\n"
            "    fn eval(self: *Self, x: i64) -> i64 { return self.m *% x +% self.b; }\n"
            "}\n"
            "fn run_dyn(c: *dyn Compute, x: i64) -> i64 { return c.eval(x); }\n"
            "\n"
            "@recursive\n"
            "fn gcd(a: u64, b: u64) -> u64 {\n"
            "    if b == 0_u64 { return a; }\n"
            "    return gcd(b, a % b);\n"
            "}\n"
            "\n"
            "fn check_arch() -> i32 {\n"
            "    comptime if @target_arch() == .AArch64 { return 183_i32; }\n"
            "    else { return 0_i32; }\n"
            "}\n"
            "\n"
            "pub fn main(env: *mut Env) -> i32 {\n"
            "    if check_arch() != 183_i32 { return 1_i32; }\n"
            "    if gcd(1071_u64, 462_u64) != 21_u64 { return 2_i32; }\n"
            "    // NEON + core.math_vec + core.color + core.fmt\n"
            "    let a = math_vec.Vec4.new(1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32);\n"
            "    let b = math_vec.Vec4.new(4.0_f32, 3.0_f32, 2.0_f32, 1.0_f32);\n"
            "    if a.dot(b).trunc_to_int.[i32]() != 20_i32 { return 3_i32; }\n"
            "    let c = color.Srgb8.new(0x33_u8, 0x66_u8, 0x99_u8, 0xFF_u8);\n"
            "    if c.pack_rgba_u32() != 0xFF996633_u32 { return 4_i32; }\n"
            "    var fbuf: [64]u8 = [0_u8; 64];\n"
            "    var fc = fmt.FmtCursor.new();\n"
            "    fc.write_str(&mut fbuf, \"a64=\");\n"
            "    fc.write_u64(&mut fbuf, 42_u64);\n"
            "    if fc.len() != 6_usize || fc.overflowed || fbuf[4_usize] != b'4' || fbuf[5_usize] != b'2' { return 6_i32; }\n"
            "    // dyn + atomics + futex Mutex + clock\n"
            "    let af = Affine.{ m: 3_i64, b: 11_i64 };\n"
            "    if run_dyn(&af, 9_i64) != 38_i64 { return 7_i32; }\n"
            "    var ac = sync.AtomicCounter.init(100_u64);\n"
            "    if ac.fetch_add(25_u64, .SeqCst) != 100_u64 || ac.load(.Acquire) != 125_u64 { return 8_i32; }\n"
            "    var mu = os_sync.Mutex.new();\n"
            "    let g = mu.lock();\n"
            "    g.unlock(&mut mu);\n"
            "    if time.Instant.now(&env.clock).nanos == 0_u64 { return 9_i32; }\n"
            "    // std.fs file I/O + stat\n"
            f"    var wf = fs.File.create_write(&env.fs, \"{f_tmp}\") catch {{ return 10_i32; }};\n"
            "    wf.write_all(\"eon-aarch64\".as_bytes()) catch { wf.close(); return 11_i32; };\n"
            "    wf.close();\n"
            f"    let st = fs.stat_path(&env.fs, \"{f_tmp}\") catch {{ return 12_i32; }};\n"
            "    if !st.is_file || st.is_dir || st.size != 11_u64 { return 13_i32; }\n"
            f"    fs.remove_file(&env.fs, \"{f_tmp}\") catch {{ return 14_i32; }};\n"
            "    // std.net UDP loopback over AArch64 asm-generic syscalls\n"
            "    var srv = net.UdpSocket.bind(&env.net, net.SocketAddrV4.new(net.Ipv4Addr.localhost(), 0_u16)) catch { return 15_i32; };\n"
            "    let saddr = srv.local_addr() catch { srv.close(); return 16_i32; };\n"
            "    var cli = net.UdpSocket.bind(&env.net, net.SocketAddrV4.new(net.Ipv4Addr.localhost(), 0_u16)) catch { srv.close(); return 17_i32; };\n"
            "    let sent = cli.send_to(\"ping\".as_bytes(), saddr) catch { cli.close(); srv.close(); return 18_i32; };\n"
            "    var rbuf: [16]u8 = [0_u8; 16];\n"
            "    let rec = srv.recv_from(&mut rbuf) catch { cli.close(); srv.close(); return 19_i32; };\n"
            "    cli.close();\n"
            "    srv.close();\n"
            "    if sent != 4_usize || rec.len != 4_usize || rbuf[0_usize] != b'p' { return 20_i32; }\n"
            "    rt.print_str(\"AARCH64_OK\\n\");\n"
            "    return 0_i32;\n"
            "}\n",
            encoding="utf-8",
        )
        for mode in ("--dev", "--release"):
            out_bin = p / f"a64_suite_{mode[2:]}"
            cp_b = run_cmd([eonc, "build", mode, "--target=aarch64-linux", str(src), "-o", str(out_bin)])
            assert cp_b.returncode == 0, f"AArch64 {mode} build failed:\n{cp_b.stderr}"
            cp_h = run_cmd(["readelf", "-h", str(out_bin)])
            assert "AArch64" in cp_h.stdout, f"Expected EM_AARCH64:\n{cp_h.stdout}"
            cp_r = run_cmd([qemu, str(out_bin)])
            assert cp_r.returncode == 0 and "AARCH64_OK" in cp_r.stdout, (
                f"qemu-aarch64 {mode} failed rc={cp_r.returncode} out={cp_r.stdout!r} err={cp_r.stderr!r}"
            )

        # Shared library (--shared) + freestanding (--target=aarch64-nostd) ELF64 checks
        lib_src = p / "libmath.eon"
        lib_src.write_text(
            "module demo.libmath;\n"
            "@export(\"C\")\n"
            "pub fn a64_add_mul(a: i64, b: i64, c: i64) -> i64 { return a *% b +% c; }\n",
            encoding="utf-8",
        )
        so_path = p / "libmath_a64.so"
        cp_so = run_cmd([eonc, "build", "--release", "--shared", "--target=aarch64-linux", str(lib_src), "-o", str(so_path)])
        assert cp_so.returncode == 0, f"AArch64 --shared build failed:\n{cp_so.stderr}"
        cp_so_h = run_cmd(["readelf", "-W", "-h", "--dyn-syms", str(so_path)])
        assert "AArch64" in cp_so_h.stdout and "DYN" in cp_so_h.stdout and "a64_add_mul" in cp_so_h.stdout, cp_so_h.stdout

        nostd_src = p / "kern_a64.eon"
        nostd_src.write_text(
            "module demo.kern_a64;\n"
            "pub fn kmain() -> i64 {\n"
            "    comptime if @target_arch() == .AArch64 && @target_is_nostd() { return 42_i64; }\n"
            "    else { @compile_error(\"expected aarch64-nostd\"); }\n"
            "}\n",
            encoding="utf-8",
        )
        kern_bin = p / "kern_a64.elf"
        cp_k = run_cmd([eonc, "build", "--release", "--target=aarch64-nostd", str(nostd_src), "-o", str(kern_bin)])
        assert cp_k.returncode == 0, f"AArch64 nostd build failed:\n{cp_k.stderr}"
        cp_k_h = run_cmd(["readelf", "-h", str(kern_bin)])
        assert "AArch64" in cp_k_h.stdout and "EXEC" in cp_k_h.stdout, cp_k_h.stdout

    print("[PASS] AArch64 back end")


def test_riscv64_backend(eonc: str) -> None:
    qemu = "qemu-riscv64"
    with tempfile.TemporaryDirectory(prefix="eon_rv64_") as td:
        p = Path(td)
        f_tmp = str(p / "rv_io.txt")
        src = p / "rv64_suite.eon"
        src.write_text(
            "module demo.rv64_suite;\n"
            "import core.math_vec;\n"
            "import core.color;\n"
            "import core.fmt;\n"
            "import core.sync;\n"
            "import std.rt;\n"
            "import std.time;\n"
            "import std.fs;\n"
            "import std.sync as os_sync;\n"
            "import std.net;\n"
            "\n"
            "iface Eval { fn eval(self: *Self, x: i64) -> i64; }\n"
            "struct Affine { m: i64; b: i64; }\n"
            "impl Eval for Affine { fn eval(self: *Self, x: i64) -> i64 { return self.m *% x +% self.b; } }\n"
            "fn run_dyn(e: *dyn Eval, x: i64) -> i64 { return e.eval(x); }\n"
            "\n"
            "@recursive\n"
            "fn gcd(a: u64, b: u64) -> u64 {\n"
            "    if b == 0_u64 { return a; }\n"
            "    return gcd(b, a % b);\n"
            "}\n"
            "\n"
            "fn check_arch() -> i32 {\n"
            "    comptime if @target_arch() == .RiscV64 { return 243_i32; }\n"
            "    else { return 0_i32; }\n"
            "}\n"
            "\n"
            "pub fn main(env: *mut Env) -> i32 {\n"
            "    if check_arch() != 243_i32 { return 1_i32; }\n"
            "    if gcd(1071_u64, 462_u64) != 21_u64 { return 2_i32; }\n"
            "    let a = math_vec.Vec4.new(1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32);\n"
            "    let b = math_vec.Vec4.new(4.0_f32, 3.0_f32, 2.0_f32, 1.0_f32);\n"
            "    if a.dot(b).trunc_to_int.[i32]() != 20_i32 { return 3_i32; }\n"
            "    let c = color.Srgb8.new(0x33_u8, 0x66_u8, 0x99_u8, 0xFF_u8);\n"
            "    if c.pack_rgba_u32() != 0xFF996633_u32 { return 4_i32; }\n"
            "    var fbuf: [64]u8 = [0_u8; 64];\n"
            "    var fc = fmt.FmtCursor.new();\n"
            "    fc.write_str(&mut fbuf, \"rv=\");\n"
            "    fc.write_u64(&mut fbuf, 243_u64);\n"
            "    if fc.len() != 6_usize || fc.overflowed || fbuf[3_usize] != b'2' || fbuf[5_usize] != b'3' { return 6_i32; }\n"
            "    let af = Affine.{ m: 3_i64, b: 11_i64 };\n"
            "    if run_dyn(&af, 9_i64) != 38_i64 { return 7_i32; }\n"
            "    var ac = sync.AtomicCounter.init(100_u64);\n"
            "    if ac.fetch_add(25_u64, .SeqCst) != 100_u64 || ac.load(.Acquire) != 125_u64 { return 8_i32; }\n"
            "    var mu = os_sync.Mutex.new();\n"
            "    let g = mu.lock();\n"
            "    g.unlock(&mut mu);\n"
            "    if time.Instant.now(&env.clock).nanos == 0_u64 { return 9_i32; }\n"
            f"    var wf = fs.File.create_write(&env.fs, \"{f_tmp}\") catch {{ return 10_i32; }};\n"
            "    wf.write_all(\"eon-riscv64\".as_bytes()) catch { wf.close(); return 11_i32; };\n"
            "    wf.close();\n"
            f"    let st = fs.stat_path(&env.fs, \"{f_tmp}\") catch {{ return 12_i32; }};\n"
            "    if !st.is_file || st.is_dir || st.size != 11_u64 { return 13_i32; }\n"
            f"    fs.remove_file(&env.fs, \"{f_tmp}\") catch {{ return 14_i32; }};\n"
            "    var srv = net.UdpSocket.bind(&env.net, net.SocketAddrV4.new(net.Ipv4Addr.localhost(), 0_u16)) catch { return 15_i32; };\n"
            "    let saddr = srv.local_addr() catch { srv.close(); return 16_i32; };\n"
            "    var cli = net.UdpSocket.bind(&env.net, net.SocketAddrV4.new(net.Ipv4Addr.localhost(), 0_u16)) catch { srv.close(); return 17_i32; };\n"
            "    let sent = cli.send_to(\"pong\".as_bytes(), saddr) catch { cli.close(); srv.close(); return 18_i32; };\n"
            "    var rbuf: [16]u8 = [0_u8; 16];\n"
            "    let rec = srv.recv_from(&mut rbuf) catch { cli.close(); srv.close(); return 19_i32; };\n"
            "    cli.close();\n"
            "    srv.close();\n"
            "    if sent != 4_usize || rec.len != 4_usize || rbuf[0_usize] != b'p' { return 20_i32; }\n"
            "    rt.print_str(\"RISCV64_OK\\n\");\n"
            "    return 0_i32;\n"
            "}\n",
            encoding="utf-8",
        )
        for mode in ("--dev", "--release"):
            out_bin = p / f"rv64_suite_{mode[2:]}"
            cp_b = run_cmd([eonc, "build", mode, "--target=riscv64-linux", str(src), "-o", str(out_bin)])
            assert cp_b.returncode == 0, f"RISC-V 64 {mode} build failed:\n{cp_b.stderr}"
            cp_h = run_cmd(["readelf", "-h", str(out_bin)])
            assert "RISC-V" in cp_h.stdout, f"Expected EM_RISCV:\n{cp_h.stdout}"
            cp_r = run_cmd([qemu, str(out_bin)])
            assert cp_r.returncode == 0 and "RISCV64_OK" in cp_r.stdout, (
                f"qemu-riscv64 {mode} failed rc={cp_r.returncode} out={cp_r.stdout!r} err={cp_r.stderr!r}"
            )

        lib_src = p / "libmath_rv.eon"
        lib_src.write_text(
            "module demo.libmath_rv;\n"
            "@export(\"C\")\n"
            "pub fn rv64_add_mul(a: i64, b: i64, c: i64) -> i64 { return a *% b +% c; }\n",
            encoding="utf-8",
        )
        so_path = p / "libmath_rv64.so"
        cp_so = run_cmd([eonc, "build", "--release", "--shared", "--target=riscv64-linux", str(lib_src), "-o", str(so_path)])
        assert cp_so.returncode == 0, f"RISC-V 64 --shared build failed:\n{cp_so.stderr}"
        cp_so_h = run_cmd(["readelf", "-W", "-h", "--dyn-syms", str(so_path)])
        assert "RISC-V" in cp_so_h.stdout and "DYN" in cp_so_h.stdout and "rv64_add_mul" in cp_so_h.stdout, cp_so_h.stdout

        nostd_src = p / "kern_rv64.eon"
        nostd_src.write_text(
            "module demo.kern_rv64;\n"
            "pub fn kmain() -> i64 {\n"
            "    comptime if @target_arch() == .RiscV64 && @target_is_nostd() { return 243_i64; }\n"
            "    else { @compile_error(\"expected riscv64-nostd\"); }\n"
            "}\n",
            encoding="utf-8",
        )
        kern_bin = p / "kern_rv64.elf"
        cp_k = run_cmd([eonc, "build", "--release", "--target=riscv64-nostd", str(nostd_src), "-o", str(kern_bin)])
        assert cp_k.returncode == 0, f"RISC-V 64 nostd build failed:\n{cp_k.stderr}"
        cp_k_h = run_cmd(["readelf", "-h", str(kern_bin)])
        assert "RISC-V" in cp_k_h.stdout and "EXEC" in cp_k_h.stdout, cp_k_h.stdout

    print("[PASS] RISC-V 64 back end")


def test_linkers_and_framebuffers(eonc: str):
    """Windows, macOS and Android files and the three bare-metal framebuffers. Windows programs run
    in Wine and the framebuffers in QEMU if these are installed."""
    import hashlib
    import struct
    import zipfile

    with tempfile.TemporaryDirectory(prefix="eon_linkers_") as td:
        p = Path(td)

        # 1. Windows PE32+ (--dev + --release + --gui + --shared .dll) live under Wine
        win_src = p / "windows_test.eon"
        win_src.write_text(
            "module demo.windows_test;\n"
            "import core.col;\n"
            "import core.str;\n"
            "import std.rt;\n"
            "import std.os.windows;\n"
            "@extern(\"C\")\n"
            "fn win_cb(a: i64, b: i64, c: i64, d: i64, e: i64) -> i64 {\n"
            "    return a *% 10000_i64 +% b *% 1000_i64 +% c *% 100_i64 +% d *% 10_i64 +% e;\n"
            "}\n"
            "fn sum_sq(alloc: *mut AllocCap) -> i64 ! OutOfMemory {\n"
            "    var buf = try col.DynBuf.[i64].init(alloc, 16_usize);\n"
            "    errdefer buf.destroy(alloc);\n"
            "    var i: i64 = 1_i64;\n"
            "    while i <= 10_i64 { try buf.push(alloc, i *% i); i = i +% 1_i64; }\n"
            "    var sum: i64 = 0_i64;\n"
            "    let s = buf.as_slice();\n"
            "    var k: usize = 0_usize;\n"
            "    while k < s.len { sum = sum +% s[k]; k = k +% 1_usize; }\n"
            "    buf.destroy(alloc);\n"
            "    return sum;\n"
            "}\n"
            "pub fn main(env: *mut Env) -> i32 ! OutOfMemory {\n"
            "    rt.print_str(\"WINDOWS_OK\\n\");\n"
            "    let sum = try sum_sq(&mut env.alloc);\n"
            "    let qpc_ok: u64 = if windows.qpc_freq() > 0_u64 && windows.qpc_now() > 0_u64 { 1_u64 } else { 0_u64 };\n"
            "    let cb = win_cb(1_i64, 2_i64, 3_i64, 4_i64, 5_i64);\n"
            "    var out = try str.StrBuf.init(&mut env.alloc, 64_usize);\n"
            "    errdefer out.destroy(&mut env.alloc);\n"
            "    try out.push_str_grow(&mut env.alloc, \"SUM=\");\n"
            "    try out.push_u64_grow(&mut env.alloc, sum.bitcast.[u64]());\n"
            "    try out.push_str_grow(&mut env.alloc, \" CB=\");\n"
            "    try out.push_u64_grow(&mut env.alloc, cb.bitcast.[u64]());\n"
            "    try out.push_str_grow(&mut env.alloc, \" QPC=\");\n"
            "    try out.push_u64_grow(&mut env.alloc, qpc_ok);\n"
            "    try out.push_byte_grow(&mut env.alloc, b'\\n');\n"
            "    rt.print_bytes(out.as_bytes());\n"
            "    out.destroy(&mut env.alloc);\n"
            "    return 42_i32;\n"
            "}\n",
            encoding="utf-8",
        )
        wine = shutil.which("wine")
        for mode in ("--dev", "--release"):
            exe = p / f"win_{mode[2:]}.exe"
            r = run_cmd([eonc, "build", mode, "--target=x86_64-windows", str(win_src), "-o", str(exe)])
            assert r.returncode == 0, f"Windows PE32+ {mode} build failed:\n{r.stderr}"
            b = exe.read_bytes()
            assert b[:2] == b"MZ", "Missing MZ DOS stub"
            if wine:
                wenv = os.environ.copy()
                wenv["WINEDEBUG"] = "-all"
                w = subprocess.run([wine, str(exe)], env=wenv, capture_output=True, text=True, timeout=30)
                assert w.returncode == 42 and "WINDOWS_OK" in w.stdout and "SUM=385 CB=12345 QPC=1" in w.stdout, (
                    f"Wine {mode} failed: rc={w.returncode} out={w.stdout!r} err={w.stderr[:300]!r}"
                )
        gui_exe = p / "win_gui.exe"
        assert run_cmd([eonc, "build", "--release", "--gui", "--target=x86_64-windows", str(win_src), "-o", str(gui_exe)]).returncode == 0
        gb = gui_exe.read_bytes()
        g_pe = struct.unpack_from("<I", gb, 0x3C)[0]
        assert struct.unpack_from("<H", gb, g_pe + 24 + 68)[0] == 2, "Expected IMAGE_SUBSYSTEM_WINDOWS_GUI (2)"
        dll_p = p / "win_lib.dll"
        assert run_cmd([eonc, "build", "--release", "--shared", "--target=x86_64-windows", str(win_src), "-o", str(dll_p)]).returncode == 0
        db = dll_p.read_bytes()
        d_pe = struct.unpack_from("<I", db, 0x3C)[0]
        assert (struct.unpack_from("<H", db, d_pe + 22)[0] & 0x2000) != 0, "Expected IMAGE_FILE_DLL"

        # 2. Darwin Mach-O 64 + SHA-256 LC_CODE_SIGNATURE + .app bundle
        dar_src = p / "darwin_test.eon"
        dar_src.write_text(
            "module demo.darwin_test;\n"
            "import std.rt;\n"
            "import std.os.darwin;\n"
            "pub fn main(env: *mut Env) -> i32 {\n"
            "    _ = env;\n"
            "    let ptr = darwin.page_alloc(4096_usize);\n"
            "    if ptr != 0_u64 { _ = darwin.page_free(ptr, 4096_usize); }\n"
            "    rt.print_str(\"DARWIN_OK\\n\");\n"
            "    return 0_i32;\n"
            "}\n",
            encoding="utf-8",
        )

        def check_macho(path: Path, exp_cpu: int, exp_plat: int):
            data = path.read_bytes()
            magic, cputype, _, _, ncmds, sizeofcmds, _, _ = struct.unpack_from("<8I", data, 0)
            assert magic == 0xFEEDFACF and cputype == exp_cpu
            off = 32
            cs_off = cs_sz = plat = 0
            seen = set()
            for _ in range(ncmds):
                cmd, cmdsize = struct.unpack_from("<II", data, off)
                seen.add(cmd)
                if cmd == 0x1D:
                    cs_off, cs_sz = struct.unpack_from("<II", data, off + 8)
                elif cmd == 0x32:
                    plat = struct.unpack_from("<I", data, off + 8)[0]
                off += cmdsize
            assert off == 32 + sizeofcmds and plat == exp_plat
            assert {0x80000034, 0x80000033, 0x80000028, 0x1D}.issubset(seen)
            sb_magic, _, sb_cnt, slot_ty, cd_rel = struct.unpack_from(">5I", data, cs_off)
            assert sb_magic == 0xFADE0CC0 and sb_cnt == 1 and slot_ty == 0
            cd_off = cs_off + cd_rel
            cd_magic, _, _, _, hash_off, _, _, n_code, code_limit = struct.unpack_from(">9I", data, cd_off)
            hsz, hty, _, psh = struct.unpack_from(">4B", data, cd_off + 36)
            assert cd_magic == 0xFADE0C02 and hsz == 32 and hty == 2 and psh == 12 and code_limit == cs_off
            pg_sz = 1 << psh
            assert n_code == (code_limit + pg_sz - 1) // pg_sz
            for idx in range(n_code):
                want = hashlib.sha256(data[idx * pg_sz : min((idx + 1) * pg_sz, code_limit)]).digest()
                got = data[cd_off + hash_off + idx * 32 : cd_off + hash_off + (idx + 1) * 32]
                assert want == got, f"Mach-O LC_CODE_SIGNATURE SHA-256 mismatch on page {idx}"

        for triple, cput, plat, nm in [
            ("aarch64-macos", 0x0100000C, 1, "mac_arm64"),
            ("x86_64-macos", 0x01000007, 1, "mac_x64"),
            ("aarch64-ios", 0x0100000C, 2, "ios_arm64"),
        ]:
            outp = p / nm
            r = run_cmd([eonc, "build", "--release", f"--target={triple}", str(dar_src), "-o", str(outp)])
            assert r.returncode == 0, f"Mach-O {triple} build failed:\n{r.stderr}"
            check_macho(outp, cput, plat)
        app_dir = p / "CalcTest.app"
        assert run_cmd([eonc, "build", "--release", "--target=aarch64-macos", str(dar_src), "-o", str(app_dir)]).returncode == 0
        assert (app_dir / "Contents/Info.plist").is_file()
        check_macho(app_dir / "Contents/MacOS/CalcTest", 0x0100000C, 1)

        # 3. Android ET_DYN .so + Signed APK v2 (zipalign + AXML + OpenSSL ECDSA-P256 verify)
        and_src = p / "android_test.eon"
        and_src.write_text(
            "module demo.android_test;\n"
            "import std.rt;\n"
            "import std.os.android;\n"
            "@export\n"
            "@extern(\"C\")\n"
            "pub fn ANativeActivity_onCreate(act: u64, st: u64, sz: usize) {\n"
            "    _ = act; _ = st; _ = sz;\n"
            "    _ = android.log_info(\"EonM24\\0\".as_bytes(), \"OK\\0\".as_bytes());\n"
            "}\n"
            "pub fn main(env: *mut Env) -> i32 { _ = env; rt.print_str(\"AND\\n\"); return 0_i32; }\n",
            encoding="utf-8",
        )
        openssl = shutil.which("openssl")
        for triple, abi, em in [("aarch64-android", "arm64-v8a", 183), ("x86_64-android", "x86_64", 62)]:
            apkp = p / f"app_{abi}.apk"
            r = run_cmd([eonc, "build", "--release", f"--target={triple}", str(and_src), "-o", str(apkp)])
            assert r.returncode == 0, f"Android APK {triple} build failed:\n{r.stderr}"
            raw_apk = apkp.read_bytes()
            with zipfile.ZipFile(apkp, "r") as zf:
                assert zf.testzip() is None
                axml = zf.read("AndroidManifest.xml")
                assert struct.unpack_from("<I", axml, 0)[0] == 0x00080003
                so_name = f"lib/{abi}/libmain.so"
                so_b = zf.read(so_name)
                assert so_b[:4] == b"\x7fELF" and struct.unpack_from("<HH", so_b, 16) == (3, em)
                lh = zf.getinfo(so_name).header_offset
                fn_l, ex_l = struct.unpack_from("<HH", raw_apk, lh + 26)
                assert (lh + 30 + fn_l + ex_l) % 4096 == 0, "libmain.so not 4096-byte zipaligned"
            eocd_off = raw_apk.rfind(b"PK\x05\x06")
            _, cd_off = struct.unpack_from("<II", raw_apk, eocd_off + 12)
            assert raw_apk[cd_off - 16 : cd_off] == b"APK Sig Block 42"
            blk_sz = struct.unpack_from("<Q", raw_apk, cd_off - 24)[0]
            blk_start = cd_off - blk_sz - 8
            pos = blk_start + 20 + 8
            sd_len = struct.unpack_from("<I", raw_apk, pos)[0]; pos += 4
            sd = raw_apk[pos : pos + sd_len]; pos += sd_len
            pos += 8
            sig_alg, sig_len = struct.unpack_from("<II", raw_apk, pos); pos += 8
            sig_der = raw_apk[pos : pos + sig_len]
            assert sig_alg == 0x0201
            sec1, sec3, sec4 = raw_apk[:blk_start], raw_apk[cd_off:eocd_off], bytearray(raw_apk[eocd_off:])
            struct.pack_into("<I", sec4, 16, blk_start)
            chunks = []
            for sec in (sec1, sec3, bytes(sec4)):
                if not sec:
                    chunks.append(hashlib.sha256(b"\xa5\x00\x00\x00\x00").digest())
                else:
                    for off_c in range(0, len(sec), 1048576):
                        part = sec[off_c : off_c + 1048576]
                        chunks.append(hashlib.sha256(b"\xa5" + struct.pack("<I", len(part)) + part).digest())
            want_d = hashlib.sha256(b"\x5a" + struct.pack("<I", len(chunks)) + b"".join(chunks)).digest()
            assert want_d == sd[16:48], "APK v2 Merkle digest mismatch"
            if openssl:
                cert_len = struct.unpack_from("<I", sd, 52)[0]
                cf, pf, sdf, sigf = p / f"c_{abi}.der", p / f"p_{abi}.pem", p / f"s_{abi}.bin", p / f"g_{abi}.der"
                cf.write_bytes(sd[56 : 56 + cert_len])
                sdf.write_bytes(sd)
                sigf.write_bytes(sig_der)
                pf.write_bytes(subprocess.check_output([openssl, "x509", "-inform", "DER", "-in", str(cf), "-pubkey", "-noout"]))
                vr = subprocess.run([openssl, "dgst", "-sha256", "-verify", str(pf), "-signature", str(sigf), str(sdf)], capture_output=True, text=True)
                assert vr.returncode == 0 and "Verified OK" in vr.stdout, f"OpenSSL ECDSA-P256 failed: {vr.stdout} {vr.stderr}"

        # 4. All 3 bare-metal nostd framebuffers live in QEMU (x86_64, AArch64, RISC-V 64)
        nostd_cases = [
            ("x86_64-nostd", "x86_64", "qemu-system-x86_64", "0x00400000_u64", True),
            ("aarch64-nostd", "aarch64", "qemu-system-aarch64", "0x45000000_u64", False),
            ("riscv64-nostd", "riscv64", "qemu-system-riscv64", "0x85000000_u64", False),
        ]
        for triple, arch, qname, heap_base, is_x64 in nostd_cases:
            ksrc = p / f"fb_{arch}.eon"
            init_ser = "    fb.serial_init();\n" if is_x64 else ""
            exit_ok = "        fb.qemu_exit(0x10_u8);\n" if is_x64 else "        fb.qemu_exit();\n"
            exit_fl = "        fb.qemu_exit(0x20_u8);\n" if is_x64 else "        fb.qemu_exit();\n"
            ksrc.write_text(
                f"module demo.fb_{arch};\n"
                f"import kernel.arch.{arch}.fb;\n"
                "pub fn kmain() {\n"
                f"{init_ser}"
                "    let info = fb.init_framebuffer(800_u32, 600_u32);\n"
                "    fb.put_pixel(&info, 10_u32, 5_u32, 0xFF112233_u32);\n"
                "    let px = fb.read_pixel(&info, 10_u32, 5_u32);\n"
                f"    var hp = fb.StaticHeap.init({heap_base}, 0x01000000_u64);\n"
                "    let blk = hp.alloc_aligned(4096_u64, 64_u64);\n"
                "    let fp: f32 = 1.5_f32 * 4.0_f32;\n"
                f"    if px == 0xFF112233_u32 && blk == {heap_base} && fp > 5.9_f32 && fp < 6.1_f32 {{\n"
                f"        fb.serial_write(\"[Eon-nostd-fb] {arch} 800x600 OK\\n\");\n"
                f"{exit_ok}"
                "    } else {\n"
                f"        fb.serial_write(\"[Eon-nostd-fb] {arch} FAIL\\n\");\n"
                f"{exit_fl}"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            kelf = p / f"fb_{arch}.elf"
            rb = run_cmd([eonc, "build", "--release", f"--target={triple}", str(ksrc), str(ROOT / f"kernel/arch/{arch}/fb.hal.eon"), "-o", str(kelf)])
            assert rb.returncode == 0, f"{triple} build failed:\n{rb.stderr}"
            qbin = shutil.which(qname)
            if qbin:
                if arch == "x86_64":
                    qcmd = [qbin, "-nographic", "-m", "128M", "-vga", "std", "-no-reboot", "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04", "-kernel", str(kelf)]
                    exp_rc = 33
                elif arch == "aarch64":
                    qcmd = [qbin, "-M", "virt", "-cpu", "cortex-a57", "-m", "256M", "-device", "ramfb", "-nographic", "-kernel", str(kelf)]
                    exp_rc = 0
                else:
                    qcmd = [qbin, "-M", "virt", "-bios", str(kelf), "-m", "256M", "-device", "ramfb", "-nographic"]
                    exp_rc = 0
                qr = subprocess.run(qcmd, capture_output=True, text=True, timeout=20)
                assert qr.returncode == exp_rc and f"[Eon-nostd-fb] {arch} 800x600 OK" in qr.stdout, (
                    f"{qname} failed rc={qr.returncode} out={qr.stdout!r} err={qr.stderr[:300]!r}"
                )

    print("[PASS] Windows, macOS and Android files, bare-metal framebuffers")


def test_gpu_shaders(eonc: str) -> None:
    spirv_val = "spirv-val"

    with tempfile.TemporaryDirectory(prefix="eon_gpu_") as tmp:
        p = Path(tmp)

        # 1. Negative validation tests: E0820, E0821, E0822
        bad_std430 = p / "bad_std430.eon"
        bad_std430.write_text(
            "module test;\n"
            "struct BadS { x: f32; }\n"
            "@gpu(.Compute, local_size = (4, 1, 1))\n"
            "pub fn k(@binding(0, 0) b: write GpuBuf[BadS]) {\n"
            "    let g = @gpu_global_id();\n"
            "    b[g.x] = BadS.{ x: 1.0_f32 };\n"
            "}\n"
            "pub fn main() -> i32 { return 0_i32; }\n",
            encoding="utf-8",
        )
        r = run_cmd([eonc, "check", str(bad_std430)])
        assert r.returncode != 0 and "E0820" in r.stderr, f"expected E0820, got rc={r.returncode} err={r.stderr}"

        bad_cap = p / "bad_cap.eon"
        bad_cap.write_text(
            "module test;\n"
            "@gpu(.Compute, local_size = (4, 1, 1))\n"
            "pub fn k(a: *mut AllocCap) { let _ = a; }\n"
            "pub fn main() -> i32 { return 0_i32; }\n",
            encoding="utf-8",
        )
        r = run_cmd([eonc, "check", str(bad_cap)])
        assert r.returncode != 0 and "E0821" in r.stderr, f"expected E0821, got rc={r.returncode} err={r.stderr}"

        bad_bar = p / "bad_bar.eon"
        bad_bar.write_text(
            "module test;\n"
            "@gpu(.Compute, local_size = (8, 1, 1))\n"
            "pub fn k(@binding(0, 0) b: write GpuBuf[u32]) {\n"
            "    let tid = @gpu_local_id().x;\n"
            "    if tid < 4_u32 { @gpu_workgroup_barrier(); }\n"
            "    b[tid] = tid;\n"
            "}\n"
            "pub fn main() -> i32 { return 0_i32; }\n",
            encoding="utf-8",
        )
        r = run_cmd([eonc, "check", str(bad_bar)])
        assert r.returncode != 0 and "E0822" in r.stderr, f"expected E0822, got rc={r.returncode} err={r.stderr}"

        # 2. A vertex and a fragment shader (helper function, discard, texture sample, flat int) and
        #    a compute shader (@gpu_shared, barrier, while)
        shaders = p / "shaders.eon"
        shaders.write_text(
            "module gpu_demo;\n\n"
            "@layout(std430)\n"
            "pub struct Quad {\n"
            "    pub bounds: f32x4;\n"
            "    pub color: f32x4;\n"
            "    pub corner_radius: f32;\n"
            "    pub border_width: f32;\n"
            "    pub flags: u32;\n"
            "    pub _pad: u32;\n"
            "}\n\n"
            "@layout(std430)\n"
            "pub struct QuadVsOut {\n"
            "    @position pub pos: f32x4;\n"
            "    @location(0) pub local_pos: f32x2;\n"
            "    @location(1) pub half_size: f32x2;\n"
            "    @location(2) pub color: f32x4;\n"
            "    @location(3) pub params: f32x2;\n"
            "    @location(4) pub flags: u32;\n"
            "}\n\n"
            "fn rounded_box_sdf(p: f32x2, b: f32x2, r: f32) -> f32 {\n"
            "    let qx = @gpu_abs(p.x) - b.x + r;\n"
            "    let qy = @gpu_abs(p.y) - b.y + r;\n"
            "    let ox = @gpu_max(qx, 0.0_f32);\n"
            "    let oy = @gpu_max(qy, 0.0_f32);\n"
            "    let outside = @gpu_length(f32x2.{ ox, oy });\n"
            "    let inside = @gpu_min(@gpu_max(qx, qy), 0.0_f32);\n"
            "    return outside + inside - r;\n"
            "}\n\n"
            "@gpu(.Vertex)\n"
            "pub fn quad_vs(\n"
            "    @binding(0, 0) quads: read GpuBuf[Quad],\n"
            "    @push_const viewport: f32x4,\n"
            ") -> QuadVsOut {\n"
            "    let vi = @gpu_vertex_index();\n"
            "    let ii = @gpu_instance_index();\n"
            "    let q = quads[ii];\n"
            "    let ux: f32 = if (vi == 1_u32) || (vi == 2_u32) || (vi == 5_u32) { 1.0_f32 } else { 0.0_f32 };\n"
            "    let uy: f32 = if (vi == 2_u32) || (vi == 4_u32) || (vi == 5_u32) { 1.0_f32 } else { 0.0_f32 };\n"
            "    let px = q.bounds.x + ux * q.bounds.z;\n"
            "    let py = q.bounds.y + uy * q.bounds.w;\n"
            "    let ndc_x = (px / viewport.x) * 2.0_f32 - 1.0_f32;\n"
            "    let ndc_y = (py / viewport.y) * 2.0_f32 - 1.0_f32;\n"
            "    let hs = f32x2.{ q.bounds.z * 0.5_f32, q.bounds.w * 0.5_f32 };\n"
            "    let lp = f32x2.{ (ux - 0.5_f32) * q.bounds.z, (uy - 0.5_f32) * q.bounds.w };\n"
            "    return QuadVsOut.{\n"
            "        pos: f32x4.{ ndc_x, ndc_y, 0.0_f32, 1.0_f32 },\n"
            "        local_pos: lp,\n"
            "        half_size: hs,\n"
            "        color: q.color,\n"
            "        params: f32x2.{ q.corner_radius, q.border_width },\n"
            "        flags: q.flags,\n"
            "    };\n"
            "}\n\n"
            "@gpu(.Fragment)\n"
            "pub fn quad_fs(\n"
            "    @binding(0, 1) atlas: read GpuImage2D[f32x4],\n"
            "    @location(0) local_pos: f32x2,\n"
            "    @location(1) half_size: f32x2,\n"
            "    @location(2) color: f32x4,\n"
            "    @location(3) params: f32x2,\n"
            "    @location(4) flags: u32,\n"
            ") -> f32x4 {\n"
            "    let fc = @gpu_frag_coord();\n"
            "    let d = rounded_box_sdf(local_pos, half_size, params.x);\n"
            "    let alpha = 1.0_f32 - @gpu_smoothstep(-0.5_f32, 0.5_f32, d);\n"
            "    if alpha <= 0.001_f32 {\n"
            "        @gpu_discard();\n"
            "    }\n"
            "    let uv = f32x2.{ @gpu_clamp(fc.x * 0.001_f32, 0.0_f32, 1.0_f32), @gpu_clamp(fc.y * 0.001_f32, 0.0_f32, 1.0_f32) };\n"
            "    let tex = atlas.sample(uv);\n"
            "    let mul: f32 = if flags == 1_u32 { tex.x } else { 1.0_f32 };\n"
            "    let a = color.w * alpha * mul;\n"
            "    return f32x4.{ color.x * a, color.y * a, color.z * a, a };\n"
            "}\n\n"
            "@gpu(.Compute, local_size = (8, 8, 1))\n"
            "pub fn tile_cs(\n"
            "    @binding(0, 0) quads: read GpuBuf[Quad],\n"
            "    @binding(0, 1) out_buf: write GpuBuf[f32],\n"
            "    @push_const screen: u32x2,\n"
            ") {\n"
            "    @gpu_shared var tile: [64]f32 = [0.0_f32; 64];\n"
            "    let gid = @gpu_global_id();\n"
            "    let lid = @gpu_local_id();\n"
            "    let lidx = (lid.y *% 8_u32 +% lid.x) & 63_u32;\n"
            "    tile[lidx] = quads[0_u32].corner_radius;\n"
            "    @gpu_workgroup_barrier();\n"
            "    if gid.x < screen.x && gid.y < screen.y {\n"
            "        let idx = gid.y *% screen.x +% gid.x;\n"
            "        var acc: f32 = tile[lidx];\n"
            "        var k: u32 = 0_u32;\n"
            "        while k < 4_u32 {\n"
            "            acc = acc + @gpu_exp(-0.5_f32 * k.to_float.[f32]());\n"
            "            k = k +% 1_u32;\n"
            "        }\n"
            "        out_buf[idx] = acc;\n"
            "    }\n"
            "}\n\n"
            "pub fn main() -> i32 {\n"
            "    let vs_spv = @embed_gpu_spirv(\"quad_vs\");\n"
            "    let fs_spv = @embed_gpu_spirv(quad_fs);\n"
            "    let cs_spv = @embed_gpu_spirv(\"tile_cs\");\n"
            "    let vs_msl = @embed_gpu_msl(\"quad_vs\");\n"
            "    let fs_msl = @embed_gpu_msl(quad_fs);\n"
            "    let cs_msl = @embed_gpu_msl(\"tile_cs\");\n"
            "    if vs_spv.len < 20_usize || (vs_spv.len % 4_usize) != 0_usize { return 1_i32; }\n"
            "    if fs_spv.len < 20_usize || (fs_spv.len % 4_usize) != 0_usize { return 2_i32; }\n"
            "    if cs_spv.len < 20_usize || (cs_spv.len % 4_usize) != 0_usize { return 3_i32; }\n"
            "    if vs_spv[0_usize] != 0x03_u8 || vs_spv[1_usize] != 0x02_u8 || vs_spv[2_usize] != 0x23_u8 || vs_spv[3_usize] != 0x07_u8 { return 4_i32; }\n"
            "    if fs_spv[0_usize] != 0x03_u8 || fs_spv[1_usize] != 0x02_u8 || fs_spv[2_usize] != 0x23_u8 || fs_spv[3_usize] != 0x07_u8 { return 5_i32; }\n"
            "    if cs_spv[0_usize] != 0x03_u8 || cs_spv[1_usize] != 0x02_u8 || cs_spv[2_usize] != 0x23_u8 || cs_spv[3_usize] != 0x07_u8 { return 6_i32; }\n"
            "    if vs_msl.len < 50_usize || fs_msl.len < 50_usize || cs_msl.len < 50_usize { return 7_i32; }\n"
            "    return 42_i32;\n"
            "}\n",
            encoding="utf-8",
        )

        msl_checks = {
            "quad_vs": ["vertex EonVsOut quad_vs", "[[position]]", "[[user(locn0)]]", "[[flat]]", "[[vertex_id]]", "[[instance_id]]"],
            "quad_fs": ["fragment float4 quad_fs", "static inline float eon_fn_", "discard_fragment()", "smoothstep(", ".sample(_smp,", "[[stage_in]]"],
            "tile_cs": ["kernel void tile_cs", "threadgroup float _s", "threadgroup_barrier(mem_flags::mem_threadgroup)", "exp(", "[[thread_position_in_grid]]"],
        }
        for entry, must_have in msl_checks.items():
            spv1 = p / f"{entry}_1.spv"
            spv2 = p / f"{entry}_2.spv"
            msl1 = p / f"{entry}_1.metal"
            msl2 = p / f"{entry}_2.metal"
            r1 = run_cmd([eonc, "emit-spirv", "--entry", entry, "-o", str(spv1), str(shaders)])
            assert r1.returncode == 0, f"emit-spirv {entry} failed:\n{r1.stderr}"
            r2 = run_cmd([eonc, "emit-spirv", "--entry", entry, "-o", str(spv2), str(shaders)])
            assert r2.returncode == 0 and spv1.read_bytes() == spv2.read_bytes(), f"emit-spirv {entry} non-deterministic"
            rv = run_cmd([spirv_val, "--target-env", "vulkan1.3", str(spv1)])
            assert rv.returncode == 0, f"spirv-val vulkan1.3 failed on {entry}:\n{rv.stdout}\n{rv.stderr}"
            rv0 = run_cmd([spirv_val, str(spv1)])
            assert rv0.returncode == 0, f"spirv-val default failed on {entry}:\n{rv0.stdout}\n{rv0.stderr}"

            m1 = run_cmd([eonc, "emit-msl", "--entry", entry, "-o", str(msl1), str(shaders)])
            assert m1.returncode == 0, f"emit-msl {entry} failed:\n{m1.stderr}"
            m2 = run_cmd([eonc, "emit-msl", "--entry", entry, "-o", str(msl2), str(shaders)])
            assert m2.returncode == 0 and msl1.read_text() == msl2.read_text(), f"emit-msl {entry} non-deterministic"
            mtxt = msl1.read_text(encoding="utf-8")
            assert "#include <metal_stdlib>" in mtxt and "goto " not in mtxt, f"invalid MSL in {entry}"
            for tok in must_have:
                assert tok in mtxt, f"missing `{tok}` in emitted MSL for {entry}"

        # 3. Live @embed_gpu_spirv & @embed_gpu_msl across interp, x86_64, aarch64, riscv64, windows
        ri = run_cmd([eonc, "run", "--interp", str(shaders)])
        assert ri.returncode == 42, f"interp embed_gpu failed rc={ri.returncode}: {ri.stderr}"

        exe_x64 = p / "embed_x64"
        rx = run_cmd([eonc, "build", "--native", "--release", str(shaders), "-o", str(exe_x64)])
        assert rx.returncode == 0, f"x64 embed_gpu build failed: {rx.stderr}"
        assert run_cmd([str(exe_x64)]).returncode == 42

        qa64 = shutil.which("qemu-aarch64")
        if qa64:
            exe_a64 = p / "embed_a64"
            ra = run_cmd([eonc, "build", "--native", "--target=aarch64-linux", str(shaders), "-o", str(exe_a64)])
            assert ra.returncode == 0, f"a64 embed_gpu build failed: {ra.stderr}"
            assert run_cmd([qa64, str(exe_a64)]).returncode == 42

        qrv64 = shutil.which("qemu-riscv64")
        if qrv64:
            exe_rv64 = p / "embed_rv64"
            rr = run_cmd([eonc, "build", "--native", "--target=riscv64-linux", str(shaders), "-o", str(exe_rv64)])
            assert rr.returncode == 0, f"rv64 embed_gpu build failed: {rr.stderr}"
            assert run_cmd([qrv64, str(exe_rv64)]).returncode == 42

        wine = shutil.which("wine")
        if wine:
            exe_win = p / "embed_win.exe"
            rw = run_cmd([eonc, "build", "--native", "--release", "--target=x86_64-windows", str(shaders), "-o", str(exe_win)])
            assert rw.returncode == 0, f"windows embed_gpu build failed: {rw.stderr}"
            wr = subprocess.run([wine, str(exe_win)], env={**os.environ, "WINEDEBUG": "-all"}, capture_output=True)
            assert wr.returncode == 42, f"wine embed_gpu rc={wr.returncode}"

    print("[PASS] @gpu shaders: diagnostics, SPIR-V and Metal output")


def run_in_all_modes(eonc: str, src_path: Path, out_dir: Path):
    """Run a program that exits with 0 in the interpreter, in the dev, release and sanitizer builds,
    and on AArch64 and RISC-V under QEMU."""
    name = src_path.stem
    ri = run_cmd([eonc, "run", "--interp", str(src_path)])
    assert ri.returncode == 0, f"{name}: --interp failed rc={ri.returncode}:\n{ri.stdout}\n{ri.stderr}"

    for mode in ("dev", "release", "sanitize"):
        exe = out_dir / f"{name}_{mode}"
        rb = run_cmd([eonc, "build", f"--{mode}", str(src_path), "-o", str(exe)])
        assert rb.returncode == 0, f"{name}: {mode} build failed:\n{rb.stdout}\n{rb.stderr}"
        rr = run_cmd([str(exe)])
        assert rr.returncode == 0, f"{name}: {mode} run failed rc={rr.returncode}:\n{rr.stdout}\n{rr.stderr}"

    for arch in ("aarch64", "riscv64"):
        exe = out_dir / f"{name}_{arch}"
        rb = run_cmd([eonc, "build", "--native", f"--target={arch}-linux", str(src_path), "-o", str(exe)])
        assert rb.returncode == 0, f"{name}: {arch} build failed:\n{rb.stderr}"
        rr = run_cmd([f"qemu-{arch}", str(exe)])
        assert rr.returncode == 0, f"{name}: {arch} run failed rc={rr.returncode}"


def test_function_pointers(eonc: str):
    """Function pointers without captures take 8 bytes and may be stored anywhere. Capturing closures
    may not. A missing import of a type's methods is reported as E0132."""
    src_path = ROOT / "tests" / "selfhost" / "function_pointers.eon"
    with tempfile.TemporaryDirectory(prefix="eon_fnptr_") as td:
        p = Path(td)

        # 1. Run the program in every mode and on every architecture
        run_in_all_modes(eonc, src_path, p)

        # 2. `str.bytes_eq(...)` without `import core.str;` -> E0132, not an internal error
        #    (EIR-Lint)
        bad_str = p / "missing_str_import.eon"
        bad_str.write_text(
            "module test.missing_str;\n"
            "pub fn eq(a: *str, b: *str) -> bool {\n"
            "    return str.bytes_eq(a.as_bytes(), b.as_bytes());\n"
            "}\n"
            "pub fn main() -> i32 { return 0_i32; }\n",
            encoding="utf-8",
        )
        r_str = run_cmd([eonc, "build", "--release", str(bad_str), "-o", str(p / "bad_str_bin")])
        out_str = r_str.stdout + r_str.stderr
        assert r_str.returncode != 0 and "E0132" in out_str and "EIR-Lint" not in out_str, (
            f"Expected clean E0132 without EIR-Lint for missing core.str, got rc={r_str.returncode}:\n{out_str}"
        )

        # 3. A comptime check for duplicate key bindings -> E0520
        bad_dup = p / "dup_keymap.eon"
        bad_dup.write_text(
            "module test.dup_keymap;\n"
            "pub struct KeySpec { pub ctx: u16; pub key: u16; pub mods: u8; }\n"
            "comptime fn check_no_dups(xs: *[KeySpec]) -> bool {\n"
            "    var i: usize = 0_usize;\n"
            "    while i < xs.len {\n"
            "        var j: usize = i +% 1_usize;\n"
            "        while j < xs.len {\n"
            "            if xs[i].ctx == xs[j].ctx && xs[i].key == xs[j].key && xs[i].mods == xs[j].mods {\n"
            "                @compile_error(\"duplicate keybinding detected\");\n"
            "                return false;\n"
            "            }\n"
            "            j = j +% 1_usize;\n"
            "        }\n"
            "        i = i +% 1_usize;\n"
            "    }\n"
            "    return true;\n"
            "}\n"
            "const BAD: [2]KeySpec = [\n"
            "    KeySpec.{ ctx: 1_u16, key: 13_u16, mods: 2_u8 },\n"
            "    KeySpec.{ ctx: 1_u16, key: 13_u16, mods: 2_u8 },\n"
            "];\n"
            "const OK: bool = comptime { check_no_dups(&BAD) };\n"
            "pub fn main() -> i32 { return if OK { 0_i32 } else { 1_i32 }; }\n",
            encoding="utf-8",
        )
        r_dup = run_cmd([eonc, "check", str(bad_dup)])
        out_dup = r_dup.stdout + r_dup.stderr
        assert r_dup.returncode != 0 and "E0520" in out_dup and "duplicate keybinding detected" in out_dup, (
            f"Expected E0520 duplicate keybinding error, got rc={r_dup.returncode}:\n{out_dup}"
        )

    print("[PASS] Function pointers")


def test_closure_abi(eonc: str):
    """Eon functions, @extern("C") functions and closures must be callable through a closure, and C
    functions also through a plain function pointer."""
    src_path = ROOT / "tests" / "selfhost" / "closure_abi.eon"
    with tempfile.TemporaryDirectory(prefix="eon_closure_") as td:
        p = Path(td)
        run_in_all_modes(eonc, src_path, p)

        # An extern "C" function (`abs`) as a function pointer (8 bytes) and as a closure (16 bytes)
        ext_src = p / "extern_function.hal.eon"
        ext_src.write_text(
            "module test.extern_function @hal;\n"
            "extern \"C\" fn abs(x: i32) -> i32;\n"
            "pub fn main() -> i32 {\n"
            "    let bare: fn(i32) -> i32 = abs;\n"
            "    if bare(-42_i32) != 42_i32 { return 1_i32; }\n"
            "    let cap: i32 = 10_i32;\n"
            "    var cl = |x: i32| { x +% cap };\n"
            "    if cl(5_i32) != 15_i32 { return 2_i32; }\n"
            "    cl = abs;\n"
            "    if cl(-99_i32) != 99_i32 { return 3_i32; }\n"
            "    return 0_i32;\n"
            "}\n",
            encoding="utf-8",
        )
        for mode, flags in (("dev", ["--dev"]), ("release", ["--release"]), ("sanitize", ["--sanitize"])):
            exe = p / f"extern_function_{mode}"
            rb = run_cmd([eonc, "build", *flags, "-l", "libc.so.6", str(ext_src), "-o", str(exe)])
            assert rb.returncode == 0, f"closure ABI: extern FnRef {mode} build failed:\n{rb.stdout}\n{rb.stderr}"
            rr = run_cmd([str(exe)])
            assert rr.returncode == 0, f"closure ABI: extern FnRef {mode} run failed rc={rr.returncode}:\n{rr.stdout}\n{rr.stderr}"

    print("[PASS] Calls through closures")


def test_void_tails(eonc: str):
    """`if`, `match` and `loop` without a value may end the arms of a `match` without a value."""
    with tempfile.TemporaryDirectory(prefix="eon_void_tail_") as td:
        run_in_all_modes(eonc, ROOT / "tests" / "selfhost" / "void_if_match_tail.eon", Path(td))
    print("[PASS] Arms of a match without a value")


def test_shared_library(eonc: str):
    """A shared library runs @init and @fini, and its allocator works in threads it did not start."""
    with tempfile.TemporaryDirectory(prefix="eon_shared_dlopen_") as td:
        p = Path(td)
        plugin_src = p / "plugin.hal.eon"
        plugin_src.write_text(
            "module dltest.plugin @hal;\n"
            "import core.col;\n"
            "import std.rt;\n"
            "import std.alloc;\n"
            "const SLOT_INIT: usize = 0_usize;\n"
            "const SLOT_FINI_PTR: usize = 1_usize;\n"
            "@init\n"
            "fn on_load() {\n"
            "    let _ = rt.dso_slot_fetch_add(SLOT_INIT, 1_u64);\n"
            "    var ac = alloc.shared_root_cap();\n"
            "    var b = col.DynBuf.[u64].init(&mut ac, 16_usize) catch { return; };\n"
            "    let _ = b.push(&mut ac, 77_u64) catch {};\n"
            "    b.destroy(&mut ac);\n"
            "}\n"
            "@fini\n"
            "fn on_unload() {\n"
            "    let addr = rt.dso_slot_load(SLOT_FINI_PTR);\n"
            "    if addr != 0_u64 {\n"
            "        raw {\n"
            "            let ptr = rawptr_mut.[u64].from_usize(addr.trunc.[usize]());\n"
            "            ptr.* = 0xCAFE_u64;\n"
            "        }\n"
            "    }\n"
            "}\n"
            "@extern(\"C\")\n"
            "pub fn plugin_init_count() -> u64 { return rt.dso_slot_load(SLOT_INIT); }\n"
            "@extern(\"C\")\n"
            "pub fn plugin_set_fini_ptr(addr: u64) { rt.dso_slot_store(SLOT_FINI_PTR, addr); }\n"
            "@extern(\"C\")\n"
            "pub fn plugin_mt_work(tid: u64, iters: u64) -> u64 {\n"
            "    var ac = alloc.shared_root_cap();\n"
            "    var acc: u64 = 0_u64;\n"
            "    var i: u64 = 0_u64;\n"
            "    while i < iters {\n"
            "        var b1 = col.DynBuf.[u64].init(&mut ac, 8_usize) catch { return 0_u64; };\n"
            "        var k: u64 = 0_u64;\n"
            "        while k < 16_u64 {\n"
            "            let _ = b1.push(&mut ac, tid *% 1000_u64 +% i +% k) catch {};\n"
            "            k = k +% 1_u64;\n"
            "        }\n"
            "        let s1 = b1.as_slice();\n"
            "        if s1.len > 15_usize { acc = acc +% s1[15_usize]; }\n"
            "        b1.destroy(&mut ac);\n"
            "        if (i & 63_u64) == 0_u64 {\n"
            "            var b2 = col.DynBuf.[u64].init(&mut ac, 1024_usize) catch { return 0_u64; };\n"
            "            let _ = b2.push(&mut ac, i ^ tid) catch {};\n"
            "            let s2 = b2.as_slice();\n"
            "            if s2.len > 0_usize { acc = acc +% s2[0_usize]; }\n"
            "            b2.destroy(&mut ac);\n"
            "        }\n"
            "        i = i +% 1_u64;\n"
            "    }\n"
            "    return acc;\n"
            "}\n",
            encoding="utf-8",
        )
        so_path = p / "libplugin.so"
        rb = run_cmd([eonc, "build", "--release", "--shared", str(plugin_src), "-o", str(so_path)])
        assert rb.returncode == 0, f"shared build failed:\n{rb.stdout}\n{rb.stderr}"

        re_dyn = run_cmd(["readelf", "-d", str(so_path)])
        assert re_dyn.returncode == 0
        assert "INIT_ARRAY" in re_dyn.stdout and "FINI_ARRAY" in re_dyn.stdout, f"Missing INIT/FINI_ARRAY:\n{re_dyn.stdout}"

        od = run_cmd(["objdump", "-d", str(so_path)])
        assert od.returncode == 0
        assert "%gs:" not in od.stdout, "Shared library must not reference %gs segment register!"

        cc = shutil.which("cc") or shutil.which("gcc")
        if cc:
            host_c = p / "host.c"
            host_bin = p / "host"
            host_c.write_text(
                "#define _GNU_SOURCE\n"
                "#include <dlfcn.h>\n#include <pthread.h>\n#include <stdint.h>\n#include <stdio.h>\n"
                "typedef uint64_t (*f_init_t)(void);\n"
                "typedef void (*f_fini_t)(uint64_t);\n"
                "typedef uint64_t (*f_work_t)(uint64_t, uint64_t);\n"
                "struct arg { f_work_t fn; uint64_t tid; uint64_t n; uint64_t out; };\n"
                "static void *thr(void *p){ struct arg *a=(struct arg*)p; a->out=a->fn(a->tid,a->n); return NULL; }\n"
                "static uint64_t ref(uint64_t tid, uint64_t n){\n"
                "    uint64_t acc=0; for(uint64_t i=0;i<n;i++){ acc+=tid*1000ULL+i+15ULL; if((i&63ULL)==0) acc+=(i^tid); } return acc;\n"
                "}\n"
                "int main(int argc, char **argv){\n"
                "    for(int c=0;c<2;c++){\n"
                "        void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL); if(!h) return 1;\n"
                "        f_init_t fi=(f_init_t)dlsym(h,\"plugin_init_count\");\n"
                "        f_fini_t ff=(f_fini_t)dlsym(h,\"plugin_set_fini_ptr\");\n"
                "        f_work_t fw=(f_work_t)dlsym(h,\"plugin_mt_work\");\n"
                "        if(!fi||!ff||!fw) return 2;\n"
                "        if(fi()!=1) return 3;\n"
                "        volatile uint64_t flag=0; ff((uint64_t)(uintptr_t)&flag);\n"
                "        pthread_t th[8]; struct arg a[8];\n"
                "        for(int t=0;t<8;t++){ a[t]=(struct arg){fw,(uint64_t)(t+1),1000,0}; pthread_create(&th[t],NULL,thr,&a[t]); }\n"
                "        for(int t=0;t<8;t++){ pthread_join(th[t],NULL); if(a[t].out!=ref(a[t].tid,a[t].n)) return 4; }\n"
                "        if(dlclose(h)!=0) return 5;\n"
                "        if(flag!=0xCAFEULL) return 6;\n"
                "    }\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            rc_c = run_cmd([cc, "-O2", "-pthread", str(host_c), "-ldl", "-o", str(host_bin)])
            assert rc_c.returncode == 0, f"C host build failed:\n{rc_c.stderr}"
            rr = run_cmd([str(host_bin), str(so_path)])
            assert rr.returncode == 0, f"dlopen multi-threaded host failed rc={rr.returncode}:\n{rr.stdout}\n{rr.stderr}"

    print("[PASS] Shared libraries with @init and @fini")


def test_binary_hardening(eonc: str) -> None:
    """--protect, --obf-seed, @protect, encrypted strings, stripped symbols and the integrity check."""
    with tempfile.TemporaryDirectory(prefix="eon_protect_") as td:
        p = Path(td)
        src = p / "hardened_app.eon"
        src.write_text(
            "module demo.hardened;\n"
            "import std.rt;\n"
            "\n"
            "@hot\n"
            "fn hot_mix(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {\n"
            "    return ((a +% b) ^ (c *% 3_u64)) +% ((d ^ e) +% f);\n"
            "}\n"
            "\n"
            "@protect(light)\n"
            "fn light_calc(x: u64, y: u64) -> u64 {\n"
            "    let a = (x +% y) ^ 0x1234_5678_9ABC_DEF0_u64;\n"
            "    let b = (a -% y) & 0x0F0F_0F0F_F0F0_F0F0_u64;\n"
            "    let c = (a | b) +% 0x42_u64;\n"
            "    return c ^ (x -% y);\n"
            "}\n"
            "\n"
            "@protect(cff)\n"
            "fn cff_loop(n: u64, seed: u64) -> u64 {\n"
            "    var acc: u64 = seed ^ 0xCAFE_BABE_1234_5678_u64;\n"
            "    var i: u64 = 0_u64;\n"
            "    while i < n {\n"
            "        if (i & 1_u64) == 0_u64 {\n"
            "            acc = (acc +% (i *% 7_u64)) ^ (acc >> 3_u64);\n"
            "        } else {\n"
            "            acc = (acc -% (i +% 13_u64)) +% ((acc & 0xFF_u64) <<% 5_u64);\n"
            "        }\n"
            "        i = i +% 1_u64;\n"
            "    }\n"
            "    return acc;\n"
            "}\n"
            "\n"
            "@protect(cff)\n"
            "fn cff_switch(k: u32, v: u64) -> u64 {\n"
            "    match k {\n"
            "        0_u32 => { return v +% 10_u64; }\n"
            "        1_u32 => { return v ^ 0x55AA_u64; }\n"
            "        2_u32 => { return v *% 7_u64; }\n"
            "        _ => { return v -% 3_u64; }\n"
            "    }\n"
            "}\n"
            "\n"
            "@protect(vm)\n"
            "fn vm_arith_loop(n: u64, seed: u64) -> u64 {\n"
            "    var acc: u64 = seed;\n"
            "    var i: u64 = 0_u64;\n"
            "    while i < n {\n"
            "        if (i & 3_u64) == 0_u64 {\n"
            "            acc = (acc +% 0x9E37_79B9_u64) ^ (i *% 17_u64);\n"
            "        } else if (i & 1_u64) == 1_u64 {\n"
            "            acc = (acc -% i) ^ (acc >> 5_u64);\n"
            "        } else {\n"
            "            acc = (acc *% 3_u64) +% (i <<% 2_u64);\n"
            "        }\n"
            "        i = i +% 1_u64;\n"
            "    }\n"
            "    return acc;\n"
            "}\n"
            "\n"
            "@protect(vm)\n"
            "fn vm_signed_branch(a: i32, b: i32) -> i32 {\n"
            "    if a < b {\n"
            "        return (b -% a) *% 3_i32;\n"
            "    }\n"
            "    return (a -% b) +% 11_i32;\n"
            "}\n"
            "\n"
            "@cold\n"
            "fn unused_cold_anchor(x: u64) -> u64 {\n"
            "    return x ^ 0x5555_AAAA_3333_CCCC_u64;\n"
            "}\n"
            "\n"
            "pub fn main() -> i32 {\n"
            "    let sentinel = \"EON_HARDENING_LITERAL_773311\";\n"
            "    let h1 = hot_mix(1_u64, 2_u64, 3_u64, 4_u64, 5_u64, 6_u64);\n"
            "    let h2 = light_calc(0x11223344_u64, 0x55667788_u64);\n"
            "    let h3 = cff_loop(25_u64, 0xABCDEF01_u64);\n"
            "    let h4 = vm_arith_loop(25_u64, 0x13579BDF_u64);\n"
            "    let h5 = vm_signed_branch(-10_i32, 7_i32);\n"
            "    let h6 = vm_signed_branch(20_i32, -3_i32);\n"
            "    let h7 = cff_switch(1_u32, 0x100_u64) +% cff_switch(2_u32, 9_u64);\n"
            "    if h5 != 51_i32 || h6 != 34_i32 { return 9_i32; }\n"
            "    if h1 == 0_u64 { let _ = unused_cold_anchor(h2); }\n"
            "    if !rt.code_integrity_ok() { return 7_i32; }\n"
            "    if rt.live_code_hash() == 0_u64 || rt.live_code_hash() != rt.expected_code_hash() { return 8_i32; }\n"
            "    rt.print_str(sentinel); rt.print_nl();\n"
            "    rt.print_u64(h1); rt.print_nl();\n"
            "    rt.print_u64(h2); rt.print_nl();\n"
            "    rt.print_u64(h3); rt.print_nl();\n"
            "    rt.print_u64(h4); rt.print_nl();\n"
            "    rt.print_i64(h5.widen.[i64]()); rt.print_nl();\n"
            "    rt.print_i64(h6.widen.[i64]()); rt.print_nl();\n"
            "    rt.print_u64(h7); rt.print_nl();\n"
            "    return 0_i32;\n"
            "}\n",
            encoding="utf-8",
        )

        b_plain = p / "app_plain"
        b_p1 = p / "app_prot1"
        b_p2 = p / "app_prot2"
        b_dev = p / "app_dev_prot"

        for cmd in [
            [eonc, "build", "--release", "--verify-opt", str(src), "-o", str(b_plain)],
            [eonc, "build", "--release", "--verify-opt", "--protect", "--obf-seed=0xDEADBEEFCAFE1234", str(src), "-o", str(b_p1)],
            [eonc, "build", "--release", "--verify-opt", "--protect", "--obf-seed=0x1122334455667788", str(src), "-o", str(b_p2)],
            [eonc, "build", "--dev", "--verify-opt", "--protect", "--obf-seed=0xDEADBEEFCAFE1234", str(src), "-o", str(b_dev)],
        ]:
            rb = run_cmd(cmd)
            assert rb.returncode == 0, f"Build failed ({cmd}):\n{rb.stdout}\n{rb.stderr}"

        r_plain = run_cmd([str(b_plain)])
        assert r_plain.returncode == 0, f"plain failed rc={r_plain.returncode}"
        for b in (b_p1, b_p2, b_dev):
            rr = run_cmd([str(b)])
            assert rr.returncode == 0, f"{b.name} failed rc={rr.returncode}"
            assert rr.stdout == r_plain.stdout, f"Output mismatch for {b.name}:\n{rr.stdout}\nvs\n{r_plain.stdout}"

        # String literal must not appear in plaintext on disk
        raw_p1 = b_p1.read_bytes()
        raw_p2 = b_p2.read_bytes()
        assert b"EON_HARDENING_LITERAL_773311" not in raw_p1, "Plaintext string leaked into protected binary!"
        assert raw_p1 != raw_p2, "Different --obf-seed values must produce distinct protected binaries!"

        # .symtab / .strtab must be stripped
        rs = run_cmd(["readelf", "-W", "-S", str(b_p1)])
        assert rs.returncode == 0
        assert ".symtab" not in rs.stdout and ".strtab" not in rs.stdout, f"Symbol table not stripped:\n{rs.stdout}"

        # Patching 1 byte inside .text (inside the cold unexecuted function or alignment pad) must break integrity check
        # Find .text file offset & size via readelf -W -S
        text_off = None
        text_sz = None
        for line in rs.stdout.splitlines():
            if "] .text " in line:
                parts = line.split()
                idx_t = parts.index(".text")
                text_off = int(parts[idx_t + 3], 16)
                text_sz = int(parts[idx_t + 4], 16)
                break
        assert text_off is not None and text_sz is not None and text_sz > 16
        # Flip the last byte of .text (inside padding/tail of cold function, never executed or harmless nop)
        tampered = bytearray(raw_p1)
        # Find a 0x90 (NOP) or 0xCC padding byte inside .text to flip safely without crashing execution
        flip_pos = None
        for off in range(text_off + text_sz - 1, text_off, -1):
            if tampered[off] == 0x00 or tampered[off] == 0x90:
                flip_pos = off
                break
        if flip_pos is not None:
            tampered[flip_pos] ^= 0x01
            b_tamp = p / "app_tampered"
            b_tamp.write_bytes(bytes(tampered))
            b_tamp.chmod(0o755)
            rt_res = run_cmd([str(b_tamp)])
            assert rt_res.returncode == 7, f"Expected tampered .text to fail code_integrity_ok (rc=7), got {rt_res.returncode}"

        # Protected --shared library: minimal .dynsym (only @extern("C"), not internal pub fn) + encrypted strings in @init
        sh_src = p / "prot_lib.eon"
        sh_src.write_text(
            "module demo.prot_lib;\n"
            "import std.rt;\n"
            "pub fn internal_pub_secret(x: u64) -> u64 { return x +% 1_u64; }\n"
            "@init\n"
            "fn lib_init() {\n"
            "    let tag = \"SHARED_ENC_STR_882200\";\n"
            "    let bs = tag.as_bytes();\n"
            "    if bs.len == 21_usize && bs[0_usize] == b'S' && bs[20_usize] == b'0' {\n"
            "        rt.dso_slot_store(0_usize, 1337_u64);\n"
            "    }\n"
            "}\n"
            "@extern(\"C\")\n"
            "pub fn api_check() -> u64 {\n"
            "    if !rt.code_integrity_ok() { return 0_u64; }\n"
            "    return rt.dso_slot_load(0_usize) +% internal_pub_secret(41_u64);\n"
            "}\n",
            encoding="utf-8",
        )
        so_p = p / "libprot.so"
        rso = run_cmd([eonc, "build", "--release", "--shared", "--protect", "--obf-seed=0xFEEDFACE", str(sh_src), "-o", str(so_p)])
        assert rso.returncode == 0, f"Protected shared build failed:\n{rso.stdout}\n{rso.stderr}"
        assert b"SHARED_ENC_STR_882200" not in so_p.read_bytes(), "Encrypted string leaked in protected .so!"
        rnm = run_cmd(["nm", "-D", "--defined-only", str(so_p)])
        assert rnm.returncode == 0
        assert "api_check" in rnm.stdout, f"Missing @extern(\"C\") export api_check:\n{rnm.stdout}"
        assert "internal_pub_secret" not in rnm.stdout, f"Internal pub fn leaked in protected .dynsym:\n{rnm.stdout}"
        cc = shutil.which("cc") or shutil.which("gcc")
        if cc:
            hc = p / "sh_host.c"
            hb = p / "sh_host"
            hc.write_text(
                "#include <dlfcn.h>\n#include <stdint.h>\n"
                "int main(int argc, char **argv){\n"
                "  void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL); if(!h) return 1;\n"
                "  uint64_t (*f)(void) = (uint64_t(*)(void))dlsym(h, \"api_check\"); if(!f) return 2;\n"
                "  uint64_t v = f(); dlclose(h);\n"
                "  return (v == 1379ULL) ? 0 : 3;\n"
                "}\n",
                encoding="utf-8",
            )
            assert run_cmd([cc, "-O2", str(hc), "-ldl", "-o", str(hb)]).returncode == 0
            rh = run_cmd([str(hb), str(so_p)])
            assert rh.returncode == 0, f"Protected .so dlopen check failed rc={rh.returncode}"

    print("[PASS] Binary hardening")


def test_incremental_real_projects(eonc: str):
    """Incremental builds of packages that use generics, closures, C functions and unsafe modules."""
    with tempfile.TemporaryDirectory(prefix="eon_inc_real_") as td:
        p = Path(td)
        (p / "pkg_lib" / "src").mkdir(parents=True)
        (p / "app" / "src").mkdir(parents=True)

        (p / "pkg_lib" / "build.eon").write_text(
            'module pkg_lib.build;\n'
            'pub fn build(b: *mut BuildCap) {\n'
            '    b.add_lib("pkg_lib", "src");\n'
            '}\n',
            encoding="utf-8",
        )
        lib_file = p / "pkg_lib" / "src" / "lib.eon"
        lib_file.write_text(
            "module pkg_lib.math;\n"
            "import core.col;\n"
            "pub iface Scorer {\n"
            "    fn score(self: *Self) -> u64;\n"
            "}\n"
            "pub struct Base { pub k: u64; }\n"
            "impl Scorer for Base {\n"
            "    fn score(self: *Self) -> u64 { return self.k *% 2_u64; }\n"
            "}\n"
            "fn priv_helper(x: u64) -> u64 { return x +% 3_u64; }\n"
            "pub fn fast_calc(x: u64) -> u64 @noalloc {\n"
            "    return priv_helper(x) +% 10_u64;\n"
            "}\n"
            "pub fn sum_vec(alloc: *mut AllocCap, n: u64) -> u64 ! OutOfMemory {\n"
            "    var buf = try col.DynBuf.[u64].init(alloc, 4_usize);\n"
            "    errdefer buf.destroy(alloc);\n"
            "    try buf.push(alloc, n);\n"
            "    try buf.push(alloc, fast_calc(n));\n"
            "    let s = buf.as_slice();\n"
            "    let res = if s.len >= 2_usize { s[0_usize] +% s[1_usize] } else { 0_u64 };\n"
            "    buf.destroy(alloc);\n"
            "    return res;\n"
            "}\n"
            "pub fn score_dyn(s: *dyn Scorer) -> u64 { return s.score(); }\n",
            encoding="utf-8",
        )

        (p / "app" / "build.eon").write_text(
            'module app.build;\n'
            'pub fn build(b: *mut BuildCap) {\n'
            '    b.add_dep("pkg_lib", "../pkg_lib");\n'
            '    b.allow_hal("app.cbridge");\n'
            '    b.link_lib("libc.so.6");\n'
            '    b.set_out_dir("out");\n'
            '    b.add_exe("demo", "src");\n'
            '}\n',
            encoding="utf-8",
        )
        (p / "app" / "src" / "cbridge.hal.eon").write_text(
            'module app.cbridge @hal;\n'
            'extern "C" fn abs(x: i32) -> i32;\n'
            'pub fn c_abs(x: i32) -> i32 {\n'
            '    return abs(x);\n'
            '}\n',
            encoding="utf-8",
        )
        (p / "app" / "src" / "main.eon").write_text(
            "module app.main;\n"
            "import pkg_lib.math;\n"
            "import app.cbridge;\n"
            "fn add_one(v: u64) -> u64 { return v +% 1_u64; }\n"
            "fn apply_fn(f: fn(u64) -> u64, x: u64) -> u64 { return f(x); }\n"
            "pub fn main(env: *mut Env) -> i32 ! OutOfMemory {\n"
            "    let s = try math.sum_vec(&mut env.alloc, 5_u64);\n"
            "    let base = math.Base.{ k: 4_u64 };\n"
            "    let d = math.score_dyn(&base);\n"
            "    let a = cbridge.c_abs(-3_i32).widen.[i64]().bitcast.[u64]();\n"
            "    let bias: u64 = 2_u64;\n"
            "    let cl = |v: u64| { v +% bias };\n"
            "    let r = apply_fn(add_one, cl(s +% d +% a));\n"
            "    return (r & 127_u64).trunc.[i32]();\n"
            "}\n",
            encoding="utf-8",
        )

        app_dir = p / "app"
        cache_root = app_dir / "out" / ".eon-cache" / "demo"
        out_bin = app_dir / "out" / "demo"

        # 1. Cold default build --release --audit-tcb:
        # s = 5 + (5+3+10) = 23, d = 8, a = 3, cl = +2, add_one = +1 -> r = 37
        r1 = run_cmd([eonc, "build", "--release", "--audit-tcb"], cwd=app_dir)
        assert r1.returncode == 0, f"cold project release build failed:\n{r1.stdout}\n{r1.stderr}"
        assert "app.cbridge" in r1.stdout, f"expected TCB audit output on cold build:\n{r1.stdout}"
        rel_dirs = [d for d in cache_root.glob("release*") if "-lto" not in d.name]
        assert len(rel_dirs) == 1, f"expected 1 default release cache dir under {cache_root}, got {rel_dirs}"
        rel_cache = rel_dirs[0]
        assert (rel_cache / "_inc_prog.emi").is_file(), "expected default release manifest"
        assert (rel_cache / "_comdat.emi").is_file(), "expected _comdat.emi for generics/dyn/fnref"
        assert (rel_cache / "_cached_bin").is_file(), "expected _cached_bin"
        assert subprocess.run([str(out_bin)]).returncode == 37

        main_emi = rel_cache / "app.main.emi"
        assert main_emi.is_file(), "expected app.main.emi"
        main_emi_mtime_1 = main_emi.stat().st_mtime_ns

        # 2. `eon run --release` without changes, from the project, from its parent directory and
        #    with an absolute path -> all use the same cache
        r2 = run_cmd([eonc, "run", "--release"], cwd=app_dir)
        assert r2.returncode == 37, f"expected rc=37 from warm eon run --release, got {r2.returncode}:\n{r2.stderr}"
        assert main_emi.stat().st_mtime_ns == main_emi_mtime_1
        r2_rel = run_cmd([eonc, "run", "--release", "app"], cwd=p)
        assert r2_rel.returncode == 37 and main_emi.stat().st_mtime_ns == main_emi_mtime_1, "relative path must share cache with cwd=app"
        r2_abs = run_cmd([eonc, "run", "--release", str(app_dir)], cwd=p)
        assert r2_abs.returncode == 37 and main_emi.stat().st_mtime_ns == main_emi_mtime_1, "absolute path must share cache with relative path"

        # 3. Body-only edit in pkg_lib/src/lib.eon (add 10 -> 20, plus instantiate a NEW generic DynBuf[u32]!):
        # s = 5 + (5+3+20) + 1 = 34, d = 8, a = 3, cl = +2, add_one = +1 -> r = 48
        lib_file.write_text(
            "module pkg_lib.math;\n"
            "import core.col;\n"
            "pub iface Scorer {\n"
            "    fn score(self: *Self) -> u64;\n"
            "}\n"
            "pub struct Base { pub k: u64; }\n"
            "impl Scorer for Base {\n"
            "    fn score(self: *Self) -> u64 { return self.k *% 2_u64; }\n"
            "}\n"
            "fn priv_helper(x: u64) -> u64 { return x +% 3_u64; }\n"
            "pub fn fast_calc(x: u64) -> u64 @noalloc {\n"
            "    return priv_helper(x) +% 20_u64;\n"
            "}\n"
            "pub fn sum_vec(alloc: *mut AllocCap, n: u64) -> u64 ! OutOfMemory {\n"
            "    var buf = try col.DynBuf.[u64].init(alloc, 4_usize);\n"
            "    errdefer buf.destroy(alloc);\n"
            "    var b32 = try col.DynBuf.[u32].init(alloc, 2_usize);\n"
            "    errdefer b32.destroy(alloc);\n"
            "    try b32.push(alloc, 1_u32);\n"
            "    try buf.push(alloc, n);\n"
            "    try buf.push(alloc, fast_calc(n));\n"
            "    let s = buf.as_slice();\n"
            "    let s32 = b32.as_slice();\n"
            "    let extra: u64 = if s32.len >= 1_usize { s32[0_usize].widen.[u64]() } else { 0_u64 };\n"
            "    let res = (if s.len >= 2_usize { s[0_usize] +% s[1_usize] } else { 0_u64 }) +% extra;\n"
            "    b32.destroy(alloc);\n"
            "    buf.destroy(alloc);\n"
            "    return res;\n"
            "}\n"
            "pub fn score_dyn(s: *dyn Scorer) -> u64 { return s.score(); }\n",
            encoding="utf-8",
        )
        r3 = run_cmd([eonc, "build", "--release", "--audit-tcb"], cwd=app_dir)
        assert r3.returncode == 0, f"incremental 1-file edit failed:\n{r3.stdout}\n{r3.stderr}"
        assert "app.cbridge" in r3.stdout, f"expected cached TCB audit output on incremental build:\n{r3.stdout}"
        assert main_emi.stat().st_mtime_ns == main_emi_mtime_1, "app.main.emi should NOT be recompiled on body-only pkg_lib edit!"
        assert subprocess.run([str(out_bin)]).returncode == 48

        # 4. Switch to --dev, then back to --release (must restore _cached_bin cleanly!), then --release --lto, then --rebuild / --no-cache
        r4 = run_cmd([eonc, "run", "--dev"], cwd=app_dir)
        assert r4.returncode == 48, f"dev run failed: rc={r4.returncode}\n{r4.stderr}"
        dev_dirs = list(cache_root.glob("dev*"))
        assert len(dev_dirs) == 1 and (dev_dirs[0] / "_inc_prog.emi").is_file()
        r5 = run_cmd([eonc, "run", "--release"], cwd=app_dir)
        assert r5.returncode == 48, f"release restore run failed: rc={r5.returncode}\n{r5.stderr}"
        assert main_emi.stat().st_mtime_ns == main_emi_mtime_1
        r6 = run_cmd([eonc, "build", "--release", "--lto"], cwd=app_dir)
        assert r6.returncode == 0, f"release --lto build failed:\n{r6.stderr}"
        lto_dirs = list(cache_root.glob("release-lto*"))
        assert len(lto_dirs) == 1 and (lto_dirs[0] / "_inc_prog.emi").is_file() and (lto_dirs[0] / "_cached_bin").is_file()
        r7 = run_cmd([eonc, "run", "--release", "--lto"], cwd=app_dir)
        assert r7.returncode == 48
        r8 = run_cmd([eonc, "build", "--release", "--no-cache"], cwd=app_dir)
        assert r8.returncode == 0, f"--no-cache build failed:\n{r8.stderr}"
        assert subprocess.run([str(out_bin)]).returncode == 48
        r9 = run_cmd([eonc, "build", "--release", "--rebuild"], cwd=app_dir)
        assert r9.returncode == 0, f"--rebuild build failed:\n{r9.stderr}"
        assert subprocess.run([str(out_bin)]).returncode == 48

        # 5. Standalone `eon run --release` caching & invalidation
        one_file = p / "standalone.eon"
        one_file.write_text("module solo;\npub fn main() -> i32 { return 19_i32; }\n", encoding="utf-8")
        xdg_dir = p / "xdg_cache"
        env_xdg = dict(os.environ)
        env_xdg["XDG_CACHE_HOME"] = str(xdg_dir)
        rs1 = subprocess.run([eonc, "run", "--release", str(one_file)], cwd=p, env=env_xdg, capture_output=True, text=True)
        assert rs1.returncode == 19, f"standalone run 1 failed: {rs1}"
        run_bins = list((xdg_dir / "eon" / "run").glob("*/bin"))
        assert len(run_bins) == 1, f"expected cached standalone binary in XDG_CACHE_HOME, got {run_bins}"
        one_file.write_text("module solo;\npub fn main() -> i32 { return 27_i32; }\n", encoding="utf-8")
        rs2 = subprocess.run([eonc, "run", "--release", str(one_file)], cwd=p, env=env_xdg, capture_output=True, text=True)
        assert rs2.returncode == 27, f"standalone run invalidation failed: {rs2}"

        # 6. Remove the allow_hal entry from build.eon -> the cache is invalid, and the check fails
        build_file = p / "app" / "build.eon"
        build_file.write_text(
            build_file.read_text(encoding="utf-8").replace('    b.allow_hal("app.cbridge");\n', ""),
            encoding="utf-8",
        )
        r_bad_hal = run_cmd([eonc, "build", "--release"], cwd=app_dir)
        assert r_bad_hal.returncode != 0 and "disallowed @hal module" in (r_bad_hal.stdout + r_bad_hal.stderr), (
            f"incremental build MUST enforce allow_hal whitelist:\n{r_bad_hal.stdout}\n{r_bad_hal.stderr}"
        )

    print("[PASS] Incremental builds of packages and single files")


def test_baseline_ivy(eonc: str):
    """SIMD and bit counts must work without AVX2, BMI1 and LZCNT when the target is the baseline CPU."""
    if os.uname().machine != "x86_64":
        return
    with tempfile.TemporaryDirectory(prefix="eon_ivy_") as td:
        exe = Path(td) / "baseline"
        result = run_cmd([eonc, "build", "--release", "--target-cpu=baseline",
                          "tests/selfhost/baseline_ivy.eon", "-o", str(exe)])
        assert result.returncode == 0, result.stderr
        for cmd in ([[str(exe)], ["qemu-x86_64", "-cpu", "IvyBridge", str(exe)]]
                    if shutil.which("qemu-x86_64") else [[str(exe)]]):
            result = run_cmd(cmd)
            assert result.returncode == 0, (cmd, result.returncode, result.stderr)
        dump = run_cmd(["objdump", "-d", "--no-show-raw-insn", str(exe)])
        assert dump.returncode == 0, dump.stderr
        for line in dump.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                assert not parts[1].startswith(("v", "lzcnt", "tzcnt")), line
    print("[PASS] Code for x86-64 CPUs without AVX2, BMI1 and LZCNT")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eonc", default=str(ROOT / "selfhost/out/eonc2_rel"))
    args = ap.parse_args()
    eonc = str(Path(args.eonc).resolve())
    missing = [tool for tool in REQUIRED_TOOLS if shutil.which(tool) is None]
    if missing:
        print(f"error: install these tools first: {', '.join(missing)}", file=sys.stderr)
        return 2
    missing = [tool for tool in OPTIONAL_TOOLS if shutil.which(tool) is None]
    if missing:
        print(f"[SKIP] Checks that need these tools: {', '.join(missing)}")
    test_ui_suites(eonc)
    test_baseline_ivy(eonc)
    test_emi_invalidation(eonc)
    test_emi_user_error_tags_stable(eonc)
    test_incremental_real_projects(eonc)
    test_long_analysis(eonc)
    test_incremental_contracts(eonc)
    test_incremental_methods(eonc)
    test_constants(eonc)
    test_incremental_shaders(eonc)
    test_real_native_stack_budget(eonc)
    test_inline_stack_limit(eonc)
    test_debug_info(eonc)
    test_optimizer_and_bounds(eonc)
    test_cli_install(eonc)
    test_project_cli(eonc)
    test_packages(eonc)
    test_core_and_std(eonc)
    test_fmt_and_lsp(eonc)
    test_targets(eonc)
    test_aarch64_backend(eonc)
    test_riscv64_backend(eonc)
    test_linkers_and_framebuffers(eonc)
    test_gpu_shaders(eonc)
    test_function_pointers(eonc)
    test_closure_abi(eonc)
    test_void_tails(eonc)
    test_shared_library(eonc)
    test_binary_hardening(eonc)
    print("All regression tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
