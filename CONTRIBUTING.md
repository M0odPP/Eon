# Contributing to Eon

Bug reports and pull requests are welcome. For larger changes, please open an issue first.

## Rules

1. **The seed compiler is frozen.** `compiler/` contains the Rust compiler that starts the bootstrap. Changes go into `selfhost/src`. The seed has to be able to compile `selfhost/src`, so new language features cannot be used there. See [compiler/BOOTSTRAP_SEED.md](compiler/BOOTSTRAP_SEED.md).
2. **The compiler is safe code.** `selfhost/src` has no `.hal.eon` files.
3. **No C toolchain.** Building and running Eon programs on Linux must not need a C compiler, an assembler, a linker or libc.
4. **The output is reproducible.** The same source gives the same bytes, whatever the number of threads, and the compiler has to reproduce itself.
5. **Performance claims come with numbers.** Measure with `bench/run_bench.py`, which also checks that both programs compute the same result.

## Setting up

You need what the [README](README.md#getting-started) lists, and these tools for the tests:

- **Required:** `nm`, `objdump` and `readelf` from binutils, `qemu-aarch64`, `qemu-riscv64` and `spirv-val`.
- **Optional:** a C compiler, `gdb`, `openssl`, `qemu-x86_64`, `qemu-system-x86_64`, `qemu-system-aarch64`, `qemu-system-riscv64` and `wine`. Checks that need a missing tool are skipped.

## Building and testing

Build the seed compiler once:

```bash
cargo build --release --manifest-path compiler/Cargo.toml
```

Build the compiler in release and in dev mode and check that it reproduces itself. The second command reuses the first stage:

```bash
python3 tools/bootstrap_stage3.py --release
python3 tools/bootstrap_stage3.py --skip-stage1
```

Run the regression tests, which include the tests of error messages in `tests/ui`:

```bash
python3 tests/selfhost/run_regressions.py --eonc selfhost/out/eonc2_rel
```

Run the fuzzers. The first one checks that broken programs are rejected, the second one compares the interpreter with dev and release builds:

```bash
python3 tests/fuzz/soundness_fuzz.py -n 1000 --jobs 4 --eonc selfhost/out/eonc2_rel
python3 tests/fuzz/diff_backends.py -n 1000 --jobs 4 --release --verify-opt --eonc selfhost/out/eonc2_rel
```

The tests of `std` and of the libraries are ordinary packages. Run them from their directory, for example:

```bash
cd libs/eon_img/tests && ../../../selfhost/out/eonc2_rel run --release
```

The tests of `eon_dbus` need a message bus. Put `dbus-run-session --` in front of the command if there is none.

If you changed the kernel or the code generator for x86_64, boot the kernel as well:

```bash
python3 kernel/run_qemu.py --eonc selfhost/out/eonc2_rel
```

## Before you open a pull request

- The bootstrap, the regression tests and both fuzzers pass.
- A fixed bug has a test. Tests of error messages are in `tests/ui`, or in `tests/selfhost` if the seed compiler does not know the rule.
- The code is formatted with `eon fmt`. Leave `tests/ui` as it is, because its tests refer to fixed lines and columns.
- Changed `eon.lock` files are part of the commit. The compiler updates them when it builds a package whose dependencies have changed.
- Comments and documents are written in plain English.
