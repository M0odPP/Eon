# Roadmap

Eon is experimental. The next goal is version 1.0, the first one with a stable language.

## What works today

- The compiler is written in Eon and reproduces itself byte for byte. The Rust compiler in [`compiler/`](compiler) is needed only for the first step.
- It checks references, `linear` values, pool handles, array bounds, integer overflow, effects and stack use.
- It generates code for x86_64, AArch64 and RISC-V 64 and links executables for Linux, Windows, macOS, iOS, Android and bare metal. The [README](README.md#targets) shows how well each target is tested.
- Functions marked `@gpu` are compiled to SPIR-V and Metal.
- Builds are incremental, packages record their dependencies in `eon.lock`, and the formatter and the language server are part of the compiler.
- There are libraries for windows, drawing, text, user interfaces, audio and common file formats, and [a calculator](apps/eon_calc) that uses them.
- [A small kernel](kernel) boots in QEMU with two processors, and [a few command-line tools](utils) run without libc.

## Before 1.0

- **Checker.** Close the gaps that the README lists under [known limitations](README.md#known-limitations).
- **Specification.** Bring the specification and the compiler in line, then freeze the grammar, the calling convention, the `.emi` format and the API of `eon_ui`.
- **Tests.** Grow the conformance tests for the language, the verifier, the code generators and `@gpu` to at least 5,000.
- **Real devices.** Run the tests in CI on Apple Silicon, on Windows for x86_64 and ARM64, on Android and on RISC-V boards. Today these targets run in QEMU or Wine, or are only built.
