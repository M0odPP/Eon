<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/eon-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/eon-wordmark-light.svg">
    <img alt="Eon" src="assets/brand/eon-wordmark-dark.svg" height="84">
  </picture>
</p>

<p align="center">
  A systems language that checks ownership, array bounds and integer overflow at compile time.
</p>

<p align="center">
  <a href="https://github.com/M0odPP/Eon/actions/workflows/ci.yml"><img src="https://github.com/M0odPP/Eon/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
</p>

Eon is a statically typed language for programs that need control over memory and latency: engines, user interfaces, command-line tools, kernels. The compiler is written in Eon and builds itself. It produces native executables for Linux, Windows, macOS, Android, iOS and bare metal without LLVM, a C compiler or an external linker.

<p align="center">
  <img src="assets/screenshots/eon_calc.png" width="640" alt="EonCalc in scientific mode with its calculation history">
  <br>
  <sub>EonCalc, a calculator written in Eon. Layout, text and rendering come from the libraries in <a href="libs">libs/</a>.</sub>
</p>

> [!WARNING]
> Eon is experimental. The language still changes, and the checker has [known gaps](#known-limitations). Do not use it in production yet.

## A first look

```eon
module bodies;

import core.mem;
import std.rt;

pub pool Body {
    pub x: f32;
    pub vx: f32;
}

// The loop range proves that `i` is in bounds, so no check runs here.
fn integrate(bodies: *mut ArenaPool[Body], dt: f32) @noalloc {
    for i in 0_usize..bodies.len() {
        bodies.x[i] = bodies.x[i] + bodies.vx[i] * dt;
    }
}

pub fn main(env: *mut Env) -> i32 ! MemError {
    var frame = try mem.FrameArena.init(&mut env.alloc, 4096_usize);
    errdefer frame.destroy(&mut env.alloc);

    var bodies = try mem.init_frame_pool.[Body](&mut frame, 4_usize);
    _ = try bodies.push(.{ x: 1.0_f32, vx: 2.5_f32 });
    integrate(&mut bodies, 0.5_f32);

    rt.print_u64(bodies.len().widen.[u64]());
    rt.print_nl();

    frame.destroy(&mut env.alloc);
    return 0_i32;
}
```

Remove the last `frame.destroy` and the program no longer compiles:

```text
error[E0109]: ZM-09: `linear` value `frame` dropped at scope exit without being consumed
```

## Why Eon

- **References without lifetime annotations.** References can be passed to functions and returned from `view` functions, but not stored in ordinary structs. The borrow checker never asks for a lifetime parameter.
- **Proofs instead of runtime checks.** `xs[i]` and `a + b` compile only if the compiler can show that they stay in range. Otherwise you choose: `xs.at(i)` and `a +? b` return an error, `a +% b` wraps.
- **Resources you cannot forget.** A `linear` value must be consumed on every path, including early returns on error.
- **Column storage in the language.** A `pool` keeps each field in its own array. Handles are four bytes and only work with the pool that created them.
- **Explicit access to the system.** Code that reads files takes an `FsCap` argument, code that allocates takes an `AllocCap`. There are no global variables to hide behind.
- **Unsafe code in plain sight.** Raw pointers, inline assembly and C calls are allowed only in `.hal.eon` files, and `--audit-tcb` lists all of them.

## Getting started

You need Linux on an x86_64 processor with AVX2, Python 3, a Rust toolchain and about 7 GB of free memory. Rust is needed once, to build the bootstrap compiler.

```bash
git clone https://github.com/M0odPP/Eon.git
cd Eon
cargo build --release --manifest-path compiler/Cargo.toml
python3 tools/bootstrap_stage3.py --release
python3 tools/install_cli.py
```

The bootstrap script builds the compiler three times and fails unless the last two binaries are identical. The installer adds an `eon` command to `~/.local/bin`. It runs the compiler from this checkout. Set `EONC` to use a different one.

Save this as `hello.eon` and start it with `eon run hello.eon`:

```eon
module hello;

import std.rt;

pub fn main(_env: *mut Env) -> i32 {
    rt.print_str("Hello from Eon\n");
    return 0_i32;
}
```

## Commands

| Command | What it does |
| :--- | :--- |
| `eon build [path]` | Builds a package or a single file. Add `--release` to optimize, or `--release --lto` for full cross-module optimization. |
| `eon run [path] -- args` | Builds and runs a program. `--interp` uses the reference interpreter. |
| `eon check <path>` | Checks and verifies code without building it. |
| `eon build --sanitize` | Adds guard pages and a quarantine for freed memory. |
| `eon build --audit-tcb` | Lists every use of raw pointers, assembly and C functions. |
| `eon fmt <path>` | Formats source files. `--check` only reports. |
| `eon lsp` | Starts the language server, used by the [VS Code extension](editors/vscode). |

`eon build --help` lists all options. Without a path, `build` and `run` use the `build.eon` in the current directory, or the only one under `apps/`. `eon run` passes everything after `--` to the program and returns its exit status. You can rebuild a program while it is running: the compiler writes a temporary file and renames it into place.

Builds are incremental. Packages keep their cache in `out/.eon-cache/`, and `eon run` on a single file keeps it in `$XDG_CACHE_HOME/eon/run/`. Use `--rebuild` to build everything again or `--no-cache` to build without the cache.

Release builds for x86_64 use AVX2. For programs that have to run on processors without it, put `--target-cpu=baseline` after `--release`.

## Targets

Cross-compiling needs no extra tools:

```bash
eon build --release --target=x86_64-windows apps/eon_calc -o eon_calc.exe
```

| | x86_64 | AArch64 | RISC-V 64 |
| :--- | :---: | :---: | :---: |
| Linux | tested | tested in QEMU | tested in QEMU |
| Windows | tested in Wine | incomplete | |
| macOS | builds | builds | |
| iOS | | builds | |
| Android | builds | builds | |
| Bare metal (`nostd`) | tested in QEMU | tested in QEMU | tested in QEMU |

"Builds" means that the compiler produces a binary and the tests check its format and signature, but it has not run on a real device.

## Performance

The compiler builds its own 223,000 lines of Eon in release mode in about 16 seconds with a peak of about 500 MiB of memory, measured on a Ryzen 5 5600H. Runtime comparisons with Rust are in [bench/BENCHMARKS.md](bench/BENCHMARKS.md). Read the [note on benchmarks](#known-limitations) first.

## Repository layout

| Path | Contents |
| :--- | :--- |
| [`selfhost/`](selfhost/src) | The compiler, written in Eon |
| [`compiler/`](compiler) | The frozen bootstrap compiler, written in Rust |
| [`core/`](core), [`std/`](std) | The library for code without an operating system, and the standard library |
| [`libs/`](libs) | Windowing, GPU rendering, text, UI, audio, images, SVG, JSON, archives, D-Bus, desktop integration |
| [`apps/eon_calc/`](apps/eon_calc) | A desktop calculator built on those libraries |
| [`kernel/`](kernel) | A small kernel for x86_64 that boots in QEMU |
| [`utils/`](utils) | `wc`, `grep` and an HTTP server that do not use libc |
| [`examples/`](examples), [`bench/`](bench), [`tests/`](tests) | Example programs, benchmarks and test suites |

## Documentation

- **Language specification:** [philosophy](spec/00-philosophy-and-guarantees.md), [syntax](spec/01-lexical-and-syntax.md), [types](spec/02-types-and-memory-layout.md), [ownership](spec/03-ownership-borrows-linearity.md), [verification](spec/04-verification-and-arithmetic.md), [generics](spec/05-generics-interfaces-comptime.md), [concurrency](spec/06-concurrency-and-memory-model.md), [effects and capabilities](spec/07-effects-capabilities-io.md), [hardware, C and GPU](spec/08-hal-ffi-and-gpu.md), [modules and ABI](spec/09-abi-modules-and-hotreload.md), [compiler internals](spec/10-compiler-ir-and-bootstrap.md), [grammar](spec/grammar.ebnf), [changes in 0.2](spec/CHANGES-v0.2.md)
- **Project:** [architecture](ARCHITECTURE.md), [roadmap](ROADMAP.md), [benchmarks](bench/BENCHMARKS.md)

## Known limitations

- A destroyed buffer can still be read. The compiler rejects destroying a `linear` value twice, but not reading it afterwards, and for a plain `Buf[T]` it misses both. Build with `--sanitize` to catch such bugs at run time.
- Generic functions do not track ownership of `T`. A buffer or a linear value passed as `T` can be copied or dropped without an error.
- `.bitcast()` accepts types it should reject, such as buffers, pool handles and capabilities.
- `@size_of` can report less than the real size of a struct whose fields need padding.
- The linker does not report missing symbols. The program crashes when it calls one.
- An incremental build leaves out the debug information. Use `--rebuild` before you start a debugger.
- The specification is ahead of the compiler. For example, hot reload, `spawn_fiber` and the errors E0123, E0130 and E0801 are described there but do not exist yet.
- There is no package registry. Packages refer to each other by local path.
- The benchmarks were written for this repository, and several use a different algorithm or explicit SIMD on the Eon side. Use them to spot regressions, not to compare languages.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) explains the workflow and the checks a change has to pass. Please report soundness bugs as described in [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE). [`libs/eon_text`](libs/eon_text) contains the Liberation fonts under the [SIL Open Font License](libs/eon_text/OFL.txt). Programs built with `eon_ui` contain these fonts too.
