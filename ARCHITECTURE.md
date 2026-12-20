# Architecture

This document explains how the compiler, the standard library and the other parts of the repository fit together. The language itself is described in the [specification](spec/00-philosophy-and-guarantees.md).

## From source code to a program

```mermaid
flowchart TD
    src["Source files"] --> parse["Lexer and parser"]
    parse --> names["Name resolution and types"]
    names --> check["Type checker and comptime"]
    check --> cfg["Control-flow graph: borrows, linear values, effects"]
    cfg --> eir["EIR, the intermediate code in SSA form"]
    eir --> verify["Verifier: proves array bounds and arithmetic"]
    verify --> interp["Interpreter"]
    verify --> gpu["SPIR-V and Metal for @gpu functions"]
    verify --> opt["Optimizer (release builds)"]
    verify --> codegen["Code generators: x86_64, AArch64, RISC-V 64"]
    opt --> codegen
    codegen --> link["Linkers: ELF, PE, Mach-O, APK"]
```

1. **Parsing.** Files are parsed in parallel into one syntax tree. Modules from `core/` and `std/` are loaded when a program imports them.
2. **Names and types.** The compiler builds the module graph, computes the layout of all types and checks every expression. Code in `comptime` runs in a small virtual machine.
3. **Control flow.** Every function becomes a control-flow graph. On this graph the compiler checks references, `linear` values, pool handles and the effects of functions, for example `@noalloc`.
4. **EIR.** The graphs are translated into EIR, the intermediate code of the compiler. It is in SSA form: every value is assigned once. `eir_lint` checks that it is well-formed.
5. **Verification.** The verifier tracks the range of every value, the differences between values and their known bits. It uses them to prove that an index is in bounds and that arithmetic does not overflow. What it cannot prove is a compile error. The optimizer uses the same facts.
6. **Optimization.** Release builds inline functions, keep values in registers, remove redundant loads and calculations, and vectorize loops.
7. **Code generation.** The code generators write machine code directly. There is no assembler and no external linker.

The syntax tree and the control-flow graphs are released as soon as the next step has read them, which keeps the memory use low.

## Source files of the compiler

All files are in [`selfhost/src`](selfhost/src).

| Files | Task |
| :--- | :--- |
| `main` | Command line, loading of files, packages, incremental builds |
| `span`, `diag`, `tok` | Source positions, error messages, token kinds |
| `lexer`, `parser`, `ast` | Syntax |
| `resolve`, `types`, `check`, `comptime` | Names, types and layouts, type checker, execution of code at compile time |
| `cfg`, `cfg_ir` | Control-flow graphs |
| `borrow`, `effects` | References, linear values and pools; effects, recursion and stack use |
| `eir`, `verify`, `interp` | Intermediate code, verifier, interpreter |
| `eir_opt`, `eir_protect` | Optimizer, obfuscation for `@protect` |
| `target` | Description of the supported targets |
| `mach_ir`, `mach_regalloc` | Machine code with virtual registers, register allocation |
| `mach_isel`, `mach_opt_x64`, `mach_x64`, `x64_asm` | x86_64 |
| `mach_isel_a64`, `mach_opt_a64`, `mach_a64`, `a64_asm` | AArch64 |
| `mach_isel_rv64`, `mach_opt_rv64`, `mach_rv64`, `rv64_asm` | RISC-V 64 |
| `elf64`, `pe_coff`, `macho`, `apk_pkg` | Linkers for Linux and bare metal, Windows, macOS and iOS; Android packages |
| `gpu_check`, `gpu_spirv`, `gpu_msl` | Rules for `@gpu` functions, SPIR-V 1.6 and Metal 2.4 |
| `emi`, `build_sys` | Cache files and library archives, `build.eon` |
| `tcb_audit`, `fmt`, `lsp`, `ui_test` | `--audit-tcb`, `eon fmt`, `eon lsp`, `eon test` |

**Two ways to machine code.** Every architecture has a direct code generator that supports all of EIR. Dev builds use only this one. Release builds send a function through `mach_ir` and the register allocator, and fall back to the direct generator if the function contains something that this path does not support.

**Runtime functions.** Programs for Linux do not need a C library. The compiler generates the program start, the memory allocator and the thread scheduler itself, mostly in the `*_asm` files, and links only the functions that a program uses. On Windows, macOS and iOS they call the system libraries.

## Incremental builds

Package builds and `eon run` for x86_64 Linux keep one `.emi` file per module. It contains the hash of the module, its public interface and its machine code. After a change the compiler rebuilds the functions that changed. If the interface of a module changed, the modules that import it are rebuilt too. The cache depends on the compiler, the options and the libraries, and every file has a checksum. If anything does not match, the compiler does a full build.

`eon.lock` records a hash of the source files of every dependency.

## Reproducible output

Most steps use several threads, but their results are always put together in the order of the source code. The number of threads therefore does not change a single byte of the program.

The compiler has to reproduce itself as well. [`tools/bootstrap_stage3.py`](tools/bootstrap_stage3.py) does this:

1. `eonc0`, the frozen compiler in [`compiler/`](compiler) written in Rust, builds `eonc1`.
2. `eonc1` builds `eonc2`.
3. `eonc2` builds `eonc3`, which must be identical to `eonc2`.

## Safe and unsafe code

Code that dereferences raw pointers, uses inline assembly or calls C functions is allowed only in files that end in `.hal.eon` and declare the module as `@hal`. All other code is safe code. A package has to name all of these modules in its `build.eon` with `allow_hal`, its own and those of its dependencies. `eon build --audit-tcb` lists every such file of a program with its hash and the number of unsafe places.

- The compiler in `selfhost/src` has no `.hal.eon` files.
- [`core/`](core) makes no system calls, so it also works on bare metal. Atomics and hardware registers are in `.hal.eon` files.
- [`std/`](std) is the interface to the operating system. Functions that open files or network connections or allocate memory take a capability such as `FsCap`, `NetCap` or `AllocCap`, which the program receives in `main`. Clocks, processes, threads, Unix sockets and shared libraries do not need one. `std` supports Linux in full, and Windows, macOS and Android in part.

## Libraries

```mermaid
flowchart TD
    calc["apps/eon_calc"] --> ui["eon_ui: elements, layout, input"]
    ui --> text["eon_text: fonts and text layout"]
    ui --> gpu["eon_gpu: drawing"]
    ui --> win["eon_win: windows and events"]
    text --> gpu
    gpu --> win
```

`eon_win` opens windows with Wayland, X11, Win32, Cocoa, UIKit or Android, or draws to a framebuffer without an operating system. `eon_gpu` draws with Vulkan, Metal or in software. The application is the same on all of them.

The other libraries do not depend on these or on each other: `eon_archive`, `eon_audio`, `eon_dbus`, `eon_img`, `eon_json`, `eon_svg` and `eon_xdg`. Only `eon_audio` needs `.hal.eon` files.
