# Benchmarks

The programs in this directory and in [`utils/`](../utils) compare Eon with safe Rust (`#![forbid(unsafe_code)]`).

**Use the numbers to spot regressions, not to compare the languages.** All programs were written for this repository and suit Eon well: they store data in `pool` columns and arenas. Several of them use a different algorithm or explicit SIMD on the Eon side.

## How they are measured

- AMD Ryzen 5 5600H, Linux 7.3.5, November 2026
- Eon: `selfhost/out/eonc2_rel build --release`
- Rust: `rustc 1.100.0-nightly (5db7f4be8 2026-09-01)` with `-C opt-level=3 -C lto=fat -C codegen-units=1 -C panic=abort -C target-cpu=native`

`run_bench.py` starts both programs in turn, once to warm up and then 11 times, and reports the median. It also checks that both compute the same result. To repeat the measurement:

```bash
python3 bench/run_bench.py --eonc selfhost/out/eonc2_rel --eon-flags=--release --runs 11 --compile-runs 3
python3 utils/bench_utils.py --eonc selfhost/out/eonc2_rel
```

## Run time

| Program | Eon | Rust | Eon / Rust | Instructions in Eon | Instructions in Rust |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `01_json_dom` | 48.9 ms | 55.5 ms | 0.88 | 696 M | 789 M |
| `02_eon_lexer_parser` | 59.8 ms | 60.8 ms | 0.98 | 937 M | 956 M |
| `03_utf8_scan` | 57.4 ms | 75.0 ms | 0.76 | 766 M | 593 M |
| `04_ui_layout` | 40.8 ms | 51.1 ms | 0.80 | 477 M | 363 M |
| `05_ecs_physics` | 24.1 ms | 53.3 ms | 0.45 | 272 M | 169 M |
| `06_hashmap_intern` | 68.9 ms | 73.7 ms | 0.93 | 477 M | 474 M |
| `07_radix_pdqsort` | 17.9 ms | 20.6 ms | 0.87 | 231 M | 184 M |
| `08_matmul_f32` | 27.9 ms | 29.0 ms | 0.96 | 379 M | 170 M |
| `09_nbody_simd` | 36.2 ms | 41.0 ms | 0.88 | 334 M | 381 M |
| `10_par_reduce_graph` | 30.3 ms | 49.7 ms | 0.61 | 1,890 M | 1,350 M |
| `11_alloc_churn` | 40.6 ms | 44.0 ms | 0.92 | 422 M | 370 M |

The geometric mean of Eon / Rust is 0.81. In most programs Eon runs more instructions than Rust.

## Compile time

`12_compile_speed` generates a project with 21 files and about 31,000 lines in each language.

| Build | Eon | Rust |
| :--- | ---: | ---: |
| Everything | 412 ms | 9,374 ms |
| After a change in one function | 38 ms | 711 ms |

The Rust project is built with fat LTO, which takes much longer than a normal release build.

## Programs without libc

| | Eon | Rust |
| :--- | ---: | ---: |
| `ewc`, 32 MiB of text | 8.2 GB/s | 4.5 GB/s |
| `egrep`, plain text | 11.7 GB/s | 3.3 GB/s |
| `egrep`, regular expression | 5.8 GB/s | 2.0 GB/s |
| `ehttpd` on 4 cores, requests per second | 378,000 | 394,000 |
| `ehttpd`, 99th percentile of the response time | 233 µs | 249 µs |
| `ehttpd`, memory | 616 KiB | 3,028 KiB |
| Size of `ewc` | 56 kB | 1,995 kB |
