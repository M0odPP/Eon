# Benchmarks

The programs in this directory and in [`utils/`](../utils) compare Eon with safe Rust (`#![forbid(unsafe_code)]`).

**Use the numbers to spot regressions, not to compare the languages.** All programs were written for this repository and suit Eon well: they store data in `pool` columns and arenas. Several of them use a different algorithm or explicit SIMD on the Eon side.

## How they are measured

- AMD Ryzen 5 5600H, Linux 7.3.8, December 2026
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
| `01_json_dom` | 49.1 ms | 56.7 ms | 0.87 | 697 M | 789 M |
| `02_eon_lexer_parser` | 60.7 ms | 64.0 ms | 0.95 | 937 M | 956 M |
| `03_utf8_scan` | 49.1 ms | 65.1 ms | 0.75 | 767 M | 593 M |
| `04_ui_layout` | 36.4 ms | 46.0 ms | 0.79 | 477 M | 363 M |
| `05_ecs_physics` | 23.1 ms | 51.5 ms | 0.45 | 272 M | 169 M |
| `06_hashmap_intern` | 60.3 ms | 63.3 ms | 0.95 | 476 M | 474 M |
| `07_radix_pdqsort` | 16.6 ms | 21.2 ms | 0.78 | 231 M | 184 M |
| `08_matmul_f32` | 22.0 ms | 25.8 ms | 0.85 | 202 M | 170 M |
| `09_nbody_simd` | 34.9 ms | 39.4 ms | 0.89 | 334 M | 381 M |
| `10_par_reduce_graph` | 32.1 ms | 48.8 ms | 0.66 | 1,833 M | 1,351 M |
| `11_alloc_churn` | 38.9 ms | 42.1 ms | 0.92 | 425 M | 370 M |

The geometric mean of Eon / Rust is 0.79. In most programs Eon runs more instructions than Rust.

## Compile time

`12_compile_speed` generates a project with 21 files and about 31,000 lines in each language.

| Build | Eon | Rust |
| :--- | ---: | ---: |
| Everything | 858 ms | 8,960 ms |
| After a change in one function | 38 ms | 773 ms |

The Rust project is built with fat LTO, which takes much longer than a normal release build.

## Programs without libc

The numbers are the median of five runs of `bench_utils.py`.

| | Eon | Rust |
| :--- | ---: | ---: |
| `ewc`, 32 MiB of text | 9.1 GB/s | 4.3 GB/s |
| `egrep`, plain text | 14.1 GB/s | 3.1 GB/s |
| `egrep`, regular expression | 5.6 GB/s | 1.9 GB/s |
| `ehttpd` on 4 cores, requests per second | 441,000 | 418,000 |
| `ehttpd`, 99th percentile of the response time | 100 µs | 238 µs |
| `ehttpd`, memory | 584 KiB | 3,020 KiB |
| Size of `ewc` | 23 kB | 1,995 kB |
