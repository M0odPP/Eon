# The seed compiler

This directory contains `eonc0`, the first Eon compiler, written in Rust. Its only task is to start the bootstrap: it compiles the Eon compiler in [`selfhost/src`](../selfhost/src) for the first time.

`eonc0` is frozen. New features, optimizations and targets go into `selfhost/src`, which has to stay within the language that `eonc0` understands. This directory changes only if the bootstrap breaks without it.

[`tools/bootstrap_stage3.py`](../tools/bootstrap_stage3.py) runs the whole bootstrap. `eonc0` builds `eonc1`, `eonc1` builds `eonc2`, and `eonc2` builds `eonc3`. The script fails unless `eonc2` and `eonc3` are identical.
