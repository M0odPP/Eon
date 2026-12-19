# Layout prototype

Computes the layout of a small tree of boxes for 100 frames and draws the result as text. The
example shows how to combine data that lives for the whole program with data that lives for one
frame.

```bash
eon run examples/layout_proto                # dev build
eon run --release examples/layout_proto      # optimized
eon run --sanitize examples/layout_proto     # with checks for memory errors and leaks
eon run --interp examples/layout_proto       # interpreter instead of native code
```

What to look at:

- **The tree** is stored in a `SlotPool[TreeNode]`. The nodes refer to each other with
  `Link[Self]`. The program removes a node and checks that its old handle is rejected
  (`aba_rejected=1`).
- **The boxes** of a frame are stored in an `ArenaPool[LayoutBox]` on a `FrameArena` of 4096 bytes,
  which is reset after every frame. There are no further allocations.
- **Checked and proven indexing:** `fill_rect` checks its arithmetic and its index at run time
  (`+?`, `*?` and `at_mut`). In the loop that prints the grid the compiler proves that
  `gy * stride + gx` is in bounds, so no check is left in the program.
- **Errors:** `errdefer_probe_step` fails on purpose after an allocation. The line `metrics:` shows
  that nothing leaked (`err_cleanup_leaks=0`, `final_live_allocs=0`).
