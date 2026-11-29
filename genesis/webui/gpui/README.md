# Genesis desktop viewer (GPUI)

A native counterpart to the React web UI in `../frontend`, built with
[GPUI](https://www.gpui.rs/), the GPU-accelerated UI framework from Zed.

It reads runs from either of two places:

- **Local run databases.** The app searches a directory for `programs.sqlite`
  (written by the Rust engine under `results/<task>/<run>/`) and older `*.db`/`*.sqlite`
  files, and opens them read-only. You don't need a server.
- **The HTTP API.** This is the Postgres-backed `genesis_rust_backend` (`/api/runs/...`)
  that the web UI uses.

## Run it

```bash
cd genesis/webui/gpui
cargo run --release                                  # ./results, or the repo's results/
cargo run --release -- --results /path/to/results
cargo run --release -- --api http://localhost:8080   # genesis_rust_backend
cargo install --path .                               # installs `genesis-gpui`
```

`GENESIS_RESULTS` and `GENESIS_API_URL` work in place of the flags. To get a run
to look at without credentials:

```bash
cargo run --release -p genesis-cli -- evolve examples/circle_packing_rs --config configs/rust/offline_demo.yaml
```

The evaluator compiles the candidate programs, so `rustc` must be on `PATH`.

## Views

| Left | Right (selected program) |
|---|---|
| **Tree**: the lineage, coloured by score, with the path to the best program in gold | **Overview**: run totals, best program, patch types, models |
| **Programs**: a sortable table | **Node**: proposal, parent and children (clickable), raw metadata |
| **Metrics**: scores by generation, best-so-far and mean; click a point to select it | **Code**: the source with syntax highlighting (syntect, by the program's `language`), EVOLVE-BLOCK lines marked |
| **Path → Best**: each step from the root to the best program, with its score delta | **Diff**: a syntax-highlighted unified diff against the parent |
| **Islands**: per-island counts and best scores | **Evaluation**: metrics, evaluator feedback, stderr |

Keys: `↑/↓` or `j/k` change the selection; `p` jumps to the parent and `b` to the best
program. `1`–`5` switch the left view, and `o n c d e` switch the right panel. `⌘R`
refreshes. The open run reloads every 5 seconds while **live** is on.

This app doesn't yet have the web UI's Embeddings, Clusters, LLM Posterior, Pareto
Front or Scratchpad views.

## Notes

- This is a standalone package with its own `[workspace]`, so the engine
  workspace's CI never builds GPUI.
- `gpui` is built with `runtime_shaders`, so it doesn't need Xcode's separate
  Metal toolchain. It is tested on macOS. GPUI also supports Linux, but this app
  hasn't been tried there.
