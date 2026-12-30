# Working on JetOrt

Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) before changing code. It is binding: if a
change conflicts with it, change the document first and say why.

- The engine takes tensors, runs one forward pass and returns tensors. It never learns what a
  model is for. New models are configuration, or an adapter in `src/adapters/`.
- Dependencies point downwards only. `tests/architecture_test.rs` checks this; do not loosen it
  to make a change fit.
- Before committing: `cargo fmt --all -- --check`,
  `cargo clippy --locked --all-targets -- -D warnings`, `cargo test --locked`.
- Changes to inference are compared on a Jetson with `tools/regress.py`. Never update a file in
  `tests/golden/` without explaining what changed in the answers.
