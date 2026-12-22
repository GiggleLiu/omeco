# Changelog

All notable changes to omeco are documented here. This file is the single
authoritative changelog; the mdBook appendix page includes it verbatim.
omeco adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.2.7 — 2026-12-21

### Added

- `Treewidth` optimizer: weighted min-degree elimination-order heuristic
  (`optimize_treewidth`, `EliminationAlgorithm`) for scalable contraction
  ordering.
- Structural simplification utilities: `preprocess::simplify`, `splice`,
  `simplify_then_optimize`, `Simplified`, `SimplifyReport` (Python:
  `simplify_then_optimize`, `SimplifyReport`). They are explicit opt-in
  helpers — no optimizer runs them by default. `simplify` requires labels to
  be `Ord` because merged pairs are processed in sorted order.
- Warm-start API: `treesa::prepare_warm_anneal`, `warm_exprtree_to_nested`, and
  `WarmAnnealCtx` convert a seed tree to a mutable `ExprTree` and back, so
  callers can drive their own annealing loop over the public `expr_tree`
  rewrite utilities.
- Added `TreeSASlicer::forbidden_slices` / `with_forbidden_slices`,
  `Slicer::with_forbidden` / `Slicer::is_forbidden`, and
  `slicer::label_index_map`: labels (same 0-based internal index convention as
  `fixed_slices`) the slicer must never slice, e.g. output labels (#45, request 1).
  If a label is both fixed and forbidden, the fixed slice wins. If all useful
  labels are forbidden, slicing stops early once stalled and `sc_target` may be
  unmet. `Slicer::new` and `TreeSASlicer::new` are unchanged. Python:
  `TreeSASlicer(..., forbidden_slices=None)`, `TreeSASlicer.fast(forbidden_slices=...)`
  and a `forbidden_slices` getter.
- `slice_code` / `TreeSASlicer` is now deterministic: ties between labels
  with equal counts are broken by smallest internal label index (first-appearance
  order in `original_ixs`, previously dependent on `HashMap` iteration order),
  and the non-fixed sliced labels in the returned `SlicedEinsum` are in ascending
  internal index order after the fixed slices. For tie-free inputs the chosen
  slices are unchanged; only their order in `slicing` may differ (#45, request 2).

### Changed

- TreeSA ranks trials by the complexity of the emitted tree instead of the
  internal expression-tree score, fixing cases where a worse trial won.
- Greedy builds the nested einsum in one bottom-up pass, and its pair
  selection no longer scales quadratically on large networks.
- Python `TreeSA()` now delegates its default β schedule to Rust
  `TreeSA::default()` (`0..300`); the previous duplicate used `1..=300` and
  could shift results by several bits.
- The Julia behavioral-alignment rule is retired; JSON interop is unchanged.
- Note for downstream Rust code: `expr_tree::ExprInfo` gained a public
  `leaf_input_dims` field and `TreeSASlicer` gained a public `forbidden_slices`
  field since 0.2.6, so code that constructs or exhaustively destructures them
  by fields needs updating.

### Fixed

- Worker-thread stack overflow on deep contraction trees (issue #29): TreeSA
  trial pools now size worker stacks from the network size.
- `make python-dev` now builds with `--release`, so the development install no
  longer reads as a library performance problem. Direct `maturin develop`
  invocations still follow maturin's own profile default.

## 0.2.6 — 2026-07-10

### Changed

- Updated dependencies to the latest compatible versions.

## 0.2.5 — 2026-06-30

### Added
- Comprehensive mdBook documentation following tropical-gemm standard
- Pretty printing for Python `NestedEinsum` with ASCII tree visualization
- PyTorch integration guide and examples
- GPU optimization guide with `rw_weight` configuration
- Slicing strategy guide for memory-constrained environments
- Troubleshooting guide with common issues and solutions
- API reference for Python and Rust APIs
- Performance benchmarks comparing Rust vs Julia
- Algorithm comparison guide (Greedy vs TreeSA)

### Changed
- Migrated documentation from scattered markdown files to structured mdBook
- Improved Python bindings with better `__str__` and `__repr__` methods

### Deprecated
- Legacy `docs/score_function_guide.md` (migrated to mdBook)

## 0.2.1 — 2024-01

### Fixed
- **Issue #6**: Hyperedge index preservation in contraction operations ([PR #7](https://github.com/GiggleLiu/omeco/pull/7))
  - Fixed `contract_tree!` macro to correctly preserve tensor indices during contraction
  - Added regression tests to verify hyperedge handling
  - Ensures contraction order matches input tensor order specified in `ixs`

### Added
- Test suite for hyperedge index preservation
- CI improvements for better test coverage

## 0.2.0 — 2024-01

### Added
- TreeSA (Tree-based Simulated Annealing) optimizer
- `TreeSA.fast()` preset for quick high-quality optimization
- Slicing support with `TreeSASlicer` for memory reduction
- `ScoreFunction` for configurable optimization objectives
- `contraction_complexity` and `sliced_complexity` functions
- Python bindings via PyO3
- `optimize_code` generic function accepting optimizer instances
- Read-write complexity (rwc) metric for GPU optimization

### Changed
- Improved API ergonomics with preset methods
- Better default parameters for optimizers

### Performance
- 1.4-1.5x faster than Julia OMEinsumContractionOrders.jl on benchmarks
- Efficient TreeSA implementation with better exploration

## 0.1.0 — 2023

### Added
- Initial release
- GreedyMethod optimizer
- Basic contraction order optimization
- Support for tensor networks with arbitrary indices
- Complexity calculation (time and space)
- Rust core library
- Basic documentation

### Features
- Greedy algorithm with configurable parameters
- Stochastic variants for improved solutions
- Efficient index handling with generic types
- HashMap-based dimension tracking
