# Simplification and Warm-Start Utilities

Two optional utilities compose with the optimizers: structural simplification
before a search, and warm-start conversion for a caller-owned annealing loop.
Neither changes the optimizers' defaults.

## Structural simplification (`omeco::preprocess`)

Structured networks often carry locally reducible structure: chains of tensors,
absorbed boundary tensors, and other neighbours whose merge cannot grow an
intermediate. `simplify` deterministically fuses pairs that are both
rank- and dimension-aware size-non-increasing, `splice` expands the collapsed
super-tensors back to the original tensor indices, and `simplify_then_optimize`
chains the two around any optimizer.

```rust
use omeco::preprocess::simplify_then_optimize;
use omeco::{EinCode, GreedyMethod};
use std::collections::HashMap;

let code = EinCode::new(
    vec![vec!['a', 'b'], vec!['b', 'c'], vec!['c', 'd'], vec!['d', 'e']],
    vec!['a', 'e'],
);
let sizes: HashMap<char, usize> =
    [('a', 2), ('b', 2), ('c', 2), ('d', 2), ('e', 2)].into();
let (tree, report) =
    simplify_then_optimize(&code, &sizes, &GreedyMethod::default()).unwrap();
println!("shrink = {:.1}%", 100.0 * report.shrink);
```

`simplify` requires labels to be `Ord`, because merged pairs are processed in
sorted order. It is an explicit opt-in: the returned tree's leaves are always
the original tensors, but the pass can commit to a contraction order before the
optimizer runs, so benchmark it on your network rather than assuming it helps.
See the `preprocess_optimize` example.

## Warm-start annealing (`omeco::treesa`)

`prepare_warm_anneal` turns any seed `NestedEinsum` (e.g. a greedy result) into
a mutable `ExprTree` plus the metadata needed to drive your own annealing loop
over the public `expr_tree` rewrite utilities; `warm_exprtree_to_nested` converts
the annealed tree back. This gives you full control of the schedule, stopping
rule, and acceptance criterion — useful for wall-clock-bounded or eager-output
search — in contrast to the fully-managed `optimize_treesa`.

Seeds may be arbitrary binary trees, including ones with unary nodes produced by
Treewidth's elimination order; bare-leaf seeds are rejected because there is
nothing to rewrite. Evaluate the converted tree with `contraction_complexity`
rather than an `ExprTree`-internal score when it matters. See the
`warm_start_anneal` example.
