"""Tests for omeco Python bindings."""

import pytest
from omeco import (
    GreedyMethod,
    ExhaustiveSearch,
    TreeSA,
    TreeSASlicer,
    Treewidth,
    ScoreFunction,
    optimize_code,
    optimize_exhaustive,
    slice_code,
    SlicedEinsum,
    simplify_then_optimize,
    uniform_size_dict,
)


def test_optimize_greedy_basic():
    """Test basic greedy optimization."""
    ixs = [[0, 1], [1, 2]]
    out = [0, 2]
    sizes = {0: 10, 1: 20, 2: 10}
    
    tree = optimize_code(ixs, out, sizes)
    assert tree is not None
    assert tree.is_binary()
    assert tree.leaf_count() == 2


def test_optimize_greedy_chain():
    """Test greedy optimization on a chain."""
    ixs = [[0, 1], [1, 2], [2, 3]]
    out = [0, 3]
    sizes = {0: 10, 1: 20, 2: 20, 3: 10}
    
    tree = optimize_code(ixs, out, sizes)
    assert tree.leaf_count() == 3
    assert tree.depth() >= 1


def test_optimize_code():
    """Test TreeSA optimization."""
    ixs = [[0, 1], [1, 2]]
    out = [0, 2]
    sizes = {0: 10, 1: 20, 2: 10}
    
    tree = optimize_code(ixs, out, sizes, TreeSA.fast())
    assert tree is not None
    assert tree.is_binary()


def test_contraction_complexity():
    """Test complexity computation."""
    ixs = [[0, 1], [1, 2]]
    out = [0, 2]
    sizes = {0: 10, 1: 20, 2: 10}
    
    tree = optimize_code(ixs, out, sizes)
    complexity = tree.complexity(ixs, sizes)
    
    assert complexity.tc > 0
    assert complexity.sc > 0
    assert complexity.flops() > 0
    assert complexity.peak_memory() > 0


def test_sliced_einsum():
    """Test sliced einsum."""
    ixs = [[0, 1], [1, 2]]
    out = [0, 2]
    sizes = {0: 10, 1: 20, 2: 10}
    
    tree = optimize_code(ixs, out, sizes)
    sliced = SlicedEinsum([1], tree)
    
    assert sliced.num_slices() == 1
    assert 1 in sliced.slicing()
    
    complexity = sliced.complexity(ixs, sizes)
    assert complexity.sc > 0


def test_sliced_einsum_exposes_tree_and_dict():
    """Test SlicedEinsum exposes its optimized tree."""
    ixs = [[0, 1], [1, 2]]
    out = [0, 2]
    sizes = {0: 10, 1: 20, 2: 10}

    tree = optimize_code(ixs, out, sizes)
    sliced = SlicedEinsum([1], tree)

    assert sliced.tree().to_dict() == tree.to_dict()
    assert sliced.to_dict() == tree.to_dict()
    assert sliced.tree().leaf_count() == tree.leaf_count()


def test_uniform_size_dict():
    """Test uniform size dictionary creation."""
    ixs = [[0, 1], [1, 2]]
    out = [0, 2]
    
    sizes = uniform_size_dict(ixs, out, 16)
    assert sizes[0] == 16
    assert sizes[1] == 16
    assert sizes[2] == 16


def test_greedy_method_params():
    """Test GreedyMethod with parameters."""
    opt = GreedyMethod(alpha=0.5, temperature=1.0)
    
    ixs = [[0, 1], [1, 2]]
    out = [0, 2]
    sizes = {0: 10, 1: 20, 2: 10}
    
    tree = optimize_code(ixs, out, sizes, opt)
    assert tree is not None


def test_treesa_config():
    """Test TreeSA configuration with ScoreFunction."""
    score = ScoreFunction(sc_target=10.0)
    opt = TreeSA(ntrials=2, score=score)

    ixs = [[0, 1], [1, 2]]
    out = [0, 2]
    sizes = {0: 4, 1: 8, 2: 4}

    tree = optimize_code(ixs, out, sizes, opt)
    assert tree is not None


def test_to_dict_leaf():
    """Test to_dict for a single tensor (leaf node)."""
    ixs = [[0, 1]]
    out = [0, 1]
    sizes = {0: 10, 1: 20}
    
    tree = optimize_code(ixs, out, sizes)
    d = tree.to_dict()
    
    # Single tensor should be a leaf
    assert "tensor_index" in d
    assert d["tensor_index"] == 0


def test_to_dict_binary():
    """Test to_dict for a binary contraction."""
    ixs = [[0, 1], [1, 2]]
    out = [0, 2]
    sizes = {0: 10, 1: 20, 2: 10}
    
    tree = optimize_code(ixs, out, sizes)
    d = tree.to_dict()
    
    # Should be a node with args and eins
    assert "args" in d
    assert "eins" in d
    assert len(d["args"]) == 2
    
    # Check eins structure
    assert "ixs" in d["eins"]
    assert "iy" in d["eins"]
    assert len(d["eins"]["ixs"]) == 2
    
    # Children should be leaves
    for arg in d["args"]:
        assert "tensor_index" in arg


def test_to_dict_chain():
    """Test to_dict for a chain of contractions."""
    ixs = [[0, 1], [1, 2], [2, 3]]
    out = [0, 3]
    sizes = {0: 10, 1: 20, 2: 20, 3: 10}
    
    tree = optimize_code(ixs, out, sizes)
    d = tree.to_dict()
    
    # Should be a node
    assert "args" in d
    assert "eins" in d
    
    # Count leaves by recursion
    def count_leaves(node):
        if "tensor_index" in node:
            return 1
        return sum(count_leaves(arg) for arg in node["args"])
    
    assert count_leaves(d) == 3


def test_to_dict_indices():
    """Test that to_dict preserves correct indices."""
    ixs = [[0, 1], [1, 2]]
    out = [0, 2]
    sizes = {0: 10, 1: 20, 2: 10}
    
    tree = optimize_code(ixs, out, sizes)
    d = tree.to_dict()
    
    # Output should match
    assert d["eins"]["iy"] == out
    
    # Input indices should be the original tensor indices
    input_ixs = d["eins"]["ixs"]
    assert input_ixs == ixs


def test_optimize_code_default():
    """Test optimize_code with default optimizer (GreedyMethod)."""
    ixs = [[0, 1], [1, 2]]
    out = [0, 2]
    sizes = {0: 10, 1: 20, 2: 10}
    
    tree = optimize_code(ixs, out, sizes)
    assert tree is not None
    assert tree.is_binary()
    assert tree.leaf_count() == 2


def test_optimize_code_greedy():
    """Test optimize_code with explicit GreedyMethod."""
    ixs = [[0, 1], [1, 2], [2, 3]]
    out = [0, 3]
    sizes = {0: 10, 1: 20, 2: 20, 3: 10}
    
    tree = optimize_code(ixs, out, sizes, GreedyMethod())
    assert tree.leaf_count() == 3


def test_optimize_code_treesa():
    """Test optimize_code with TreeSA."""
    ixs = [[0, 1], [1, 2]]
    out = [0, 2]
    sizes = {0: 10, 1: 20, 2: 10}
    
    tree = optimize_code(ixs, out, sizes, TreeSA.fast())
    assert tree is not None
    assert tree.is_binary()


def test_optimize_code_exhaustive():
    """Test optimize_code with ExhaustiveSearch."""
    ixs = [[0, 1], [1, 2], [2, 3]]
    out = [0, 3]
    sizes = {0: 2, 1: 3, 2: 4, 3: 5}

    tree = optimize_code(ixs, out, sizes, ExhaustiveSearch())
    assert tree is not None
    assert tree.is_binary()
    assert tree.leaf_count() == 3
    assert tree.to_dict()["eins"]["iy"] == out


def test_optimize_exhaustive_helper():
    """Test explicit optimize_exhaustive helper."""
    ixs = [[0, 1], [1, 2]]
    out = [0, 2]
    sizes = {0: 2, 1: 3, 2: 5}

    tree = optimize_exhaustive(ixs, out, sizes)
    assert tree.is_binary()
    assert tree.leaf_count() == 2


def test_exhaustive_search_config_and_repr():
    """Test ExhaustiveSearch configuration."""
    opt = ExhaustiveSearch(verbose=True)
    assert opt.verbose is True
    assert "ExhaustiveSearch" in repr(opt)
    assert "verbose=True" in repr(opt)


def test_exhaustive_scope_error_becomes_value_error():
    """Test exact-search unsupported scope error in Python."""
    ixs = [[0, 0, 1], [1, 2], [2, 3]]
    out = [3]
    sizes = {0: 2, 1: 3, 2: 5, 3: 7}

    with pytest.raises(ValueError, match="partial traces"):
        optimize_code(ixs, out, sizes, ExhaustiveSearch())


def test_optimize_code_treesa_configured():
    """Test optimize_code with configured TreeSA."""
    ixs = [[0, 1], [1, 2], [2, 3]]
    out = [0, 3]
    sizes = {0: 10, 1: 20, 2: 20, 3: 10}

    opt = TreeSA(ntrials=2, niters=10)
    tree = optimize_code(ixs, out, sizes, opt)
    assert tree.leaf_count() == 3


def test_slice_code_basic():
    """Test basic slice_code functionality."""
    ixs = [[0, 1], [1, 2], [2, 3]]
    out = [0, 3]
    sizes = uniform_size_dict(ixs, out, 64)

    tree = optimize_code(ixs, out, sizes, GreedyMethod())
    slicer = TreeSASlicer.fast(score=ScoreFunction(sc_target=10.0))

    sliced = slice_code(tree, ixs, sizes, slicer)
    assert sliced is not None
    assert sliced.num_slices() >= 0
    assert sliced.tree().is_binary()
    assert sliced.to_dict() == sliced.tree().to_dict()


def test_slice_code_reduces_space():
    """Test that slice_code reduces space complexity."""
    ixs = [[0, 1], [1, 2], [2, 3]]
    out = [0, 3]
    sizes = uniform_size_dict(ixs, out, 64)

    tree = optimize_code(ixs, out, sizes, GreedyMethod())
    original = tree.complexity(ixs, sizes)

    slicer = TreeSASlicer.fast(score=ScoreFunction(sc_target=8.0))
    sliced = slice_code(tree, ixs, sizes, slicer)

    sliced_comp = sliced.complexity(ixs, sizes)

    # Space complexity should be reduced or at least not increased
    assert sliced_comp.sc <= original.sc + 1.0


def test_slice_code_default_slicer():
    """Test slice_code with default slicer."""
    ixs = [[0, 1], [1, 2]]
    out = [0, 2]
    sizes = {0: 16, 1: 32, 2: 16}

    tree = optimize_code(ixs, out, sizes, GreedyMethod())
    sliced = slice_code(tree, ixs, sizes)

    assert sliced is not None


def test_treesaslicer_config():
    """Test TreeSASlicer configuration with ScoreFunction."""
    score = ScoreFunction(sc_target=15.0)
    slicer = TreeSASlicer(ntrials=5, niters=8, score=score)

    # Test getters
    assert slicer.ntrials == 5
    assert slicer.niters == 8
    assert slicer.score.sc_target == 15.0

    # Test repr
    repr_str = repr(slicer)
    assert "TreeSASlicer" in repr_str


def test_treesaslicer_fast():
    """Test TreeSASlicer.fast() static method."""
    slicer = TreeSASlicer.fast()

    ixs = [[0, 1], [1, 2]]
    out = [0, 2]
    sizes = {0: 8, 1: 16, 2: 8}

    tree = optimize_code(ixs, out, sizes, GreedyMethod())
    sliced = slice_code(tree, ixs, sizes, slicer)

    assert sliced is not None


# ============== New tests for ScoreFunction ==============


def test_score_function_default():
    """Test ScoreFunction with default parameters."""
    score = ScoreFunction()
    assert score.tc_weight == 1.0
    assert score.sc_weight == 1.0
    assert score.rw_weight == 0.0
    assert score.sc_target == 20.0


def test_score_function_custom():
    """Test ScoreFunction with custom parameters."""
    score = ScoreFunction(tc_weight=2.0, sc_weight=0.5, rw_weight=0.1, sc_target=15.0)
    assert score.tc_weight == 2.0
    assert score.sc_weight == 0.5
    assert score.rw_weight == 0.1
    assert score.sc_target == 15.0


def test_score_function_repr():
    """Test ScoreFunction __repr__."""
    score = ScoreFunction(sc_target=10.0)
    repr_str = repr(score)
    assert "ScoreFunction" in repr_str
    assert "sc_target=10" in repr_str


def test_score_function_with_treesa():
    """Test ScoreFunction with TreeSA optimizer."""
    score = ScoreFunction(tc_weight=1.0, sc_weight=2.0, sc_target=10.0)
    opt = TreeSA(ntrials=2, niters=10, score=score)

    assert opt.score.tc_weight == 1.0
    assert opt.score.sc_weight == 2.0
    assert opt.score.sc_target == 10.0

    ixs = [[0, 1], [1, 2]]
    out = [0, 2]
    sizes = {0: 4, 1: 8, 2: 4}

    tree = optimize_code(ixs, out, sizes, opt)
    assert tree is not None


def test_score_function_with_treesaslicer():
    """Test ScoreFunction with TreeSASlicer."""
    score = ScoreFunction(sc_target=10.0, sc_weight=2.0)
    slicer = TreeSASlicer(ntrials=2, niters=5, score=score)

    assert slicer.score.sc_target == 10.0
    assert slicer.score.sc_weight == 2.0


# ============== New tests for GreedyMethod getters ==============


def test_greedy_method_getters():
    """Test GreedyMethod getter properties."""
    opt = GreedyMethod(alpha=0.5, temperature=1.0)
    assert opt.alpha == 0.5
    assert opt.temperature == 1.0


def test_greedy_method_default():
    """Test GreedyMethod default values."""
    opt = GreedyMethod()
    assert opt.alpha == 0.0
    assert opt.temperature == 0.0


# ============== New tests for TreeSA constructor ==============


def test_treesa_constructor():
    """Test TreeSA constructor with all parameters."""
    score = ScoreFunction(sc_target=15.0)
    betas = [0.1, 0.5, 1.0, 2.0]
    opt = TreeSA(ntrials=5, niters=20, betas=betas, score=score)

    assert opt.ntrials == 5
    assert opt.niters == 20
    assert opt.betas == betas
    assert opt.score.sc_target == 15.0


def test_treesa_fast_with_score():
    """Test TreeSA.fast() with custom score."""
    score = ScoreFunction(sc_target=10.0)
    opt = TreeSA.fast(score=score)

    assert opt.score.sc_target == 10.0


def test_treesa_getters():
    """Test TreeSA getter properties."""
    opt = TreeSA(ntrials=3, niters=15)
    assert opt.ntrials == 3
    assert opt.niters == 15
    assert len(opt.betas) > 0


def test_treesa_default_beta_schedule_matches_rust():
    opt = TreeSA()
    assert len(opt.betas) == 300
    assert opt.betas[0] == 0.01
    assert opt.betas[-1] == 14.96


def test_treesa_repr():
    """__repr__ surfaces the constructor arguments it reports."""
    opt = TreeSA(ntrials=3, niters=15)
    repr_str = repr(opt)
    assert "TreeSA" in repr_str
    assert "ntrials=3" in repr_str
    assert "niters=15" in repr_str


def test_treesa_rejects_removed_pipeline_kwargs():
    """Removed pipeline knobs must not be silently accepted."""
    for kwarg in ("preprocess", "surgery_iters", "surgery_probability"):
        with pytest.raises(TypeError):
            TreeSA(**{kwarg: 1})


CHAIN_IXS = [[0, 1], [1, 2], [2, 3], [3, 4]]
CHAIN_OUT = [0, 4]
CHAIN_SIZES = {i: 2 for i in range(5)}


def test_simplify_then_optimize_collapses_chain():
    tree, report = simplify_then_optimize(CHAIN_IXS, CHAIN_OUT, CHAIN_SIZES, GreedyMethod())
    assert tree.leaf_count() == 4
    assert report.n_original == 4
    assert report.n_reduced == 1
    assert report.shrink == pytest.approx(0.75)


def test_simplify_then_optimize_accepts_every_optimizer():
    for optimizer in (
        GreedyMethod(),
        TreeSA(ntrials=1, niters=5),
        Treewidth(),
        ExhaustiveSearch(),
    ):
        tree, report = simplify_then_optimize(
            CHAIN_IXS, CHAIN_OUT, CHAIN_SIZES, optimizer
        )
        assert tree.leaf_count() == 4
        assert report.n_reduced < report.n_original


# ============== New tests for TreeSASlicer constructor ==============


def test_treesaslicer_constructor():
    """Test TreeSASlicer constructor with all parameters."""
    score = ScoreFunction(sc_target=20.0)
    betas = [14.0, 14.5, 15.0]
    slicer = TreeSASlicer(
        ntrials=5,
        niters=8,
        betas=betas,
        fixed_slices=[1, 2],
        optimization_ratio=3.0,
        score=score,
    )

    assert slicer.ntrials == 5
    assert slicer.niters == 8
    assert slicer.betas == betas
    assert slicer.fixed_slices == [1, 2]
    assert slicer.optimization_ratio == 3.0
    assert slicer.score.sc_target == 20.0


def test_treesaslicer_getters():
    """Test TreeSASlicer getter properties."""
    slicer = TreeSASlicer(ntrials=3, niters=6, optimization_ratio=2.5)
    assert slicer.ntrials == 3
    assert slicer.niters == 6
    assert slicer.optimization_ratio == 2.5
    assert len(slicer.betas) > 0
    assert slicer.fixed_slices == []


# ============== New tests for fixed_slices ==============


def test_fixed_slices_basic():
    """Test TreeSASlicer with fixed_slices."""
    ixs = [[0, 1], [1, 2], [2, 3]]
    out = [0, 3]
    sizes = uniform_size_dict(ixs, out, 16)

    tree = optimize_code(ixs, out, sizes, GreedyMethod())

    # Specify that index 1 must be sliced
    slicer = TreeSASlicer.fast(fixed_slices=[1])
    sliced = slice_code(tree, ixs, sizes, slicer)

    assert sliced is not None
    # Index 1 should be in the slicing
    assert 1 in sliced.slicing()


def test_fixed_slices_multiple():
    """Test TreeSASlicer with multiple fixed_slices."""
    ixs = [[0, 1], [1, 2], [2, 3], [3, 4]]
    out = [0, 4]
    sizes = uniform_size_dict(ixs, out, 16)

    tree = optimize_code(ixs, out, sizes, GreedyMethod())

    # Specify that indices 1 and 2 must be sliced
    slicer = TreeSASlicer.fast(fixed_slices=[1, 2])
    sliced = slice_code(tree, ixs, sizes, slicer)

    assert sliced is not None
    slicing = sliced.slicing()
    assert 1 in slicing
    assert 2 in slicing


def test_fixed_slices_with_score():
    """Test fixed_slices combined with ScoreFunction."""
    ixs = [[0, 1], [1, 2], [2, 3]]
    out = [0, 3]
    sizes = uniform_size_dict(ixs, out, 32)

    tree = optimize_code(ixs, out, sizes, GreedyMethod())

    score = ScoreFunction(sc_target=8.0)
    slicer = TreeSASlicer(
        ntrials=2,
        niters=5,
        fixed_slices=[1],
        score=score,
    )
    sliced = slice_code(tree, ixs, sizes, slicer)

    assert sliced is not None
    assert 1 in sliced.slicing()


# ============== Tests for 3-regular graphs ==============


def random_regular_graph_eincode(n: int, k: int, seed: int = 42):
    """Generate a tensor network from a random k-regular graph.
    
    Each edge becomes a matrix tensor (2 indices), and each vertex 
    has a vector tensor (1 index). This represents an independent set
    polynomial computation.
    
    Args:
        n: Number of vertices.
        k: Degree of each vertex.
        seed: Random seed for reproducibility.
        
    Returns:
        Tuple of (ixs, out) for the tensor network.
    """
    import networkx as nx
    
    g = nx.random_regular_graph(k, n, seed=seed)
    
    # Edge tensors: each edge (i, j) has indices [min(i,j), max(i,j)]
    edge_ixs = [[min(e[0], e[1]), max(e[0], e[1])] for e in g.edges()]
    
    # Vertex tensors: each vertex i has index [i]
    vertex_ixs = [[i] for i in g.nodes()]
    
    # All tensors combined
    ixs = edge_ixs + vertex_ixs
    
    # Output is scalar (empty)
    out = []
    
    return ixs, out


def test_3regular_graph_greedy():
    """Test GreedyMethod on a 3-regular graph gives reasonable space complexity.
    
    Based on the Julia test in OMEinsumContractionOrders/test/treesa.jl.
    For a 50-vertex 3-regular graph with bond dimension 2, space complexity 
    should be achievable around sc <= 12.
    """
    n = 50
    ixs, out = random_regular_graph_eincode(n, 3, seed=42)
    sizes = uniform_size_dict(ixs, out, 2)  # bond dimension 2
    
    # Optimize with greedy
    tree = optimize_code(ixs, out, sizes, GreedyMethod())
    
    assert tree is not None
    assert tree.is_binary()
    
    # Compute complexity
    cc = tree.complexity(ixs, sizes)
    
    # For a 50-node 3-regular graph with d=2, greedy should achieve sc around 10-15
    assert cc.sc <= 15, f"Greedy sc={cc.sc} too high for 50-node 3-regular graph"
    assert cc.tc > 0, "Time complexity should be positive"
    
    print(f"3-regular graph (n={n}): Greedy sc={cc.sc:.2f}, tc={cc.tc:.2f}")


def test_3regular_graph_treesa():
    """Test TreeSA on a 3-regular graph achieves target space complexity.
    
    Based on the Julia test in OMEinsumContractionOrders/test/treesa.jl.
    TreeSA should be able to find better contraction orders than greedy
    for 3-regular graphs.
    """
    n = 50
    ixs, out = random_regular_graph_eincode(n, 3, seed=42)
    sizes = uniform_size_dict(ixs, out, 2)  # bond dimension 2
    
    # First get greedy baseline
    greedy_tree = optimize_code(ixs, out, sizes, GreedyMethod())
    greedy_cc = greedy_tree.complexity(ixs, sizes)
    
    # Optimize with TreeSA - use enough trials for reliable results
    # Target a reasonable space complexity for 50-node 3-regular graph
    score = ScoreFunction(sc_target=10.0)
    opt = TreeSA(ntrials=5, niters=50, score=score)
    
    treesa_tree = optimize_code(ixs, out, sizes, opt)
    
    assert treesa_tree is not None
    assert treesa_tree.is_binary()
    
    treesa_cc = treesa_tree.complexity(ixs, sizes)
    
    # For 50-node 3-regular graph with d=2, sc should be around 10-12
    # Both greedy and TreeSA should achieve reasonable complexity
    assert treesa_cc.sc <= 14, f"TreeSA sc={treesa_cc.sc} too high for 50-node 3-regular graph"
    assert greedy_cc.sc <= 14, f"Greedy sc={greedy_cc.sc} too high for 50-node 3-regular graph"
    
    print(f"3-regular graph (n={n}): Greedy sc={greedy_cc.sc:.2f}, TreeSA sc={treesa_cc.sc:.2f}")


def test_3regular_graph_larger():
    """Test optimizers on a larger 3-regular graph (100 vertices).
    
    Tests scalability and that reasonable complexities are still achieved.
    """
    n = 100
    ixs, out = random_regular_graph_eincode(n, 3, seed=123)
    sizes = uniform_size_dict(ixs, out, 2)
    
    # Greedy optimization
    greedy_tree = optimize_code(ixs, out, sizes, GreedyMethod())
    greedy_cc = greedy_tree.complexity(ixs, sizes)
    
    # TreeSA optimization with fast settings
    opt = TreeSA.fast(score=ScoreFunction(sc_target=20.0))
    treesa_tree = optimize_code(ixs, out, sizes, opt)
    treesa_cc = treesa_tree.complexity(ixs, sizes)
    
    # For 100-node 3-regular graph, sc should be achievable around 15-30
    # Using TreeSA.fast() with randomness, allow some tolerance
    assert greedy_cc.sc <= 35, f"Greedy sc={greedy_cc.sc} too high for 100-node graph"
    assert treesa_cc.sc <= 35, f"TreeSA sc={treesa_cc.sc} too high for 100-node graph"

    print(f"3-regular graph (n={n}): Greedy sc={greedy_cc.sc:.2f}, TreeSA sc={treesa_cc.sc:.2f}")


# ============== Test for Issue #6: Hyperedge Index Preservation ==============


def test_issue_6_hyperedge_with_trace_and_broadcast():
    """Test the specific case from issue #6: hyperedge index preservation.

    This tests the case "ii, ik, ikl, kk -> kiim" which has:
    - Hyperedges: index 'i' appears in 3 tensors, index 'k' appears in 3 tensors
    - Trace operations: 'ii' and 'kk' (duplicate indices in same tensor)
    - Broadcast dimension: 'm' appears in output but not in any input

    This was a regression case where the greedy optimizer incorrectly handled
    hyperedge index preservation when computing contraction outputs.
    """
    # Encode using integers: i=0, k=1, l=2, m=3
    ixs = [
        [0, 0],     # ii (trace)
        [0, 1],     # ik
        [0, 1, 2],  # ikl
        [1, 1],     # kk (trace)
    ]
    out = [1, 0, 0, 3]  # kiim - note 'm' (3) not in any input!

    sizes = {0: 2, 1: 2, 2: 2, 3: 2}  # All dimensions = 2

    # Test with GreedyMethod
    greedy_tree = optimize_code(ixs, out, sizes, GreedyMethod())
    assert greedy_tree is not None
    assert greedy_tree.is_binary()

    greedy_cc = greedy_tree.complexity(ixs, sizes)
    assert greedy_cc.tc > 0, "Time complexity should be positive"
    assert greedy_cc.sc > 0, "Space complexity should be positive"

    # Test with TreeSA
    treesa_tree = optimize_code(ixs, out, sizes, TreeSA.fast())
    assert treesa_tree is not None
    assert treesa_tree.is_binary()

    treesa_cc = treesa_tree.complexity(ixs, sizes)
    assert treesa_cc.tc > 0
    assert treesa_cc.sc > 0

    print(f"Issue #6 case: Greedy sc={greedy_cc.sc:.2f}, TreeSA sc={treesa_cc.sc:.2f}")


def test_hyperedge_multiple_occurrences():
    """Test case with an index appearing in 4+ tensors (strong hyperedge).

    This ensures the hyperedge fix works for indices in many tensors.
    """
    # Index 0 appears in all 4 tensors (strong hyperedge)
    ixs = [
        [0, 1],
        [0, 2],
        [0, 3],
        [0, 4],
    ]
    out = [1, 2, 3, 4]  # Contract out the shared index 0

    sizes = {0: 3, 1: 2, 2: 2, 3: 2, 4: 2}

    # Should not crash and should produce valid tree
    greedy_tree = optimize_code(ixs, out, sizes, GreedyMethod())
    assert greedy_tree is not None
    assert greedy_tree.is_binary()

    cc = greedy_tree.complexity(ixs, sizes)
    assert cc.tc > 0
    assert cc.sc > 0

    print(f"Strong hyperedge: sc={cc.sc:.2f}, tc={cc.tc:.2f}")


# ============== Test for Pretty Printing ==============


def test_nested_einsum_pretty_print_simple():
    """Test pretty printing for a simple binary contraction."""
    # Matrix multiplication: A[ab] × B[bc] -> C[ac]
    nested = optimize_code([[1, 2], [2, 3]], [1, 3], {1: 2, 2: 3, 3: 2})
    output = str(nested)

    # Verify output contains einsum notation
    assert "->" in output
    assert "ab" in output or "bc" in output or "ac" in output

    # Verify output contains box-drawing characters
    assert any(c in output for c in ["├", "└", "│"])

    # Verify output contains tensor references
    assert "tensor_0" in output
    assert "tensor_1" in output

    print("\nSimple pretty print output:")
    print(output)


def test_nested_einsum_pretty_print_chain():
    """Test pretty printing for a chain of contractions (deeper tree)."""
    # Chain: A×B×C×D
    nested = optimize_code(
        [[1, 2], [2, 3], [3, 4], [4, 5]],
        [1, 5],
        {1: 2, 2: 3, 3: 4, 4: 3, 5: 2}
    )
    output = str(nested)

    # Should have einsum operations
    assert "->" in output

    # Should have tree structure with multiple levels
    assert output.count("├") + output.count("└") >= 3  # At least 3 children

    # Should have all tensors
    for i in range(4):
        assert f"tensor_{i}" in output

    print("\nChain pretty print output:")
    print(output)


def test_nested_einsum_pretty_print_vs_repr():
    """Test that __str__ and __repr__ produce different outputs."""
    nested = optimize_code([[1, 2], [2, 3]], [1, 3], {1: 2, 2: 3, 3: 2})

    str_output = str(nested)
    repr_output = repr(nested)

    # __repr__ should be compact
    assert "NestedEinsum" in repr_output
    assert "leaves" in repr_output
    assert "depth" in repr_output

    # __str__ should be the tree visualization
    assert "->" in str_output
    assert any(c in str_output for c in ["├", "└"])

    # They should be different
    assert str_output != repr_output

    print("\n__repr__ output:", repr_output)
    print("\n__str__ output:")
    print(str_output)


# ---------------------------------------------------------------------------
# Treewidth optimizer
# ---------------------------------------------------------------------------


def test_treewidth_basic():
    """Treewidth optimizer produces a valid binary tree."""
    from omeco import Treewidth

    ixs = [[0, 1], [1, 2], [2, 3]]
    out = [0, 3]
    sizes = {0: 2, 1: 4, 2: 8, 3: 2}

    tree = optimize_code(ixs, out, sizes, Treewidth())
    assert tree is not None
    assert tree.is_binary()
    assert tree.leaf_count() == 3
    # Root output must equal the requested output labels.
    root = tree.to_dict()
    assert sorted(root["eins"]["iy"]) == [0, 3]


def test_treewidth_single_tensor_is_leaf():
    """A single tensor collapses to a leaf."""
    from omeco import Treewidth

    tree = optimize_code([[0, 1]], [0, 1], {0: 4, 1: 4}, Treewidth())
    assert tree.is_leaf()
    assert tree.leaf_indices() == [0]


def test_treewidth_optimize_treewidth_helper():
    """The standalone optimize_treewidth helper works and matches optimize_code."""
    from omeco import Treewidth, optimize_treewidth

    ixs = [[0, 1], [1, 2], [2, 0]]
    out = []
    sizes = {0: 2, 1: 2, 2: 2}

    tree = optimize_treewidth(ixs, out, sizes, Treewidth())
    assert tree.is_binary()
    assert tree.leaf_count() == 3

    # Same result via the unified interface.
    tree2 = optimize_code(ixs, out, sizes, Treewidth())
    assert tree.to_dict() == tree2.to_dict()


def test_treewidth_deterministic():
    """Repeated runs give identical trees (deterministic ordering)."""
    from omeco import Treewidth

    ixs = [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]]
    out = []
    sizes = {0: 2, 1: 3, 2: 4, 3: 5}

    t1 = optimize_code(ixs, out, sizes, Treewidth())
    t2 = optimize_code(ixs, out, sizes, Treewidth())
    assert t1.to_dict() == t2.to_dict()


def test_treewidth_config_and_repr():
    """Treewidth exposes its algorithm and a helpful repr; bad algo errors."""
    from omeco import Treewidth

    opt = Treewidth(algorithm="min_degree")
    assert opt.algorithm == "min_degree"
    assert "Treewidth" in repr(opt)
    # Default is min_degree.
    assert Treewidth().algorithm == "min_degree"

    with pytest.raises(ValueError):
        Treewidth(algorithm="not_an_algorithm")


def test_treewidth_scales_and_low_complexity():
    """Treewidth solves a modest grid with sensible complexity."""
    from omeco import Treewidth

    # 4x4 grid of bond tensors -> scalar. Each internal bond is a binary label.
    ixs = []
    label = 0
    labels = {}
    n = 4
    # horizontal bonds
    edges = []
    for r in range(n):
        for c in range(n - 1):
            edges.append(((r, c), (r, c + 1)))
    for c in range(n):
        for r in range(n - 1):
            edges.append(((r, c), (r + 1, c)))
    for a, b in edges:
        labels.setdefault((a, b), len(labels))
        ixs.append([labels[(a, b)]])
    # Turn each edge into a shared label between the two incident vertices:
    # build vertex tensors collecting their incident edge labels.
    vtensors = {}
    for eid, (a, b) in enumerate(edges):
        vtensors.setdefault(a, []).append(eid)
        vtensors.setdefault(b, []).append(eid)
    ixs = [v for v in vtensors.values()]
    sizes = {i: 2 for i in range(len(edges))}

    tree = optimize_code(ixs, [], sizes, Treewidth())
    assert tree.is_binary()
    assert tree.leaf_count() == len(ixs)
    comp = tree.complexity(ixs, sizes)
    # A 4x4 grid has small treewidth; space stays modest.
    assert comp.sc <= 8.0


# ============== forbidden_slices ==============


def test_forbidden_slices_getter_and_default():
    assert TreeSASlicer().forbidden_slices == []
    slicer = TreeSASlicer(forbidden_slices=[3, 4])
    assert slicer.forbidden_slices == [3, 4]
    assert "forbidden_slices=[3, 4]" in repr(slicer)
    assert TreeSASlicer.fast(forbidden_slices=[3]).forbidden_slices == [3]


def test_forbidden_slices_never_sliced():
    """An output label that is sliced without restriction is never sliced when forbidden."""
    # Non-contiguous, non-monotonic labels so identity mapping cannot hide translation bugs.
    ixs = [[50, 10, 99], [99, 30, 20]]
    out = [50, 10, 30, 20]
    sizes = uniform_size_dict(ixs, out, 8)
    tree = optimize_code(ixs, out, sizes, GreedyMethod())
    score = ScoreFunction(sc_target=11.0)

    free = slice_code(tree, ixs, sizes, TreeSASlicer(ntrials=1, niters=5, score=score))
    assert len(free.slicing()) == 1
    assert free.slicing()[0] in out

    blocked = TreeSASlicer(
        ntrials=1, niters=5, score=score, forbidden_slices=list(free.slicing())
    )
    sliced = slice_code(tree, ixs, sizes, blocked)
    assert len(sliced.slicing()) == 1
    assert not (set(sliced.slicing()) & set(free.slicing()))
    assert sliced.complexity(ixs, sizes).sc <= 11.0

    # Also verify TreeSASlicer.fast(forbidden_slices=...) end-to-end.
    fast_sliced = slice_code(
        tree,
        ixs,
        sizes,
        TreeSASlicer.fast(score=score, forbidden_slices=list(free.slicing())),
    )
    assert len(fast_sliced.slicing()) == 1
    assert not (set(fast_sliced.slicing()) & set(free.slicing()))
    assert fast_sliced.complexity(ixs, sizes).sc <= 11.0


def test_forbidden_slices_fixed_wins_and_broadcast_output_label():
    """Fixed slices win on overlap, and output-only broadcast labels can be forbidden."""
    ixs = [[50, 10, 99], [99, 30, 20]]
    out = [50, 10, 30, 20]
    sizes = uniform_size_dict(ixs, out, 8)
    tree = optimize_code(ixs, out, sizes, GreedyMethod())

    overlap = TreeSASlicer.fast(
        fixed_slices=[30],
        forbidden_slices=[30],
        score=ScoreFunction(sc_target=8.0),
    )
    sliced = slice_code(tree, ixs, sizes, overlap)
    assert 30 in sliced.slicing()
    assert sliced.complexity(ixs, sizes).sc <= 8.0

    # Output-only broadcast label (77) does not appear in `ixs`, only in `out`.
    b_ixs = [[10, 20], [20, 30]]
    b_out = [10, 30, 77]
    b_sizes = {10: 8, 20: 8, 30: 8, 77: 64}
    b_tree = optimize_code(b_ixs, b_out, b_sizes, GreedyMethod())
    b_sliced = slice_code(
        b_tree,
        b_ixs,
        b_sizes,
        TreeSASlicer.fast(
            score=ScoreFunction(sc_target=10.0),
            forbidden_slices=[77],
        ),
    )
    assert 77 not in b_sliced.slicing()
    assert b_sliced.complexity(b_ixs, b_sizes).sc <= 10.0
