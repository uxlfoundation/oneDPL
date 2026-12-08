# Benchmarking Offset-Based Segmented Reduction on Real and Synthetic Segment Distributions

Table of contents:

- [Introduction](#introduction)
- [Proposal in brief](#proposal-in-brief)
- [Benchmarks of segmented reduction in the industry](#benchmarks-of-segmented-reduction-in-the-industry)
  - [Uniform lengths with a swept average (ModernGPU)](#uniform-lengths-with-a-swept-average-moderngpu)
  - [Fixed and bounded-uniform lengths (CUB)](#fixed-and-bounded-uniform-lengths-cub)
  - [Real sparse matrices (SpMV literature)](#real-sparse-matrices-spmv-literature)
  - [Real graphs (SNAP)](#real-graphs-snap)
  - [Real workloads in the CUB benchmarks](#real-workloads-in-the-cub-benchmarks)
  - [Synthetic power-law graphs (R-MAT, Graph500)](#synthetic-power-law-graphs-r-mat-graph500)
  - [Data sources and their users](#data-sources-and-their-users)
  - [How the libraries measure segmented reduction](#how-the-libraries-measure-segmented-reduction)
  - [Summary](#summary)
- [Important uses and their data](#important-uses-and-their-data)
- [Segment lengths of the important data](#segment-lengths-of-the-important-data)
  - [Families of segment lengths](#families-of-segment-lengths)
  - [Statistics of the real data sets](#statistics-of-the-real-data-sets)
- [Proposal: benchmark data](#proposal-benchmark-data)
  - [Criteria and options](#criteria-and-options)
    - [Synthetic regimes](#synthetic-regimes)
  - [Generated segment layouts](#generated-segment-layouts)
    - [Why generate instead of shipping files](#why-generate-instead-of-shipping-files)
    - [The generator and its parameters](#the-generator-and-its-parameters)
    - [Choice of the important points](#choice-of-the-important-points)
    - [Describing the points with the generator](#describing-the-points-with-the-generator)
- [Proposal: measurement and reporting](#proposal-measurement-and-reporting)
  - [Measurement protocol](#measurement-protocol)
  - [What the time of a call consists of](#what-the-time-of-a-call-consists-of)
  - [Normalization of the times across devices](#normalization-of-the-times-across-devices)
  - [Metrics and reporting](#metrics-and-reporting)
  - [How results are judged](#how-results-are-judged)
- [What is added and what runs where](#what-is-added-and-what-runs-where)
  - [What is added](#what-is-added)
  - [Time budget and the plan of the measurements](#time-budget-and-the-plan-of-the-measurements)
  - [Implementation status](#implementation-status)
- [Open Questions](#open-questions)
- [Appendix A: the generator](#appendix-a-the-generator)
  - [A region](#a-region)
  - [From regions to points](#from-regions-to-points)
  - [Reproducibility](#reproducibility)
- [Appendix B: the core regions](#appendix-b-the-core-regions)
- [Appendix C: the real data files](#appendix-c-the-real-data-files)
  - [File format of the segments](#file-format-of-the-segments)
  - [Preparation of the data, step by step](#preparation-of-the-data-step-by-step)
  - [Delivery of the data](#delivery-of-the-data)
- [Tables](#tables)
- [References](#references)

## Introduction

The [Offset-Based Segmented Reduction](README.md) RFC ([#2848](https://github.com/uxlfoundation/oneDPL/pull/2848)) adds
a `reduce_by_segment` overload whose segments are defined by `num_segments + 1` offsets. Its performance depends on the
distribution of the segment lengths much more than on the input size alone: the work per segment ranges from nothing to
the whole input, which makes the work hard to distribute evenly. The hard cases are many short or empty segments, each
of which adds work of its own, and skewed distributions, where a few very long segments coexist with many short ones and
make the work hard to balance. The offsets may lie outside the input, and offsets that decrease are erroneous but safe
(see [Empty, Overlapping, Negatively Sized, and Unordered
Segments](README.md#empty-overlapping-negatively-sized-and-unordered-segments) in the RFC): the implementation clamps
every offset to `[0, input size]`, so a segment outside the input or with its end before its begin reduces nothing and
gets the initial value, like an empty segment. Such segments therefore need no regime of their own.

This RFC proposes the data and the measurement of the benchmarks of this algorithm: a generator of segment layouts that
describes the documented uses of the algorithm, fitted copies (twins) of sixteen reference inputs and the average-length
sweep that other libraries use; the rules by which the results are measured and judged; and which measurements run where
within the time budget of the benchmark suite.

Terms used below:

- **Element, segment.** An element of the input; a segment is the range of elements between two neighbouring offsets.
  `n` is the number of elements, `m` the number of segments.
- **Layout.** The lengths of all segments of an input, i.e. its offsets.
- **Family of lengths.** A kind of distribution of the segment lengths, e.g. fixed, narrow or heavy-tailed.
- **Region, point.** A region is one line of the regions file of the generator and describes a set of layouts; a point
  is one layout of a region at one size.
- **Reference input, twin.** A reference input is one of sixteen matrices and graphs of the SpMV literature, fifteen
  real ones and the generated `dense2`; its twin is a region fitted to it.
- **Regions file, role.** `scripts/segment_regions.txt` holds all regions; the role of a region (`core`, `use`, `twin`
  or `reference`, [Table 11](#table-11)) says how its results are used.
- **Core set, core file.** The core set is the 21 points of the 17 `core` regions, on which the performance is judged
  (see [Choice of the important points](#choice-of-the-important-points)); the core file
  `scripts/segment_regions_core.txt` holds them with the 16 twins and two documented uses at exact sizes, 39 points.
- **cv, Gini, percentiles.** The coefficient of variation of the lengths (the standard deviation divided by the
  average), the Gini coefficient (0 for equal lengths, close to 1 when a few segments hold most of the elements) and the
  percentiles p10 to p99, over all segments including the empty ones (see [Statistics of the real data
  sets](#statistics-of-the-real-data-sets)).
- **TV.** The total variation distance between two histograms: half the sum of the absolute differences of their shares,
  0 for equal and 1 for disjoint histograms.
- **CUB, key-based version.** CUB is the library of CUDA primitives the results are compared with; the key-based version
  is the existing `reduce_by_segment` overload that takes a key per element.
- **Warm, cold.** In the warm state the input stays in the cache between the measured calls; in the cold state the
  last-level cache is flushed before every call.

This document first reviews how the literature and other libraries benchmark segmented reductions and the closely
related sparse matrix-vector multiplication (SpMV) [[9]](#ref-9), [[7]](#ref-7), [[3]](#ref-3): which data they use and
how they measure. It then describes the uses of the algorithm that the benchmarks should represent and the segment
lengths of their data. The proposal compares the ways to provide such data and chooses the generator, with its design,
the choice of the points and how the points are written down; it then describes the measurement and how the results are
judged, and what is added and run where within the time budget. Open questions follow; the appendices hold the details
of the generator, the catalogue of regions, the real data files and the harnesses of other libraries.

## Proposal in brief

- **Data.** The benchmarks run only generated segment layouts: 17 core regions and 45 other regions of documented uses,
  16 twins of the reference inputs, and the average-length sweep of ModernGPU as the reference of the industry;
  synthetic shapes without a documented use are not run.
- **Decision.** A change is judged on the 21 points of the core set against the previous version, by a robust rule per
  point, per family of lengths and over the set, with a bound on the slowest point, and against CUB by raw times; the
  twins are judged separately.
- **Where it runs.** The weekly full run measures the core file within 1/N of its time (N algorithms, now 93); an A/B
  run of a change measures all 189 points and re-runs the points that break a bound.
- **Real files.** The SuiteSparse and SNAP files are not run in continuous integration; they serve to fit and check the
  twins and for runs on demand.
- **What is added.** The generator, the tool `seggen`, the regions files and the benchmark of `reduce_by_segment` with
  offsets with its CUB counterpart.

## Benchmarks of segmented reduction in the industry

This section reviews which data the libraries and the literature use to benchmark segmented reductions and SpMV, where
these data come from, and how the libraries measure the time.

### Uniform lengths with a swept average (ModernGPU)

ModernGPU [[29]](#ref-29) benchmarks its segmented reduction on segments whose lengths are drawn uniformly from
`[1, 2 * avg]`, so that the average length is `avg`. The code also supports lengths in `[0, 2 * avg]`, i.e. empty
segments, but the benchmark program runs only the variant without them [[30]](#ref-30). One series fixes the average at
500 and varies the input size; the other fixes the input size at 20M elements and sweeps the average over 10, 20, 50,
..., 500K. The sweep compares implementations over the whole range of lengths rather than at a few points.

### Fixed and bounded-uniform lengths (CUB)

The CUB benchmarks of CCCL [[31]](#ref-31) (`cub/benchmarks/bench/segmented_reduce`) measure
`cub::DeviceSegmentedReduce` with fixed-size segments of `2^0..2^16` elements and with variable-size segments uniformly
distributed in `[1, MaxSegmentSize]` for `MaxSegmentSize = 2^1..2^16`, on inputs of `2^16..2^28` elements. Like
ModernGPU, they cover a wide range of lengths but no skewed distributions and no empty segments.

### Real sparse matrices (SpMV literature)

Williams et al. [[7]](#ref-7) selected 14 matrices with diverse row structures for SpMV on multicore platforms; Bell and
Garland [[9]](#ref-9) adopted the same set for GPUs, and ModernGPU [[29]](#ref-29) uses it in its CSR SpMV benchmark.
All of them (except a generated dense 2,000 × 2,000 matrix) come from the University of Florida, now SuiteSparse, Matrix
Collection [[12]](#ref-12). In the terms of this algorithm, a row is a segment: "Rows" is the number of segments,
"Nonzeros" is the input size, and "Row length" is the segment length, whose average is Nonzeros / Rows.

<a id="table-1"></a>**Table 1. The matrices of the Williams and Bell–Garland set.** One row per matrix: its domain, its
numbers of rows and nonzeros, and the average and the longest row; a row is a segment, and the nonzeros are the input
size.

| Matrix | Domain | Rows | Nonzeros | Row length: avg / max |
|---|---|---|---|---|
| dense2 | dense (generated) | 2,000 | 4,000,000 | 2,000 / 2,000 |
| pdb1HYS | protein | 36,417 | 4,344,765 | 119 / 204 |
| consph | FEM, spheres | 83,334 | 6,010,480 | 72 / 81 |
| cant | FEM, cantilever | 62,451 | 4,007,383 | 64 / 78 |
| pwtk | wind tunnel | 217,918 | 11,634,424 | 53 / 180 |
| rma10 | FEM, harbor | 46,835 | 2,374,001 | 51 / 145 |
| conf5_4-8x8-05 | QCD | 49,152 | 1,916,928 | 39 / 39 |
| shipsec1 | FEM, ship | 140,874 | 7,813,404 | 55 / 102 |
| mac_econ_fwd500 | economics | 206,500 | 1,273,389 | 6 / 44 |
| mc2depi | epidemiology | 525,825 | 2,100,225 | 4 / 4 |
| cop20k_A | FEM, accelerator | 121,192 | 2,624,331 | 22 / 81, 21,349 empty rows |
| scircuit | circuit | 170,998 | 958,936 | 6 / 353 |
| webbase-1M | web graph | 1,000,005 | 3,105,536 | 3 / 4,700 |
| rail4284 | linear programming | 4,284 | 11,284,032 | 2,634 / 56,182 |

FEM stands for the finite element method [[28]](#ref-28), QCD for quantum chromodynamics [[32]](#ref-32).

The counts are those of the CSR form, with symmetric matrices expanded to both triangles. Merrill and Garland
[[15]](#ref-15) evaluate the merge-based SpMV of CUB on the whole collection, several thousand matrices, which removes
the selection bias of a small set at the cost of benchmark time.

For this proposal, the set matters as a collection of length distributions rather than of matrices. Its matrices range
from practically one length to wide spreads with very long rows; [Table 7](#table-7) groups them into families of
lengths.

### Real graphs (SNAP)

The Stanford Large Network Dataset Collection [[33]](#ref-33) provides social, web, communication and road networks
whose degree distributions [[17]](#ref-17) follow power laws [[8]](#ref-8): most rows are short, some are empty, and a
few rows have hundreds to tens of thousands of entries. Several SNAP graphs are also part of SuiteSparse (group `SNAP`),
for example:

<a id="table-2"></a>**Table 2. The SNAP graphs.** One row per graph, as in Table 1, with the number of empty rows.

| Graph | Rows | Nonzeros | Row length: avg / max | Empty rows |
|---|---|---|---|---|
| web-Google | 916,428 | 5,105,039 | 6 / 456 | 176,974 |
| soc-LiveJournal1 | 4,847,571 | 68,993,773 | 14 / 20,293 | 539,119 |

### Real workloads in the CUB benchmarks

In 2026 the CUB team studied the same question for `DeviceSegmentedReduce` and `DeviceSegmentedSort` [[34]](#ref-34),
[[35]](#ref-35): it converted SuiteSparse matrices to stored segment offsets, analyzed 261 of them [[36]](#ref-36),
chose a small set with the team of cuSPARSE [[37]](#ref-37) and a few customer workloads [[38]](#ref-38), characterized
the segment sizes [[39]](#ref-39) (the shares of empty and single-entry rows, the Gini coefficient [[40]](#ref-40), the
entropy [[41]](#ref-41)) and compared the performance on inputs generated from fitted parametric distributions with that
on the real ones. Such distributions reproduced the times on the real data only with large deviations, so the team
stores the actual segment sizes [[35]](#ref-35), [[42]](#ref-42). Its data, harness and results are internal; only the
plans and the conclusions are public.

### Synthetic power-law graphs (R-MAT, Graph500)

R-MAT [[4]](#ref-4) and the Kronecker generator of Graph500 [[11]](#ref-11) produce graphs with power-law degree
distributions from a few parameters, at any scale and without external data. A simpler alternative for segment lengths
alone is to draw them from a Zipf or Pareto distribution [[8]](#ref-8) with an exponent and a cap. Both reproduce the
skew of real graphs, but not their exact structure.

### Data sources and their users

The subsections above take their real inputs from two collections only: SuiteSparse for the matrices and SNAP for the
graphs. Sparse and graph libraries use a few more collections for their benchmarks, and this section lists them, so
that the choice made here can be compared with common practice and the set can be extended later (see
[Open Questions](#open-questions)).

For each collection, the table gives where to get it, what it contains, and who uses it, with references to the
publications or the code. The last column shows which inputs are common in the literature. Using the same inputs lets us
relate our results to what is known about them, e.g. which of them are hard to balance, and run other libraries, such as
CUB or ModernGPU, on exactly the same segments. The published numbers themselves are not directly comparable: they are
mostly for SpMV or graph algorithms, on other hardware. Many of the graphs of these collections are also available in
SuiteSparse in the Matrix Market format, and SNAP provides plain edge lists, so the conversion described in [Preparation
of the data, step by step](#preparation-of-the-data-step-by-step) can read them. The Graph500 generator is different: it
produces graphs instead of storing them.

<a id="table-3"></a>**Table 3. Collections of real matrices and graphs.** One row per collection: where to get it, what
it contains and who uses it.

| Source | Link | Content | Used, for example, by |
|---|---|---|---|
| SuiteSparse Matrix Collection [[12]](#ref-12) | https://sparse.tamu.edu (files also on the mirror https://www.cise.ufl.edu/research/sparse/) | about 2,900 sparse matrices from science and engineering, plus graphs mirrored from other collections | Williams et al. [[7]](#ref-7), Bell and Garland [[9]](#ref-9), ModernGPU [[29]](#ref-29), Merrill and Garland (CUB SpMV) [[15]](#ref-15), CSR5 [[13]](#ref-13), the benchmarks of Ginkgo through its `ssget` tool [[22]](#ref-22) |
| SNAP [[33]](#ref-33) | https://snap.stanford.edu/data | social, web, citation, communication, road and collaboration networks | graph analytics literature, Gunrock [[16]](#ref-16); many SNAP graphs are mirrored in SuiteSparse (group `SNAP`) |
| Laboratory for Web Algorithmics (LAW) [[5]](#ref-5) | https://law.di.unimi.it/datasets.php | large web and social crawls (e.g. `uk-2002`, `sk-2005`) | GAP Benchmark Suite (`sk-2005`) [[14]](#ref-14); several LAW graphs are mirrored in SuiteSparse (group `LAW`) |
| DIMACS Implementation Challenges, 9th and 10th [[10]](#ref-10) | https://sparse.tamu.edu/DIMACS10 (the 10th challenge graphs in SuiteSparse, e.g. `road_usa`; original site https://sites.cc.gatech.edu/dimacs10/) | road networks, meshes, clustering and partitioning instances | GAP Benchmark Suite (the road network of the USA from the 9th challenge) [[14]](#ref-14) |
| Graph500 Kronecker generator [[11]](#ref-11) | https://graph500.org | synthetic power-law graphs of any scale, R-MAT style [[4]](#ref-4) | the Graph500 ranking, GAP Benchmark Suite (`kron`) [[14]](#ref-14) |
| Matrix Market [[2]](#ref-2) | https://math.nist.gov/MatrixMarket | an older matrix collection and the coordinate file format used by SuiteSparse | the input format of most sparse libraries and of this proposal's conversion |

### How the libraries measure segmented reduction

The libraries above measure their segmented reductions with different benchmark harnesses. The harnesses differ in what
they time, in the state of the caches, and in when they stop, so the numbers of two libraries are comparable only where
these choices agree. The table compares the harnesses whose code is open.

<a id="table-4"></a>**Table 4. Benchmark harnesses of the libraries.** One row per harness: how it times a call, how
many calls make one sample, the state of the caches, when it stops, and which memory traffic it counts in the reported
bandwidth.

| Harness | Timer | Calls per sample | Caches | Stop | Traffic counted |
|---|---|---|---|---|---|
| NVBench (CUB) | CUDA events, blocking kernel | 1 | cold (L2 flushed) | relative standard deviation below 0.5 % or stable, or a timeout | values, offsets, results |
| primbench (rocPRIM now) | HIP events, blocking kernel | a batch, doubled up to a minimum time | cold by default | coefficient of variation below 1 %, or a timeout | values |
| Google Benchmark (rocPRIM before the move) | HIP events | a batch of 10 | warm | iterations chosen by Google Benchmark | values |
| ModernGPU 1.1 | CUDA events | a loop of hundreds of calls | warm | a fixed number of calls | elements |
| oneDPL | host steady clock | 1, synchronous | warm, flushed or regenerated | a target time after warm-up | time only (the report adds the effective bandwidth, see [Metrics and reporting](#metrics-and-reporting)) |

Two differences matter most for a comparison with oneDPL. A batch or a loop of calls queued in one stream hides most of
the fixed cost of a call, because the launch of each call overlaps with the work of the previous one, while oneDPL and
the cold NVBench samples include it. And a cold cache gives longer times than a warm one for inputs that fit into the
cache. The numbers of different harnesses are therefore comparable only on large inputs, unless the same harness runs
both libraries, as it does for the CUB counterpart of the oneDPL benchmarks (see [File format of the
segments](#file-format-of-the-segments)).

### Summary

The table below compares the approaches reviewed above: whether they reproduce skewed distributions and empty
segments, whether they need external data, and who uses them.

<a id="table-5"></a>**Table 5. The reviewed approaches to the data.** One row per approach: whether it covers skewed
lengths and empty segments, whether it needs external data, and who uses it.

| Approach | Covers skew | Empty segments | External data | Used by |
|---|---|---|---|---|
| Uniform, swept average | no | supported, not run | no | ModernGPU |
| Fixed / bounded uniform | no | no | no | CUB benchmarks |
| Real matrices (Williams / Bell–Garland set) | partly | one matrix | yes, ~240 MB of archives | SpMV literature, ModernGPU |
| Real graphs (SNAP) | yes | yes | yes, from tens to hundreds of MB | graph analytics literature |
| Real workloads (CUB) | yes | yes | yes, not public | CUB benchmarks (planned) |
| Power-law generators | yes | yes | no | Graph500 |

For oneDPL this means:

- No reviewed benchmark covers short, empty and skewed segments together: the libraries use fixed or uniform lengths,
  the SpMV literature real matrices and the graph literature real graphs.
- Real data are the common practice for irregular segments, but they come in a few fixed sizes and have to be
  downloaded.
- Inputs drawn from distributions fitted to real data reproduce the times on the real data only with large deviations
  from the times on the real data [[35]](#ref-35), [[42]](#ref-42): a benchmark needs more than the distribution of the
  lengths.
- The harnesses differ in what they count: a batch or a loop of calls hides the fixed cost of a call, and a cold cache
  lengthens the times of the inputs that fit into the cache; numbers of different harnesses are comparable only on large
  inputs or when one harness runs both libraries.

## Important uses and their data

The oneDPL benchmarks used so far generate the segments synthetically: the lengths are drawn uniformly from one or two
ranges (e.g. 1..1024, 1..16, 2K..128K, 64K..256K, and a mixture of 95 % short and 5 % very long segments). Such regimes
are easy to reason about, but they miss irregular shapes of real data. Offset-defined segments describe any ragged
structure: ragged tensors, groups and clusters, rows of sparse matrices and neighborhoods of graph vertices, among the
uses found in the [usage study](usage_pattern_study.md). Sparse matrices and graphs are well represented in real data
collections and can serve as examples of real irregular length distributions: in their Compressed Sparse Row (CSR) form
[[3]](#ref-3), [[27]](#ref-27), the row offsets are exactly the offsets of this algorithm, and a row sum or a vertex
degree computation is a segmented reduction over them. They have nearly uniform rows (finite element meshes
[[28]](#ref-28)), heavy-tailed rows (web and social graphs [[8]](#ref-8)), and empty rows: isolated vertices, which have
no edges [[17]](#ref-17), and rows without nonzeros in structurally singular matrices [[6]](#ref-6). The other uses of
segmented reduction are covered by generated layouts of their documented shapes.

For example, the matrix

```
    | 1 0 2 0 |
A = | 0 0 0 0 |
    | 3 4 0 5 |
```

is stored in the CSR form as three arrays: the nonzeros row by row, the column of each of them (counted from 0), and
the offsets at which the rows start. Row 0 has 1 in column 0 and 2 in column 2, row 1 has no nonzeros, and row 2 has 3,
4 and 5 in columns 0, 1 and 3:

```
values      = [1, 2, 3, 4, 5]
columns     = [0, 2, 0, 1, 3]
row_offsets = [0, 2, 2, 5]    // row r is values[row_offsets[r] .. row_offsets[r + 1])
```

The row sums are the segmented reduction of `values` with `row_offsets` as the offsets. The segment lengths are the
row lengths 2, 0 and 3, and the empty row gets the init value:

```cpp
oneapi::dpl::reduce_by_segment(policy, values, values + 5, sums, 3, row_offsets, 0);
// sums = [1 + 2, 0, 3 + 4 + 5] = [3, 0, 12]
```

A sparse matrix-vector product `y = A * x` reduces the products `values[k] * x[columns[k]]` over the same segments,
and in a graph stored in this form a row is the neighborhood of a vertex. A benchmark needs only the row offsets: they
define the segments, while the values can be generated. The data collections store the matrices as lists of entries
(the Matrix Market coordinate format [[2]](#ref-2)); the conversion described below builds the row offsets from them.

The benchmarks should represent what applications run. A use counts as important when a source documents it: an
application, a library or a benchmark that calls a segmented reduction, or the same computation, on data of a known
kind, so that both the shape of its segments and its sizes can be taken from the source. The [usage
study](usage_pattern_study.md) and the sources of the [regions](#describing-the-points-with-the-generator) give such
uses in machine learning, high-energy physics, molecular simulation, numerical solvers and graph analytics. One or two
uses of each kind of data make up the core set, on which the performance is judged:

<a id="table-6"></a>**Table 6. The documented uses of the core set.** One row per domain: the use, its family of
lengths, what a segment is, the sizes given by the source, and the sources.

| Domain | Use | Family of lengths | A segment is | Sizes of the source | Sources |
|---|---|---|---|---|---|
| Array libraries, linear programming | batched sums over a short last axis; columns of network-flow linear programs | fixed length | 1 or 2 elements | `2^24` elements of length 1; `2^20` and 2,000,000 of length 2 | [[48]](#ref-48), [[51]](#ref-51), [[52]](#ref-52) |
| Recommender systems | embedding bags of the MLPerf recommendation benchmark | fixed length | the lookups of one feature, constant lengths 1 to 100 | one batch of 65,536: 14,024,704 elements | [[49]](#ref-49), [[50]](#ref-50) |
| PDE solvers | a 7-point 3D stencil | fixed length | a row of 7 elements | about `10^6` rows | [[9]](#ref-9) |
| Language models | argmax over the vocabulary | fixed length | a row of the output, 32,000 or 128,256 elements | 64 rows | [[64]](#ref-64) |
| Molecular dynamics | neighbour lists | narrow | the atoms within the cutoff of an atom: mean 752, cv 0.03 | `2^24` elements | [[53]](#ref-53) |
| High-energy physics | particle-flow candidates, muons and electrons per collision event | narrow; many empty | the objects of an event: mean 1606, cv 0.18; mean 1.27; mean 0.21, none in 83 % of the events | about 42,000 events; `2^18` elements | [[54]](#ref-54), [[55]](#ref-55) |
| Graph learning | degrees of a protein interaction graph; one pooling call over molecules; one sampled batch | lognormal; small inputs | the neighbours of a vertex (mean 28.3, at most 721); the atoms of a molecule; the sampled neighbours of a seed | `2^20`; 816; 6,574 | [[56]](#ref-56), [[61]](#ref-61), [[18]](#ref-18) |
| Circuit simulation | rows of circuit matrices | heavy tail | a row, a heavy tail up to `10^5` times the average | `2^24` | [[59]](#ref-59), [[60]](#ref-60) |
| Mixture of experts | tokens per expert | few giant | the tokens routed to an expert, one expert about 11 times the mean | 524,288 and `2^20` tokens for 64 experts; `2^26` and 503,316,480 for 256 | [[23]](#ref-23), [[25]](#ref-25) |
| Graph analytics | connected components | few giant | the vertices of a component, one holding 97.73 % | 875,713 vertices | [[58]](#ref-58) |

The sixteen reference inputs of the review, fifteen real matrices and graphs and the generated `dense2`, are the other
kind of important data: finite element models, fluid dynamics, lattice quantum chromodynamics, a protein, an epidemic
model, economics, a linear program, a circuit, and web and social graphs. They are not tied to one application, but they
show the irregular shapes of real data and are the reference for the generated layouts; their domains are listed in
[Table 1](#table-1) and [Table 2](#table-2).

## Segment lengths of the important data

This section describes the segment lengths of the important data: first their shapes over all the uses, then the
statistics of the sixteen real inputs, which set the ranges of the generated layouts and the targets of the twins.

### Families of segment lengths

Two kinds of data were analysed: the sixteen real inputs described in [Statistics of the real data
sets](#statistics-of-the-real-data-sets), and the documented uses of segmented reductions in applications, from the
[usage study](usage_pattern_study.md) and the sources of [the regions](#describing-the-points-with-the-generator). Their
segment lengths fall into a few families:

<a id="table-7"></a>**Table 7. Families of segment lengths.** One row per family: the domains and examples where it
occurs and the reference inputs that have it.

| Family | Domains and examples | Reference inputs |
|---|---|---|
| Fixed length | batched sums of 1 or 2 elements (array libraries, network-flow LP), embedding bags of recommender models, stencils of PDE solvers, argmax over the vocabulary of a language model | `dense2`, `conf5_4-8x8-05`, `mc2depi` |
| Narrow | neighbour lists of molecular dynamics, particle-flow candidates per collision event | `pwtk`, `shipsec1`, `cant`, `consph`, `pdb1HYS` (cv 0.09 to 0.27) |
| Moderate or lognormal spread | degrees of a protein interaction graph of graph learning (median 15, average 28.3, maximum 721) | `rma10`, `cop20k_A`, `mac_econ_fwd500` (cv 0.55 to 0.72) |
| Heavy tail with hubs, maximum 60 to 1,500 times the average | web and social graphs, rows of circuit matrices | `scircuit`, `web-Google`, `soc-LiveJournal1`, `webbase-1M` |
| Many empty segments | objects per collision event (no electron in 83 % of the events), graphs | `web-Google`, `soc-LiveJournal1` (scattered), `cop20k_A` (one run) |
| A few long or giant segments | tokens per expert of a mixture of experts, the giant connected component of a graph | `rail4284` |
| Small inputs, one call of a few thousand elements | pooling of the molecules of a graph neural network, one sampled batch of it | none |

Each family loads another part of the cost of a call: short and empty segments the work per segment, heavy tails and
giant segments the balance of the work, long fixed segments the reading of the data, small inputs the fixed cost of the
call. Hence every family gets points of its own. The collections and the usage study show which families occur, but not
how often, so the families are covered evenly and are not weighted. The average length follows the input size only
loosely (the rank correlation is 0.45 over the reference inputs), so the two are swept separately.

### Statistics of the real data sets

To choose the parameters of the generated layouts and to fit the twins, this section describes the segment lengths of
the sixteen reference inputs: the matrices and the two SNAP graphs above. All values are computed from the row lengths
that the benchmarks read. Table 8 gives the distribution of the lengths over the segments, Table 9 the share of the
elements by segment length, and the observations after them set the ranges of the generated layouts.

The columns of Table 8:

- The percentiles [[43]](#ref-43) are over the segments.
- cv is the coefficient of variation [[44]](#ref-44) of the length: the standard deviation divided by the average.
- Gini is the Gini coefficient [[40]](#ref-40) of the lengths: 0 when all segments have the same length, close to 1
  when a few segments hold most of the elements.
- "Length 1" is the share of the segments of one element.
- "Longest empty run" is the largest number of consecutive empty segments.

<a id="table-8"></a>**Table 8. Distribution of the segment lengths of the reference inputs.** One row per input, sorted
by cv; the columns are explained above.

| Input | Elements | Segments | Length: avg | p10 / p50 / p90 / p99 | max | cv | Gini | Length 1 | Empty segments | Longest empty run |
|---|---|---|---|---|---|---|---|---|---|---|
| dense2 | 4,000,000 | 2,000 | 2,000 | 2,000 / 2,000 / 2,000 / 2,000 | 2,000 | 0.00 | 0.00 | 0 | 0 | 0 |
| conf5_4-8x8-05 | 1,916,928 | 49,152 | 39.0 | 39 / 39 / 39 / 39 | 39 | 0.00 | 0.00 | 0 | 0 | 0 |
| mc2depi | 2,100,225 | 525,825 | 4.0 | 4 / 4 / 4 / 4 | 4 | 0.02 | 0.00 | 0 | 0 | 0 |
| pwtk | 11,634,424 | 217,918 | 53.4 | 54 / 54 / 54 / 66 | 180 | 0.09 | 0.02 | 0 | 0 | 0 |
| shipsec1 | 7,813,404 | 140,874 | 55.5 | 36 / 54 / 72 / 90 | 102 | 0.20 | 0.09 | 0 | 0 | 0 |
| cant | 4,007,383 | 62,451 | 64.2 | 49 / 74 / 76 / 76 | 78 | 0.22 | 0.11 | 0.4 % | 0 | 0 |
| consph | 6,010,480 | 83,334 | 72.1 | 45 / 81 / 81 / 81 | 81 | 0.26 | 0.10 | 4.4 % | 0 | 0 |
| pdb1HYS | 4,344,765 | 36,417 | 119 | 75 / 123 / 156 / 177 | 204 | 0.27 | 0.15 | 0 | 0 | 0 |
| rma10 | 2,374,001 | 46,835 | 50.7 | 22 / 46 / 100 / 115 | 145 | 0.55 | 0.30 | 0 | 0 | 0 |
| cop20k_A | 2,624,331 | 121,192 | 21.7 | 0 / 23 / 45 / 55 | 81 | 0.64 | 0.33 | 0 | 21,349 (17.6 %) | 21,349 |
| mac_econ_fwd500 | 1,273,389 | 206,500 | 6.2 | 3 / 5 / 10 / 24 | 44 | 0.72 | 0.33 | <0.1 % | 0 | 0 |
| scircuit | 958,936 | 170,998 | 5.6 | 3 / 5 / 8 / 22 | 353 | 0.78 | 0.25 | <0.1 % | 0 | 0 |
| web-Google | 5,105,039 | 916,428 | 5.6 | 0 / 3 / 14 / 23 | 456 | 1.18 | 0.57 | 14.0 % | 176,974 (19.3 %) | 9 |
| rail4284 | 11,284,032 | 4,284 | 2,634 | 88 / 1,159 / 6,987 / 19,700 | 56,182 | 1.60 | 0.65 | 0 | 0 | 0 |
| soc-LiveJournal1 | 68,993,773 | 4,847,571 | 14.2 | 0 / 4 / 36 / 142 | 20,293 | 2.54 | 0.72 | 18.9 % | 539,119 (11.1 %) | 84 |
| webbase-1M | 3,105,536 | 1,000,005 | 3.1 | 2 / 2 / 3 / 17 | 4,700 | 8.16 | 0.35 | 0.6 % | 0 | 0 |

The time of a segmented reduction depends on both its elements and its segments [[15]](#ref-15), [[29]](#ref-29). Every
element is read and combined, and every segment adds work of its own: at least reading its bounds and writing its
result, and often more, depending on how the implementation handles segments of different lengths. On top of that, every
call has a fixed cost. How much each part weighs differs between implementations and inputs, so the statistics describe
both the segments and the elements: the first table describes the segments, and the next one shows how the elements are
spread over the segments of different lengths, as the share of the elements, in percent, that lie in the segments of
each length range.

<a id="table-9"></a>**Table 9. Share of the elements by segment length, in percent.** One row per input, in the order of
Table 8; a column is a range of segment lengths, and a cell is the share of the elements of the input that lie in
segments of that range; an empty cell is zero, and <1 is below one percent.

| Input | 1-3 | 4-15 | 16-63 | 64-255 | 256-1K | 1K-4K | 4K-16K | 16K-64K |
|---|---|---|---|---|---|---|---|---|
| dense2 |  |  |  |  |  | 100 |  |  |
| conf5_4-8x8-05 |  |  | 100 |  |  |  |  |  |
| mc2depi | <1 | 100 |  |  |  |  |  |  |
| pwtk | <1 | <1 | 98 | 2 |  |  |  |  |
| shipsec1 |  |  | 75 | 25 |  |  |  |  |
| cant | <1 |  | 30 | 70 |  |  |  |  |
| consph | <1 |  | 9 | 91 |  |  |  |  |
| pdb1HYS |  |  | 3 | 97 |  |  |  |  |
| rma10 |  | <1 | 53 | 47 |  |  |  |  |
| cop20k_A |  | 2 | 96 | 1 |  |  |  |  |
| mac_econ_fwd500 | 13 | 69 | 17 |  |  |  |  |  |
| scircuit | 5 | 85 | 9 | 1 | <1 |  |  |  |
| web-Google | 10 | 61 | 28 | 1 | <1 |  |  |  |
| rail4284 | <1 | <1 | <1 | 1 | 6 | 28 | 49 | 16 |
| soc-LiveJournal1 | 4 | 17 | 41 | 30 | 8 | <1 | <1 | <1 |
| webbase-1M | 61 | 13 | 8 | 9 | 3 | 5 | <1 |  |

**Figure 1. Shares of the segments and of the elements by segment length.** One panel per reference input, in the order
of Table 8: the bars are the shares of the segments in the ranges of lengths of Table 9, and the line is the share of
the elements (Table 9); the leftmost range holds the empty segments. Opened on its own in a browser ([the figure
file](figures/segment_lengths_hist.svg)), the figure shows the values of the bar or the point under the mouse.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/segment_lengths_hist_dark.svg">
  <img alt="Sixteen small charts, one per reference input: the shares of the segments and of the elements by segment length" src="figures/segment_lengths_hist.svg">
</picture>

Where the bars and the line peak in the same range, the elements are spread over the lengths like the segments, as for
the fixed and narrow lengths of the first two rows of panels. Where the line lies to the right of the bars, a few long
segments hold a large share of the elements, which dominate the work of reading the data: in `webbase-1M`, 91.6 % of the
segments are 1 to 3 elements long but hold only 61.5 % of the elements, while the segments of 1K to 4K elements, too few
to show as bars, hold 5.2 %; in `soc-LiveJournal1` most segments are shorter than 16, but most elements lie in segments
of 16 to 255; in `rail4284` the segments peak at 1K to 4K and the elements at 4K to 16K. The leftmost bar is the share
of the empty segments (17.6 % in `cop20k_A`, 11 to 19 % in the graphs): they hold no elements, but each still costs the
work of a segment.

**Figure 2. The lengths of the non-empty segments, as the share of the segments with a length of at least x.** One panel
per reference input, in the same order, on logarithmic axes: the blue curve is the input, the grey curves are the other
inputs for comparison. Opened on its own in a browser ([the figure file](figures/segment_lengths_ccdf.svg)), the figure
shows the share at the point of the curve under the mouse.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/segment_lengths_ccdf_dark.svg">
  <img alt="Sixteen small charts, one per reference input: the share of the non-empty segments with a length of at least x, on logarithmic axes" src="figures/segment_lengths_ccdf.svg">
</picture>

Every curve starts at 1, since every non-empty segment has a length of at least 1, and ends at the longest segment of
the input. A vertical drop means that all segments have about one length: 2,000 in `dense2`, 39 in `conf5_4-8x8-05`, 4
in `mc2depi`. A steep fall after a plateau means narrow lengths, as in the finite element matrices. A long straight
decline on these logarithmic axes is a power-law tail, as in `scircuit`, `web-Google` and `soc-LiveJournal1`; its slope
is `-(α - 1)`, where `α` is the exponent of the power-law fit in the observations below. The height of a curve at a
length is the share of the segments at least that long: in `soc-LiveJournal1`, 1.1 % of the non-empty segments have 142
elements or more, and the longest has 20,293. `rail4284` lies far to the right: all its segments are long, and
`webbase-1M` falls sharply at the shortest lengths but keeps a thin tail up to 4,700.

Observations:

- **Averages and sizes.** The averages range from 3 to about 2,600, five of them below 10, and the input sizes from
  about 1 to 69 million elements; the rank correlation [[45]](#ref-45) between the two is moderate (0.45), so the length
  and the size are swept separately.
- **Spread and empty segments.** Half of the inputs are much narrower than the uniform distribution `[1, 2 * avg]`,
  whose cv is about 0.58: eight have a cv of at most 0.27, three practically a single length. Thirteen inputs have no
  empty segments; the graphs have 11 to 19 % of them, scattered, and `cop20k_A` has 17.6 % in one run.
- **Heavy tails.** Four inputs (`scircuit`, `web-Google`, `soc-LiveJournal1`, `webbase-1M`) have a maximum of 60 to
  1,500 times the average; a maximum likelihood fit of a power law [[8]](#ref-8) to the lengths of at least 10 gives
  exponents from about 2 to 3.4, a rough estimate. The Gini coefficient tells how much of the elements the long segments
  hold: `webbase-1M` has an extreme maximum but a moderate Gini (0.35), `soc-LiveJournal1` a high one (0.72).
- **What the statistics set.** They set the ranges of the generated layouts and the targets of the twins, but not
  weights by frequency of use, which the collections do not give. Inputs generated from fitted distributions reproduce
  the times on the real data only with large deviations [[35]](#ref-35), [[42]](#ref-42), so the twins also keep the
  placement of the lengths and the correlation of neighbouring lengths.

## Proposal: benchmark data

### Criteria and options

A benchmark of the algorithm needs segment layouts of the shapes and the sizes above. Four ways to provide them were
considered (Table 10).

The options are judged by five criteria: the data represent documented uses; a layout is reproducible on every machine;
any size can be measured; no data have to be delivered to the benchmark machines; and oneDPL and CUB can be given
identical inputs.

<a id="table-10"></a>**Table 10. Options for the benchmark data.** One row per option: its strengths and weaknesses
against the criteria above, and the verdict.

| Option | Strengths | Weaknesses | Verdict |
|---|---|---|---|
| Synthetic regimes: lengths drawn from a few distributions, as in ModernGPU and CUB | cheap, any size, easy to reason about | miss the irregular shapes of real data; inputs drawn from fitted distributions reproduce the times of the real ones only with large deviations from the times on the real data [[35]](#ref-35), [[42]](#ref-42) | not run, except the average-length sweep as the reference curve |
| Real files: the row offsets of matrices and graphs from public collections | real shapes, the common practice of the SpMV literature | one size per file, hundreds of MB to download and convert, few kinds of applications | not run in CI; used to fit and check the twins and on demand |
| Recorded workloads of applications, as planned for the CUB benchmarks | the exact data of the users | not public | not available |
| A generator of segment layouts, each described by one line of text | any shape and size, reproducible from a seed, no data files, the same segments for oneDPL and CUB | imitates real data only up to its parameters | chosen |

The proposal chooses the generator as the only source of the data the benchmarks run ([Generated segment
layouts](#generated-segment-layouts)): its regions describe the documented uses above, the twins of the reference inputs
and, as the reference of the industry, the average-length sweep below. Synthetic shapes without a documented use are not
run. The real files are not run in continuous integration either: they serve to fit and check the twins and for runs on
demand; their format, preparation and delivery are described in the [appendix](#appendix-c-the-real-data-files).

#### Synthetic regimes

The benchmarks used so far, and those of the other libraries, draw the lengths from a few distributions: uniform in one
or two ranges (1..1024, 1..16, 2K..128K, 64K..256K and a mixture of 95 % short and 5 % very long segments), fixed or
bounded-uniform lengths, or a power law. These are synthetic shapes without a documented use, and the proposal does not
run them. One of them stays: the average-length sweep of ModernGPU [[30]](#ref-30), lengths uniform in `[1, 2 * avg -
1]`, so that the average is exactly `avg`, for `avg = 2, 5, 10, 20, 50, ..., 500K` at `2^24` elements. It is the common
reference curve of the industry, its averages span those of the reference inputs (3 to about 2,600) and beyond, and the
generator expresses it by the regions `sweep_avg_2` to `sweep_avg_500000` (role `reference`).

### Generated segment layouts

The real files fix a few dozen layouts. The benchmarks also need layouts of any size and of the shapes that real
workloads have, so they generate the segment lengths from short text descriptions. This section explains why the
generator is chosen, how it works, how the benchmark points are chosen and how they are written down. The real files
stay the reference wherever they exist.

#### Why generate instead of shipping files

- **Reproducible from a seed.** A layout is defined by one line of text, which includes its seed. The same line gives
  the same segments on every machine, so a result can be repeated and two results can be compared.
- **Any size.** The same description works for `2^16` and for `2^28` elements. A data file has one size.
- **No data delivery.** Nothing has to be downloaded, converted or stored. The generator is a header of the benchmark
  sources plus a small tool.
- **The same segments for oneDPL and CUB.** The CUB counterpart of the benchmark includes the same generator, so both
  libraries are given identical segments.
- **Real files remain the reference.** A generated layout only imitates a real one. For the 16 real matrices and graphs
  the generator also produces fitted copies (twins, see below) for runs without the files.

#### The generator and its parameters

The generator makes every layout from a region of one line: the input size `n`, the number of segments `m` or the
average length, the bounds of the lengths, a shape (fixed, uniform, a discrete histogram, a histogram by powers of two,
lognormal or a truncated power law, optionally with the longest segments holding a given share), the share of empty
segments, the placement along the index (shuffled, sorted, grouped by length, in runs, one run, a linear trend or
correlated neighbours) and a seed. A region expands into points over a grid of `n` and `m` and a Latin hypercube over
its other ranges (see [From regions to points](#from-regions-to-points)), with the same samples at every `n`. The
generator draws integers and does its few steps with real numbers in a fixed order with `+`, `-`, `*`, `/`, the square
root and its own logarithm and exponential (see [Reproducibility](#reproducibility)), so a point gives the same segments
with every compiler and device that these checks cover (the CUDA build is not checked yet). No data files are needed.

The keys, the shapes and placements, the expansion into points and the reproducibility are described in [Appendix
A](#appendix-a-the-generator).

#### Choice of the important points

- **Core points decide.** The decision on a change of the implementation rests on the core points: the bounds on the
  geometric means over the set and over each family and the count of points slower than CUB in [How results are
  judged](#how-results-are-judged) are computed on them, while the other documented points enter only through the bound
  on any single point. A core point is a documented use at the sizes of its source, e.g. a vocabulary of 32,000 or
  128,256 entries for a batch of 64, a batch of about 42,000 collision events, a stencil of about `10^6` rows, or
  524,288 tokens routed to 64 experts, because those are the sizes the application runs. The core set holds one or two
  uses per family of lengths of the [table of families](#families-of-segment-lengths), so that no family outweighs the
  others; the 16 twins are judged separately, as the reference inputs at their own sizes.
- **Other documented uses give context.** They add more sizes and variants of the same kinds of data; a result on them
  explains a result on the core set but does not decide on its own.
- **Sizes.** Sweeps over `n` from `2^16` to `2^26` by factors of 4 cover the three parts of the [time of a
  call](#what-the-time-of-a-call-consists-of): for small inputs a call costs mostly its fixed part, while the input fits
  into the last-level cache warm runs read it from there, and beyond the cache the reading from memory dominates. The
  core points add the exact sizes of their sources, from 816 elements to about `5 × 10^8`.
- **No synthetic shapes.** Shapes without a documented use are not run: tuning to shapes that no application has would
  add special cases to the implementation without a benefit to its users. The only synthetic layouts are those of the
  average-length sweep, kept as the reference of the industry.

##### Roles and the core set

Every region is preceded by a comment with what it stands for, its source and its role. The role says how a result is
used.

<a id="table-11"></a>**Table 11. Roles of the regions.** One row per role: what a region of the role stands for and how
its results are used in a decision.

| Role | Meaning | Use in a decision |
|---|---|---|
| `core` | A documented use, chosen to judge the performance: one or two per kind of data, at the sizes of its source. | Decides. |
| `use` | Another documented use. | Context. |
| `twin` | A fitted copy of one of the 16 real inputs. | Stands for its file. |
| `reference` | The average-length sweep of the ModernGPU benchmarks. | Places the results next to those of other libraries. |

The file has 95 regions and 189 points: 17 `core`, 45 `use`, 16 `twin` and 17 `reference` regions. Decisions about
performance are made on the core set and the twins; the other documented uses give context, and the sweep places the
results next to those of other libraries. The core set covers each kind of data of [Table 6](#table-6) once or twice.

The core file `scripts/segment_regions_core.txt` holds the core set, the twins and two documented uses: 35 regions and
39 points, i.e. the 21 core points at the sizes of their sources, the 16 twins and two documented uses at exact sizes
(`fixed_table`, `fixed_2^22_m96`). Its lines are those of the full file with only `n` (and the values of `alpha` of
`powerlaw_cap1e5`) narrowed, so every point is the same as in the full file. The runner takes a regions file by `-g`:

```
./run_compiled_benchmarks.sh -d <onedpl bin dir> -c <cuda bin dir> -a <device> -g segment_regions_core.txt
```

A name without a directory is looked up next to the script; the default is `segment_regions.txt`. A single point can be
run with the environment variable `ONEDPLBENCH_SEGMENTS_SPEC`, which takes a point as printed by `seggen --points`.

##### Twins of the reference inputs

For each of the 16 real matrices and graphs the file has a twin: a region with the size (`n`, `m`) of the original and a
fitted shape, used in the runs instead of the files. A twin is fitted to:

- the histogram of the row lengths by powers of two (`shape=log2hist:...`);
- the share of empty rows (`empty=`);
- the placement of the empty or long rows (`place=run`, `runs` or `linear` with `class=`);
- the correlation of the lengths of neighbouring rows (`place=smooth`, `corr=`).

Table 12 shows how close each twin is to its original: the total variation distance [[47]](#ref-47) between the
histograms of the segments and of the elements by powers of two, and the empty segments and the correlation of
neighbouring lengths (the correlation coefficient of each length with the next one) of the original and the twin.

<a id="table-12"></a>**Table 12. How close the twins are to their originals.** One row per reference input: the
placement rule of its twin; the total variation distance between the histograms of the segments and of the elements by
powers of two; and, as original / twin, the share of empty segments, the longest run of empty segments and the
correlation of neighbouring lengths.

| Input | Placement of the twin | TV, segments | TV, elements | Empty, % | Longest empty run | Neighbour correlation |
|---|---|---|---|---|---|---|
| `cant` | correlated neighbours | 0.000 | 0.012 | 0 | 0 | 0.89 / 0.86 |
| `conf5_4-8x8-05` | shuffled | 0.000 | 0.000 | 0 | 0 | one length |
| `consph` | correlated neighbours | 0.001 | 0.011 | 0 | 0 | 0.72 / 0.57 |
| `cop20k_A` | correlated neighbours, one run of empty segments | 0.001 | 0.013 | 17.6 / 17.6 | 21,349 / 21,349 | 0.93 / 0.93 |
| `dense2` | shuffled | 0.000 | 0.000 | 0 | 0 | one length |
| `mac_econ_fwd500` | shuffled | 0.001 | 0.074 | 0 | 0 | 0.04 / 0.00 |
| `mc2depi` | shuffled | 0.000 | 0.000 | 0 | 0 | 0.16 / 0.00 |
| `pdb1HYS` | correlated neighbours | 0.001 | 0.052 | 0 | 0 | 0.92 / 0.91 |
| `pwtk` | correlated neighbours | 0.000 | 0.007 | 0 | 0 | 0.92 / 0.86 |
| `rail4284` | correlated neighbours, a linear trend of the long segments | 0.013 | 0.026 | 0 | 0 | 0.55 / 0.20 |
| `rma10` | correlated neighbours | 0.003 | 0.019 | 0 | 0 | 0.85 / 0.83 |
| `scircuit` | shuffled | 0.001 | 0.034 | 0 | 0 | 0.23 / 0.00 |
| `shipsec1` | correlated neighbours | 0.000 | 0.032 | 0 | 0 | 0.88 / 0.85 |
| `soc-LiveJournal1` | correlated neighbours, empty segments in runs | 0.001 | 0.044 | 11.1 / 11.1 | 84 / 11 | 0.39 / 0.26 |
| `web-Google` | empty segments in runs | 0.001 | 0.051 | 19.3 / 19.3 | 9 / 10 | 0.04 / 0.01 |
| `webbase-1M` | correlated neighbours, long segments in runs | 0.001 | 0.019 | 0 | 0 | 0.50 / 0.29 |

The histograms of the segments differ by at most 0.013, i.e. at most 1.3 % of the segments fall into another bucket;
those of the elements differ more, up to 0.074, because a twin reproduces a length only up to its bucket. A twin does
not reproduce a block structure of the original (rows that repeat in blocks or related rows that lie together). The four
sets with such a structure, `rail4284`, `rma10`, `soc-LiveJournal1` and `webbase-1M`, are also the ones where, in checks
on the real files, the twins differ most from the originals in time. A twin therefore stands for its file in a coarse
check; the real files stay the reference.

#### Describing the points with the generator

Every point of the benchmarks is written down as a region of the file `scripts/segment_regions.txt`, preceded by a
comment with what it stands for, its source and its role (see [A region](#a-region) for the syntax). Table 13 sums up
the groups of regions, and Table 14 says how each family of lengths is generated; the core regions, with the reason and
the sources of each, are in [Appendix B](#appendix-b-the-core-regions), and the last subsection shows how to add a
region.

<a id="table-13"></a>**Table 13. Groups of regions.** One row per group of the regions file: the number of its regions
and their roles.

| Group | Regions | Roles |
|---|---|---|
| The average-length sweep | 17 | `reference` |
| Twins of the 16 reference inputs | 16 | `twin` |
| Fixed lengths | 5 | `core`, `use` |
| Narrow lengths | 2 | `core` |
| Short segments with many empty ones | 5 | `use`, `core` |
| Lognormal-like lengths | 2 | `core`, `use` |
| Heavy tails with hubs | 7 | `use`, `core` |
| Few giant segments | 3 | `core` |
| Orderings of the lengths along the index | 2 | `use`, `core` |
| Small inputs, where a call costs mostly its fixed part | 2 | `core` |
| More fixed lengths | 2 | `use` |
| Large fixed lengths of HPC reductions | 2 | `use` |
| Directed graphs with many empty in-degrees | 1 | `use` |
| Runs of equal keys, mostly single elements | 2 | `use` |
| Known lengths of real uses | 15 | `use`, `core` |
| Argmax over the vocabulary of a model | 7 | `use`, `core` |
| Fixed sizes of two scientific codes | 5 | `use` |

<a id="table-14"></a>**Table 14. How each family of lengths is generated.** One row per family of Table 7: the shape and
the keys of the regions that produce it.

| Family | Generated as |
|---|---|
| Fixed length | a fixed `len`; embedding bags as a discrete histogram of lengths 1 to 100 with equal lengths grouped together |
| Narrow | uniform in narrow bounds or lognormal with a small sigma |
| Moderate or lognormal spread | lognormal |
| Heavy tail with hubs, maximum 60 to 1,500 times the average | truncated power law, exponents 2.1 to 3.2 (core: 2.1 and 2.65) |
| Many empty segments | a discrete histogram with a share of empty segments |
| A few long or giant segments | lognormal or power law with the top segments holding a given share |
| Small inputs, one call of a few thousand elements | lognormal or uniform at the size of the source |

##### How to add a region

1. Decide what the region stands for, its source and its role. A new `core` region needs a documented use, at the sizes
   of that use.
2. Write the line `name: key=value ...` into `scripts/segment_regions.txt`, preceded by a comment with these three
   things, and give it a `seed`.
3. Run `seggen --expand scripts/segment_regions.txt` and read the points and the dropped ones with their reasons.
4. Run the benchmark on one point and check that the segments are as intended.
5. For a `core` region, copy its line into `segment_regions_core.txt`, narrowing only `n` (or the values of a list), so
   that every point stays the same.
6. A new shape or placement rule goes into the generator together with a new reference layout for `seggen --check`.

## Proposal: measurement and reporting

### Measurement protocol

- **Timer.** Every call is timed on the host and waits for its completion, so its time includes the fixed cost of the
  call.
- **Repetitions.** After warm-up calls, the calls are repeated up to a maximum count or a target time, and the median is
  reported.
- **Cache state.** Warm by default: an input that fits into the cache stays there between the calls, as in an
  application that calls the algorithm repeatedly on the same data. A cold variant flushes the last-level cache before
  every call; it is measured only for the points whose input fits into the cache, because larger inputs are read from
  memory in both states. The harness can also generate the input anew before every call; that state is not used here.
- **Included and excluded.** As described in [What the time of a call consists
  of](#what-the-time-of-a-call-consists-of): the compilation of the kernels and the transfers between the host and the
  device are excluded; the preparation on the host, the allocations, the launches and the reads back to the host are
  included.
- **Why.** Other harnesses hide the fixed cost by batches of calls or measure only cold caches; single synchronous calls
  keep the fixed cost, which dominates small inputs, and the warm state matches repeated calls.

### What the time of a call consists of

The time of a call consists of a fixed part (the preparation on the host, the allocation of temporary memory, the kernel
launches, the reads back to the host and the wait for the completion), the reading of the data, from the last-level
cache or from memory, and the computations, which overlap with the reading. The benchmarks measure all of these. They
exclude the compilation of the kernels, by warm-up runs, because it is paid once per application and depends on the
compiler and on the caching of the compiled kernels rather than on the algorithm; and they exclude the transfers between
the host and the device, by keeping the input in the memory of the device, because they depend on where the application
keeps its data and any implementation would pay the same for them.

### Normalization of the times across devices

oneDPL and CUB run on different GPUs, so their raw times compare both the code and the GPU. Decisions use the raw times
([How results are judged](#how-results-are-judged)); next to them the report shows two numbers that separate the speed
of the memory of a GPU from the work of the code:

```
T_norm = T - R(B) + R_ref(B)        E = R(B) / T
```

- `T` is the measured time of our call.
- `B` is the number of bytes the call reads and writes, as in the effective bandwidth of [Metrics and
  reporting](#metrics-and-reporting).
- `R(B)` is the time of an ideal call on our GPU that only reads `B` bytes: one kernel that does nothing but read,
  measured in the same run.
- `R_ref(B)` is the same on the other GPU.

The normalized time `T_norm` replaces what even an ideal call needs on our GPU by what it needs on the other GPU, so
what is left is the extra work of our code: more kernels, waits, computations. The efficiency `E` needs no reference
device: 1 means that the call is as fast as reading its bytes once, 0.5 that it takes twice as long. Both are estimates:
the ideal read includes the caches of each GPU, and on a GPU reading and computing overlap.

### Metrics and reporting

For every point and device the benchmark reports the median time, the effective bandwidth `(n * sizeof(value) + (m + 1)
* sizeof(offset) + m * sizeof(result)) / time`, and the ratio to the key-based `reduce_by_segment` on the same segments.
Comparisons with other libraries on other hardware, such as CUB, are described in [Normalization of the times across
devices](#normalization-of-the-times-across-devices). A report shows, per device, the average length sweep as a line
chart, and the twins of the reference inputs as charts of the ratio and of the bandwidth, sorted by the average row
length, with the tables of all values.

The key-based `reduce_by_segment` cannot express empty segments, so on inputs with empty rows it produces fewer results
and is excluded from the comparison there.

### How results are judged

Results are judged on the core set against the previous version of oneDPL on the same device at three levels, a point, a
family and the set; the comparison with CUB by raw times, the twins and the other uses follow:

- **A point.** A change is measured in several rounds, in an alternating order. The estimate of a point is the median of
  its ratios new / old over the rounds. A point is significantly slower when the ratio exceeds `1 + δ` in all rounds, or
  the lower quartile of its ratios over the rounds does, with `δ = max(3 %, 3σ)`, where `σ` is the noise of the run
  measured on control points whose code did not change.
- **A family.** The geometric mean over the core points of each family of lengths must not exceed 1.02, so that a loss
  in one family is not hidden by gains in others.
- **The set.** The geometric mean over the core set must not exceed 1.00, and no documented point (core, twin or other
  use) may be more than 10 % slower than in the previous version; such a point is re-run 2 to 3 times, and the median of
  the runs decides. The report lists the worst point, the 90th percentile of the ratios and the number of significantly
  slower points.
- **CUB.** The number of core points slower than CUB, by raw times, must not grow; points where oneDPL is 2 times slower
  or more are critical and are addressed first.
- **Twins and other uses.** The twins are judged separately, as a coarse check of the reference inputs; a doubtful
  result is checked on the real file on demand. The other documented uses give context.
- The key-based `reduce_by_segment` is not compared on inputs with empty segments, which it cannot express.
- **Why these bounds.** 3 % is about the noise of a point between runs on a quiet device, and `3σ` widens it on a
  noisier one; the bounds on the means, 1.02 for a family and 1.00 for the set, are tighter than for one point because a
  mean of several points is less noisy; 10 % for one point is well above the noise, so a confirmed loss of that size is
  real; and a gap of 2 times to CUB is too large for tuning and points to a structural problem.

## What is added and what runs where

### What is added

The benchmark suite gets, next to its existing benchmarks:

- the generator of segment layouts, a header shared by the oneDPL and the CUB benchmarks, and the tool `seggen` that
  lists the points and checks the reproducibility;
- the regions files `scripts/segment_regions.txt` (all 189 points) and `scripts/segment_regions_core.txt` (the core set,
  39 points), selected by the option `-g` of the runner;
- the benchmark `reduce_by_segment_offsets` and its CUB counterpart on the generated layouts;
- the report of the results described in [Metrics and reporting](#metrics-and-reporting).

### Time budget and the plan of the measurements

The full run of the benchmark suite measures N algorithms, currently 93. The measurements of one algorithm are planned
to fit into 1/N of the measurement time of the full run, i.e. about the time of an average algorithm, the warm and the
cold passes together. In this configuration the cost of a point is mostly fixed: the generation of the layout, the
transfers, the verification and, in the cold state, the flush of the cache before every call cost more than the timed
calls themselves, so the number of points, not their size, sets the time. Hence:

- **The full run** (weekly) measures the core file without its two largest points, `moe_256` at 503,316,480 and
  `fixed_2^22_m96` at 402,653,184 elements, whose preparation costs most, in the warm state, and in the cold state only
  its 21 points whose input fits into the cache (`n <= 2^22`, 16 MB of 4-byte values, a conservative bound for the
  devices of the run): 37 warm and 21 cold measurements, expected to fit the budget.
- **An A/B run** of a change of the algorithm runs only these benchmarks and does not use the budget of the suite: all
  189 points warm and the 95 points with `n <= 2^22` cold, for the old and the new version; the points that break the
  bounds of [How results are judged](#how-results-are-judged) are re-run 2 to 3 times.
- **Local checks** use the core file.
- The budget is checked by measuring the cost of every point in the configuration of the full run on every device of the
  run, and the selection is revised when the suite or the costs change.

### Implementation status

Implemented in the benchmark sources: the generator, a header shared by the oneDPL and the CUB benchmarks; the tool
`seggen` (`--expand`, `--points`, `--check`); the regions files `scripts/segment_regions.txt` and
`scripts/segment_regions_core.txt` with the runner option `-g`; and the file mode of the `reduce_by_segment` and
`reduce_by_segment_offsets` benchmarks with the conversion of the real data sets. Prototyped locally: the report of the
results. Not done yet: the check of the reproducibility in the CUDA build (see [Reproducibility](#reproducibility)), an
input of the CI workflow that passes the regions file, and the removal of the earlier synthetic regimes and of the file
mode from the CI runs.

## Open Questions

- Whether the real files are needed beyond fitting and checking the twins and runs on demand, and if so, where to host
  them, with the licensing review of the SuiteSparse and SNAP data.
- Whether the weekly full run should also measure the full file (189 points), beyond the budget of one algorithm.
- Whether to extend the reference inputs beyond the Williams / Bell–Garland matrices, e.g. to a sample of the whole
  SuiteSparse collection as in [[15]](#ref-15).
- Value types (`float`, `double`, integer types) and offset types (32-bit and 64-bit) to measure.
- Whether the same layouts should also drive the benchmarks of the host policies.
- Whether to take the values of the real inputs from the matrices instead of generating them: for a sum of
  floating-point values it does not change the performance, but for operations whose work depends on the values (e.g.
  the minimum with its position) it may.
- Whether to accept the parameters that the catalogue of regions marks as assumptions, e.g. the load imbalance of a
  mixture of experts.

## Appendix A: the generator

This appendix sums up the generator; the header `include/onedplbench/segment_generator.hpp` of the benchmark sources
holds the full rules.

### A region

A region is one line of the file `scripts/segment_regions.txt` of the benchmarks:

```
name: key=value key=value ...
```

`#` starts a comment up to the end of the line. Comments and blank lines are dropped before the regions are read, so
they never change the points. Every value may be one value or a range (see "From regions to points" below).

<a id="table-15"></a>**Table 15. The keys of a region.** One row per key: what it sets.

| Key | Meaning |
|---|---|
| `n` | Input size, the number of elements. |
| `m` or `avg` | The number of segments or the average length; one of them. With `shape=discrete` both may be left out, then the number of segments follows from `n` and the mean of the listed lengths. |
| `len=LO..HI` | Hard bounds of the lengths. One value, e.g. `len=2`, means that every length is that value. |
| `shape=` | The distribution of the lengths (next subsection). |
| `empty=` | The share of empty segments. |
| `top=`, `top_share=` | Exactly `top` segments of equal length hold the share `top_share` of all elements. |
| `place=` | Rules that set the order of the lengths along the index, applied in the given order. |
| `class=` | The segments that the `run`, `runs` and `linear` rules act on: `empty` (length 0, the default), `short` (1 to 511), `long` (512 or more) or a range `LO-HI`. |
| `type=` | The value type; only recorded. |
| `seed=` | The seed of the random numbers; required. |
| `k=` | The number of Latin hypercube samples (see below); 4 by default. |

### From regions to points

A region expands into points in two steps. The keys `n`, `m` / `avg` and every explicit list `{x,y}` form a grid, and
every combination is a point; the other keys written as ranges are covered by one Latin hypercube of `k` samples
[[1]](#ref-1), the same samples at every point of the grid, so that a curve over `n` keeps its shape. A range without an
explicit step doubles from point to point when a bound is written as `2^K`, else takes 8 evenly spaced points; points
that cannot be built, e.g. with fewer elements than the non-empty segments need, are dropped with the reason. A point is
named after its region, followed by `.key=value` for every key that varies, e.g. `narrow_md.n=2^24` or
`powerlaw_cap1e5.alpha=2.1`; the runner writes one CSV file per point without `n`, `<benchmark>_gen_<point>.csv` with
`=` written as `-`.

### Reproducibility

The same seed gives the same segments with every compiler and floating-point mode the benchmarks are built with, because
the oneDPL and the CUB benchmarks are built by different compilers. The random numbers come from xoshiro256**, seeded by
splitmix64 [[21]](#ref-21), [[46]](#ref-46); a bounded integer is drawn by Lemire's method [[20]](#ref-20); the few
steps with real numbers keep a fixed order of operations and use only operations that IEEE 754 rounds correctly, with
the generator's own logarithm and exponential. `seggen --check` compares the SHA-256 of a few reference layouts with
values built into the tool before every run, and the runner skips the generated layouts if they differ. An independent
Python implementation of the generator and builds with several compilers gave byte-identical layouts; the CUDA build is
not checked yet.

## Appendix B: the core regions

The regions file holds all 95 regions, each preceded by a comment with what it stands for, its source and its role. The
table lists the 17 core regions, on which the performance is judged; the sizes of their core points are given in the
reasons.

<a id="table-16"></a>**Table 16. The core regions.** One row per core region: its sizes in the regions file, why it is
there, including the sizes of its core points, and its sources.

| Region | Sizes | Why this region | Sources |
|---|---|---|---|
| `fixed_1` | `2^16`, `2^20`, `2^24` | Every segment has one element (16.8 million segments at `2^24`): batched sums of this shape are reported slow by CuPy users; 11 of the 26 embedding features of the MLPerf recommendation benchmark also have length 1. Core point at `2^24`. | [[48]](#ref-48), [[49]](#ref-49), [[50]](#ref-50) |
| `fixed_2` | `2^16`, `2^20`, 2,000,000, `2^24` | Two elements per segment, a million segments: a sum over the last axis was measured 35 times slower than a manual add; columns of network-flow linear programs also have exactly 2 entries. Core points at `2^20` and 2,000,000. | [[51]](#ref-51), [[52]](#ref-52) |
| `narrow_md` | `2^20 – 2^26` | Neighbour lists of molecular dynamics: every atom of the rhodopsin benchmark has about 752 neighbours within the cutoff, almost all lists of the same length (cv 0.03). Core point at `2^24`. | [[53]](#ref-53) |
| `narrow_pf` | `2^20 – 2^26` | Particle-flow candidates per collision event of CMS open data (mean 1606, cv 0.18), summed per event; `2^26` elements are a batch of about 42,000 events (the file holds 395,138). Core point at `2^26`. | [[54]](#ref-54), [[26]](#ref-26) |
| `hep_muons` | `2^16 – 2^22` | Muons per event: mean 1.27, 0.7 % empty; most segments have one element. Core point at `2^18`. | [[55]](#ref-55) |
| `hep_electrons` | `2^16 – 2^22` | Electrons per event: none in 83 % of the events, mean 0.21, so more segments than elements. Core point at `2^18`. | [[55]](#ref-55) |
| `lognormal_degrees` | `2^20 – 2^26` | Degrees of the protein-interaction graph of GraphSAGE and GaAN (mean 28.3, median 15, at most 721); the graph has 1,612,348 edge ends, about 1.5 times `2^20`. Core point at `2^20`. | [[56]](#ref-56), [[18]](#ref-18), [[19]](#ref-19) |
| `powerlaw_cap1e5` | `2^24` | The same, capped at `10^5` times the average: the tails of circuit matrices (ASIC_680k: 69,712; Circuit5M: about `1.2 × 10^5`), beyond the 16 real sets; core at the exponents 2.1 and 2.65. | [[59]](#ref-59), [[60]](#ref-60) |
| `moe_64` | 524,288, `2^20 – 2^26` | Tokens per expert of a mixture of 64 experts; 524,288 routed tokens as in the MegaBlocks study. One expert gets about 11 times the mean load: an assumption at the upper end of the load imbalance such systems are sized for. Core points at 524,288 and `2^20`. | [[23]](#ref-23), [[24]](#ref-24) |
| `moe_256` | `2^20 – 2^26`, 503,316,480 | 256 experts at the size of a DeepSeek-V3 pretraining batch (15,360 sequences of an assumed 4,096 tokens, 8 experts per token); 4 experts hold 17 % of the tokens (an assumption, as above). The smaller sizes scale it down. Core points at `2^26` and 503,316,480. | [[25]](#ref-25) |
| `giant_component` | 875,713 | Connected components of the web-Google graph: one holds 97.73 % of the vertices, beside 2,745 small ones. | [[58]](#ref-58) |
| `order_grouped` | 14,024,704 | The embedding bags of the MLPerf recommendation benchmark: 26 features of constant lengths 1 to 100, each in a run of 65,536 (one batch). | [[49]](#ref-49), [[50]](#ref-50) |
| `small_molecules` | 816 | One pooling call of a molecule neural network: 32 molecules of 25.5 atoms. | [[61]](#ref-61), [[57]](#ref-57) |
| `small_gnn_batch` | 6,574 | One sampled batch of a graph neural network: 1,024 seeds with up to 10 sampled neighbours each, 6,574 neighbours in all. | [[18]](#ref-18), [[62]](#ref-62), [[63]](#ref-63) |
| `fixed_7` | 458,752, 7,340,032, 29,360,128 | The 7-point 3D stencil; core at about `10^6` rows (7,340,032). | [[9]](#ref-9) |
| `vocab_32000` | 32,000, 2,048,000, 16,384,000 | Argmax over the vocabulary of Llama-2; core at 64 rows | [[64]](#ref-64) |
| `vocab_128256` | 128,256, 8,208,384, 65,667,072 | Argmax over the vocabulary of Llama-3; core at 64 rows | [[64]](#ref-64) |

## Appendix C: the real data files

The real matrices and graphs are the reference of the generated layouts. This appendix describes the file format of
their segments, how the data are prepared, and how they are delivered to the benchmarks.

### File format of the segments

A segments file is little-endian binary: the 8-byte magic `ONEDPLSG`, a `uint64` version (1), a `uint64` number of
segments `m`, a `uint64` number of elements `nnz`, and `m + 1` `int64` offsets with `offsets[0] = 0` and `offsets[m] =
nnz`. A conversion script produces it from the Matrix Market files of SuiteSparse, including the SNAP graphs mirrored
there, and, optionally, from the edge lists of SNAP, expanding symmetric matrices to both triangles and keeping empty
rows. A manifest records the source URL, the checksum of the source archive and of the result, the application and the
reason the input is in the set, and the statistics of the rows: `m`, `nnz`, the number of empty rows, and the minimum,
average, median, 99th percentile and maximum row length. The 16 segment files take about 65 MB together.

The benchmark selects a file through an environment variable (e.g. `ONEDPLBENCH_SEGMENTS_FILE`); the input size is then
taken from the file. The same mechanism serves the key-based `reduce_by_segment`, whose keys are derived from the
offsets, and the CUB counterpart, so that all three run on identical segments (the key-based version only on the inputs
without empty rows, see [Metrics and reporting](#metrics-and-reporting)).

### Preparation of the data, step by step

A script prepares the data once. It downloads the 15 archives of the Williams / Bell–Garland matrices and of the two
SNAP graphs from the SuiteSparse collection, through its University of Florida mirror
(`https://www.cise.ufl.edu/research/sparse/MM/<group>/<name>.tar.gz`; behind a proxy, `http_proxy` and `https_proxy`
must be set), into a cache; checks their checksums; converts every Matrix Market file into a segments file as above,
with symmetric matrices expanded to both triangles and rows without entries giving empty segments; generates `dense2`,
2,000 segments of 2,000 elements; and writes the manifest.

### Delivery of the data

Two options are considered:

- **A separate data repository included as a git submodule.** It holds the converted offsets files, the conversion
  script and the manifest, pinned by the submodule commit, so every run uses the same data. It requires hosting a new
  repository and a review of the licenses of the third-party data (the SuiteSparse Matrix Collection is distributed
  under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and asks for a citation of [[12]](#ref-12); the terms
  of the SNAP datasets must be checked).
- **Download on the benchmark machine with a persistent cache.** The runner downloads the archives once per machine,
  verifies their checksums and converts them. It needs no new repository, but depends on the availability of the
  external servers on the first run of every machine.

Downloading on every run is not proposed: the archives total about 0.5 GB (about 65 MB once converted), and an
unavailable server would break the runs. Since continuous integration runs only generated layouts, the files are needed
only to fit and check the twins and for runs on demand, so the second option suffices and no data repository is needed.

## Tables

- [Table 1. The matrices of the Williams and Bell–Garland set](#table-1)
- [Table 2. The SNAP graphs](#table-2)
- [Table 3. Collections of real matrices and graphs](#table-3)
- [Table 4. Benchmark harnesses of the libraries](#table-4)
- [Table 5. The reviewed approaches to the data](#table-5)
- [Table 6. The documented uses of the core set](#table-6)
- [Table 7. Families of segment lengths](#table-7)
- [Table 8. Distribution of the segment lengths of the reference inputs](#table-8)
- [Table 9. Share of the elements by segment length, in percent](#table-9)
- [Table 10. Options for the benchmark data](#table-10)
- [Table 11. Roles of the regions](#table-11)
- [Table 12. How close the twins are to their originals](#table-12)
- [Table 13. Groups of regions](#table-13)
- [Table 14. How each family of lengths is generated](#table-14)
- [Table 15. The keys of a region](#table-15)
- [Table 16. The core regions](#table-16)

## References

#### Books and articles

1. <a id="ref-1"></a>M. D. McKay, R. J. Beckman and W. J. Conover. *Comparison of Three Methods for Selecting Values of
   Input Variables in the Analysis of Output from a Computer Code.* Technometrics 21(2), 239-245, 1979.
   https://doi.org/10.1080/00401706.1979.10489755
2. <a id="ref-2"></a>R. F. Boisvert, R. Pozo, K. Remington, R. F. Barrett and J. J. Dongarra. *Matrix Market: A Web
   Resource for Test Matrix Collections.* In: Quality of Numerical Software, Chapman & Hall, 1997.
   https://math.nist.gov/MatrixMarket
3. <a id="ref-3"></a>Y. Saad. *Iterative Methods for Sparse Linear Systems.* 2nd ed., SIAM, 2003, Chapter 3 (storage
   schemes of sparse matrices). https://doi.org/10.1137/1.9780898718003
4. <a id="ref-4"></a>D. Chakrabarti, Y. Zhan and C. Faloutsos. *R-MAT: A Recursive Model for Graph Mining.* Proceedings
   of the SIAM International Conference on Data Mining, 2004. https://doi.org/10.1137/1.9781611972740.43
5. <a id="ref-5"></a>P. Boldi and S. Vigna. *The WebGraph Framework I: Compression Techniques.* Proceedings of WWW'04,
   2004. https://doi.org/10.1145/988672.988752
6. <a id="ref-6"></a>T. A. Davis. *Direct Methods for Sparse Linear Systems.* SIAM, 2006 (structural rank and
   structurally singular matrices). https://doi.org/10.1137/1.9780898718881
7. <a id="ref-7"></a>S. Williams, L. Oliker, R. Vuduc, J. Shalf, K. Yelick and J. Demmel. *Optimization of Sparse
   Matrix-Vector Multiplication on Emerging Multicore Platforms.* Proceedings of SC'07, 2007.
   https://doi.org/10.1145/1362622.1362674
8. <a id="ref-8"></a>A. Clauset, C. R. Shalizi and M. E. J. Newman. *Power-Law Distributions in Empirical Data.* SIAM
   Review 51(4), 2009 (power laws, Zipf and Pareto distributions, heavy tails, the maximum likelihood fit with a lower
   bound). https://doi.org/10.1137/070710111
9. <a id="ref-9"></a>N. Bell and M. Garland. *Implementing Sparse Matrix-Vector Multiplication on Throughput-Oriented
   Processors.* Proceedings of SC'09, 2009. Also: *Efficient Sparse Matrix-Vector Multiplication on CUDA*, NVIDIA
   Technical Report NVR-2008-004, 2008. https://doi.org/10.1145/1654059.1654078
10. <a id="ref-10"></a>C. Demetrescu, A. V. Goldberg and D. S. Johnson (eds.). *The Shortest Path Problem: Ninth DIMACS
    Implementation Challenge.* DIMACS Series in Discrete Mathematics and Theoretical Computer Science 74, AMS, 2009.
    https://doi.org/10.1090/dimacs/074 D. A. Bader, H. Meyerhenke, P. Sanders and D. Wagner (eds.). *Graph Partitioning
    and Graph Clustering: Tenth DIMACS Implementation Challenge.* Contemporary Mathematics 588, AMS, 2013.
    https://doi.org/10.1090/conm/588
11. <a id="ref-11"></a>R. C. Murphy, K. B. Wheeler, B. W. Barrett and J. A. Ang. *Introducing the Graph 500.* Cray User
    Group, 2010. https://graph500.org
12. <a id="ref-12"></a>T. A. Davis and Y. Hu. *The University of Florida Sparse Matrix Collection.* ACM Transactions on
    Mathematical Software 38(1), 2011. https://doi.org/10.1145/2049662.2049663, https://sparse.tamu.edu
13. <a id="ref-13"></a>W. Liu and B. Vinter. *CSR5: An Efficient Storage Format for Cross-Platform Sparse Matrix-Vector
    Multiplication.* Proceedings of ICS'15, 2015. https://doi.org/10.1145/2751205.2751209
14. <a id="ref-14"></a>S. Beamer, K. Asanović and D. Patterson. *The GAP Benchmark Suite.* arXiv:1508.03619, 2015.
    https://arxiv.org/abs/1508.03619, https://github.com/sbeamer/gapbs
15. <a id="ref-15"></a>D. Merrill and M. Garland. *Merge-Based Parallel Sparse Matrix-Vector Multiplication.*
    Proceedings of SC'16, 2016. https://doi.org/10.1109/SC.2016.57, abstract and preprint:
    https://github.com/dumerrill/merge-spmv
16. <a id="ref-16"></a>Y. Wang, A. Davidson, Y. Pan, Y. Wu, A. Riffel and J. D. Owens. *Gunrock: A High-Performance
    Graph Processing Library on the GPU.* Proceedings of PPoPP'16, 2016. https://doi.org/10.1145/2851141.2851145,
    https://github.com/gunrock/gunrock
17. <a id="ref-17"></a>R. Diestel. *Graph Theory.* 5th ed., Springer, 2017, Chapter 1 (the degree of a vertex; a vertex
    of degree 0 is isolated). https://doi.org/10.1007/978-3-662-53622-3. Also: *Degree (graph theory).* Wikipedia.
    https://en.wikipedia.org/wiki/Degree_(graph_theory)
18. <a id="ref-18"></a>W. L. Hamilton, R. Ying and J. Leskovec. *Inductive Representation Learning on Large Graphs.*
    Advances in Neural Information Processing Systems 30, 2017 (GraphSAGE). https://arxiv.org/abs/1706.02216
19. <a id="ref-19"></a>J. Zhang, X. Shi, J. Xie, H. Ma, I. King and D.-Y. Yeung. *GaAN: Gated Attention Networks for
    Learning on Large and Spatiotemporal Graphs.* arXiv:1803.07294, 2018. https://arxiv.org/abs/1803.07294
20. <a id="ref-20"></a>D. Lemire. *Fast Random Integer Generation in an Interval.* ACM Transactions on Modeling and
    Computer Simulation 29(1), 2019. https://doi.org/10.1145/3230636
21. <a id="ref-21"></a>D. Blackman and S. Vigna. *Scrambled Linear Pseudorandom Number Generators.* ACM Transactions on
    Mathematical Software 47(4), 2021. https://doi.org/10.1145/3460772
22. <a id="ref-22"></a>H. Anzt et al. *Ginkgo: A Modern Linear Operator Algebra Framework for High Performance
    Computing.* ACM Transactions on Mathematical Software 48(1), 2022. https://doi.org/10.1145/3480935,
    https://github.com/ginkgo-project/ginkgo, `ssget`: https://github.com/ginkgo-project/ssget
23. <a id="ref-23"></a>T. Gale, D. Narayanan, C. Young and M. Zaharia. *MegaBlocks: Efficient Sparse Training with
    Mixture-of-Experts.* arXiv:2211.15841, 2022. https://arxiv.org/abs/2211.15841
24. <a id="ref-24"></a>N. Muennighoff et al. *OLMoE: Open Mixture-of-Experts Language Models.* arXiv:2409.02060, 2024.
    https://arxiv.org/abs/2409.02060
25. <a id="ref-25"></a>DeepSeek-AI et al. *DeepSeek-V3 Technical Report.* arXiv:2412.19437, 2024.
    https://arxiv.org/abs/2412.19437
26. <a id="ref-26"></a>I. Osborne and M. Goyal. *Advancing Awkward Arrays for High-Performance CPU and GPU Processing.*
    arXiv:2607.28145, 2026. https://arxiv.org/abs/2607.28145

#### Libraries, repositories and other resources

27. <a id="ref-27"></a>*Sparse matrix: Compressed sparse row.* Wikipedia.
    https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_%28CSR,_CRS_or_Yale_format%29
28. <a id="ref-28"></a>*Finite element method.* Wikipedia. https://en.wikipedia.org/wiki/Finite_element_method
29. <a id="ref-29"></a>S. Baxter. *ModernGPU.* NVIDIA Research. https://github.com/moderngpu/moderngpu (version 1.1:
    `benchmarksegreduce`, `benchmarkspmvcsr`); segmented reduction: https://moderngpu.github.io/segreduce.html
30. <a id="ref-30"></a>S. Baxter. *ModernGPU 1.1: segmented reduction benchmark and timer.*
   https://github.com/moderngpu/moderngpu/blob/4cddabe1201a325fc630ed4ce718583d35658f8e/benchmarksegreduce/benchmarksegreduce.cu,
   https://github.com/moderngpu/moderngpu/blob/4cddabe1201a325fc630ed4ce718583d35658f8e/src/mgpucontext.cu
31. <a id="ref-31"></a>NVIDIA CCCL: CUB device-wide segmented reduction and its benchmarks.
    https://github.com/NVIDIA/cccl (`cub/benchmarks/bench/segmented_reduce`).
32. <a id="ref-32"></a>*Quantum chromodynamics.* Wikipedia. https://en.wikipedia.org/wiki/Quantum_chromodynamics
33. <a id="ref-33"></a>J. Leskovec and A. Krevl. *SNAP Datasets: Stanford Large Network Dataset Collection.* 2014.
    https://snap.stanford.edu/data
34. <a id="ref-34"></a>NVIDIA CCCL issue #11250. *[FEA]: collect segmented reduce benchmarks.* 2026.
    https://github.com/NVIDIA/cccl/issues/11250
35. <a id="ref-35"></a>NVIDIA CCCL issue #11251. *[SPIKE]: Investigate a distribution-based workload model for segmented
    algorithm benchmarks.* 2026. https://github.com/NVIDIA/cccl/issues/11251
36. <a id="ref-36"></a>NVIDIA CCCL issue #11024. *[FEA]: Add SuiteSparse Matrix Market workloads for segmented reduce.*
    2026. https://github.com/NVIDIA/cccl/issues/11024
37. <a id="ref-37"></a>NVIDIA. *cuSPARSE.* https://docs.nvidia.com/cuda/cusparse/
38. <a id="ref-38"></a>NVIDIA CCCL issue #11313. *[FEA]: Collect representative DeviceSegmentedReduce workloads.* 2026.
    https://github.com/NVIDIA/cccl/issues/11313
39. <a id="ref-39"></a>NVIDIA CCCL issue #11315. *[SPIKE]: Characterize real segmented-workload distributions.* 2026.
    https://github.com/NVIDIA/cccl/issues/11315
40. <a id="ref-40"></a>*Gini coefficient.* Wikipedia. https://en.wikipedia.org/wiki/Gini_coefficient
41. <a id="ref-41"></a>*Entropy (information theory).* Wikipedia.
    https://en.wikipedia.org/wiki/Entropy_(information_theory)
42. <a id="ref-42"></a>NVIDIA CCCL issue #11317. *[SPIKE]: Compare real and modeled segmented-algorithm performance.*
    2026. https://github.com/NVIDIA/cccl/issues/11317
43. <a id="ref-43"></a>*Percentile.* Wikipedia. https://en.wikipedia.org/wiki/Percentile
44. <a id="ref-44"></a>*Coefficient of variation.* Wikipedia. https://en.wikipedia.org/wiki/Coefficient_of_variation
45. <a id="ref-45"></a>*Spearman's rank correlation coefficient.* Wikipedia.
    https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient
46. <a id="ref-46"></a>S. Vigna. *xoshiro / xoroshiro generators and the PRNG shootout* (reference code of xoshiro256**
    and splitmix64). https://prng.di.unimi.it/
47. <a id="ref-47"></a>*Total variation distance of probability measures.* Wikipedia.
    https://en.wikipedia.org/wiki/Total_variation_distance_of_probability_measures
48. <a id="ref-48"></a>CuPy issue #8092. *Batched cupy.sum on short reduction axes are slow.* 2024.
    https://github.com/cupy/cupy/issues/8092
49. <a id="ref-49"></a>MLCommons. *DLRM-DCNv2 benchmark (retired), README.*
   https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/retired_benchmarks/recommendation_v2/torchrec_dlrm/README.MD
50. <a id="ref-50"></a>MLCommons. *multi_hot.py of the DLRM-DCNv2 benchmark (retired).*
   https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/retired_benchmarks/recommendation_v2/torchrec_dlrm/multi_hot.py
51. <a id="ref-51"></a>NVIDIA CCCL issue #921. *Performance of small sums could be improved.* 2023.
    https://github.com/NVIDIA/cccl/issues/921
52. <a id="ref-52"></a>NVIDIA. *cuOpt: benchmarks/linear_programming/utils/get_datasets.py* (instances from
   https://plato.asu.edu/ftp/lptestset/).
   https://github.com/NVIDIA/cuopt/blob/4fdae250cb6727434da3855816f5be15cbb112ce/benchmarks/linear_programming/utils/get_datasets.py
53. <a id="ref-53"></a>LAMMPS. *Benchmark log and data of the rhodopsin problem.*
   https://raw.githubusercontent.com/lammps/lammps/298d74992c38296279a7d13cf96c0a706dd4eca6/bench/log.15Jul25.rhodo.fixed.g++.1,
   https://github.com/lammps/lammps/blob/298d74992c38296279a7d13cf96c0a706dd4eca6/bench/data.rhodo
54. <a id="ref-54"></a>CERN Open Data Portal. *CMS Open Data record 31313: SingleMuon PFNano Run2016G.*
    https://opendata.cern.ch/record/31313
55. <a id="ref-55"></a>CERN Open Data Portal. *CMS Open Data record 30563: SingleMuon Run2016H NanoAODv9.*
    https://opendata.cern.ch/record/30563 (DOI 10.7483/OPENDATA.CMS.4BUS.64MV)
56. <a id="ref-56"></a>GraphSAGE project. *Protein-protein interaction graph (ppi.zip).*
    http://snap.stanford.edu/graphsage/ppi.zip
57. <a id="ref-57"></a>Open Graph Benchmark. *Graph property prediction* (ogbg-molhiv).
    https://ogb.stanford.edu/docs/graphprop/
58. <a id="ref-58"></a>SNAP. *web-Google: Google web graph.* https://snap.stanford.edu/data/web-Google.html
59. <a id="ref-59"></a>University of Florida mirror of the SuiteSparse Matrix Collection: matrices ASIC_680k and
    lp_osa_60 (`MM/<group>/<name>.tar.gz`). https://www.cise.ufl.edu/research/sparse/MM/
60. <a id="ref-60"></a>D. Merrill. *merge-spmv README* (statistics of Circuit5M).
    https://github.com/dumerrill/merge-spmv/blob/18895571ce9af960ee207dae541b0ffc701ea4bb/README.md
61. <a id="ref-61"></a>Open Graph Benchmark. *Molecule example main_pyg.py.*
   https://github.com/snap-stanford/ogb/blob/61e9784ca76edeaa6e259ba0f836099608ff0586/examples/graphproppred/mol/main_pyg.py#L76
62. <a id="ref-62"></a>PyTorch Geometric. *examples/reddit.py.*
   https://github.com/pyg-team/pytorch_geometric/blob/d1f2f8642387b6e0563d6aee227c39130746c738/examples/reddit.py#L21-L26
63. <a id="ref-63"></a>PyTorch Geometric. *examples/ogbn_train.py.*
   https://github.com/pyg-team/pytorch_geometric/blob/d1f2f8642387b6e0563d6aee227c39130746c738/examples/ogbn_train.py#L47-L53
64. <a id="ref-64"></a>Hugging Face. *Model configurations (vocabulary sizes)*: Llama-2
    https://huggingface.co/NousResearch/Llama-2-7b-hf/raw/8efe6c9b93655b934e27bd9981e3ec13e55aee9d/config.json, Llama-3
    https://huggingface.co/NousResearch/Meta-Llama-3-8B/raw/315b20096dc791d381d514deb5f8bd9c8d6d3061/config.json, BERT
    https://huggingface.co/google-bert/bert-base-uncased/raw/86b5e0934494bd15c9632b12f734a8a67f723594/config.json, GPT-2
    https://huggingface.co/openai-community/gpt2/raw/607a30d783dfa663caf39e06633721c8d4cfcd7e/config.json, Qwen2.5
    https://huggingface.co/Qwen/Qwen2.5-0.5B/raw/060db6499f32faf8b98477b0a26969ef7d8b9987/config.json, Gemma-2
    https://huggingface.co/unsloth/gemma-2-9b/raw/9145841c83add11c48155cd7bb87d8656703f997/config.json