
# Benchmarking Offset-Based Segmented Reduction on Generated Segment Layouts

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
      - [Roles and the core set](#roles-and-the-core-set)
      - [Twins of the reference inputs](#twins-of-the-reference-inputs)
    - [Describing the points with the generator](#describing-the-points-with-the-generator)
      - [How to add a region](#how-to-add-a-region)
- [Proposal: measurement and reporting](#proposal-measurement-and-reporting)
  - [Measurement protocol](#measurement-protocol)
  - [What the time of a call consists of](#what-the-time-of-a-call-consists-of)
  - [Normalization of the times across devices](#normalization-of-the-times-across-devices)
  - [Metrics and reporting](#metrics-and-reporting)
  - [How results are judged](#how-results-are-judged)
- [Proposal: benchmarks of the fixed-length overloads](#proposal-benchmarks-of-the-fixed-length-overloads)
  - [What the fixed-length overloads change](#what-the-fixed-length-overloads-change)
  - [Important segment lengths](#important-segment-lengths)
  - [Points and the core set](#points-and-the-core-set)
  - [Measurement of the fixed-length overloads](#measurement-of-the-fixed-length-overloads)
  - [Judging the fixed-length overloads](#judging-the-fixed-length-overloads)
- [What is added and what runs where](#what-is-added-and-what-runs-where)
  - [What is added](#what-is-added)
  - [Time budget and the plan of the measurements](#time-budget-and-the-plan-of-the-measurements)
  - [Implementation status](#implementation-status)
- [Open Questions](#open-questions)
- [Appendix A: the generator](#appendix-a-the-generator)
  - [A region](#a-region)
  - [Shapes and placements](#shapes-and-placements)
  - [From regions to points](#from-regions-to-points)
  - [Reproducibility](#reproducibility)
- [Appendix B: the core regions](#appendix-b-the-core-regions)
- [Appendix C: the real data files](#appendix-c-the-real-data-files)
  - [File format of the segments](#file-format-of-the-segments)
  - [Preparation of the data, step by step](#preparation-of-the-data-step-by-step)
  - [Delivery of the data](#delivery-of-the-data)
- [Appendix D: the regions files](#appendix-d-the-regions-files)
- [Tables](#tables)
- [References](#references)
  - [Books and articles](#books-and-articles)
  - [Libraries, repositories and other resources](#libraries-repositories-and-other-resources)

## Introduction

The [Offset-Based Segmented Reduction](README.md) RFC ([#2848](https://github.com/uxlfoundation/oneDPL/pull/2848)) adds
a `reduce_by_segment` overload whose segments are defined by `num_segments + 1` offsets. Its performance depends on the
distribution of the segment lengths much more than on the input size alone: the work per segment ranges from nothing to
the whole input, which makes the work difficult to share evenly. The hard cases are many short or empty segments, each
of which adds work of its own, and skewed distributions, where a few very long segments coexist with many short ones.
Offsets that decrease are erroneous: the results are unspecified, but the input is never read out of bounds (see [Empty,
Overlapping, Negatively Sized, and Unordered
Segments](README.md#empty-overlapping-negatively-sized-and-unordered-segments) in the RFC). The implementation of the
offsets overload in oneDPL ([#2863](https://github.com/uxlfoundation/oneDPL/pull/2863)) clamps every offset, including
one outside the input, to `[0, input size]`, so a segment entirely beyond the input or with its end before its begin
reduces nothing and gets the initial value, like an empty segment (a segment that crosses the end of the input reduces
its part inside it); such segments therefore need no regime of their own.

This RFC proposes the data and the measurement of the benchmarks of this algorithm: a generator of segment layouts that
describes the documented uses of the algorithm, fitted copies (twins) of the 16 reference inputs and the average-length
sweep that other libraries use; the rules by which the results are measured and judged; and which measurements run where
within the time budget of the benchmark suite. The first implementation of the fixed-length overloads of the RFC is in
progress ([#2951](https://github.com/uxlfoundation/oneDPL/pull/2951)), for the host and the device policies; their
benchmarks are planned on a data set of their own, whose segments all have one length ([Benchmarks of the fixed-length
overloads](#proposal-benchmarks-of-the-fixed-length-overloads)).

Terms used below:

- **Element, segment.** An element of the input; a segment is the range of elements between two neighbouring offsets.
  `n` is the number of elements, `m` the number of segments.
- **Layout.** The lengths of all segments of an input; their running sums are its offsets.
- **Family of lengths.** A kind of distribution of the segment lengths, e.g. fixed, narrow or heavy-tailed.
- **Region, point.** A region is one line of the regions file of the generator and describes a set of layouts; a point
  is one layout of a region, with one value of every key, e.g. one size `n`.
- **Reference input, twin.** A reference input is one of 16 matrices and graphs used in the literature on sparse
  matrix-vector multiplication (SpMV) and on graphs: fifteen real ones and the generated `dense2`; its twin is a region
  fitted to it.
- **Regions file, role.** `scripts/segment_regions.txt` holds the regions of the offsets overload; the role of a region
  (`core`, `use`, `twin` or `reference`, [Table 11](#table-11)) says how its results are used; the role `reference` of
  the average-length sweep is unrelated to the reference inputs.
- **Core set, core file.** The core set is the 21 points of the 17 `core` regions, on which the performance is judged
  (see [Choice of the important points](#choice-of-the-important-points)); the core file
  `scripts/segment_regions_core.txt` holds them with the 16 twins, 37 points. The fixed-length overloads have a data set
  of their own (`scripts/segment_regions_fixed.txt` and `scripts/segment_regions_fixed_core.txt`; see [Benchmarks of the
  fixed-length overloads](#proposal-benchmarks-of-the-fixed-length-overloads)).
- **cv, Gini, percentiles.** The coefficient of variation of the lengths (the standard deviation divided by the
  average), the Gini coefficient (0 for equal lengths, close to 1 when a few segments hold most of the elements) and the
  percentiles p10 to p99, over all segments including the empty ones (see [Statistics of the real data
  sets](#statistics-of-the-real-data-sets)).
- **TV.** The total variation distance between two histograms: half the sum of the absolute differences of their shares,
  0 for equal and 1 for disjoint histograms.
- **CUB.** The library of CUDA primitives the results are compared with.
- **Key-based version.** The existing `reduce_by_segment` overload that takes a key per element.
- **Warm, cold.** In the warm state the input stays in the cache between the measured calls; in the cold state a buffer
  is written before every call, which evicts the input; its size is 40 times the size of the cache that the GPU reports
  (on the host, the buffer is 4 MB per core, at most 256 MB, without the factor of 40).

This document first reviews how the literature and other libraries benchmark segmented reductions and the closely
related SpMV [[7]](#ref-7), [[9]](#ref-9), [[15]](#ref-15): which data they use and how they measure. It then describes
the uses of the algorithm that the benchmarks should represent and the segment lengths of their data. The proposal
compares the ways to provide such data and chooses the generator, with its design, the choice of the points and how the
points are written down; it then describes the measurement and how the results are judged, the benchmarks of the
fixed-length overloads, and what is added and run where within the time budget. Open questions follow; the appendices
hold the details of the generator, the core regions, the real data files and the regions files.

## Proposal in brief

The list describes the target state: [Implementation status](#implementation-status) says what is not done yet, e.g. the
continuous integration (CI) still runs the earlier synthetic regimes and measures the full regions file.

- **Data.** The benchmarks run only generated segment layouts: 17 core regions and 45 other regions of documented uses,
  16 twins of the reference inputs, and the average-length sweep of ModernGPU as the reference of the industry;
  synthetic shapes without a documented use are not run.
- **Decision.** A change is judged on the 21 points of the core set against the old version, by rules per point, per
  family of lengths and over the set, with a bound on any single point (the 10 % rule of [How results are
  judged](#how-results-are-judged)), and against CUB by raw times; the twins and the other documented uses are bound
  only by the 10 % rule.
- **Where it runs.** The weekly full run measures the core file of the offsets overload without its largest point, cold
  and warm (the rules use the cold times; the warm times are only reported), within 1/N of the time of the full run (N
  is the number of benchmarks of the full run); an A/B run of a change (see [Time budget and the plan of the
  measurements](#time-budget-and-the-plan-of-the-measurements)) measures all 189 points cold in rounds and measures
  again the points that break a bound; the benchmarks of the fixed-length overloads have runs of their own (see below).
- **Real files.** The SuiteSparse and SNAP files are not run in CI; they serve to fit and check the twins and for runs
  on demand with the prototype of a file mode ([Appendix C](#appendix-c-the-real-data-files)).
- **Fixed-length overloads.** Their benchmarks run the 100 points of their own regions files (the segments of a point
  all have one length) with the protocol and the rules, with a core set of their own of 8 points (6 of the 21 core
  points and two documented uses), and compare them with the offsets overload on the same points, with the fixed-size
  overload of CUB and, for one segment, with `reduce` ([Benchmarks of the fixed-length
  overloads](#proposal-benchmarks-of-the-fixed-length-overloads)).
- **What is added.** The generator, the C++ tool `seggen` built with the benchmarks, the regions files of both data
  sets, the benchmark of the offset-based `reduce_by_segment` and its CUB counterpart, and the report
  `scripts/segments_report.py`.

## Benchmarks of segmented reduction in the industry

This section reviews which data the libraries and the literature use to benchmark segmented reductions and SpMV, where
these data come from, and how the libraries measure the time.

### Uniform lengths with a swept average (ModernGPU)

ModernGPU [[29]](#ref-29) draws the lengths uniformly from `[1, 2 * avg]`; one series fixes the average at 500 and
varies the input size, the other fixes the input size at 20 million elements and sweeps the average over 10, 20, 50,
..., 500,000 [[30]](#ref-30). Its code also supports empty segments, but the benchmark program does not run them.

### Fixed and bounded-uniform lengths (CUB)

The CUB benchmarks of the CUDA Core Compute Libraries (CCCL) [[31]](#ref-31) measure `cub::DeviceSegmentedReduce` with
fixed segments of `2^0..2^16` elements and with lengths uniform in `[1, MaxSegmentSize]` for `MaxSegmentSize =
2^1..2^16`, on `2^16..2^28` elements: a wide range of lengths, but no skew and no empty segments.

### Real sparse matrices (SpMV literature)

Williams et al. [[7]](#ref-7) selected 14 matrices with diverse row structures for SpMV on multicore platforms; Bell and
Garland [[9]](#ref-9) adopted the same set for GPUs, and ModernGPU [[29]](#ref-29) uses it in its SpMV benchmark of the
Compressed Sparse Row (CSR) format. All of them (except a generated dense 2,000 × 2,000 matrix) come from the University
of Florida Sparse Matrix Collection, now the SuiteSparse Matrix Collection [[12]](#ref-12). In terms of this algorithm,
a row is a segment: "Rows" is the number of segments, "Nonzeros" is the input size, and "Row length" is the segment
length, whose average is Nonzeros / Rows.

<a id="table-1"></a>**Table 1. The matrices of the Williams and Bell–Garland set.** One row per matrix: its domain (FEM
is the finite element method [[28]](#ref-28), QCD quantum chromodynamics [[32]](#ref-32)), its numbers of rows and
nonzeros, and the average and the maximum row length; a row is a segment, and the nonzeros are the input size.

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

The counts are those of the CSR form: the stored entries including explicit zeros (the "Pattern Entries" of the
collection page; its "Nonzeros" is smaller for `pwtk`, `rma10` and `shipsec1`), with symmetric matrices expanded to both
triangles. Merrill and Garland [[15]](#ref-15) use the whole collection instead, several thousand matrices, at the cost
of benchmark time.

For this proposal, the set matters as a collection of length distributions rather than of matrices. Its matrices range
from practically one length to wide spreads with very long rows; [Table 7](#table-7) groups them into families of
lengths.

### Real graphs (SNAP)

The Stanford Large Network Dataset Collection (SNAP) [[33]](#ref-33) provides social, web, communication and road
networks whose degree distributions [[17]](#ref-17) are heavy-tailed and often modelled by power laws [[8]](#ref-8):
most rows are short, some are empty, and a few rows have hundreds to tens of thousands of entries. Several SNAP graphs
are also part of SuiteSparse (group `SNAP`), for example:

<a id="table-2"></a>**Table 2. Two SNAP graphs.** One row per graph, as in Table 1, with the number of empty rows. The
rows follow the numbering of SuiteSparse, in which 40,715 of the empty rows of web-Google are unused ids; SNAP lists
875,713 nodes.

| Graph | Rows | Nonzeros | Row length: avg / max | Empty rows |
|---|---|---|---|---|
| web-Google | 916,428 | 5,105,039 | 6 / 456 | 176,974 |
| soc-LiveJournal1 | 4,847,571 | 68,993,773 | 14 / 20,293 | 539,119 |

### Real workloads in the CUB benchmarks

In 2026 the CUB team studied the data of the benchmarks of `DeviceSegmentedReduce` and `DeviceSegmentedSort`
[[34]](#ref-34), [[35]](#ref-35). It converted SuiteSparse matrices to segment offsets and analysed 261 of them
[[36]](#ref-36). For segmented reduction it took the SuiteSparse matrices of its segmented sort benchmarks and five
customer workloads of the cuDF library (libcudf) [[37]](#ref-37). It set out to characterise the segment sizes
[[38]](#ref-38) (the shares of empty and single-entry rows, the Gini coefficient [[39]](#ref-39), the entropy
[[40]](#ref-40)) and compared the times on inputs generated from fitted parametric distributions with the times on the
real ones. The team judged the difference too large, most of all for segmented sort (for segmented reduction the
distributions were acceptable only with a high tolerance), and stores the actual segment sizes [[35]](#ref-35),
[[41]](#ref-41). Its data, harness and results are internal; only the plans and the conclusions are public.

### Synthetic power-law graphs (R-MAT, Graph500)

R-MAT [[4]](#ref-4) and the Kronecker generator of Graph500 [[11]](#ref-11) produce power-law graphs from a few
parameters, at any scale and without external data; a Zipf or Pareto distribution [[8]](#ref-8) with an exponent and a
cap does the same for segment lengths alone. All of them reproduce the skew of real graphs, but not their exact
structure.

### Data sources and their users

Sparse and graph libraries take their real inputs from a few sources, listed below with their users. Of these sources
the subsections above use only SuiteSparse and SNAP as inputs. LAW and DIMACS would be extensions of the reference
inputs (not proposed here; the extension to more SuiteSparse matrices is in [Open Questions](#open-questions)), Graph500
is a generator, and Matrix Market is the file format of the conversion. Inputs common in the literature let the oneDPL
results be related to the known results for the same inputs and let other libraries, such as CUB or ModernGPU, run on
exactly the same segments; the published numbers themselves are mostly for SpMV or graph algorithms on other hardware
and are not directly comparable.

<a id="table-3"></a>**Table 3. Sources of matrices and graphs.** One row per source: where to get it, what it contains
and who uses it.

| Source | Link | Content | Used, for example, by |
|---|---|---|---|
| SuiteSparse Matrix Collection [[12]](#ref-12) | https://sparse.tamu.edu (files also on the mirror https://www.cise.ufl.edu/research/sparse/) | about 2,900 sparse matrices from science and engineering, plus graphs mirrored from other collections | Williams et al. [[7]](#ref-7), Bell and Garland [[9]](#ref-9), ModernGPU [[29]](#ref-29), Merrill and Garland (CUB SpMV) [[15]](#ref-15), CSR5 [[13]](#ref-13), the benchmarks of Ginkgo through its `ssget` tool [[22]](#ref-22) |
| SNAP [[33]](#ref-33) | https://snap.stanford.edu/data | social, web, citation, communication, road and collaboration networks | graph analytics literature, Gunrock [[16]](#ref-16); many SNAP graphs are mirrored in SuiteSparse (group `SNAP`) |
| Laboratory for Web Algorithmics (LAW) [[5]](#ref-5) | https://law.di.unimi.it/datasets.php | large web and social crawls (e.g. `uk-2002`, `sk-2005`) | GAP Benchmark Suite (`sk-2005`) [[14]](#ref-14); several LAW graphs are mirrored in SuiteSparse (group `LAW`) |
| DIMACS Implementation Challenges, 9th and 10th [[10]](#ref-10) | https://sparse.tamu.edu/DIMACS10 (the 10th challenge graphs in SuiteSparse, e.g. `road_usa`; original site https://sites.cc.gatech.edu/dimacs10/) | road networks, meshes, clustering and partitioning instances | GAP Benchmark Suite (the road network of the USA from the 9th challenge) [[14]](#ref-14) |
| Graph500 Kronecker generator [[11]](#ref-11) | https://graph500.org | synthetic power-law graphs of any scale, R-MAT style [[4]](#ref-4) | the Graph500 ranking, GAP Benchmark Suite (`kron`) [[14]](#ref-14) |
| Matrix Market [[2]](#ref-2) | https://math.nist.gov/MatrixMarket | an older matrix collection and the coordinate file format used by SuiteSparse | most sparse libraries; the conversion of this proposal |

### How the libraries measure segmented reduction

The libraries above measure their segmented reductions with different benchmark harnesses. The harnesses differ in what
they time, in the state of the caches, and in when they stop, so the numbers of two libraries are comparable only where
these choices agree. The table compares the harnesses whose code is open.

<a id="table-4"></a>**Table 4. Benchmark harnesses of the libraries.** One row per harness: how it times a call, how
many calls make one sample, the state of the caches, when it stops, and which memory traffic it counts in the reported
bandwidth.

| Harness | Timer | Calls per sample | Caches | Stop | Traffic counted |
|---|---|---|---|---|---|
| NVBench (CUB) [[64]](#ref-64) | CUDA events, blocking kernel | 1 | cold (L2 flushed by writing a buffer of its size) | relative standard deviation below 0.5 %, or a stable measurement, or a timeout | values and results, and the offsets for variable sizes |
| primbench (rocPRIM now) [[65]](#ref-65) | HIP events, blocking kernel | a batch, doubled up to a minimum time | cold by default (a buffer of 256 MiB written) | coefficient of variation below 1 %, or a timeout | values |
| Google Benchmark (rocPRIM before the move to primbench) [[66]](#ref-66) | HIP events | a batch of 10 | warm | iterations chosen by Google Benchmark | values |
| ModernGPU 1.1 [[30]](#ref-30) | CUDA events | a loop of 500 to 10,000 calls | warm | a fixed number of calls | elements |
| oneDPL | host steady clock | 1, synchronous | warm or cold (a buffer of 40 times the cache written, to be read instead, see [Measurement protocol](#measurement-protocol); a third mode regenerates the input, not used here) | a target time after warm-up | none (time only; the report adds the effective bandwidth, see [Metrics and reporting](#metrics-and-reporting)) |

Two differences matter most for a comparison with oneDPL. A batch or a loop of calls queued in one stream hides most of
the fixed cost of a call, because the launch of each call overlaps with the work of the previous one, while oneDPL and
the NVBench samples include this cost. A cold cache also gives longer times than a warm one for inputs that fit into the
cache, and a flush that writes its buffer, as these three cold harnesses do, adds to the next call the write-back of the
modified lines it leaves in the cache, so the cold times also depend on how the cache is flushed and on its size. The
numbers of different harnesses are therefore comparable only on large inputs, unless the same harness runs both
libraries, as it does for the CUB counterpart of the oneDPL benchmarks (see [Why generate instead of shipping
files](#why-generate-instead-of-shipping-files)).

### Summary

The table below compares the approaches reviewed above: whether they reproduce skewed distributions and empty
segments, whether they need external data, and who uses them.

<a id="table-5"></a>**Table 5. The reviewed approaches to the data.** One row per approach: whether it covers skewed
lengths and empty segments, whether it needs external data, and who uses it.

| Approach | Covers skew | Empty segments | External data | Used by |
|---|---|---|---|---|
| Uniform, swept average | no | supported, not run | no | ModernGPU |
| Fixed / bounded uniform | no | no | no | CUB benchmarks |
| Real matrices (Williams / Bell–Garland set) | partly | one matrix | yes, about 260 MB of archives for the 13 matrices (see [Appendix C](#appendix-c-the-real-data-files)) | SpMV literature, ModernGPU |
| Real graphs (SNAP) | yes | yes | yes, from tens to hundreds of MB | graph analytics literature |
| Real workloads (CUB) | yes | yes | yes, not public | CUB benchmarks (planned) |
| Power-law generators | yes | yes | no | Graph500 |

For oneDPL this means:

- None of the benchmarks of segmented reduction reviewed in [Benchmarks of segmented reduction in the
  industry](#benchmarks-of-segmented-reduction-in-the-industry) covers skewed lengths yet (ModernGPU runs the real
  matrices only in its SpMV benchmark, and the real workloads of CUB are planned): the segmented-reduction benchmarks
  use fixed or uniform lengths. Skewed lengths and empty segments come with the real matrices and graphs of the SpMV and
  graph literature or with graph generators such as Graph500.
- Real data are common practice for irregular segments, but they come in a few fixed sizes and have to be downloaded.
- The CUB team found the times of inputs drawn from fitted distributions too far from those of real data, most of all
  for segmented sort, and for segmented reduction acceptable only with a high tolerance (see [Real workloads in the CUB
  benchmarks](#real-workloads-in-the-cub-benchmarks)): a benchmark needs more than the distribution of the lengths.
- The harnesses differ in what they count: a batch or a loop of calls hides the fixed cost of a call, and a cold cache
  lengthens the times of the inputs that fit into the cache; numbers of different harnesses are comparable only on large
  inputs or when one harness runs both libraries.

## Important uses and their data

The oneDPL benchmarks used so far generate the segments synthetically, with the lengths drawn from a few distributions
([Synthetic regimes](#synthetic-regimes)). Such regimes are easy to reason about, but they miss the irregular shapes of
real data. Offset-defined segments describe any ragged structure: ragged tensors, groups and clusters, rows of sparse
matrices and neighbourhoods of graph vertices, which are among the uses found in the [usage
study](usage_pattern_study.md). Sparse matrices and graphs are well represented in real data collections and can serve
as examples of real irregular length distributions: in their CSR form [[3]](#ref-3), [[27]](#ref-27), the row offsets
are exactly the offsets of this algorithm, and a row sum or a vertex degree computation is a segmented reduction over
them. They have nearly uniform rows (finite element meshes [[28]](#ref-28)), heavy-tailed rows (web and social graphs
[[8]](#ref-8)), and empty rows: isolated vertices, which have no edges [[17]](#ref-17), and rows without nonzeros in
structurally singular matrices [[6]](#ref-6). The other uses of segmented reduction are covered by generated layouts of
their documented shapes.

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

The row sums are the segmented reduction of `values` with `row_offsets` as the offsets. The segment lengths are the row
lengths 2, 0 and 3, and the empty row gets the initial value:

```cpp
oneapi::dpl::reduce_by_segment(policy, values, values + 5, sums, 3, row_offsets, 0);
// sums = [1 + 2, 0, 3 + 4 + 5] = [3, 0, 12]
```

A sparse matrix-vector product `y = A * x` reduces the products `values[k] * x[columns[k]]` over the same segments, and
in a graph stored in this form a row is the neighbourhood of a vertex. A benchmark needs only the row offsets: they
define the segments, while the values can be generated. The data collections store the matrices as lists of entries (the
Matrix Market coordinate format [[2]](#ref-2)); the conversion described in [Appendix
C](#appendix-c-the-real-data-files) builds the row offsets from them.

The benchmarks should represent what applications run. A use counts as important when a source documents it: an
application, a library or a benchmark that calls a segmented reduction, or the same computation, on data of a known
kind, so that the shape of its segments can be taken from the source, and its sizes too or, where the source gives none,
chosen at the scale of the application. Where a source documents the use but not a parameter of the shape (the load
imbalance of a mixture of experts), the parameter is marked as an assumption in the regions file, in [Table 6](#table-6)
and in [Table 18](#table-18), and is an open question (see [Open Questions](#open-questions)). The mixture of experts is
documented by the shape of its segments only: the studies give the tokens per expert, but the only call of a segmented
reduction on them that was found, in the backward pass of an index operation of MegaBlocks, is never reached from its
layers; it is kept for its few giant segments, and whether to keep it is an open question too. The [usage
study](usage_pattern_study.md) and the sources of the [regions](#describing-the-points-with-the-generator) give such
uses in machine learning, high-energy physics, molecular simulation, numerical solvers, graph analytics, circuit
simulation, linear programming, climate modelling and genomics. Every family of lengths of [Table 7](#table-7) has at
least one use in the core set, on which the performance is judged:

<a id="table-6"></a>**Table 6. The documented uses of the core set.** One row per domain: the use, its family of
lengths, what a segment is, the sizes of its core points (those of the source where it gives them, else chosen at its
scale) and the main sources; the regions, their points and all their sources are in [Table 18](#table-18).

| Domain | Use | Family of lengths | A segment is | Sizes | Sources |
|---|---|---|---|---|---|
| Array libraries, linear programming | batched sums over a short last axis; columns of network-flow linear programs | fixed length | 1 or 2 elements | `2^24` elements of length 1; `2^20` and 2,000,000 of length 2 | [[47]](#ref-47), [[50]](#ref-50), [[51]](#ref-51) |
| Recommender systems | embedding bags of the MLPerf recommendation benchmark | fixed length | the lookups of one feature, constant lengths 1 to 100 | one batch of 65,536 samples: 14,024,704 elements | [[48]](#ref-48), [[49]](#ref-49) |
| Solvers of partial differential equations (PDE) | a 7-point 3D stencil | fixed length | a row of 7 elements | about `10^6` rows | [[9]](#ref-9) |
| Language models | argmax over the vocabulary | fixed length | a row of the output, 32,000 or 128,256 elements | 64 rows | [[63]](#ref-63) |
| Molecular dynamics | neighbour lists | narrow | the atoms within the neighbour-list distance of an atom (cutoff plus skin): mean 752 (the full list, twice the half list of the log), cv 0.03 | `2^24` elements | [[52]](#ref-52) |
| High-energy physics | particle-flow candidates, muons and electrons per collision event | narrow; many empty | the objects of an event: particle-flow candidates mean 1,606, cv 0.18; muons mean 1.27; electrons mean 0.21, none in 83 % of the events | `2^26` elements (about 42,000 events) for particle-flow candidates; `2^18` elements for muons and electrons | [[53]](#ref-53), [[54]](#ref-54) |
| Graph learning | degrees of a protein interaction graph; one pooling call over molecules; one sampled batch | lognormal; small inputs (the other two) | the neighbours of a vertex (mean 28.3, at most 721); the atoms of a molecule; the sampled neighbours of a seed | `2^20`; 816; 6,574 elements (the last one computed for this proposal; the sources give 1,024 seeds and a fan-out of 10) | [[55]](#ref-55), [[60]](#ref-60), [[18]](#ref-18) |
| Circuit simulation | rows of circuit matrices | heavy tail | a row; in the source matrices a heavy tail up to `10^5` times the average, beyond the 16 reference inputs | `2^24` elements, two exponents (2.1 and 2.65) | [[58]](#ref-58), [[59]](#ref-59) |
| Mixture of experts | tokens per expert (the shape only, no reached call found) | few giant | the tokens routed to an expert, one expert (64 experts) or four experts (256) about 11 times the mean each (assumed) | 524,288 and `2^20` tokens for 64 experts; `2^26` and 503,316,480 for 256 | [[23]](#ref-23), [[25]](#ref-25) |
| Graph analytics | connected components | few giant | the vertices of a component, one holding 97.73 % | 875,713 vertices | [[57]](#ref-57) |

The 16 reference inputs of the review, fifteen real matrices and graphs and the generated `dense2`, are the other kind
of important data: finite element models, a wind tunnel, lattice quantum chromodynamics, a protein, an epidemic model,
economics, a linear program, a circuit, web and social graphs and a dense matrix. They are not tied to one application,
but they show the irregular shapes of real data and are the reference for the generated layouts; the domains of the
matrices are listed in [Table 1](#table-1), and the two graphs of [Table 2](#table-2) are a web and a social network.

## Segment lengths of the important data

This section describes the segment lengths of the important data: first their shapes over all the uses, then the
statistics of the 16 reference inputs, which set the ranges of the generated layouts and the targets of the twins.

### Families of segment lengths

Two kinds of data were analysed: the 16 reference inputs described in [Statistics of the real data
sets](#statistics-of-the-real-data-sets), and the documented uses of segmented reductions in applications, from the
[usage study](usage_pattern_study.md) and the sources of [the regions](#describing-the-points-with-the-generator). Their
segment lengths fall into a few families:

<a id="table-7"></a>**Table 7. Families of segment lengths.** One row per family: the domains and examples where it
occurs, the reference inputs that have it, and how the generator of the proposal produces it.

| Family | Domains and examples | Reference inputs | Generated as |
|---|---|---|---|
| Fixed length | batched sums of 1 or 2 elements (array libraries, network-flow linear programs), embedding bags of recommender models, stencils of PDE solvers, argmax over the vocabulary of a language model, normalization layers of language models, vertical columns of climate models, sequencing reads and quadrature points of finite elements | `dense2`, `conf5_4-8x8-05`, `mc2depi` (practically one length) | a fixed `len`; embedding bags as a discrete histogram of lengths 1 to 100 with equal lengths grouped together |
| Narrow | neighbour lists of molecular dynamics, particle-flow candidates per collision event | `pwtk`, `shipsec1`, `cant`, `consph`, `pdb1HYS` (cv 0.09 to 0.27) | uniform in narrow bounds or lognormal with a small sigma |
| Moderate or lognormal spread | degrees of a protein interaction graph of graph learning (median 15, average 28.3, maximum 721) | `rma10`, `cop20k_A`, `mac_econ_fwd500` (cv 0.55 to 0.72) | lognormal |
| Heavy tail with hubs, maximum 60 to 1,500 times the average | web and social graphs, rows of circuit matrices | `scircuit`, `web-Google`, `soc-LiveJournal1`, `webbase-1M` | truncated power law, exponents 2 to 3.2 (core: 2.1 and 2.65) |
| Many empty segments | objects per collision event (no electron in 83 % of the events), graphs | `web-Google`, `soc-LiveJournal1` (scattered), `cop20k_A` (one run) | a discrete histogram with a share of empty segments |
| A few long or giant segments | tokens per expert of a mixture of experts, the giant connected component of a graph | `rail4284` | lognormal or power law with the top segments holding a given share |
| Small inputs, one call of up to a few thousand elements | pooling of the molecules of a graph neural network, one sampled batch of it | none | lognormal or uniform at the size of the source |

[Tables 6](#table-6) and [18](#table-18) use the short names fixed length, narrow, lognormal, heavy tail, many empty,
few giant and small inputs for these families.

Each family stresses a different part of the cost of a call: short and empty segments the work per segment, heavy tails
and giant segments the balance of the work, long fixed segments the reading of the data, small inputs the fixed cost of
the call. The collections and the usage study show which families occur, but not how often, so every family gets core
points and is judged on its own, without weights by frequency. The average length follows the input size only loosely
(see [Statistics of the real data sets](#statistics-of-the-real-data-sets)), so the two are swept separately.

### Statistics of the real data sets

To choose the parameters of the generated layouts and to fit the twins, this section describes the segment lengths of
the 16 reference inputs: the matrices and the two SNAP graphs above. All values are computed from the row lengths of the
real files, as converted in [Appendix C](#appendix-c-the-real-data-files). [Table 8](#table-8) gives the distribution of
the lengths over the segments, [Table 9](#table-9) the share of the elements by segment length, and the observations
after them set the ranges of the generated layouts.

The columns of [Table 8](#table-8) that need an explanation:

- The percentiles [[42]](#ref-42) are over all segments, including the empty ones; where a percentile falls between two
  neighbouring values, the higher one is taken (no interpolation).
- cv is the coefficient of variation [[43]](#ref-43) of the length: the standard deviation divided by the average.
- Gini is the Gini coefficient [[39]](#ref-39) of the lengths: 0 when all segments have the same length, close to 1
  when a few segments hold most of the elements.
- "Length 1" is the share of the segments of one element.
- "Longest empty run" is the largest number of consecutive empty segments.

<a id="table-8"></a>**Table 8. Distribution of the segment lengths of the reference inputs.** One row per input, sorted
by cv; the columns that need an explanation are explained above.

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
both the segments and the elements: [Table 8](#table-8) describes the segments, and [Table 9](#table-9) shows how the
elements are spread over the segments of different lengths, as the share of the elements, in percent, that lie in the
segments of each length range.

<a id="table-9"></a>**Table 9. Share of the elements by segment length, in percent.** One row per input, in the order of
Table 8; a column is a range of segment lengths (K is 1,024, and each range ends one below the start of the next), and a
cell is the share of the elements of the input that lie in segments of that range; an empty cell is zero, and <1 is
below one percent.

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
of Table 8: the bars are the shares of the segments in the ranges of lengths of Table 9 and, left of them, of the empty
segments (Table 8), and the line is the share of the elements (Table 9); the vertical axis gives both shares in percent.
Opened on its own in a browser ([the figure file](figures/segment_lengths_hist.svg)), the figure shows the values of the
bar or the point under the mouse.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/segment_lengths_hist_dark.svg">
  <img alt="Sixteen small charts, one per reference input: the shares of the segments and of the elements by segment length" src="figures/segment_lengths_hist.svg">
</picture>

Where the bars and the line peak in the same range, the elements are spread over the lengths like the segments, as for
the fixed and narrow lengths of the first eight panels (the inputs with cv up to 0.27). Where the line lies to the right
of the bars, a few long segments hold a large share of the elements, and these elements dominate the work of reading the
data: in `webbase-1M`, 91.6 % of the segments are 1 to 3 elements long but hold only 61.5 % of the elements, while the
segments of 1K to 4K elements, too few to show as bars, hold 5.2 %; in `soc-LiveJournal1` most segments are shorter than
16, but most elements lie in segments of 16 to 255; in `rail4284` the segments peak at 1K to 4K and the elements at 4K
to 16K. The leftmost bar is the share of the empty segments (17.6 % in `cop20k_A`, 11 to 19 % in the two SNAP graphs):
they hold no elements, but each still costs the work of a segment.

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
is `-(α - 1)`, where `α` is the exponent of a power-law tail, estimated in the observations below. The height of a curve
at a length is the share of the segments at least that long: in `soc-LiveJournal1`, 1.1 % of the non-empty segments have
142 elements or more, and the longest has 20,293. `rail4284` lies far to the right: most of its segments are long, and
`webbase-1M` falls sharply at the shortest lengths but keeps a thin tail up to 4,700.

Observations:

- **Averages and sizes.** The averages range from 3 to about 2,600, five of them below 10, and the input sizes from
  about 1 million to 69 million elements; the rank correlation [[44]](#ref-44) between the two is moderate (0.45), so
  the length and the size are swept separately.
- **Spread and empty segments.** Half of the inputs are much narrower than the uniform distribution `[1, 2 * avg]`,
  whose cv is about 0.58: eight have a cv of at most 0.27, three practically a single length. Thirteen inputs have no
  empty segments; the two SNAP graphs have 11 to 19 % of them, in short runs, and `cop20k_A` has 17.6 % in one run.
- **Heavy tails.** Four inputs (`scircuit`, `web-Google`, `soc-LiveJournal1`, `webbase-1M`) have a maximum of 60 to
  1,500 times the average; a maximum likelihood fit of a power law [[8]](#ref-8) to the lengths of at least 10 gives
  exponents from about 2 to 3.4 (a rough estimate); the regions cover exponents 2 to 3.2 (core: 2.1 and 2.65). The Gini
  coefficient tells how much of the elements the long segments hold: `webbase-1M` has an extreme maximum but a moderate
  Gini (0.35), `soc-LiveJournal1` a high one (0.72).
- **What the statistics set.** They set the ranges of the generated layouts and the targets of the twins, but not
  weights by frequency of use, which the collections do not give. The times of inputs generated from fitted
  distributions alone were judged too far from the real ones, most of all for segmented sort (for segmented reduction
  they were acceptable only with a high tolerance) [[35]](#ref-35), [[41]](#ref-41), so the twins also keep the
  placement of the lengths and, as far as the generator can, the correlation of neighbouring lengths ([Table
  12](#table-12)).

## Proposal: benchmark data

### Criteria and options

A benchmark of the algorithm needs segment layouts with the shapes and sizes of the important data described above. Four
ways to provide them were considered ([Table 10](#table-10)).

The strengths and weaknesses in Table 10 are stated against five criteria: the data represent documented uses; a layout
is reproducible on every machine; any size can be measured; no data have to be delivered to the benchmark machines; and
oneDPL and CUB can be given identical inputs.

<a id="table-10"></a>**Table 10. Options for the benchmark data.** One row per option: its strengths and weaknesses
against the criteria above, and the verdict.

| Option | Strengths | Weaknesses | Verdict |
|---|---|---|---|
| Synthetic regimes: lengths drawn from a few distributions, as in ModernGPU and CUB | cheap, any size, easy to reason about | miss the irregular shapes of real data; the times of inputs drawn from fitted distributions differ too much from those of the real inputs, most of all for segmented sort, and for segmented reduction they are acceptable only with a high tolerance (see [Real workloads in the CUB benchmarks](#real-workloads-in-the-cub-benchmarks)) [[35]](#ref-35), [[41]](#ref-41) | not run, except the average-length sweep as the reference curve |
| Real files: the row offsets of matrices and graphs from public collections | real shapes, the common practice of the SpMV literature | one size per file, hundreds of MB to download and convert, few kinds of applications | not run in CI; used to fit and check the twins and on demand |
| Recorded workloads of applications, as planned for the CUB benchmarks | the exact data of the users | not public | not available |
| A generator of segment layouts, each described by one line of text | any shape and size, reproducible from a seed, no data files, the same segments for oneDPL and CUB | imitates real data only up to its parameters | chosen |

The proposal chooses the generator as the only source of the data the benchmarks run in CI ([Generated segment
layouts](#generated-segment-layouts)): its regions describe the documented uses above, the twins of the reference inputs
([Twins of the reference inputs](#twins-of-the-reference-inputs)) and, as the reference of the industry, the
average-length sweep below. Synthetic shapes without a documented use are not run. The real files are not run in CI:
they serve to fit and check the twins and for runs on demand; their format, preparation and delivery are described in
[Appendix C](#appendix-c-the-real-data-files). The generator shares the weakness of the synthetic regimes: its times
need not equal those of real inputs. It is chosen because only it meets all five criteria, because the shapes of its
core points ([Choice of the important points](#choice-of-the-important-points)) come from documented uses and not from a
fit to a family of distributions, and because its twins are checked against their originals ([Twins of the reference
inputs](#twins-of-the-reference-inputs)); the real files stay the reference.

#### Synthetic regimes

The existing oneDPL benchmarks and those of the other libraries draw the lengths from a few distributions. The runner of
the oneDPL suite uses lengths uniform in `1..1024` and, for the offsets overload, also uniform in `1..16`,
`2,048..131,072` and `65,536..262,144`, and a mixture of 95 % short and 5 % very long segments; the CUB benchmarks use
fixed lengths and lengths uniform up to a bound [[31]](#ref-31). These are synthetic shapes without a documented use.
One of them stays: the average-length sweep of ModernGPU [[30]](#ref-30), lengths uniform in `[1, 2 * avg - 1]`
(ModernGPU draws `[1, 2 * avg]`), so that the mean of the distribution is `avg`, for `avg = 2, 5, 10, 20, 50, ...,
500,000` at `2^24` elements (ModernGPU uses 20 million elements and sweeps 10 to 500,000; the proposal adds 2 and 5). It
is the common reference curve of the industry; the averages of the sweep span those of the reference inputs (3 to about
2,600) and beyond, and the generator expresses it as the regions `sweep_avg_2` to `sweep_avg_500000` (role `reference`).

### Generated segment layouts

The 15 real files and the generated `dense2` fix 16 layouts, one size each. The benchmarks also need layouts of any size
and of the shapes that real workloads have, so they generate the segment lengths from short text descriptions. This
section explains why the generator is chosen, how it works, how the benchmark points are chosen and how they are written
down. The real files stay the reference wherever they exist.

#### Why generate instead of shipping files

- **Reproducible from a seed.** A layout is defined by one point of a region, a line of text that includes its seed. The
  same line gives the same segments on every machine and with every compiler and floating-point mode for which `seggen
  --check` passes (the runner skips the generated layouts otherwise; the CUDA build is not checked yet; see
  [Reproducibility](#reproducibility)), so a result can be repeated and two results can be compared.
- **Any size.** The same description works for `2^16` and for `2^28` elements. A data file has one size.
- **No data delivery.** Nothing has to be downloaded, converted or stored. The generator is a header of the benchmark
  sources plus a small tool.
- **The same segments for oneDPL and CUB.** The CUB counterpart of the benchmark is built on the same harness and the
  same generator, so both libraries are timed by the same timer on identical segments (the CUDA build has not been
  checked yet, see [Reproducibility](#reproducibility)); only the temporary memory of CUB is allocated outside the timer
  ([What the time of a call consists of](#what-the-time-of-a-call-consists-of)).
- **Twins of the reference inputs.** For each of the 16 reference inputs the generator produces a fitted copy (a twin,
  see [Twins of the reference inputs](#twins-of-the-reference-inputs)) for runs without the files.

#### The generator and its parameters

The generator makes every layout from a region, one line of text: the input size `n`, the number of segments `m` or the
average length, the bounds of the lengths, a shape (uniform, a discrete histogram, a histogram by powers of two,
lognormal or a truncated power law, optionally with the longest segments holding a given share; a fixed length is
`len=L`), the share of empty segments, the placement along the index (shuffled, sorted, grouped by length, in runs, one
run, a trend of the lengths, a linear change of the density of a class, or correlated neighbours) and a seed. A region
expands into points over a grid made of its explicit lists, its stepped ranges, its ranges with a power-of-two bound,
and its `n`, `m` or `avg`, and one Latin hypercube over its other ranges (see [From regions to
points](#from-regions-to-points)), with the same samples at every point of the grid. The generator draws integers and
performs its few floating-point steps in a fixed order, using only operations that IEEE 754 rounds correctly, the exact
`frexp` and `ldexp`, and its own logarithm and exponential (see [Reproducibility](#reproducibility)), so a point gives
the same segments with every compiler and floating-point mode for which `seggen --check` passes (the CUDA build is not
checked yet).

The keys, the shapes and placements, the expansion into points and the reproducibility are described in [Appendix
A](#appendix-a-the-generator).

#### Choice of the important points

Four rules choose the points that the benchmarks run.

- **Core points decide.** The decision on a change of the implementation rests on the core points. The bounds of [How
  results are judged](#how-results-are-judged) (the geometric means over the set and over each family, and the status of
  every core point against CUB) are computed on them. A core point is one size of a documented use: the size given by
  its source or, where the source gives none, a size chosen at the scale of the application, e.g. a vocabulary of 32,000
  or 128,256 entries for a batch of 64 rows, a batch of about 42,000 collision events or a stencil of about `10^6` rows.
- **Twins and other documented uses give context.** The 16 twins stand for the reference inputs at their own sizes; the
  other documented uses add more sizes and variants of the same kinds of data. They and the other sizes of the core
  regions are bound by the 10 % rule ([How results are judged](#how-results-are-judged)): a result on them explains a
  result on the core set and decides only through that rule.
- **Sizes.** The documented points are mostly run at sizes from `2^16` to `2^26` elements, by factors of 4 or 16. They
  cover three ranges of the size, in which the [time of a call](#what-the-time-of-a-call-consists-of) has different main
  parts: for small inputs a call costs mostly its fixed part; for inputs that fit into the last-level cache, warm runs
  read them from that cache; beyond that cache, reading from memory dominates. The core points add the sizes of their
  uses, from 816 elements to about `5 × 10^8`.
- **No synthetic shapes.** Except the average-length sweep, shapes without a documented use are not run: tuning to
  shapes that no application has would add special cases to the implementation without a benefit to its users.

##### Roles and the core set

Every region is preceded by a comment with what it stands for, its role and its source; for the twins and the sweep, the
source is in the header of their group. The regions files are in [Appendix D](#appendix-d-the-regions-files). The role
says how a result is used.

<a id="table-11"></a>**Table 11. Roles of the regions.** One row per role: what a region of the role stands for and how
its results are used in a decision.

| Role | Meaning | Use in a decision |
|---|---|---|
| `core` | A documented use, chosen to judge the performance, at the sizes of its source or, where the source gives none, at a size chosen at the scale of the application. | Its core points ([Table 18](#table-18)) decide through the bounds; all its points are bound by the 10 % rule. |
| `use` | Another documented use. | Context; bound by the 10 % rule. |
| `twin` | A fitted copy of one of the 16 reference inputs. | Stands for its file; bound by the 10 % rule. |
| `reference` | The average-length sweep of the ModernGPU benchmarks (the reference of the industry, not the 16 reference inputs). | Places the results next to those of other libraries; not judged. |

The full regions file `scripts/segment_regions.txt` has 95 regions and 189 points: 17 `core`, 45 `use`, 16 `twin` and 17
`reference` regions. The core set covers every family of lengths of [Table 7](#table-7) by one to six core regions and
one to seven points ([Table 18](#table-18)).

The core file `scripts/segment_regions_core.txt` holds the `core` regions at the sizes of their core points and the 16
twins: 33 regions and 37 points, i.e. the 21 core points and the 16 twins. The `core` lines are those of the full file
with only `n` (and, for `powerlaw_cap1e5`, the values of `alpha`) narrowed; the other lines are unchanged, so every
point of the core file is the same as in the full file. The fixed-length overloads have their own regions files ([Points
and the core set](#points-and-the-core-set)). The runner takes a regions file by `-g`:

```
./run_compiled_benchmarks.sh -d <onedpl bin dir> -c <cuda bin dir> -a <device> -g segment_regions_core.txt
```

A name without a directory is looked up next to the runner script; the default is `segment_regions.txt`. A single point
can be run with the environment variable `ONEDPLBENCH_SEGMENTS_SPEC`, which takes the third column of `seggen --points`
(the name of the point without its `n`, a colon and the keys without `n`); `n` is the size argument of the benchmark.

##### Twins of the reference inputs

For each of the 16 reference inputs the regions file has a twin: a region with the size (`n`, `m`) of the original and a
fitted shape, used in runs instead of the real files. A twin is fitted to these properties of its input:

- the histogram of the segment lengths by powers of two (`shape=log2hist:...`);
- the share of empty segments (`empty=`);
- the placement of the empty or long segments (`place=run`, `runs` or `linear` with `class=`);
- the correlation of the lengths of neighbouring segments (`place=smooth`, `corr=`).

[Table 12](#table-12) shows how close each twin is to its original: the total variation distance [[46]](#ref-46) between
the histograms of the segments and of the elements by powers of two, and the share of empty segments, the longest run of
empty segments and the correlation of neighbouring lengths (the correlation coefficient of each length with the next
one) of the original and the twin.

<a id="table-12"></a>**Table 12. How close the twins are to their originals.** One row per reference input: the
placement rule of its twin; the total variation distance between the histograms of the segments and of the elements by
powers of two; and, as original / twin, the share of empty segments, the longest run of empty segments and the
correlation of neighbouring lengths. A single value stands for both. 'One length' means that all segments have the same
length, so there is no correlation. Rows are in alphabetical order.

| Input | Placement of the twin | Total variation, segments | Total variation, elements | Empty segments, % | Longest empty run | Neighbour correlation |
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
| `rail4284` | correlated neighbours, a linear change of the density of the long segments | 0.013 | 0.026 | 0 | 0 | 0.55 / 0.20 |
| `rma10` | correlated neighbours | 0.003 | 0.019 | 0 | 0 | 0.85 / 0.83 |
| `scircuit` | shuffled | 0.001 | 0.034 | 0 | 0 | 0.23 / 0.00 |
| `shipsec1` | correlated neighbours | 0.000 | 0.032 | 0 | 0 | 0.88 / 0.85 |
| `soc-LiveJournal1` | correlated neighbours, empty segments in runs | 0.001 | 0.044 | 11.1 / 11.1 | 84 / 11 | 0.39 / 0.26 |
| `web-Google` | empty segments in runs | 0.001 | 0.051 | 19.3 / 19.3 | 9 / 10 | 0.04 / 0.01 |
| `webbase-1M` | correlated neighbours, long segments in runs | 0.001 | 0.019 | 0 | 0 | 0.50 / 0.29 |

The histograms of the segments differ by at most 0.013, i.e. at most 1.3 % of the segments fall into another bucket; the
histograms of the elements differ more, up to 0.074, because a twin reproduces a length only up to its bucket. A twin
does not reproduce a block structure of the original. In a check of all 16 twins against their originals (the 15 real
files and the generated `dense2`), with the median warm times of each twin and of its original measured in the same
rounds on one GPU, only the twins of four inputs, `rail4284`, `rma10`, `soc-LiveJournal1` and `webbase-1M`, differ from
their originals in time beyond the noise of the runs; these four have a block structure (rows that repeat in blocks or
related rows that lie together), which a twin does not reproduce. The other twelve twins are close to their originals. A
twin is therefore only a coarse substitute for its real file; the real files stay the reference.

#### Describing the points with the generator

The offsets data set is the file `scripts/segment_regions.txt` and its core subset `scripts/segment_regions_core.txt`;
every point of the benchmark of the offsets overload comes from a region of one of them, except where the benchmark runs
on the files of the fixed-length overloads ([Points and the core set](#points-and-the-core-set)). See [A
region](#a-region) for the syntax. [Table 13](#table-13) sums up the groups of regions, and [Table 7](#table-7) says how
each family of lengths is generated; the core regions, with the reason and the sources of each, are in [Table
18](#table-18) of [Appendix B](#appendix-b-the-core-regions), and [How to add a region](#how-to-add-a-region) shows how
to add one.

<a id="table-13"></a>**Table 13. Groups of regions.** One row per group of `scripts/segment_regions.txt`: the number of
its regions and their roles.

| Group | Regions | Roles |
|---|---|---|
| The average-length sweep, the reference of the industry | 17 | `reference` |
| Twins of the 16 reference inputs | 16 | `twin` |
| Fixed lengths | 5 | `core`, `use` |
| Narrow lengths | 2 | `core` |
| Short with many empty segments | 5 | `core`, `use` |
| Lognormal-like lengths | 2 | `core`, `use` |
| Heavy tails with hubs | 7 | `core`, `use` |
| Few giant segments | 3 | `core` |
| Orderings of the lengths along the index | 2 | `core`, `use` |
| Small inputs, where a call costs mostly its fixed part | 2 | `core` |
| More fixed lengths: batched sums, embedding features | 2 | `use` |
| Large fixed lengths of HPC reductions | 2 | `use` |
| Directed graphs with many empty in-degrees | 1 | `use` |
| Runs of equal keys, mostly singletons | 2 | `use` |
| Known lengths of real uses | 15 | `core`, `use` |
| Argmax over the vocabulary of a model | 7 | `core`, `use` |
| Fixed sizes of two scientific codes | 5 | `use` |

The group names are the headers of `scripts/segment_regions.txt`, shortened where a header goes on after the name (the
text in parentheses, `of RFC #2901`, and the remark 'more segments than elements possible' after 'Short with many empty
segments'); the groups after the twins are listed in the file under the header 'Kinds of real data'. The groups follow
the headers of the file and are not the families of [Table 7](#table-7): a family can have regions in several groups
(the family fixed length also has regions of the groups 'Orderings of the lengths along the index' and 'Argmax over the
vocabulary of a model'). The fixed-length overloads have their own regions files, with their own groups ([Points and the
core set](#points-and-the-core-set)).

##### How to add a region

1. Decide what the region stands for, its source and its role. A new `core` region needs a documented use, at the sizes
   of that use or, where the source gives none, at a size chosen at the scale of the application.
2. If the region needs a new shape or placement rule, add it to the generator first, together with a new test vector of
   `seggen --check`.
3. Write the line `name: key=value ...` into `scripts/segment_regions.txt`, into the group of similar regions, and give
   it a `seed`. Precede it by a comment `# name: role: why`, with the source in parentheses where there is one; for a
   `core` region whose values the core file narrows the comment says `core at <the narrowed values>`, otherwise `core:`.
4. Run `seggen --expand scripts/segment_regions.txt` and read the points and the dropped ones with their reasons.
5. Run the benchmark on one point, with `ONEDPLBENCH_SEGMENTS_SPEC` set to its spec from `seggen --points`, and check
   `n`, `m`, the share of empty segments, the maximum and the placement against the source.
6. For a `core` region, copy its line with its comment into `segment_regions_core.txt`, narrowing only `n` (and, as for
   `alpha` of `powerlaw_cap1e5`, the values of a list), so that every point stays the same; compare the triples `m`, `n`
   and layout hash that `seggen --hash` lists for the two files (the names differ where the core file narrows `n` to one
   value, e.g. `fixed_1` and `fixed_1.n=2^24`).
7. A region of one length (`len=L`), and a twin of an input of one length (as `twin_dense2` and `twin_conf5_4-8x8-05`),
   also goes into `segment_regions_fixed.txt`, with the same line and the same seed, so that its layouts are the same; a
   core point of the fixed-length benchmarks ([Table 15](#table-15)) also goes into `segment_regions_fixed_core.txt`.
8. For a `core` region, add its row to [Table 18](#table-18), and measure the noise of its points in an A/A run ([How
   results are judged](#how-results-are-judged)).
9. Update the counts of regions, points and test vectors, [Table 13](#table-13) and the copy of the files in [Appendix
   D](#appendix-d-the-regions-files), wherever they occur.

## Proposal: measurement and reporting

### Measurement protocol

- **Timer.** Every call is timed on the host and waits for its completion, so its time includes the fixed cost of the
  call.
- **Repetitions.** One run of a point is one process: 5 warm-up calls (`WARMUP_ITERS`), then a number of timed calls
  that is fixed once, after the warm-up: the target time (3 s, `TARGET_BENCHMARK_TIME`) divided by the mean time of the
  warm-up calls 2 to 5, but at least 1 and at most the option `-i` of the runner (default 100), so that the timed calls
  take about 3 s unless a bound is reached. The result of the run is the median of all its calls but the first, i.e. of
  the last four warm-up calls and the timed ones; the harness also reports the mean and the spread. The number of calls
  that the CSV reports (the column `trial`) is the number of these calls, i.e. 4 plus the timed calls.
- **Cache state.** Cold by default: the benchmarks are built with `CACHE_FLUSHING_LEVEL=1`, the build default of the
  harness, which reads a buffer 40 times the size of the cache that the GPU reports (on the host, a buffer of 4 MB per
  core, at most 256 MB) before every call and so flushes the last-level cache, as NVBench [[64]](#ref-64) and primbench
  [[65]](#ref-65) flush it by default; every call then reads its input from memory, whatever the size of that cache. The
  flush only reads. A flush that writes, as NVBench and primbench do (a memset of a buffer of the size of the L2 cache,
  or of 256 MiB) and as the harness does now (see [Implementation status](#implementation-status)), leaves the cache
  full of modified lines, and the measured call pays for writing them back to memory while it reads its input, for up to
  the size of the cache: a cost that grows with the cache and would bring back into the cold times the difference of the
  caches that the cold state removes ([Normalization of the times across
  devices](#normalization-of-the-times-across-devices)). The lines that a read leaves are clean, and replacing them
  costs nothing. The warm state, a build with `CACHE_FLUSHING_LEVEL=0`, keeps an input that fits into the cache there
  between the calls, as in an application that calls the algorithm repeatedly on the same data; for an input larger than
  the cache both states read from memory and give about the same times (whether an input is larger than the cache
  depends on the device). A third build, `CACHE_FLUSHING_LEVEL=2`, generates the input anew before every call; it is not
  used here. The rules of [How results are judged](#how-results-are-judged) use the cold times; the warm times are only
  reported, and only the weekly full run measures them.
- **Types.** The values are `float`, the default of the harness build (`VALTYPE`). The offsets are `std::uint32_t` when
  the input size and the number of offsets fit into 32 bits, as in most CSR data, which holds for all points of the
  regions files, else of the type `SEGTYPE` (default `std::size_t`); the CSV records the width (`offset_bits`).
- **Included and excluded.** As described in [What the time of a call consists
  of](#what-the-time-of-a-call-consists-of), the compilation of the kernels and the transfers of the data between the
  host and the device are excluded; the preparation on the host, the allocations (for the CUB counterpart, see there),
  the launches and the reads back to the host of the small values that the algorithm needs there are included.
- **Why.** Other harnesses hide the fixed cost by batches of calls; single synchronous calls keep the fixed cost, which
  dominates small inputs. The harnesses of CUB and rocPRIM measure the cold state by default ([Table 4](#table-4);
  NVBench also adds a batch of calls run back to back), and the cold state keeps the times comparable across devices
  whose last-level caches differ in size: a warm input somewhat larger than the cache of one device but not of the
  other is read from memory on the first and from the cache on the second, and near the size of the cache the warm time
  depends on which part of the input stays there between the calls, so it changes with the order of the reads, not only
  with the work. The warm state shows repeated calls on the same data.

### What the time of a call consists of

The time of a call consists of a fixed part (the preparation on the host, the allocation of temporary memory, the kernel
launches, the reads back to the host and the wait for the completion), the reading of the data, from the last-level
cache or from memory, and the computations, which overlap with the reading. The benchmarks measure all of these. They
exclude the compilation of the kernels, which the warm-up calls pay, because it is paid once per application and depends
on the compiler and on the caching of the compiled kernels rather than on the algorithm; and they exclude the transfers
of the data between the host and the device, by keeping the input in the memory of the device, because they depend on
where the application keeps its data and any implementation would pay the same for them. The CUB counterpart takes its
temporary memory from the caller, as the interface of CUB lets an application do, and the benchmark allocates it once,
outside the timed call, so the times of CUB lack this part of the fixed cost.

### Normalization of the times across devices

oneDPL and CUB run on different GPUs, so their raw times compare both the code and the GPU. Decisions use the raw times
([How results are judged](#how-results-are-judged)); next to them the report shows two numbers that separate the speed
of the memory of a GPU from the work of the code:

```
T_norm = T - R(B) + R_ref(B)        E = R(B) / T
```

- `T` is the measured time of a call of oneDPL, the median of a run ([How results are judged](#how-results-are-judged)
  writes it `t_old` or `t_new`, by the version).
- `B = n * sizeof(value) + (m + 1) * sizeof(offset) + m * sizeof(result)` is the number of bytes the call reads and
  writes.
- `R(B)` is the time of an ideal call on the GPU on which oneDPL runs that only moves `B` bytes: one kernel that does
  nothing but read and write them, timed like `T` in the same run, so that it includes the fixed cost of a call.
- `R_ref(B)` is the same on the paired device, the NVIDIA GPU of a comparable class on which the CUB counterpart runs.

The normalized time `T_norm` replaces what even an ideal call needs on the GPU on which oneDPL runs with what it needs
on the paired device, so what is left is the extra work of the code of oneDPL: more kernels, waits, computations; it is
compared with the time of the CUB counterpart on the paired device. The efficiency `E` needs no paired device: 1 means
that the call is as fast as moving its bytes once, 0.5 that it takes twice as long; it can exceed 1 when the input of
the call stays in the cache. Both are approximate: the ideal call `R(B)` profits from the caches of its own GPU, and on
a GPU reading and computing overlap, so a part of the work costs no extra time. Neither enters a rule.

The cold state of the [Measurement protocol](#measurement-protocol) takes one difference of the GPUs out of the raw
times: the size of the last-level cache. A pair of devices may differ in it several times over; in the warm state an
input that fits into the cache of one GPU but not of the other is read from the cache on the first and from memory on
the second, so its times compare the caches rather than the code. In the cold state every call reads its input from
memory on both, so the comparison does not depend on the sizes of their caches, provided that the flush leaves no
modified lines in the cache ([Measurement protocol](#measurement-protocol)): otherwise the call also writes them back,
which takes longer the larger the cache; the speed of the memory and the fixed cost of a call stay in the raw times, and
the normalization above separates the first.

### Metrics and reporting

For every point and device the benchmark reports the median time, the number of calls, the number of segments, the width
of the offsets, the version of the generator and the layout hash ([Reproducibility](#reproducibility)). The report adds
the effective bandwidth `B / T` (`B` is defined in [Normalization of the times across
devices](#normalization-of-the-times-across-devices)) and the ratio to the key-based `reduce_by_segment` on the same
segments (not run yet, see [Implementation status](#implementation-status)). The report gives, per device, the
average-length sweep as a line chart, and the twins of the reference inputs as charts of the ratio to the key-based
`reduce_by_segment` and of the bandwidth, sorted by the average segment length, with the tables of all values. The
report also gives the normalized time and the efficiency of [Normalization of the times across
devices](#normalization-of-the-times-across-devices), the ratio to CUB, the warm times, the estimates of the points and
the thresholds `δ_i` of [How results are judged](#how-results-are-judged).

The key-based `reduce_by_segment` cannot express empty segments, so on inputs with empty rows it produces fewer results
and is excluded from the comparison there.

### How results are judged

Results are judged against the old version of oneDPL, the merge base of the change (for the first version of the
fixed-length overloads, the offsets overload; see [Judging the fixed-length
overloads](#judging-the-fixed-length-overloads)), on the same device: on the core set by the geometric means per family
and over the set, and on every point of a `core`, `use` or `twin` region by a bound on a single point. The items below
define the rounds and the estimate of a point, these bounds, the re-measurement, the handling of failures, the
comparison with CUB, the twins and the other uses, where the rules apply, and the reasons for the bounds.

- **Rounds and a point.** A change is measured in at least 6 rounds, in pairs (an even number of rounds). A round runs
  every point once with the old and once with the new version, each run in its own process: the points in a new random
  order in every round, all drawn from one fixed seed, which the report prints, and the two versions of a point back to
  back, the old one first in one round of a pair and the new one first in the other. Both versions are built with the
  same compiler and options from the same benchmark sources, generator and regions file, so that only the oneDPL headers
  differ (for the first version of the fixed-length overloads, whose old version is the offsets overload, the two
  versions are two benchmarks of the same headers, run on the same regions file), and run on the same device in the same
  job. The estimate of a point `i` is the median of its ratios new / old over its `r_i` rounds (at least 6, and 6 more
  after a re-measurement). The point is significantly slower when at least `ceil(0.8 * r_i)` of its ratios (5 of 6
  rounds) exceed `1 + δ_i`, with `δ_i = max(3 %, 3σ_i)`. `σ_i` is the sample standard deviation of `ln(t_old / t_old')`,
  the logarithm of the ratio of the two runs of the old version (`t_old` and `t_old'`) of a round, over at least 10
  rounds of an A/A run of the point by the same scheme, in which the old version is run against itself; for small `σ_i`
  it equals the relative noise of a ratio. Every A/B run includes the A/A run of the 21 core points (of the 8 core
  points for the fixed-length overloads); the other points, which have none, take `δ_i = 3 %`, which only decides
  whether the report calls a point significantly slower. When `σ_i` of a core point exceeds 5 %, the A/A run of that
  point is repeated in new rounds (at least 10), at most twice, and `σ_i` is taken from the last repetition alone; until
  the repetition ends the verdict of the device is not final. If `σ_i` is still above 5 % after two repetitions, or if
  its old version fails in the A/A run but not in the A/B rounds, so that `σ_i` is undefined, the point is not judged on
  this device: it leaves the means and the CUB rule, stays bound by the 10 % rule, takes `δ_i = 3 %` for the report, and
  the report lists it as a candidate for a review of the core set. If the old version fails in the A/B rounds too, the
  rule of Failures applies. The significantly slower points are reported; the rules below decide, some of them through
  this test.
- **A family.** The geometric mean `G` of the estimates over the core points of each family of lengths ([Table
  18](#table-18)) must not exceed 1.02 by more than its noise: with logarithms, `ln(G) <= ln(1.02) + 3 * sqrt(sum(π/2 *
  σ_i^2 / r_i)) / p` for its `p` points that are still in the means, `π/2 * σ_i^2 / r_i` being the asymptotic variance,
  for normal noise, of the median of the `r_i` logarithms of the ratios of point `i`; the errors of different points are
  taken as independent. So a loss in one family is not hidden by gains in the others.
- **The set.** The geometric mean of the estimates over the 21 core points must not exceed 1.00 by more than its noise,
  computed in the same way, with `p` the number of core points that are still in the means (21 when none has left). The
  families count in proportion to their numbers of points, and the bound per family protects the families with few
  points. A family or the set with no point left in the means is not judged, and the report lists it. The report gives,
  for the set and for every family, the number of its core points that are still in the means.
- **Any single point (the 10 % rule).** No point of a `core`, `use` or `twin` region, at any of its sizes, may be more
  than 10 % slower than in the old version: a point breaks the rule when at least `ceil(0.8 * r_i)` of its ratios exceed
  1.10, which puts its estimate above 1.10 too. The report lists the worst point, the 90th percentile of the estimates
  of these points (the higher neighbouring value, no interpolation, as in [Table 8](#table-8)) and the number of
  significantly slower points.
- **Re-measurement.** All rules are first evaluated on the rounds measured. The points named by the failed rules, i.e.
  every point that breaks the 10 % rule, every core point of a family or of the set that fails, and every point whose
  CUB status changed, are measured once more in 6 new rounds, which are added to their earlier ones (`r_i = 12` when the
  first measurement had 6 rounds); then all rules are evaluated again, and this verdict is final.
- **Failures.** A crash or a timeout of either version on any point is run once more, right after the failure, and the
  repeat takes the place of the failed run in its round; a failed verification is not repeated (a benchmark reports a
  failed verification by the message `FAILED` that it prints to the standard error before it aborts, so the driver of
  the A/B run tells it from a crash by that message, not by the exit status). A failure of the new version that recurs,
  or a failed verification of it, fails the change. The report lists every failure, also one that did not recur. A
  timeout is a process that runs longer than 600 s (the option `-t` of the runner); the verification of
  `reduce_by_segment_offsets` compares every sum with a reference summed in `long double` within a relative 10⁻³, which
  assumes that long sums are formed from partial sums combined in a tree, as parallel implementations do (the input
  values are not negative, so a sum has no cancellation, and an empty segment must give exactly the initial value), and
  fails on a NaN or an infinity. If the old version fails on a point (a crash or a timeout that recurs, or a failed
  verification), whatever the new version does there, the change does not fail through that point: the whole point is
  excluded from every rule and leaves the means, and the report lists it. The number of calls of a version of a point is
  the smallest over its runs in the rounds of the A/B run, the re-measurement included, and counts the four warm-up
  calls. If the old version has fewer than 10 calls, the point is excluded from every rule and leaves the means, like a
  point whose old version failed; if the old version has at least 10 and the new one fewer, the point fails the change:
  the change made it too slow to be measured as before. The report lists both cases. The driver of the A/B run starts
  every run itself, with the benchmark binary and `ONEDPLBENCH_SEGMENTS_SPEC` ([Appendix
  D](#appendix-d-the-regions-files)), or with the runner on a regions file of one point, in a data directory of its own
  for every run, because the runner erases the earlier files of the benchmark in its data directory and, until the
  earlier synthetic regimes are removed from the runner, also measures them; with the runner it passes `-e`, so that a
  failed or skipped run shows in the exit status, and `-t 600`.
- **CUB.** A core point is slower than CUB when its time exceeds that of CUB on the paired device by more than `δ_i`. A
  change must not make slower than CUB a core point that was not slower before: the status of a point changes when
  `t_new > (1 + δ_i) * t_CUB` and `t_old <= (1 + δ_i) * t_CUB` and the point is significantly slower, where `t_old` and
  `t_new` are the medians of the times of the old and the new version over the rounds of the point and `t_CUB` is the
  cold time of its run in the latest weekly full run of the paired device; the number of such points therefore does not
  grow through a significant slowdown. The status depends on the pair of devices, so it is a tripwire, not a property of
  the code. The CUB times are the cold times of the latest weekly full run of the paired device ([Time budget and the
  plan of the measurements](#time-budget-and-the-plan-of-the-measurements)) and lack the allocation of the temporary
  memory (see [What the time of a call consists of](#what-the-time-of-a-call-consists-of)); a point without a CUB time
  (not measured, e.g. `moe_256` at its full size, a failure of CUB, no paired device or a layout hash different from
  that of the oneDPL result) is not judged by this rule, and the report lists it. Points that have a CUB time (for the
  offsets overload the core points and the twins, for the fixed-length overloads their 8 core points), where the time of
  the new version, the median over its rounds, is at least 2× that of CUB, are critical and are addressed first; this
  mark does not enter the verdict, and the points with `n < 2^16` are exempt from it, because their time in oneDPL
  includes the allocation of the temporary memory, which that of CUB does not. The status rule has no such exemption,
  because it needs a significant slowdown of the new version, which the allocation in the time of oneDPL does not cause
  (it is the same in both versions).
- **Twins and other uses.** The twins, the other documented uses and the other sizes of the core regions do not enter
  the means; they are bound only by the 10 % rule, and a doubtful twin result is checked on its real file on demand
  ([Appendix C](#appendix-c-the-real-data-files)). The sweep is reported, not judged.
- **Where the rules apply.** The rules apply in the A/B run of a change of the algorithm, on every device of the run,
  and in the local checks: a change that breaks a bound on any device needs a reason that the reviewers accept. The
  weekly full run compares its times with those of the previous weekly full run and reports the points more than 10 %
  slower; it finds regressions that come from other changes, such as the compiler, the runtime or shared code, and does
  not judge a change. Its list of points is informative, with no noise rule: it triggers a look, not a verdict. A local
  check is advisory: it uses a stored `σ` and does not replace the A/B run.
- **Why these bounds.** 3 % is the floor of `δ_i`: it equals `3σ_i` for `σ_i = 1 %`, a quiet point; `3σ_i` widens it for
  a noisier one. The bounds on the means, 1.02 for a family and 1.00 for the set, are tighter than the 10 % bound for
  one point because a mean of several points is less noisy. The allowance for the noise of a mean keeps a change without
  effect from failing by noise; a family of one point gets the allowance of one point. 10 % for one point is above the
  noise of a point with `σ_i` up to 5 %, and the rule needs at least `ceil(0.8 * r_i)` of the ratios above 1.10, so a
  confirmed loss of that size is real. A gap of 2× to CUB is too large for tuning and points to a structural problem.
  These thresholds are provisional until they are validated (see [Implementation status](#implementation-status)).

## Proposal: benchmarks of the fixed-length overloads

The [RFC](README.md) also defines overloads whose segments all have one length, given by `num_segments` and
`segment_length` instead of offsets ([Fixed-Length Segments](README.md#fixed-length-segments)). The first implementation
of the fixed-length overloads is in progress ([#2951](https://github.com/uxlfoundation/oneDPL/pull/2951)), for the host
and the device policies. This section plans their benchmarks: which segment lengths matter and why, which points are
run, and how they are measured and judged. As the other benchmarks of the suite, they run with the device policy; the
protocol, the report and the rules of [Proposal: measurement and reporting](#proposal-measurement-and-reporting) apply
unless this section says otherwise.

### What the fixed-length overloads change

A layout whose segments all have one length `L` is set by `m` and `L` alone, `n = m * L`. On such a layout a call of a
fixed-length overload differs from a call of the offsets overload in three ways:

- **No offsets are read.** The call moves `B_fixed = n * sizeof(value) + m * sizeof(result)` bytes, `(m + 1) *
  sizeof(offset)` fewer than the `B` of the offsets overload ([Normalization of the times across
  devices](#normalization-of-the-times-across-devices)); for `L = 1` with `float` values and 32-bit offsets this saves a
  third of the traffic (`B_fixed` is two thirds of `B`).
- **The bounds of a segment are computed from its index,** so no work-item has to search for the segment of an element,
  and all segments have the same length, so the work of the segments is balanced.
- **The mapping can be chosen on the host,** before the launch, from `m` and `L`. The RFC names four mappings: a
  work-item, a sub-group, a work-group or several work-groups per segment ([Fixed-Length
  Segments](README.md#fixed-length-segments)). The fixed-size overload of CUB has the same four: a thread, a warp or a
  block per segment, and for a segment of at least the tile of a block two passes with several blocks per segment
  [[76]](#ref-76).

The benchmarks therefore cover every mapping with documented uses, and compare the fixed-length overloads with the
offsets overload on the same layouts, which shows what the known length gains.

### Important segment lengths

A length is important when a documented use has it: an application, a library or a benchmark that reduces segments of
that length, with a source for `L` and for the number of segments or the input size, as for the other points ([Choice of
the important points](#choice-of-the-important-points)); where the source gives no number of segments, it is chosen at
the scale of the application. No synthetic sweep of the length is run: the documented lengths span 1 to 4,194,304.
[Table 14](#table-14) groups them by the class of the length, which suggests the mapping. The bounds of the classes are
approximate: they depend on the sizes of the sub-groups and the work-groups of the device and on the number of elements
a work-item reads, and an implementation may switch elsewhere; the classes only make sure that every mapping has
documented uses.

<a id="table-14"></a>**Table 14. Documented uses of segments of one length, by class of length.** One row per class: the
mapping it suggests, the uses with their lengths, the range of the number of segments over the points, and the regions.

| Length `L` | Mapping | Uses (lengths) | Segments `m` | Regions |
|---|---|---|---|---|
| 1 to 32 | a work-item per segment, or several segments per sub-group | batched sums over a short last axis (1 to 16); columns of network-flow linear programs (2); bilinear regridding (4); stencil rows (3 to 27); embedding features (1 to 27); the cuDF example (25) | 400 to 16,777,216 | `fixed_<L>` of these lengths, `fixed_25_cudf` |
| 33 to 1,024 | a sub-group or a work-group per segment | rows of lattice-QCD matrices (39); vertical columns of climate models (72, 137); sequencing reads (50 to 300); quadrature points of finite elements (64 to 1,000); embedding features (100); normalization layers of language models (512, 768); trials of an information-theory toolkit (500, 1,000); tiles of an analog-hardware simulator (512); the classes of an image classifier (1,000) | 1 to 1,048,576 | `twin_conf5_4-8x8-05`, `column_*`, `reads_*`, `quad_*`, `fixed_100`, `rmsnorm_512`, `rmsnorm_768`, `fixed_jidt_500`, `fixed_jidt_1000`, `fixed_512`, `vocab_1000` |
| 1,025 to 65,536 | a work-group per segment | normalization layers of language models (1,536 to 8,192); argmax over vocabularies (30,522 to 50,257); trials (2,000, 4,000); the dense matrix `dense2` (2,000) | 1 to 2,048 | `rmsnorm_1536` to `rmsnorm_8192`, `vocab_30522`, `vocab_32000`, `vocab_50257`, `fixed_jidt_2000`, `fixed_jidt_4000`, `twin_dense2` |
| above 65,536 | several work-groups per segment | argmax over vocabularies (128,256 to 256,000); slices and correlators of lattice QCD (110,592 to 442,368); an image and an embedding table as one segment (131,072, 196,608); trace columns of a prover (4,194,304) | 1 to 512 | `vocab_128256`, `vocab_151936`, `vocab_256000`, `fixed_slices_*`, `fixed_lattice`, `fixed_image`, `fixed_table`, `fixed_2^22*` |

The uses of the earlier regions are those of [Table 6](#table-6) and of the comments of the regions file ([Appendix
D](#appendix-d-the-regions-files)). The regions added for these benchmarks fill the cases that they missed, long rows in
many segments (`rmsnorm_1536` to `rmsnorm_8192`) and lengths of 33 to 1,024 (`rmsnorm_512`, `rmsnorm_768`, `column_*`,
`reads_*`, `quad_*`), with sources for the number of segments or with sizes at the scale of the application:

- **Normalization layers of language models.** The RMSNorm of the Llama models reduces every token over the hidden size,
  `hidden_states.pow(2).mean(-1)`, and DeepSeek-V3 also normalizes its latent queries and keys and values over 1,536 and
  512 elements [[67]](#ref-67); the hidden sizes of models with an RMSNorm or a LayerNorm are 768 (GPT-2 and BERT-base,
  LayerNorm), 1,600 (GPT-2 XL), 3,584 (Qwen2.5-7B, Gemma-2-9B), 4,096 (Llama-2-7B, Llama-3-8B, Mistral-7B), 4,608
  (Gemma-2-27B), 5,120 (Llama-2-13B), 7,168 (DeepSeek-V3) and 8,192 (Llama-2-70B, Llama-3-70B) [[68]](#ref-68). A call
  takes 2,048 tokens, the smallest of the defaults of `max_num_batched_tokens` that vLLM sets on GPUs (2,048, 8,192 and
  16,384, by the use, the memory and the kind of the device) [[69]](#ref-69) (`rmsnorm_*`).
- **Vertical columns of climate models.** The atmosphere of E3SM integrates the precipitable water of every column by a
  sum over its levels (the 72 levels of one configuration of E3SM), on the 21,600 columns of the `ne30np4.pg2` grid
  [[70]](#ref-70) (`column_72`); the IFS and ERA5 have 137 model levels and vertical integrals among their parameters,
  on the 1,440 longitudes and 721 latitudes (from −90° to +90°) of the 0.25° grid of ERA5 [[71]](#ref-71)
  (`column_137`).
- **Sequencing reads.** FastQC computes the mean quality of every read over its bases [[72]](#ref-72), and the sequencer
  gives reads of 50, 100, 150 and 300 bases [[73]](#ref-73); 65,536 reads per call is our choice (`reads_*`).
- **Quadrature points of finite elements.** MFEM computes the error of every element by a sum over its quadrature points
  [[74]](#ref-74); the bake-off problems of CEED use `q = p + 2` points per direction, i.e. 64, 512 and 1,000 points per
  hexahedron for the orders 2, 6 and 8, and their benchmark script runs up to `2^18`, `2^13` and `2^12` elements on one
  process at these orders [[75]](#ref-75) (`quad_*`).

**Real data.** A layout of one length is set by `m` and `L` alone, so a region with the `m` and `L` of a documented use
reproduces its layout exactly, not as a fit; real files add only their values, which do not change the time of a sum
(see [Open Questions](#open-questions)). Of the 15 real reference inputs, only `conf5_4-8x8-05` has rows of one length;
the other lattice-QCD matrices of its group, e.g. `conf5_0-4x4-10` and `conf6_0-4x4-30` with 3,072 rows and
`conf6_0-8x8-30` with 49,152 rows, also have 39 entries in every row [[12]](#ref-12); `mc2depi` (cv 0.02) and the others
do not, and the 16th, `dense2`, is generated.

### Points and the core set

- **Points.** These benchmarks have a data set of their own, `scripts/segment_regions_fixed.txt`: 57 regions and 100
  points whose segments all have one length, `n = m * L`. It holds copies of the 36 regions of one length (79 points)
  and of the twins of `dense2` and `conf5_4-8x8-05` (2 points) of `scripts/segment_regions.txt`, with the same region
  lines and so the same layouts, and the 19 regions added for these benchmarks (19 points). The 100 points fall into the
  four classes of [Table 14](#table-14), 40, 21, 20 and 19 of them. The core region `order_grouped` of the offsets
  overload is not in the file: it puts the 26 embedding features, of 12 different lengths, into one call. The roles are
  `core` for the 7 regions with the 8 core points, `twin` for the two twins and `use` for the others.
- **The core set.** These benchmarks have their own core set of 8 points ([Table 15](#table-15)); the core set of the
  offsets overload does not change. It holds the 6 core points of the offsets overload whose segments have one length
  and two documented uses for the classes and shapes those miss: `reads_150` for the class 33 to 1,024, and
  `rmsnorm_4096` for long rows in many segments. `reads_150` is one of the four read lengths of the sequencer (50, 100,
  150 and 300 bases), a use that the offsets set does not have. Every class has at least one core point. The core file
  `scripts/segment_regions_fixed_core.txt` holds the 8 core points and two documented uses at exact sizes, `fixed_table`
  (one segment) and `fixed_2^22_m96` (the largest input): 9 regions, 10 points. `fixed_2^22_m96` is there for the local
  checks and the runs on demand (it is also one of the 100 points of an A/B run); the weekly full run leaves it out
  ([Time budget and the plan of the measurements](#time-budget-and-the-plan-of-the-measurements)).

<a id="table-15"></a>**Table 15. The core set of the fixed-length benchmarks.** One row per point: its length, number of
segments and input size, the class of the length and the use. The names are those of `segment_regions_fixed.txt`; in the
core file a region with one value of `n` has no `.n=` suffix (e.g. `fixed_1`).

| Point | `L` | `m` | `n` | Class | Use |
|---|---|---|---|---|---|
| `fixed_1.n=2^24` | 1 | 16,777,216 | `2^24` | 1 to 32 | batched sums of one element |
| `fixed_2.n=2^20` | 2 | 524,288 | `2^20` | 1 to 32 | two elements per segment |
| `fixed_2.n=2000000` | 2 | 1,000,000 | 2,000,000 | 1 to 32 | a sum over a last axis of two elements, a million segments |
| `fixed_7.n=7340032` | 7 | 1,048,576 | 7,340,032 | 1 to 32 | rows of a 7-point 3D stencil |
| `reads_150` | 150 | 65,536 | 9,830,400 | 33 to 1,024 | the mean quality of sequencing reads |
| `rmsnorm_4096` | 4,096 | 2,048 | 8,388,608 | 1,025 to 65,536 | the normalization layers of Llama and Mistral models |
| `vocab_32000.n=2048000` | 32,000 | 64 | 2,048,000 | 1,025 to 65,536 | argmax over the vocabulary of Llama-2 |
| `vocab_128256.n=8208384` | 128,256 | 64 | 8,208,384 | above 65,536 | argmax over the vocabulary of Llama-3 |

### Measurement of the fixed-length overloads

- **Protocol.** The protocol of [Measurement protocol](#measurement-protocol), with the device policy: cold by default
  and also warm in the weekly full run, the same harness, generator and values, so that the fixed-length overloads, the
  offsets overload and CUB read identical inputs. As for the offsets, `num_segments` and `segment_length` are passed in
  32 bits when the input size fits into 32 bits, else in 64 bits (all 100 points fit into 32 bits); the CSV records the
  width. The benchmark verifies its result as `reduce_by_segment_offsets` does (the same reference, tolerance and NaN
  rule; the reference sums the segments of the layout).
- **Comparisons.** The fixed-length overload is compared with the offsets overload on the same layout, by running the
  benchmark of the offsets overload on the same regions file (`-g segment_regions_fixed.txt`) in the runs of [Time
  budget and the plan of the measurements](#time-budget-and-the-plan-of-the-measurements); this shows what the known
  length gains and how much the offsets overload loses on segments of one length. On the 9 points of the weekly run it
  is also compared with the fixed-size `cub::DeviceSegmentedReduce::Reduce(..., num_segments, segment_size, ...)` on the
  paired device. CUB has this overload since CCCL 3.1, so the CUB counterpart needs CCCL 3.1 or later; CUB takes a
  64-bit count and an `int` length [[76]](#ref-76). The own benchmark of this overload in CUB runs the lengths `2^0` to
  `2^16` at `2^16` to `2^28` elements, one call per sample, and counts the same bytes, the input and the results
  [[76]](#ref-76); its numbers are comparable with ours only through the same caveats as in [How the libraries measure
  segmented reduction](#how-the-libraries-measure-segmented-reduction).
- **One segment.** On the points with `m = 1` (`fixed_image`, `fixed_table`, one row of every `vocab_*` and `fixed_2^22`
  at `2^22`) the call is also compared with `oneapi::dpl::reduce` over the whole input, the `reduce` benchmark of the
  suite on the same size: a call with one segment is a full reduction and should not be slower than it. The ratio is
  reported, not judged.
- **Metrics.** The effective bandwidth is `B_fixed / T`, and the normalization of [Normalization of the times across
  devices](#normalization-of-the-times-across-devices) uses `B_fixed` in place of `B`.
- **Not benchmarked.** Every point has `n = m * L`. A last segment that crosses the end of the input, segments beyond
  it, `num_segments <= 0`, `segment_length < 0` and `segment_length == 0` follow the semantics of the RFC ([Types and
  Negative Values](README.md#num_segments-and-segment_length-types-and-negative-values) and [Bounding Input and Negative
  Offsets](README.md#bounding-input-and-negative-offsets)) and are checked by the tests of the implementation, not by
  these benchmarks; their cost is a few comparisons on the host.

### Judging the fixed-length overloads

- **The rules.** The rules of [How results are judged](#how-results-are-judged) apply with [Table 15](#table-15) as the
  core set. Every A/B run of the fixed-length benchmarks includes the A/A run of their 8 core points; where the rules
  say 21, read 8. The other points take `δ_i = 3 %`. All 8 core points belong to the family fixed length of [Table
  7](#table-7) ([Table 15](#table-15) is their list), so the bound on the set (1.00, stricter than the 1.02 of a family)
  is the mean bound that decides for the later versions; the CUB rule and the 2× mark apply to these 8 points; the other
  points are bound by the 10 % rule. The classes are not bounded separately: they have 1 to 4 core points, too few for a
  mean of their own; a loss in one class shows in the mean of the set, and a loss of one point beyond 10 % is caught by
  the 10 % rule.
- **The first version.** The first device version of these overloads has no old version: the offsets overload takes the
  place of the old version in every rule that needs one: the rounds, the call count, the failures, the re-measurement,
  the 10 % rule and the CUB rule (`t_old` is the median time of the offsets overload on the same regions file). `σ_i`
  comes from the A/A run of the offsets overload, the old version, on the 8 core points; the rules of the A/A run apply
  unchanged, including an old version that fails in it. The first version is accepted when no rule of Failures fails it
  (a crash or a timeout that recurs, a failed verification, or fewer than 10 calls where the offsets overload has at
  least 10), it is significantly slower than the offsets overload on none of the 8 core points (the test of [Rounds and
  a point](#how-results-are-judged)), and it breaks the 10 % rule on no point, a core point included; this covers the
  CUB rule, whose change of status needs a significant slowdown. A core point that is significantly slower than the
  offsets overload, and every point that breaks the 10 % rule, is measured once more in 6 new rounds, the tests are
  applied again to the 12 rounds, and this verdict is final. A core point that is not judged on this device is bound by
  the 10 % rule only. The 2× mark against CUB is reported as for the later versions, on the 8 core points;
  `fixed_table`, which also has a CUB time, is not marked. The mean bounds do not apply to the first version. The later
  versions are judged against their old version, by all the rules.
- **Runs.** As another algorithm of the suite, the benchmark has its own share of the time budget; its weekly full run
  and its A/B run are planned in [Time budget and the plan of the
  measurements](#time-budget-and-the-plan-of-the-measurements). The A/B run of the first version also measures the
  offsets overload on the 100 points, as its old version; that of a later version does not measure it.
- **Results.** They have the form of those of the offsets benchmark, with the widths of `num_segments` and
  `segment_length` in place of that of the offsets; the report gives, on every point where both were measured, the ratio
  of the time of the fixed-length overload to that of the offsets overload (the same direction as new / old).

## What is added and what runs where

### What is added

The benchmark suite gets, next to its existing benchmarks:

- the generator of segment layouts, a C++ header shared by the oneDPL and the CUB benchmarks, and `seggen`, a C++ tool
  built with the benchmarks (a CMake target next to them), that lists the points and checks the reproducibility;
- the regions files of the offsets overload, `scripts/segment_regions.txt` (all 189 points) and
  `scripts/segment_regions_core.txt` (the core points and the twins, 37 points), and those of the fixed-length
  overloads, `scripts/segment_regions_fixed.txt` (100 points) and `scripts/segment_regions_fixed_core.txt` (10 points),
  selected by the option `-g` of the runner;
- the benchmark `reduce_by_segment_offsets` and its CUB counterpart on the generated layouts;
- the report of the results described in [Metrics and reporting](#metrics-and-reporting).

The benchmarks of the fixed-length overloads, which run on their own two files, are planned: see [Implementation
status](#implementation-status).

### Time budget and the plan of the measurements

The full run of the benchmark suite measures all its benchmarks, N of them. The measurements of one algorithm are
planned to fit into 1/N of the measurement time of the full run, i.e. about the time of an average benchmark, the warm
and the cold passes together. In the configuration of the full run (the warm and the cold builds of the suite, run with
the default options of the runner), the cost of a point is expected to be mostly fixed: the generation of the layout,
the transfers, the verification and, in the cold state, the flush of the cache before every call are expected to cost
more than the timed calls themselves, so the number of points should set the time more than their sizes, except for the
largest points. The plan is:

- **The weekly full run** measures the core file of the offsets overload without its largest point, `moe_256` at
  503,316,480 elements, whose preparation costs most; it thus covers 20 of the 21 core points, and `moe_256` at its full
  size is measured in A/B runs. It measures the cold and the warm state: 36 cold and 36 warm measurements (the 20 core
  points and the 16 twins), expected to fit the budget. The weekly full run of the paired device measures the CUB
  counterpart on the same points, which gives the CUB times of [How results are judged](#how-results-are-judged).
- **The benchmarks of the fixed-length overloads** ([Benchmarks of the fixed-length
  overloads](#proposal-benchmarks-of-the-fixed-length-overloads)) are measured weekly on their core file without
  `fixed_2^22_m96`, the largest input: 9 points (the 8 core points and `fixed_table`), cold and warm, with the CUB
  fixed-size counterpart on the same 9 points on the paired device, which gives the CUB times of [Judging the
  fixed-length overloads](#judging-the-fixed-length-overloads), and the offsets overload on the same 9 points, cold.
- **An A/B run** of a change of the algorithm runs the benchmark of every overload that the change touches (both, for a
  change of code they share), each on its own data set, and does not use the budget of the suite: for the offsets
  overload all 189 points in the cold state, with the A/A run of its 21 core points; for the fixed-length overloads all
  100 points in the cold state, with the A/A run of the old version on their 8 core points and the comparison with
  `reduce` on the points with one segment (for their first version the old version is the offsets overload, which is
  therefore measured on the 100 points). In every benchmark the old and the new version are measured in at least 6
  rounds in pairs, and the points named by the failed rules of [How results are judged](#how-results-are-judged) are
  measured once more in 6 new rounds.
- **Local checks** use the core file of the overload that the change touches with the same rules and the `σ` of the last
  A/A run of the device; for the first version of the fixed-length overloads the old version is the offsets overload,
  run on the same core file.
- The budget is checked by measuring the cost of every point in the configuration of the full run on every device of the
  full run, and the selection is revised when the suite or the costs change.

### Implementation status

Implemented in the benchmark sources:

- the generator, a C++ header shared by the oneDPL and the CUB benchmarks, and the C++ tool `seggen` (`--expand`,
  `--points`, `--check`, `--vectors`, `--hash`), built with the benchmarks;
- the regions files of both data sets, `scripts/segment_regions.txt` and `scripts/segment_regions_core.txt` for the
  offsets overload, `scripts/segment_regions_fixed.txt` and `scripts/segment_regions_fixed_core.txt` for the
  fixed-length overloads, with the runner option `-g`;
- the benchmark `reduce_by_segment_offsets` and its CUB counterpart on the generated layouts, in the warm and the cold
  builds of the suite, with 32-bit offsets where they fit;
- the runner options `-t` (the limit of the time of a process) and `-e` (a failed or skipped run sets the exit status);
- the report `scripts/segments_report.py`: one table of the generated points with the ratios oneDPL / CUB, new / old
  (the column `target/base`) and to another algorithm on the same points, computed only on equal layouts, and their
  geometric means per role.

Prototyped outside the proposed suite:

- the file mode of the `reduce_by_segment` and `reduce_by_segment_offsets` benchmarks with the conversion of the real
  data sets, on which the twins were fitted and checked;
- the report of the results with the charts and the effective bandwidth.

Not done yet:

- the check of the reproducibility in the CUDA build (see [Reproducibility](#reproducibility));
- the read kernel `R(B)` of the [normalization](#normalization-of-the-times-across-devices), without which the report
  gives no normalized times and no efficiency;
- the runs of the key-based `reduce_by_segment` on the generated layouts for the ratio of [Metrics and
  reporting](#metrics-and-reporting);
- an input of the CI workflow that passes the regions file, with one data directory for every regions file (the runner
  erases the earlier files of the benchmark in its data directory), and a way to leave out the largest point of each
  core file in the weekly full run (another regions file or a size limit); until then the weekly full run measures the
  full file of the offsets overload (189 points);
- a driver of the A/B run: the rounds in pairs with the seed of the order, the A/A run of the core points that gives
  `σ_i`, the 6 new rounds, the repetitions of the A/A run of a noisy core point and of a crash or a timeout, and telling
  a failed verification from a crash by the message `FAILED`;
- the evaluation of the rules of [How results are judged](#how-results-are-judged) in the report, with the CUB status of
  the core points and the warm times;
- the flush by reading of the [Measurement protocol](#measurement-protocol): the harness now writes its buffer (it adds
  a number to every element), so the cold times, of oneDPL and of the CUB counterpart alike, include the write-back of
  up to the size of the cache; until then the cold times of a pair of devices whose caches differ in size are biased
  against the device with the larger cache, most for the inputs of up to a few times the size of the cache;
- the cold state as the default of the A/B runs in CI: a manual run of the CI workflow measures warm unless its input
  `cache_mode` says otherwise (the weekly scheduled run measures both states);
- the validation of the thresholds, provisional until then: the distribution of `σ_i` from A/A runs on every device, 20
  runs of a change without effect, whose new version is a rebuild of the old one, not the same binary (at most one of
  them failing, the observed share reported with its interval), and runs with an artificial slowdown of 2, 5 and 10 %
  (the share that has to be detected is stated before the runs), both shares counted on the final verdict, after the
  re-measurement;
- the weekly comparison with the previous weekly full run and its list of points more than 10 % slower;
- the table of the paired devices and the lookup of the CUB times of the weekly full run by the A/B run;
- the local-check mode that uses the stored `σ`;
- the check of the budget: the measured cost of every point in the configuration of the full run on every device, and
  the estimate of the time of an A/B run;
- the removal of the earlier synthetic regimes from the runner (`run_compiled_benchmarks.sh`);
- the benchmarks of the fixed-length overloads ([Benchmarks of the fixed-length
  overloads](#proposal-benchmarks-of-the-fixed-length-overloads)): the benchmark with its CUB counterpart (CCCL 3.1 or
  later in the CUDA build) and the comparison with `reduce` on the points with one segment.

## Open Questions

- Whether the file mode of [Appendix C](#appendix-c-the-real-data-files) should become part of the suite for runs on
  demand, with the review of the licences of the SuiteSparse and SNAP data for their download on the benchmark machines.
- Whether the weekly full run should also measure the full files (189 points of the offsets overload, 100 of the
  fixed-length overloads), although this exceeds the budget of one algorithm.
- What to drop first if the measured cost on a device exceeds the budget, e.g. the warm pass or the twins.
- How often to repeat the A/A run that gives the stored `σ` of a local check, e.g. after a change of the device driver,
  the runtime or the compiler, how old that `σ` may be, and what a local check does on a device without an A/A run.
- Which changes need an A/B run, e.g. whether a change of a brick shared with other algorithms does, and who starts it.
- Who reviews a change of the core set, since a new core point or a changed size changes the baseline of every later A/B
  run, and who maintains the table of the paired devices.
- Whether the weekly full run should also compare with a fixed reference version, so that changes accepted one by one
  with a small loss in a family do not add up unseen, and how it treats a point that is absent in the previous weekly
  full run or whose parameters changed.
- Whether to extend the reference inputs beyond the Williams / Bell–Garland matrices, e.g. to a sample of the
  SuiteSparse collection, or to the whole collection as in [[15]](#ref-15).
- Which value types (`double`, integer types) to measure besides `float`.
- Whether the same layouts should also drive the benchmarks of the host policies.
- Whether to take the values of the real inputs from the matrices instead of generating them: for a sum of
  floating-point values it does not change the performance, but for operations whose work depends on the values (e.g.
  the minimum with its position) it may.
- Whether to accept the parameters that the regions file marks as assumptions, e.g. the load imbalance of a mixture of
  experts.
- Whether to keep the mixture of experts, whose segments are documented but on which no reached call of a segmented
  reduction was found (see [Important uses and their data](#important-uses-and-their-data)).

## Appendix A: the generator

This appendix sums up the generator; the header `include/onedplbench/segment_generator.hpp` of the benchmark sources
holds the full rules.

### A region

A region is one line of a regions file of the benchmarks (e.g. `scripts/segment_regions.txt`):

```
name: key=value key=value ...
```

`#` starts a comment up to the end of the line. Comments and blank lines are dropped before the regions are read, so
they never change the points. A key written twice in a region keeps its last value. Every value except those of `len=`
and `shape=` (kept as text) and of `seed=` and `k=` (always one value) may be a single value, a list or a range (see
"From regions to points" below).

<a id="table-16"></a>**Table 16. The keys of a region.** One row per key: what it sets.

| Key | Meaning |
|---|---|
| `n=` | Input size, the number of elements. |
| `m=` or `avg=` | The number of segments or the average length; one of them. With `shape=discrete` both may be left out, then the number of segments follows from `n`, `empty` and the mean of the listed lengths. |
| `len=LO..HI` | Hard bounds of the lengths. One value, e.g. `len=2`, means that every length is that value. Without it, a non-empty segment has between 1 and `2^40` elements. |
| `shape=` | The distribution of the lengths ([Shapes and placements](#shapes-and-placements)); the default is `uniform`. |
| `empty=` | The share of empty segments; the default is 0. |
| `top=`, `top_share=` | Exactly `top` segments, whose lengths differ by at most one and may lie outside the bounds of `len`, hold the share `top_share` of all elements. |
| `place=` | Rules that set the order of the lengths along the index, written as a comma-separated list and applied in the given order, after the lengths have been shuffled once; the default is `shuffle` ([Shapes and placements](#shapes-and-placements)). |
| `class=` | The segments that the `run`, `runs` and `linear` rules act on: `empty` (length 0, the default), `short` (1 to 511), `long` (512 or more) or a range `LO-HI` (with a hyphen). |
| `type=` | The value type; only recorded. |
| `seed=` | The seed of the random numbers; required. |
| `alpha=`, `sigma=`, `median=`, `slope=`, `at=`, `mean=`, `f0=`, `f1=`, `corr=` | The parameters of a shape or a placement ([Table 17](#table-17)). |
| `k=` | The number of Latin hypercube samples (see below); 4 by default. |

### Shapes and placements

A shape says how the lengths are drawn, a placement says in which order they lie along the index; `empty=` and `top=`
act in addition to the shape ([Table 16](#table-16)).

<a id="table-17"></a>**Table 17. Shapes and placements.** One row per rule of `shape=` or `place=`: its parameters, with
the default of a parameter in parentheses, and what it does.

| Rule | Kind | Parameters | What it does |
|---|---|---|---|
| `uniform` | shape (the default) | | Every length in `[LO, HI]` is equally likely. |
| `log2hist:K=W,...` | shape | | A length falls into bucket K, `[2^(K-1), 2^K - 1]`, with the relative weight `W`; the bucket is cut to the bounds of `len`, and the length is uniform inside it. K is from 1 to 62; a weight for K = 0 is accepted and ignored (empty segments come from `empty=`). The twins use this shape. |
| `powerlaw` | shape | `alpha` (2) | A truncated Pareto tail [[8]](#ref-8): the share of the lengths of at least `x` falls like `x^(1 - alpha)` on `[a, HI + 1)`, where the lower end `a` is chosen so that the mean of the segments that are neither empty nor `top=` segments is about their average length (without `empty=` and `top=`, the average length). |
| `lognormal` | shape | `sigma` (required), `median` | The logarithm of the length is normally distributed; by default the median is `mu / exp(sigma^2 / 2)`, where `mu` is the mean length of the segments that are neither empty nor `top=` segments (without `empty=` and `top=`, the average length), so that the mean of these segments is about `mu`; draws outside the bounds are redrawn. |
| `discrete:L=W,...` | shape | | Lengths `L` with the weights `W`; if the lengths do not sum to `n`, whole segments move to the neighbouring listed lengths until they do; a remainder smaller than every such move goes to one segment. |
| `shuffle` | placement | | Random order. |
| `sorted_asc`, `sorted_desc` | placement | | Ordered by length. |
| `grouped` | placement | | Equal lengths lie next to each other; the groups follow the order in which their lengths first occur in the sequence before this rule (the shuffled draw if it is the first rule). |
| `trend` | placement | `slope` (1) | The lengths rise (`slope > 0`) or fall (`slope < 0`) along the index; a slope of 1 or -1 gives a sorted order, smaller absolute values a noisier one. |
| `run` | placement | `at` (0.5), `class` | The segments of the class form one run, starting at the position `at` (0 to 1) along the index. |
| `runs` | placement | `mean` (8), `class` | The segments of the class form runs whose mean length is `mean`, at random positions. |
| `linear` | placement | `f0`, `f1` (both 1), `class` | The density of the class changes linearly along the index, in the ratio `f0` : `f1` from the start to the end. |
| `smooth` | placement | `corr` (0.9) | The lengths follow the ranks of a hidden sequence in which each value is `corr` times the previous one plus a random part, so neighbouring lengths are similar; `corr` is the correlation of neighbouring values of this sequence, not of the lengths: the rank correlation of neighbouring lengths is slightly smaller than `corr`. |

### From regions to points

A region expands into points in two steps. First, every explicit list `{x,y}`, every range with a step or a count (`*k`,
`+k`, and `/k` for `k` evenly spaced values) and every range without a step whose bound is written as `2^K` (it doubles
from point to point) becomes an axis of a grid, and so does every other range without a step of `n`, `m` or `avg` (it
takes 8 evenly spaced values, rounded to the nearest integers for `n` and `m`, repeated values dropped); every
combination of the values of the axes is a point. Second, every other range without a step is covered by one Latin
hypercube of `k` samples [[1]](#ref-1), the same samples at every point of the grid, so that a curve over `n` keeps its
shape. A range whose lower bound is positive and whose upper bound is at least 8 times the lower one is sampled on a log
scale, any other range on a linear scale. Points that cannot be built, e.g. with fewer elements than the non-empty
segments need, are dropped with the reason (`seggen --expand` prints them as `DROPPED` lines); the runner counts every
dropped point as a failed invocation, so a regions file of the suite must have none. A point is named after its region,
followed by `.key=value` for every key that varies (in the alphabetical order of the keys; an integer that is a power of
two from 256 up is written as `2^K`, e.g. 524,288 as `2^19`, any other number in decimal), e.g. `narrow_md.n=2^24` or
`powerlaw_cap1e5.alpha=2.1`; the runner writes one CSV file per point name without `n`, `<benchmark>_gen_<point>.csv`
with `=` written as `-` and `-cub` appended for the CUB counterpart, so all sizes of a point share a file; the files lie
in the subdirectory `generated/` of the data, so that they stay out of the reports of the suite. `seggen --expand`
prints these names, and `seggen --points` prints for every point its name without `n`, its `n` and its spec, the value
of `ONEDPLBENCH_SEGMENTS_SPEC`. A malformed value, a range whose step cannot reach its end (e.g. `*1`) and more than
4,096 values of a range with a step are errors. An unknown key, a missing `n=` or `seed=`, both `m=` and `avg=` (or
neither, except with `shape=discrete`), a list or a range as `seed=` or `k=`, `k` below 1, a share or a position outside
its range (`empty` outside [0, 1), `top_share`, `at` and `corr` outside [0, 1], `slope` outside [-1, 1]), `top=` without
`m=` or `avg=`, a `lognormal` without `sigma=` and a `powerlaw` with `alpha` of 1 or less are errors too. A number is
plain decimal text: digits, one optional sign, a point and an exponent; a value, a bound or a step may also be written
`2^K` with K from 0 to 62. `inf`, `nan`, hexadecimal numbers and numbers too large to represent are errors, in the
weights of `log2hist` and `discrete` too (these take decimal text only). `n=`, `m=`, `top=`, `seed=` and `k=` need whole
numbers; a number written with a point or an exponent must also be below 9.2e18 (`1e6` is accepted, `100.7` and `1e19`
are not). Every error of a value or a range names the region and the key. The name of a region consists of letters,
digits, `_`, `^` and `-`, and a name used twice in a file is an error.

### Reproducibility

The same seed must give the same segments with every compiler and floating-point mode the benchmarks are built with,
because the oneDPL and the CUB benchmarks are built by different compilers. The random numbers come from `xoshiro256**`
[[21]](#ref-21), seeded by splitmix64 [[45]](#ref-45); a bounded integer is drawn by Lemire's method [[20]](#ref-20);
the few steps with real numbers keep a fixed order of operations and use only operations that IEEE 754 rounds correctly
and the exact `frexp` and `ldexp`, with the generator's own logarithm and exponential. For `uniform`, `powerlaw` and
`lognormal`, the drawn lengths are scaled to the sum `n` in exact integer arithmetic: by rounding their running sum, so
that every length is the floor or the ceiling of its exact share, then clamped to the bounds of `len`, the difference
being spread over the segments that can still move (`discrete` moves whole segments to the neighbouring listed lengths,
and `log2hist` moves single elements inside the bounds of the buckets, falling back to this rule only if that is not
enough). Before the generated layouts of a benchmark are run, `seggen --check` compares the SHA-256 of the layouts of 20
test vectors with values built into the tool, and the runner skips the generated layouts if they differ. An independent
Python implementation of the generator and the builds with several compilers gave byte-identical layouts; the CUDA build
is not checked yet. The pragmas of the generator do not stop the fast floating-point models of clang-based compilers
from contracting a multiply and an add into one fused operation, so every result records the version of the generator
(now 2) and the layout hash, a 64-bit FNV-1a hash of the offsets, which `seggen --hash` also lists for a regions file;
the report compares only results with equal hashes.

## Appendix B: the core regions

The regions file of the offsets benchmark holds all 95 regions, each preceded by a comment with what it stands for, its
role and its source; the whole file is in [Appendix D](#appendix-d-the-regions-files). The table lists the 17 core
regions, on which the performance is judged; the column "Core points" names their 21 core points as `seggen --expand`
prints them for this file.

<a id="table-18"></a>**Table 18. The core regions.** One row per core region: its family of lengths, its sizes in the
regions file, its core points, why it is there, and its sources.

| Region | Family | Sizes | Core points | Why this region | Sources |
|---|---|---|---|---|---|
| `fixed_1` | fixed length | `2^16`, `2^20`, `2^24` | `fixed_1.n=2^24` | Every segment has one element (16.8 million segments at `2^24`): batched sums of this shape are reported slow by CuPy users; 11 of the 26 embedding features of the MLPerf recommendation benchmark also have length 1. | [[47]](#ref-47), [[48]](#ref-48), [[49]](#ref-49) |
| `fixed_2` | fixed length | `2^16`, `2^20`, 2,000,000, `2^24` | `fixed_2.n=2^20`, `fixed_2.n=2000000` | Two elements per segment, a million segments at 2,000,000 elements: a sum over the last axis was reported much slower than a manual add; the columns of the node-arc incidence matrices of network-flow linear programs also have exactly 2 entries, and the solver of linear programs of cuOpt on the GPU (PDLP) reduces its constraint matrix column by column when it scales it (with a kernel of its own, not with a segmented reduction of CUB). | [[50]](#ref-50), [[51]](#ref-51) |
| `narrow_md` | narrow | `2^20 – 2^26` | `narrow_md.n=2^24` | Neighbour lists of molecular dynamics: every atom of the rhodopsin benchmark has about 752 neighbours within the neighbour-list distance (cutoff plus skin), almost all lists of the same length (cv 0.03). | [[52]](#ref-52) |
| `narrow_pf` | narrow | `2^20 – 2^26` | `narrow_pf.n=2^26` | Particle-flow candidates per collision event of CMS open data (mean 1,606, cv 0.18), summed per event; `2^26` elements are a batch of about 42,000 events (the file holds 395,138). | [[53]](#ref-53), [[26]](#ref-26) |
| `hep_muons` | many empty | `2^16 – 2^22` | `hep_muons.n=2^18` | Muons per event: mean 1.27, 0.7 % empty; most segments have one element. | [[54]](#ref-54) |
| `hep_electrons` | many empty | `2^16 – 2^22` | `hep_electrons.n=2^18` | Electrons per event: none in 83 % of the events, mean 0.21, so more segments than elements. | [[54]](#ref-54) |
| `lognormal_degrees` | lognormal | `2^20 – 2^26` | `lognormal_degrees.n=2^20` | Degrees of the protein interaction graph of GraphSAGE and GaAN (mean 28.3, median 15, at most 721, a self-loop counted once); the graph has 1,612,348 edge ends, about 1.5 times `2^20`. | [[55]](#ref-55), [[18]](#ref-18), [[19]](#ref-19) |
| `powerlaw_cap1e5` | heavy tail | `2^24` | `powerlaw_cap1e5.alpha=2.1`, `powerlaw_cap1e5.alpha=2.65` | A truncated power law capped at `10^5` times the average: the tails of circuit matrices (maximum over average: ASIC_680k 69,712, Circuit5M about `1.2 × 10^5`), beyond the 16 reference inputs. | [[58]](#ref-58), [[59]](#ref-59) |
| `moe_64` | few giant | 524,288, `2^20 – 2^26` | `moe_64.n=2^19`, `moe_64.n=2^20` | Tokens per expert of a mixture of 64 experts; 524,288 routed tokens as in the MegaBlocks study (a batch of 512 sequences of 1,024 tokens, one expert per token). One expert gets about 11 times the mean load: an assumption at the upper end of the load imbalance such systems are sized for, after the capacity factors of up to 11 that the study cites. The point stands for the shape: the code of MegaBlocks has a segmented sum over these segments only in the backward pass of an index operation that its layers run without gradients. | [[23]](#ref-23), [[24]](#ref-24) |
| `moe_256` | few giant | `2^20 – 2^26`, 503,316,480 | `moe_256.n=2^26`, `moe_256.n=503316480` | 256 experts at the size of a DeepSeek-V3 pretraining batch (15,360 sequences of an assumed 4,096 tokens, 8 experts per token); 4 experts hold 17 % of the tokens (an assumption, as above). The smaller sizes scale it down. | [[25]](#ref-25) |
| `giant_component` | few giant | 875,713 | `giant_component` | Connected components of the web-Google graph: one holds 97.73 % of the vertices, beside 2,745 small ones. | [[57]](#ref-57) |
| `order_grouped` | fixed length | 14,024,704 | `order_grouped` | The embedding bags of the MLPerf recommendation benchmark: 26 features of constant lengths 1 to 100 over a batch of 65,536; the segments of one length form one run, about 65,536 segments per feature. | [[48]](#ref-48), [[49]](#ref-49) |
| `small_molecules` | small inputs | 816 | `small_molecules` | One pooling call of a molecule neural network: 32 molecules of 25.5 atoms. | [[60]](#ref-60), [[56]](#ref-56) |
| `small_gnn_batch` | small inputs | 6,574 | `small_gnn_batch` | One sampled batch of a graph neural network: 1,024 seeds with up to 10 sampled neighbours each; the 6,574 neighbours in all are the count of one batch sampled and counted for this proposal (the cited sources give the seeds and the fan-out, not this count). | [[18]](#ref-18), [[61]](#ref-61), [[62]](#ref-62) |
| `fixed_7` | fixed length | 458,752, 7,340,032, 29,360,128 | `fixed_7.n=7340032` | The 7-point 3D stencil; about `10^6` rows at the core point. | [[9]](#ref-9) |
| `vocab_32000` | fixed length | 32,000, 2,048,000, 16,384,000 | `vocab_32000.n=2048000` | Argmax over the vocabulary of Llama-2; 64 rows at the core point. | [[63]](#ref-63) |
| `vocab_128256` | fixed length | 128,256, 8,208,384, 65,667,072 | `vocab_128256.n=8208384` | Argmax over the vocabulary of Llama-3; 64 rows at the core point. | [[63]](#ref-63) |

## Appendix C: the real data files

The real matrices and graphs are the reference for the generated layouts. The file mode described here is not part of
the proposed suite: its prototype served to fit and check the twins, and runs on demand would use it. This appendix
describes the file format of the segments, how the data are prepared, and how they would be delivered to the benchmarks.

### File format of the segments

A segments file is little-endian binary: the 8-byte magic `ONEDPLSG`, a `uint64` version (1), a `uint64` number of
segments `m`, a `uint64` number of elements `nnz`, and `m + 1` `int64` offsets with `offsets[0] = 0` and `offsets[m] =
nnz`. A conversion script produces it from the Matrix Market files of SuiteSparse, including the SNAP graphs mirrored
there, and, optionally, from the edge lists of SNAP, expanding symmetric matrices to both triangles and keeping empty
rows. A manifest records the source URL, the checksum of the source archive and of the result, the application and the
reason the input is in the set, and the statistics of the rows: `m`, `nnz`, the number of empty rows, and the minimum,
average, median, 99th percentile and maximum row length. The 16 segment files take about 68 MB together.

In the prototype, the benchmark selects a file through an environment variable (`ONEDPLBENCH_SEGMENTS_FILE`); the input
size is then taken from the file. The same mechanism serves the key-based `reduce_by_segment`, whose keys are derived
from the offsets, and the CUB counterpart, so that the offset-based, the key-based and the CUB benchmarks run on
identical segments (the key-based version only on the inputs without empty rows, see [Metrics and
reporting](#metrics-and-reporting)).

### Preparation of the data, step by step

A script prepares the data once. It downloads 15 archives: the 13 real matrices of the Williams and Bell–Garland set and
the two SNAP graphs, from the SuiteSparse collection through its University of Florida mirror
(`https://www.cise.ufl.edu/research/sparse/MM/<group>/<name>.tar.gz`; behind a proxy, `http_proxy` and `https_proxy`
must be set), into a cache; verifies their checksums; converts every Matrix Market file into a segments file as above,
with symmetric matrices expanded to both triangles and rows without entries giving empty segments; generates `dense2`,
2,000 segments of 2,000 elements; and writes the manifest.

### Delivery of the data

Two options are considered:

- **A separate data repository included as a git submodule.** It holds the converted offsets files, the conversion
  script and the manifest, pinned by the submodule commit, so every run uses the same data. It requires hosting a new
  repository and a review of the licences of the third-party data (the SuiteSparse Matrix Collection is distributed
  under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and asks for a citation of the papers of the
  collection, among them [[12]](#ref-12); the terms of the SNAP datasets must be checked).
- **Download on the benchmark machine with a persistent cache.** The runner downloads the archives once per machine,
  verifies their checksums and converts them. It needs no new repository, but depends on the availability of the
  external servers on the first run of every machine.

Downloading on every run is not proposed: the archives total about 0.5 GB, of which the 13 matrix archives take about
260 MB and the two SNAP archives the rest, and an unavailable server would break the runs. (Converted, the 16 segment
files take about 68 MB.) Since CI runs only generated layouts, the files are needed only to fit and check the twins and
for runs on demand, so the second option suffices and no data repository is needed.

## Appendix D: the regions files

This appendix gives the four regions files of the proposed benchmark suite: two of the benchmark of the offsets overload
and two of the [benchmarks of the fixed-length overloads](#proposal-benchmarks-of-the-fixed-length-overloads). The
offsets file `scripts/segment_regions.txt` holds 95 regions and 189 points; every region is preceded by a comment `#
name: role: why`, with the source in parentheses where there is one, and the syntax of a region is in [A
region](#a-region). The offsets core file `scripts/segment_regions_core.txt` holds 33 regions and 37 points: the 17
`core` regions and the 16 twins, each region line that of the offsets file with only `n` (and the values of `alpha` of
`powerlaw_cap1e5`) narrowed, so every point of the core file is the same point of the offsets file (see [Roles and the
core set](#roles-and-the-core-set)). The fixed-length file `scripts/segment_regions_fixed.txt` holds 57 regions and 100
points, and the fixed-length core file `scripts/segment_regions_fixed_core.txt` 9 regions and 10 points, narrowed in the
same way (see [Points and the core set](#points-and-the-core-set)). The codes in the comments (e.g. A10, C1, "study
5.3") are the rows and sections of a study of segment lengths across fields (2026-12-01) that is not part of this
proposal; the sources that the text cites are in [Table 18](#table-18) and the references.

<details>
<summary><code>scripts/segment_regions.txt</code> (283 lines)</summary>

```yaml
# Regions of segment layouts of the benchmarks of reduce_by_segment with offsets: one line "name: key=value ..." per
# region, every value may be a range (include/onedplbench/segment_generator.hpp; tools/seggen --expand lists the
# points). run_compiled_benchmarks.sh runs every point and writes one csv per region and its non-n parameters.
#
# Comments: '#' starts a comment up to the end of the line, also after a region; tools/seggen drops the comments and the
# blank lines, so they never change the points.
#
# Before every region a comment "name: role: what it stands for (with the source in parentheses where there is one)".
#   core       a documented use chosen to judge the performance, at least one per family of lengths, at the sizes of its
#              source ("core at" names those sizes);
#   use        a documented use outside the core set;
#   twin       a fitted copy of one of the 16 reference matrices and graphs (15 real, and the generated dense2), for
#              runs without the files;
#   reference  the average-length sweep of the ModernGPU benchmarks, kept as the common reference of the industry.
# Synthetic shapes without a documented use are not part of the benchmarks.
# The benchmarks of the fixed-length overloads have regions files of their own (segment_regions_fixed.txt and
# segment_regions_fixed_core.txt); their regions of one length are copies of the lines of this file.
# Sources: the rows (A1 ... I6) and sections of the study of segment lengths across fields (2026-12-01), and issues.

# == The average-length sweep, the reference of the industry ==
# Lengths uniform in [1, 2 * avg - 1] at 2^24 elements, like the average sweep of the ModernGPU benchmarks, which draws
# [1, 2 * avg], but with the mean exactly avg; the averages span those of the 16 reference matrices and graphs (3 to
# about 2600) and beyond.
# sweep_avg_2: reference: average 2
sweep_avg_2:      n=2^24 avg=2 len=1..3 seed=101
# sweep_avg_5: reference: average 5
sweep_avg_5:      n=2^24 avg=5 len=1..9 seed=102
# sweep_avg_10: reference: average 10
sweep_avg_10:     n=2^24 avg=10 len=1..19 seed=103
# sweep_avg_20: reference: average 20
sweep_avg_20:     n=2^24 avg=20 len=1..39 seed=104
# sweep_avg_50: reference: average 50
sweep_avg_50:     n=2^24 avg=50 len=1..99 seed=105
# sweep_avg_100: reference: average 100
sweep_avg_100:    n=2^24 avg=100 len=1..199 seed=106
# sweep_avg_200: reference: average 200
sweep_avg_200:    n=2^24 avg=200 len=1..399 seed=107
# sweep_avg_500: reference: average 500
sweep_avg_500:    n=2^24 avg=500 len=1..999 seed=108
# sweep_avg_1000: reference: average 1000
sweep_avg_1000:   n=2^24 avg=1000 len=1..1999 seed=109
# sweep_avg_2000: reference: average 2000
sweep_avg_2000:   n=2^24 avg=2000 len=1..3999 seed=110
# sweep_avg_5000: reference: average 5000
sweep_avg_5000:   n=2^24 avg=5000 len=1..9999 seed=111
# sweep_avg_10000: reference: average 10000
sweep_avg_10000:  n=2^24 avg=10000 len=1..19999 seed=112
# sweep_avg_20000: reference: average 20000
sweep_avg_20000:  n=2^24 avg=20000 len=1..39999 seed=113
# sweep_avg_50000: reference: average 50000
sweep_avg_50000:  n=2^24 avg=50000 len=1..99999 seed=114
# sweep_avg_100000: reference: average 100000
sweep_avg_100000: n=2^24 avg=100000 len=1..199999 seed=115
# sweep_avg_200000: reference: average 200000
sweep_avg_200000: n=2^24 avg=200000 len=1..399999 seed=116
# sweep_avg_500000: reference: average 500000
sweep_avg_500000: n=2^24 avg=500000 len=1..999999 seed=117

# == Twins of the 16 reference inputs of RFC #2901 ==
# twin: CSR rows of the SpMV matrices of Williams 2007 and Bell-Garland 2008 and two SNAP graphs; each is
# fitted to the length histogram, the empty share, the placement of the empty or long segments and the
# correlation of neighbours, at its own size. The real files are the core data; a twin stands for its file.
# twin_cant: twin: FEM, cantilever
twin_cant: n=4007383 m=62451 len=1..78 shape=log2hist:1=0.00389105,5=0.0045956,6=0.393637,7=0.597877 empty=0 corr=0.8869 place=smooth seed=1
# twin_conf5_4-8x8-05: twin: lattice QCD
twin_conf5_4-8x8-05: n=1916928 m=49152 len=1..39 shape=log2hist:6=1 empty=0 place=shuffle seed=1
# twin_consph: twin: FEM, concentric spheres
twin_consph: n=6010480 m=83334 len=1..81 shape=log2hist:1=0.0438596,5=0.00529196,6=0.125879,7=0.824969 empty=0 corr=0.7173 place=smooth seed=1
# twin_cop20k_A: twin: FEM, accelerator cavity (17.6 % empty rows)
twin_cop20k_A: n=2624331 m=121192 len=1..81 shape=log2hist:4=0.047154,5=0.746712,6=0.201046,7=0.00508799 empty=0.176158 corr=0.9271 place=smooth,run class=empty at=0.176158 seed=1
# twin_dense2: twin: a dense 2000 x 2000 matrix
twin_dense2: n=4000000 m=2000 len=1..2000 shape=log2hist:11=1 empty=0 place=shuffle seed=1
# twin_mac_econ_fwd500: twin: a macroeconomic model
twin_mac_econ_fwd500: n=1273389 m=206500 len=1..44 shape=log2hist:1=5.32688e-05,2=0.300872,3=0.420736,4=0.227492,5=0.0484262,6=0.00242131 empty=0 place=shuffle seed=1
# twin_mc2depi: twin: a 2D Markov model of an epidemic
twin_mc2depi: n=2100225 m=525825 len=1..4 shape=log2hist:2=0.00584225,3=0.994158 empty=0 place=shuffle seed=1
# twin_pdb1HYS: twin: a protein (Protein Data Bank)
twin_pdb1HYS: n=4344765 m=36417 len=1..204 shape=log2hist:5=0.00431117,6=0.0573359,7=0.486366,8=0.451987 empty=0 corr=0.9159 place=smooth seed=1
# twin_pwtk: twin: a pressurized wind tunnel
twin_pwtk: n=11634424 m=217918 len=1..180 shape=log2hist:2=0.000169789,3=0.000757166,4=0.000504777,5=0.00414376,6=0.981915,7=0.0124818,8=2.75333e-05 empty=0 corr=0.9165 place=smooth seed=1
# twin_rail4284: twin: LP of railway crew scheduling (few long rows)
twin_rail4284: n=11284032 m=4284 len=1..56182 shape=log2hist:2=0.0070028,3=0.00816993,4=0.0137722,5=0.0242764,6=0.0242764,7=0.0511204,8=0.0679272,9=0.118581,10=0.15803,11=0.179272,12=0.163632,13=0.106676,14=0.059057,15=0.0156396,16=0.00256769 empty=0 corr=0.5489 place=smooth,linear class=long f0=0.884277 f1=0.48556 seed=1
# twin_rma10: twin: 3D CFD of a harbour
twin_rma10: n=2374001 m=46835 len=1..145 shape=log2hist:3=0.00478275,4=0.0163766,5=0.258055,6=0.457094,7=0.262048,8=0.00164407 empty=0 corr=0.8476 place=smooth seed=1
# twin_scircuit: twin: circuit simulation
twin_scircuit: n=958936 m=170998 len=1..353 shape=log2hist:1=0.000251465,2=0.106551,3=0.751728,4=0.120177,5=0.0177312,6=0.003117,7=0.000374273,8=3.50881e-05,9=3.50881e-05 empty=0 place=shuffle seed=1
# twin_shipsec1: twin: FEM, ship section
twin_shipsec1: n=7813404 m=140874 len=1..102 shape=log2hist:5=0.00123515,6=0.816517,7=0.182248 empty=0 corr=0.8778 place=smooth seed=1
# twin_soc-LiveJournal1: twin: a social network (SNAP)
twin_soc-LiveJournal1: n=68993773 m=4847571 len=1..20293 shape=log2hist:1=0.212637,2=0.190482,3=0.175115,4=0.158596,5=0.131919,6=0.0829238,7=0.0344644,8=0.0105291,9=0.00274553,10=0.000575845,11=1.02125e-05,12=1.62471e-06,13=1.16051e-06,14=6.96306e-07,15=2.32102e-07 empty=0.111214 corr=0.3935 place=smooth,runs class=empty mean=1.34819 seed=1
# twin_web-Google: twin: the web graph of Google (SNAP), 19 % empty rows
twin_web-Google: n=5105039 m=916428 len=1..456 shape=log2hist:1=0.173015,2=0.218038,3=0.243173,4=0.268385,5=0.0925169,6=0.00409086,7=0.000676175,8=9.19597e-05,9=1.35235e-05 empty=0.193113 place=runs class=empty mean=1.25636 seed=1
# twin_webbase-1M: twin: a web crawl
twin_webbase-1M: n=3105536 m=1000005 len=1..4700 shape=log2hist:1=0.00587597,2=0.909625,3=0.0615617,4=0.0120879,5=0.00501897,6=0.00301798,7=0.00205799,8=0.000485998,9=0.000164999,10=4.99998e-05,11=1.09999e-05,12=4.09998e-05,13=9.99995e-07 empty=0 corr=0.4988 place=smooth,runs class=long mean=1.90741 seed=1

# == Kinds of real data (the study of segment lengths, 2026-12-01) ==
# -- Fixed lengths --
# fixed_1: core at n = 2^24: L = 1 with 16.8M segments, the batched sum of CuPy reported slow (cupy#8092); also 11 of
# the 26 embedding features of MLPerf DLRM-DCNv2 (C1)
fixed_1:      n={2^16,2^20,2^24} avg=1 len=1 seed=21
# fixed_2: core at n = 2^20 and 2000000: L = 2, 1M segments at 2000000, a sum over the last axis reported much slower
# than a manual add
# (cccl#921); network-flow LP columns, exactly 2 entries, the ends of an arc, reduced per column by cuOpt PDLP (G2a)
fixed_2:      n={2^16,2^20,2000000,2^24} avg=2 len=2 seed=22
# fixed_4: use: rows of E3SM bilinear regridding maps, 4 source cells per target cell (A16); L = 4 of cupy#8092
fixed_4:      n={2^16,2^20,2^24} avg=4 len=4 seed=23
# fixed_16: use: L = 16 of the batched sums of cupy#8092 at 2^24 elements
fixed_16:     n={2^16,2^20,2^24} avg=16 len=16 seed=24
# fixed_2^22: use: trace columns of Airbender, 2^22 rows each; the region gives 1, 4 or 16 columns,
# the prover uses 12 to 192 columns per proof tree (H1)
fixed_2^22:   n=2^22..2^26*4 avg=4194304 len=4194304 seed=28

# -- Narrow lengths --
# narrow_md: core at n = 2^24: the full neighbour list of molecular dynamics, the atoms within the neighbour-list
# distance (cutoff + skin) (LAMMPS rhodopsin, 32000 atoms: mean 752, cv 0.03, D2)
narrow_md:    n=2^20..2^26*4 avg=752 len=713..791 seed=31
# narrow_pf: core at n = 2^26, a batch of about 42000 events: particle-flow candidates per collision event (CMS PFNano
# 2016G: mean 1606, cv 0.18, D9; the source file holds 395138 events), summed per event as ragged arrays
narrow_pf:    n=2^20..2^26*4 avg=1606 len=500..4000 shape=lognormal sigma=0.18 seed=32

# -- Short with many empty segments, more segments than elements possible --
# Objects per collision event of CMS open data (SingleMuon 2016H NanoAOD, D8): most events hold none of a
# rare object; ragged per-event sums like these run as CCCL segmented reductions in Awkward Array. The source file has
# 14113 events; the sizes are our choice (2^18 elements = a batch of 0.07 to 1.3 million events).
# hep_jets: use: jets per event (mean 3.8, 0.2 % empty)
hep_jets:     n=2^16..2^22*4 shape=discrete:1=0.1003,2=0.1952,3=0.2149,4=0.1778,5=0.12,6=0.08229,7=0.04892,8=0.02897,9=0.01562,10=0.008591,11=0.003479,12=0.00213,13=0.000852,14=0.000568,15=0.000213,16=0.000284 empty=0.0021 seed=33
# hep_muons: core at n = 2^18: muons per event (mean 1.27, 0.7 % empty)
hep_muons:    n=2^16..2^22*4 shape=discrete:1=0.7668,2=0.1936,3=0.03203,4=0.006136,5=0.001142,6=0.0002854,8=7.135e-05 empty=0.0069 seed=34
# hep_electrons: core at n = 2^18: electrons per event, none in 83 % of the events (mean 0.21: more segments than
# elements)
hep_electrons: n=2^16..2^22*4 shape=discrete:1=0.8215,2=0.1489,3=0.02288,4=0.005408,5=0.001248 empty=0.8297 seed=35
# hep_fatjets: use: fat jets per event, none in 92 %
hep_fatjets:  n=2^16..2^22*4 shape=discrete:1=0.4477,2=0.5205,3=0.02912,4=0.00273 empty=0.9221 seed=36
# hep_rare: use: FSR photons per event, none in 96.7 % (mean 0.033); two photons in 5 % of the other events give a
# mean of 0.035 here
hep_rare:     n=2^20 shape=discrete:1=0.95,2=0.05 empty=0.967 seed=37

# -- Lognormal-like lengths --
# lognormal_degrees: core at n = 2^20: degrees of the protein interaction graph of GaAN / GraphSAGE, a project of RFC
# #2848 (mean 28.3, median 15, max 721, a self-loop counted once; 1612348 edge ends, about 1.5 x 2^20; G1a)
lognormal_degrees:   n=2^20..2^26*4 avg=28.3 len=1..721 shape=lognormal sigma=1.127 seed=42
# lognormal_molecules: use: atoms per molecule pooled by a molecule GNN (ogbg-molhiv: mean 25.5, median 23, max 222, B9)
lognormal_molecules: n=2^16..2^22*4 avg=25.5 len=2..222 shape=lognormal sigma=0.454 seed=43

# -- Heavy tails with hubs --
# powerlaw_cap1e3: use: degrees of networks under power laws with fitted exponents, capped at 1e3 times the average
# (web-Google in-degrees: max/mean 1085, B2)
powerlaw_cap1e3: n=2^24 avg=8 len=1..8000 shape=powerlaw alpha={2.1,2.3,2.65,3.2} seed=44
# powerlaw_cap1e4: use: the same capped at 1e4 times the average (com-Youtube max/mean 5461, B3)
powerlaw_cap1e4: n=2^24 avg=8 len=1..80000 shape=powerlaw alpha={2.1,2.3,2.65,3.2} seed=45
# powerlaw_cap1e5: core at alpha = 2.1 and 2.65: the same capped at 1e5 times the average, the tails of circuit matrices
# (ASIC_680k max/mean 69712, A4; Circuit5M about 1.2e5, A20), beyond the 16 reference inputs
powerlaw_cap1e5: n=2^24 avg=8 len=1..800000 shape=powerlaw alpha={2.1,2.3,2.65,3.2} seed=46
# hubs_circuit: use: Circuit5M, 20 rows of length 1e5 or more hold at least 12.9 % of the nonzeros (mean 10.7, A20)
hubs_circuit: n=2^26 avg=10.7 len=1..10000 shape=powerlaw alpha=2.3 top=20 top_share=0.13 seed=47
# hubs_top1pct: use: the chip design ASIC_680k, the top 1 % of the rows hold 24.3 % of the nonzeros (mean 5.67, A4);
# the bound 138 keeps the other segments shorter than the top ones, which have about 138.5 elements
hubs_top1pct: n=2^22 avg=5.7 len=1..138 shape=powerlaw alpha=2.5 top=7358 top_share=0.243 seed=48
# hubs_placed: use: hubs clustered at the start (com-Youtube: 85 % of the top 0.1 % rows in the first decile of ids, max
# 28754, B3) or at the end (lp_osa_60: about 80 % of its top 1 % rows in the last decile, A6); here the segments of 512
# or more elements (0.035 % of them) form one run at the start or at the end, which puts 42 % of the top 0.1 % into that
# decile, and the longest has 22452 elements
hubs_placed:  n=2^24 avg=5.3 len=1..28754 shape=powerlaw alpha=2.4 place=run class=long at={0,1} seed=49
# zipf_words: use: word counts under Zipf (tiny Shakespeare: mean 16.5, median 2, max 6287, E8); the truncated power
# law gives a median of 3 or 4 and a maximum up to its bound 10000
zipf_words:   n=2^20..2^24*4 avg=16.5 len=1..10000 shape=powerlaw alpha=2 seed=50

# -- Few giant segments --
# moe_64: core at n = 524288 and 2^20: tokens per expert of a mixture of 64 experts, one with about 11 times the mean
# load (an assumption at the upper end of the capacity factors MoE systems plan for); 524288 routed tokens as in the
# MegaBlocks study (C7)
moe_64:       n={524288,2^20,2^22,2^24,2^26} m=64 shape=lognormal sigma=0.3 top=1 top_share=0.17 seed=51
# moe_256: core at n = 2^26 and 503316480: 256 experts, the DeepSeek-V3 pretraining batch of 15360 sequences of an
# assumed 4096 tokens each, 8 experts per token (C7); top=4 with 17 % is an assumption as in moe_64; the smaller
# sizes scale it down
moe_256:      n={2^20,2^22,2^24,2^26,503316480} m=256 shape=lognormal sigma=0.3 top=4 top_share=0.17 seed=52
# giant_component: core: connected components of web-Google, one holds 97.73 % of the vertices, beside 2745 small ones
# (B12)
giant_component: n=875713 m=2746 len=1..1000 shape=powerlaw alpha=2.5 top=1 top_share=0.9773 seed=53

# -- Orderings of the lengths along the index --
# order_trend: use: a model of a half neighbour list (each pair once, at the lower atom id) of the rhodopsin system, the
# lengths falling along the index (mean 376, decile means 560 down to 72, D3); the slopes are our choice: -0.8 gives
# decile means 698 down to 56, -0.4 gives 556 down to 202
order_trend:  n=2^24 avg=376 len=1..751 place=trend slope={-0.8,-0.4} seed=54
# order_grouped: core: the embedding bags of MLPerf DLRM-DCNv2, 26 features of constant lengths 1 to 100 over a batch
# of 65536 (C1); the lengths are drawn with the numbers of the features as weights, about 65536 segments per feature,
# and the segments of one length form one run (12 runs)
order_grouped: n=14024704 shape=discrete:1=11,2=2,3=3,5=1,6=2,7=1,8=1,9=1,10=1,12=1,27=1,100=1 place=grouped seed=56

# -- Small inputs, where a call costs mostly its fixed part --
# small_molecules: core: one pooling call of a molecule GNN, 32 molecules of 25.5 atoms (B10)
small_molecules: n=816 avg=25.5 len=2..222 shape=lognormal sigma=0.454 seed=57
# small_gnn_batch: core: one sampled GNN batch, fan-out 10: 1024 seeds, 6574 neighbours (B8)
small_gnn_batch: n=6574 m=1024 len=1..10 seed=58

# -- More fixed lengths: batched sums, embedding features --
# fixed_8: use: L = 8 of cupy#8092 and an embedding feature of DLRM-DCNv2 (C1)
fixed_8:      n={2^16,2^20,2^24} avg=8 len=8 seed=64
# fixed_25: use: the cuDF example length (G1c) at larger sizes
fixed_25:     n={102400,1638400,26214400} avg=25 len=25 seed=65

# -- Large fixed lengths of HPC reductions --
# fixed_lattice: use: Wilson-line correlators of SIMULATeQCD, 96 stacks of 442368 sites (H2)
fixed_lattice:  n=42467328 avg=442368 len=442368 seed=69
# fixed_2^22_m96: use: 96 Airbender trace columns of 2^22 rows, 402653184 elements (H1)
fixed_2^22_m96: n=402653184 avg=4194304 len=4194304 seed=70

# -- Directed graphs with many empty in-degrees --
# graph_empty: use: in-degrees under a power law with 20 to 50 % empty segments: 36.6 % of the vertices of
# ogbn-arxiv have in-degree 0 (mean in-degree 6.89); the average 13.7 is the mean degree of the symmetrised graph, so
# the combination is a model (B5); Graph500 R-MAT 38.4 % isolated (B14)
graph_empty:  n=2^24 avg=13.7 len=1..13700 shape=powerlaw alpha=2.3 empty={0.2,0.366,0.5} seed=71

# -- Runs of equal keys, mostly singletons --
# kmer_human: use: runs of equal 22-mers of the human genome, mean 1.22 (Jellyfish, E6); the share of singletons beyond
# the mean is assumed
kmer_human:   n=2^20..2^24*4 shape=discrete:1=0.86,2=0.1,3=0.025,4=0.01,8=0.005 seed=72
# kmer_maize: use: runs of the maize genome, mean 3.72 from Jellyfish (E6); the 27 % single elements are assumed, in
# line with a lower bound of 23 % derived from FastKmer counts of another data set (E7)
kmer_maize:   n=2^20..2^24*4 shape=discrete:1=0.27,2=0.22,3=0.16,4=0.12,6=0.11,10=0.09,16=0.03 seed=73

# -- Known lengths of real uses --
# fixed_3: use: interior rows of the 3-point stencil, about 10^6 rows (Bell-Garland, A10); the sizes, 2^16, 2^20 and
# 2^22 rows, are our choice around that
fixed_3:        n={196608,3145728,12582912} avg=3 len=3 seed=74
# fixed_5: use: the 5-point stencil (A10)
fixed_5:        n={327680,5242880,20971520} avg=5 len=5 seed=75
# fixed_7: core at n = 7340032: the 7-point 3D stencil, about 10^6 rows (A10)
fixed_7:        n={458752,7340032,29360128} avg=7 len=7 seed=76
# fixed_9: use: the 9-point stencil (A10)
fixed_9:        n={589824,9437184,37748736} avg=9 len=9 seed=77
# fixed_6: use: an embedding feature of length 6 of DLRM-DCNv2 (C1)
fixed_6:        n={393216,6291456} avg=6 len=6 seed=78
# fixed_10: use: an embedding feature of length 10 (C1)
fixed_10:       n={655360,10485760} avg=10 len=10 seed=79
# fixed_12: use: an embedding feature of length 12 (C1)
fixed_12:       n={786432,12582912} avg=12 len=12 seed=80
# fixed_27: use: the 27-point 3D stencil (A10); an embedding feature of length 27 (C1)
fixed_27:       n={1769472,28311552} avg=27 len=27 seed=81
# fixed_100: use: the longest embedding feature of DLRM-DCNv2, 46.7 % of its lookups (C1)
fixed_100:      n={6553600,104857600} avg=100 len=100 seed=82
# fixed_25_cudf: use: the cuDF billion-rows example, about 400 segments of 25 (G1c)
fixed_25_cudf: n=10000 avg=25 len=25 seed=83
# fixed_slices_48: use: sliceSum of Grid on the ensemble 48^3 x 96, slices of 110592 sites (H3)
fixed_slices_48: n=10616832 avg=110592 len=110592 seed=84
# fixed_slices_64: use: sliceSum of Grid on 64^3 x 128, slices of 262144 sites (H3)
fixed_slices_64: n=33554432 avg=262144 len=262144 seed=85
# fixed_image: use: all pixels of one DiffDVR image, 256 x 512 (H6)
fixed_image:     n=131072 m=1 len=131072 seed=86
# fixed_table: use: one table of 196608 buckets, the default config of the recsys-examples embedding benchmark (G1d)
fixed_table:     n=196608 m=1 len=196608 seed=87
# fixed_2^22_m12: use: 12 Airbender trace columns (H1)
fixed_2^22_m12:  n=50331648 avg=4194304 len=4194304 seed=88

# -- Argmax over the vocabulary of a model (the reduction is max there, the layout is the same; H5) --
# The number of rows is not published: 1 (a decode step), 64 (a batch), 512 (a prefill chunk).
# vocab_1000: use: an ImageNet head
vocab_1000:   n={1000,64000,512000} avg=1000 len=1000 seed=89
# vocab_30522: use: BERT
vocab_30522:  n={30522,1953408,15627264} avg=30522 len=30522 seed=90
# vocab_32000: core at n = 2048000 (64 rows): Llama-2
vocab_32000:  n={32000,2048000,16384000} avg=32000 len=32000 seed=91
# vocab_50257: use: GPT-2
vocab_50257:  n={50257,3216448,25731584} avg=50257 len=50257 seed=92
# vocab_128256: core at n = 8208384 (64 rows): Llama-3
vocab_128256: n={128256,8208384,65667072} avg=128256 len=128256 seed=93
# vocab_151936: use: Qwen2.5
vocab_151936: n={151936,9723904,77791232} avg=151936 len=151936 seed=94
# vocab_256000: use: Gemma-2
vocab_256000: n={256000,16384000,131072000} avg=256000 len=256000 seed=95

# -- Fixed sizes of two scientific codes --
# fixed_jidt_500: use: trials of the JIDT demo benchmark, 150 surrogates + 1 = 151 segments of N = 500 (study 5.3)
fixed_jidt_500:   n=75500 avg=500 len=500 seed=96
# fixed_jidt_1000: use: the same at N = 1000
fixed_jidt_1000:  n=151000 avg=1000 len=1000 seed=97
# fixed_jidt_2000: use: the same at N = 2000
fixed_jidt_2000:  n=302000 avg=2000 len=2000 seed=98
# fixed_jidt_4000: use: the same at N = 4000
fixed_jidt_4000:  n=604000 avg=4000 len=4000 seed=99
# fixed_512: use: the default 512-wide tiles of AIHWKit; the batch is not published: 64 and 1024 (study 5.3)
fixed_512:      n={32768,524288} avg=512 len=512 seed=100
```

</details>

<details>
<summary><code>scripts/segment_regions_core.txt</code> (94 lines)</summary>

```yaml
# The core set of the segment layouts of the benchmarks of reduce_by_segment with offsets: the regions of
# segment_regions.txt the performance is judged on, at the sizes of their sources (run_compiled_benchmarks.sh
# -g segment_regions_core.txt). Every region line is the one of segment_regions.txt with only n (and the values of
# powerlaw_cap1e5.alpha) narrowed, so its points are the same; the comments are those of segment_regions.txt.
#
# Contents: at least one documented use per family of lengths (role core) and the twins of the 16 reference inputs
# of RFC #2901, which stand for the files where those are not available. Every other region of segment_regions.txt is
# a further documented use or belongs to the average-length sweep. The benchmarks of the fixed-length overloads have
# regions files of their own, segment_regions_fixed.txt and segment_regions_fixed_core.txt.

# == Core uses ==
# fixed_1: core at n = 2^24: L = 1 with 16.8M segments, the batched sum of CuPy reported slow (cupy#8092); also 11 of
# the 26 embedding features of MLPerf DLRM-DCNv2 (C1)
fixed_1:      n=2^24 avg=1 len=1 seed=21
# fixed_2: core at n = 2^20 and 2000000: L = 2, 1M segments at 2000000, a sum over the last axis reported much slower
# than a manual add
# (cccl#921); network-flow LP columns, exactly 2 entries, the ends of an arc, reduced per column by cuOpt PDLP (G2a)
fixed_2:      n={2^20,2000000} avg=2 len=2 seed=22
# order_grouped: core: the embedding bags of MLPerf DLRM-DCNv2, 26 features of constant lengths 1 to 100 over a batch
# of 65536 (C1); the lengths are drawn with the numbers of the features as weights, about 65536 segments per feature,
# and the segments of one length form one run (12 runs)
order_grouped: n=14024704 shape=discrete:1=11,2=2,3=3,5=1,6=2,7=1,8=1,9=1,10=1,12=1,27=1,100=1 place=grouped seed=56
# fixed_7: core at n = 7340032: the 7-point 3D stencil, about 10^6 rows (A10)
fixed_7:        n=7340032 avg=7 len=7 seed=76
# vocab_32000: core at n = 2048000 (64 rows): Llama-2
vocab_32000:  n=2048000 avg=32000 len=32000 seed=91
# vocab_128256: core at n = 8208384 (64 rows): Llama-3
vocab_128256: n=8208384 avg=128256 len=128256 seed=93
# narrow_md: core at n = 2^24: the full neighbour list of molecular dynamics, the atoms within the neighbour-list
# distance (cutoff + skin) (LAMMPS rhodopsin, 32000 atoms: mean 752, cv 0.03, D2)
narrow_md:    n=2^24 avg=752 len=713..791 seed=31
# narrow_pf: core at n = 2^26, a batch of about 42000 events: particle-flow candidates per collision event (CMS PFNano
# 2016G: mean 1606, cv 0.18, D9; the source file holds 395138 events), summed per event as ragged arrays
narrow_pf:    n=2^26 avg=1606 len=500..4000 shape=lognormal sigma=0.18 seed=32
# hep_muons: core at n = 2^18: muons per event (mean 1.27, 0.7 % empty)
hep_muons:    n=2^18 shape=discrete:1=0.7668,2=0.1936,3=0.03203,4=0.006136,5=0.001142,6=0.0002854,8=7.135e-05 empty=0.0069 seed=34
# hep_electrons: core at n = 2^18: electrons per event, none in 83 % of the events (mean 0.21: more segments than
# elements)
hep_electrons: n=2^18 shape=discrete:1=0.8215,2=0.1489,3=0.02288,4=0.005408,5=0.001248 empty=0.8297 seed=35
# lognormal_degrees: core at n = 2^20: degrees of the protein interaction graph of GaAN / GraphSAGE, a project of RFC
# #2848 (mean 28.3, median 15, max 721, a self-loop counted once; 1612348 edge ends, about 1.5 x 2^20; G1a)
lognormal_degrees:   n=2^20 avg=28.3 len=1..721 shape=lognormal sigma=1.127 seed=42
# powerlaw_cap1e5: core at alpha = 2.1 and 2.65: the same capped at 1e5 times the average, the tails of circuit matrices
# (ASIC_680k max/mean 69712, A4; Circuit5M about 1.2e5, A20), beyond the 16 reference inputs
powerlaw_cap1e5: n=2^24 avg=8 len=1..800000 shape=powerlaw alpha={2.1,2.65} seed=46
# moe_64: core at n = 524288 and 2^20: tokens per expert of a mixture of 64 experts, one with about 11 times the mean
# load (an assumption at the upper end of the capacity factors MoE systems plan for); 524288 routed tokens as in the
# MegaBlocks study (C7)
moe_64:       n={524288,2^20} m=64 shape=lognormal sigma=0.3 top=1 top_share=0.17 seed=51
# moe_256: core at n = 2^26 and 503316480: 256 experts, the DeepSeek-V3 pretraining batch of 15360 sequences of an
# assumed 4096 tokens each, 8 experts per token (C7); top=4 with 17 % is an assumption as in moe_64; the smaller
# sizes scale it down
moe_256:      n={2^26,503316480} m=256 shape=lognormal sigma=0.3 top=4 top_share=0.17 seed=52
# giant_component: core: connected components of web-Google, one holds 97.73 % of the vertices, beside 2745 small ones
# (B12)
giant_component: n=875713 m=2746 len=1..1000 shape=powerlaw alpha=2.5 top=1 top_share=0.9773 seed=53
# small_molecules: core: one pooling call of a molecule GNN, 32 molecules of 25.5 atoms (B10)
small_molecules: n=816 avg=25.5 len=2..222 shape=lognormal sigma=0.454 seed=57
# small_gnn_batch: core: one sampled GNN batch, fan-out 10: 1024 seeds, 6574 neighbours (B8)
small_gnn_batch: n=6574 m=1024 len=1..10 seed=58

# == Twins of the 16 reference inputs of RFC #2901 ==
# twin_cant: twin: FEM, cantilever
twin_cant: n=4007383 m=62451 len=1..78 shape=log2hist:1=0.00389105,5=0.0045956,6=0.393637,7=0.597877 empty=0 corr=0.8869 place=smooth seed=1
# twin_conf5_4-8x8-05: twin: lattice QCD
twin_conf5_4-8x8-05: n=1916928 m=49152 len=1..39 shape=log2hist:6=1 empty=0 place=shuffle seed=1
# twin_consph: twin: FEM, concentric spheres
twin_consph: n=6010480 m=83334 len=1..81 shape=log2hist:1=0.0438596,5=0.00529196,6=0.125879,7=0.824969 empty=0 corr=0.7173 place=smooth seed=1
# twin_cop20k_A: twin: FEM, accelerator cavity (17.6 % empty rows)
twin_cop20k_A: n=2624331 m=121192 len=1..81 shape=log2hist:4=0.047154,5=0.746712,6=0.201046,7=0.00508799 empty=0.176158 corr=0.9271 place=smooth,run class=empty at=0.176158 seed=1
# twin_dense2: twin: a dense 2000 x 2000 matrix
twin_dense2: n=4000000 m=2000 len=1..2000 shape=log2hist:11=1 empty=0 place=shuffle seed=1
# twin_mac_econ_fwd500: twin: a macroeconomic model
twin_mac_econ_fwd500: n=1273389 m=206500 len=1..44 shape=log2hist:1=5.32688e-05,2=0.300872,3=0.420736,4=0.227492,5=0.0484262,6=0.00242131 empty=0 place=shuffle seed=1
# twin_mc2depi: twin: a 2D Markov model of an epidemic
twin_mc2depi: n=2100225 m=525825 len=1..4 shape=log2hist:2=0.00584225,3=0.994158 empty=0 place=shuffle seed=1
# twin_pdb1HYS: twin: a protein (Protein Data Bank)
twin_pdb1HYS: n=4344765 m=36417 len=1..204 shape=log2hist:5=0.00431117,6=0.0573359,7=0.486366,8=0.451987 empty=0 corr=0.9159 place=smooth seed=1
# twin_pwtk: twin: a pressurized wind tunnel
twin_pwtk: n=11634424 m=217918 len=1..180 shape=log2hist:2=0.000169789,3=0.000757166,4=0.000504777,5=0.00414376,6=0.981915,7=0.0124818,8=2.75333e-05 empty=0 corr=0.9165 place=smooth seed=1
# twin_rail4284: twin: LP of railway crew scheduling (few long rows)
twin_rail4284: n=11284032 m=4284 len=1..56182 shape=log2hist:2=0.0070028,3=0.00816993,4=0.0137722,5=0.0242764,6=0.0242764,7=0.0511204,8=0.0679272,9=0.118581,10=0.15803,11=0.179272,12=0.163632,13=0.106676,14=0.059057,15=0.0156396,16=0.00256769 empty=0 corr=0.5489 place=smooth,linear class=long f0=0.884277 f1=0.48556 seed=1
# twin_rma10: twin: 3D CFD of a harbour
twin_rma10: n=2374001 m=46835 len=1..145 shape=log2hist:3=0.00478275,4=0.0163766,5=0.258055,6=0.457094,7=0.262048,8=0.00164407 empty=0 corr=0.8476 place=smooth seed=1
# twin_scircuit: twin: circuit simulation
twin_scircuit: n=958936 m=170998 len=1..353 shape=log2hist:1=0.000251465,2=0.106551,3=0.751728,4=0.120177,5=0.0177312,6=0.003117,7=0.000374273,8=3.50881e-05,9=3.50881e-05 empty=0 place=shuffle seed=1
# twin_shipsec1: twin: FEM, ship section
twin_shipsec1: n=7813404 m=140874 len=1..102 shape=log2hist:5=0.00123515,6=0.816517,7=0.182248 empty=0 corr=0.8778 place=smooth seed=1
# twin_soc-LiveJournal1: twin: a social network (SNAP)
twin_soc-LiveJournal1: n=68993773 m=4847571 len=1..20293 shape=log2hist:1=0.212637,2=0.190482,3=0.175115,4=0.158596,5=0.131919,6=0.0829238,7=0.0344644,8=0.0105291,9=0.00274553,10=0.000575845,11=1.02125e-05,12=1.62471e-06,13=1.16051e-06,14=6.96306e-07,15=2.32102e-07 empty=0.111214 corr=0.3935 place=smooth,runs class=empty mean=1.34819 seed=1
# twin_web-Google: twin: the web graph of Google (SNAP), 19 % empty rows
twin_web-Google: n=5105039 m=916428 len=1..456 shape=log2hist:1=0.173015,2=0.218038,3=0.243173,4=0.268385,5=0.0925169,6=0.00409086,7=0.000676175,8=9.19597e-05,9=1.35235e-05 empty=0.193113 place=runs class=empty mean=1.25636 seed=1
# twin_webbase-1M: twin: a web crawl
twin_webbase-1M: n=3105536 m=1000005 len=1..4700 shape=log2hist:1=0.00587597,2=0.909625,3=0.0615617,4=0.0120879,5=0.00501897,6=0.00301798,7=0.00205799,8=0.000485998,9=0.000164999,10=4.99998e-05,11=1.09999e-05,12=4.09998e-05,13=9.99995e-07 empty=0 corr=0.4988 place=smooth,runs class=long mean=1.90741 seed=1
```

</details>

<details>
<summary><code>scripts/segment_regions_fixed.txt</code> (163 lines)</summary>

```yaml
# Regions of segment layouts of the benchmarks of reduce_by_segment with fixed-length segments (RFC #2901): every
# segment of a point has one length, n = m * len. One line "name: key=value ..." per region, the syntax and the
# generator of segment_regions.txt (include/onedplbench/segment_generator.hpp; tools/seggen --expand lists the points).
#
# The regions of one length of segment_regions.txt (the data set of the offsets overload) are copied here with the
# same region lines, so the same layouts: the offsets overload is compared on them by running its benchmark on this
# file. The regions after them are documented uses of one length that only these benchmarks run.
#
# Before every region a comment "name: role: what it stands for (with the source in parentheses where there is one)".
#   core       a point of the core set of these benchmarks ("core at" names its size): the 6 core points of one
#              length of segment_regions.txt, rmsnorm_4096 and reads_150;
#   use        a documented use outside the core set;
#   twin       a twin of segment_regions.txt whose segments all have one length.
# Sources: the rows (A1 ... I6) and sections of the study of segment lengths across fields (2026-12-01), issues, and
# the references of RFC #2901.


# == Twins of the 16 reference inputs of RFC #2901 ==
# twin_conf5_4-8x8-05: twin: lattice QCD
twin_conf5_4-8x8-05: n=1916928 m=49152 len=1..39 shape=log2hist:6=1 empty=0 place=shuffle seed=1
# twin_dense2: twin: a dense 2000 x 2000 matrix
twin_dense2: n=4000000 m=2000 len=1..2000 shape=log2hist:11=1 empty=0 place=shuffle seed=1

# -- Fixed lengths --
# fixed_1: core at n = 2^24: L = 1 with 16.8M segments, the batched sum of CuPy reported slow (cupy#8092); also 11 of
# the 26 embedding features of MLPerf DLRM-DCNv2 (C1)
fixed_1:      n={2^16,2^20,2^24} avg=1 len=1 seed=21
# fixed_2: core at n = 2^20 and 2000000: L = 2, 1M segments at 2000000, a sum over the last axis reported much slower
# than a manual add
# (cccl#921); network-flow LP columns, exactly 2 entries, the ends of an arc, reduced per column by cuOpt PDLP (G2a)
fixed_2:      n={2^16,2^20,2000000,2^24} avg=2 len=2 seed=22
# fixed_4: use: rows of E3SM bilinear regridding maps, 4 source cells per target cell (A16); L = 4 of cupy#8092
fixed_4:      n={2^16,2^20,2^24} avg=4 len=4 seed=23
# fixed_16: use: L = 16 of the batched sums of cupy#8092 at 2^24 elements
fixed_16:     n={2^16,2^20,2^24} avg=16 len=16 seed=24
# fixed_2^22: use: trace columns of Airbender, 2^22 rows each; the region gives 1, 4 or 16 columns,
# the prover uses 12 to 192 columns per proof tree (H1)
fixed_2^22:   n=2^22..2^26*4 avg=4194304 len=4194304 seed=28

# -- More fixed lengths: batched sums, embedding features --
# fixed_8: use: L = 8 of cupy#8092 and an embedding feature of DLRM-DCNv2 (C1)
fixed_8:      n={2^16,2^20,2^24} avg=8 len=8 seed=64
# fixed_25: use: the cuDF example length (G1c) at larger sizes
fixed_25:     n={102400,1638400,26214400} avg=25 len=25 seed=65

# -- Large fixed lengths of HPC reductions --
# fixed_lattice: use: Wilson-line correlators of SIMULATeQCD, 96 stacks of 442368 sites (H2)
fixed_lattice:  n=42467328 avg=442368 len=442368 seed=69
# fixed_2^22_m96: use: 96 Airbender trace columns of 2^22 rows, 402653184 elements (H1)
fixed_2^22_m96: n=402653184 avg=4194304 len=4194304 seed=70

# -- Known lengths of real uses --
# fixed_3: use: interior rows of the 3-point stencil, about 10^6 rows (Bell-Garland, A10); the sizes, 2^16, 2^20 and
# 2^22 rows, are our choice around that
fixed_3:        n={196608,3145728,12582912} avg=3 len=3 seed=74
# fixed_5: use: the 5-point stencil (A10)
fixed_5:        n={327680,5242880,20971520} avg=5 len=5 seed=75
# fixed_7: core at n = 7340032: the 7-point 3D stencil, about 10^6 rows (A10)
fixed_7:        n={458752,7340032,29360128} avg=7 len=7 seed=76
# fixed_9: use: the 9-point stencil (A10)
fixed_9:        n={589824,9437184,37748736} avg=9 len=9 seed=77
# fixed_6: use: an embedding feature of length 6 of DLRM-DCNv2 (C1)
fixed_6:        n={393216,6291456} avg=6 len=6 seed=78
# fixed_10: use: an embedding feature of length 10 (C1)
fixed_10:       n={655360,10485760} avg=10 len=10 seed=79
# fixed_12: use: an embedding feature of length 12 (C1)
fixed_12:       n={786432,12582912} avg=12 len=12 seed=80
# fixed_27: use: the 27-point 3D stencil (A10); an embedding feature of length 27 (C1)
fixed_27:       n={1769472,28311552} avg=27 len=27 seed=81
# fixed_100: use: the longest embedding feature of DLRM-DCNv2, 46.7 % of its lookups (C1)
fixed_100:      n={6553600,104857600} avg=100 len=100 seed=82
# fixed_25_cudf: use: the cuDF billion-rows example, about 400 segments of 25 (G1c)
fixed_25_cudf: n=10000 avg=25 len=25 seed=83
# fixed_slices_48: use: sliceSum of Grid on the ensemble 48^3 x 96, slices of 110592 sites (H3)
fixed_slices_48: n=10616832 avg=110592 len=110592 seed=84
# fixed_slices_64: use: sliceSum of Grid on 64^3 x 128, slices of 262144 sites (H3)
fixed_slices_64: n=33554432 avg=262144 len=262144 seed=85
# fixed_image: use: all pixels of one DiffDVR image, 256 x 512 (H6)
fixed_image:     n=131072 m=1 len=131072 seed=86
# fixed_table: use: one table of 196608 buckets, the default config of the recsys-examples embedding benchmark (G1d)
fixed_table:     n=196608 m=1 len=196608 seed=87
# fixed_2^22_m12: use: 12 Airbender trace columns (H1)
fixed_2^22_m12:  n=50331648 avg=4194304 len=4194304 seed=88

# -- Argmax over the vocabulary of a model (the reduction is max there, the layout is the same; H5) --
# The number of rows is not published: 1 (a decode step), 64 (a batch), 512 (a prefill chunk).
# vocab_1000: use: an ImageNet head
vocab_1000:   n={1000,64000,512000} avg=1000 len=1000 seed=89
# vocab_30522: use: BERT
vocab_30522:  n={30522,1953408,15627264} avg=30522 len=30522 seed=90
# vocab_32000: core at n = 2048000 (64 rows): Llama-2
vocab_32000:  n={32000,2048000,16384000} avg=32000 len=32000 seed=91
# vocab_50257: use: GPT-2
vocab_50257:  n={50257,3216448,25731584} avg=50257 len=50257 seed=92
# vocab_128256: core at n = 8208384 (64 rows): Llama-3
vocab_128256: n={128256,8208384,65667072} avg=128256 len=128256 seed=93
# vocab_151936: use: Qwen2.5
vocab_151936: n={151936,9723904,77791232} avg=151936 len=151936 seed=94
# vocab_256000: use: Gemma-2
vocab_256000: n={256000,16384000,131072000} avg=256000 len=256000 seed=95

# -- Fixed sizes of two scientific codes --
# fixed_jidt_500: use: trials of the JIDT demo benchmark, 150 surrogates + 1 = 151 segments of N = 500 (study 5.3)
fixed_jidt_500:   n=75500 avg=500 len=500 seed=96
# fixed_jidt_1000: use: the same at N = 1000
fixed_jidt_1000:  n=151000 avg=1000 len=1000 seed=97
# fixed_jidt_2000: use: the same at N = 2000
fixed_jidt_2000:  n=302000 avg=2000 len=2000 seed=98
# fixed_jidt_4000: use: the same at N = 4000
fixed_jidt_4000:  n=604000 avg=4000 len=4000 seed=99
# fixed_512: use: the default 512-wide tiles of AIHWKit; the batch is not published: 64 and 1024 (study 5.3)
fixed_512:      n={32768,524288} avg=512 len=512 seed=100

# -- Rows of one length of further documented uses --
# The normalization layers of language models reduce every token over the hidden size (the RMSNorm of the Llama models
# is hidden_states.pow(2).mean(-1), GPT-2 and BERT have a LayerNorm); 2048 tokens per call is the smallest of the
# defaults of max_num_batched_tokens that vLLM sets on GPUs (2048, 8192 and 16384 by the use and the memory of the
# device); the sizes are those of the model configurations.
# rmsnorm_512: use: the RMSNorm of the latent keys and values of DeepSeek-V3 (kv_lora_rank 512)
rmsnorm_512:   n=1048576 avg=512 len=512 seed=118
# rmsnorm_768: use: the hidden size of GPT-2 and of BERT-base
rmsnorm_768:   n=1572864 avg=768 len=768 seed=119
# rmsnorm_1536: use: the RMSNorm of the latent queries of DeepSeek-V3 (q_lora_rank 1536)
rmsnorm_1536:  n=3145728 avg=1536 len=1536 seed=120
# rmsnorm_1600: use: the hidden size of GPT-2 XL
rmsnorm_1600:  n=3276800 avg=1600 len=1600 seed=121
# rmsnorm_3584: use: the hidden size of Qwen2.5-7B and of Gemma-2-9B
rmsnorm_3584:  n=7340032 avg=3584 len=3584 seed=122
# rmsnorm_4096: core at n = 8388608 (2048 tokens): the hidden size of Llama-2-7B, Llama-3-8B and Mistral-7B
rmsnorm_4096:  n=8388608 avg=4096 len=4096 seed=123
# rmsnorm_4608: use: the hidden size of Gemma-2-27B
rmsnorm_4608:  n=9437184 avg=4608 len=4608 seed=124
# rmsnorm_5120: use: the hidden size of Llama-2-13B
rmsnorm_5120:  n=10485760 avg=5120 len=5120 seed=125
# rmsnorm_7168: use: the hidden size of DeepSeek-V3
rmsnorm_7168:  n=14680064 avg=7168 len=7168 seed=126
# rmsnorm_8192: use: the hidden size of Llama-2-70B and Llama-3-70B
rmsnorm_8192:  n=16777216 avg=8192 len=8192 seed=127
# column_72: use: the vertical integral of precipitable water (TMQ) of E3SM sums the levels of every column, here
# the 72 levels of one of its configurations, over the 21600 columns of the ne30np4.pg2 grid
column_72:     n=1555200 avg=72 len=72 seed=128
# column_137: use: the 137 model levels of the IFS and ERA5, whose parameters include vertical integrals, over the
# 1440 x 721 points of the 0.25 degree grid of ERA5
column_137:    n=142238880 avg=137 len=137 seed=129
# reads_*: the mean quality of every read (FastQC, per-sequence quality scores) for the read lengths of the NovaSeq X,
# 2 x 50 to 2 x 300 bases; 65536 reads per call is our choice
# reads_50: use: reads of 50 bases
reads_50:      n=3276800 avg=50 len=50 seed=130
# reads_100: use: reads of 100 bases
reads_100:     n=6553600 avg=100 len=100 seed=131
# reads_150: core at n = 9830400 (65536 reads): reads of 150 bases
reads_150:     n=9830400 avg=150 len=150 seed=132
# reads_300: use: reads of 300 bases
reads_300:     n=19660800 avg=300 len=300 seed=133
# quad_*: a sum per element over its quadrature points (the element errors of MFEM) with the quadrature of the CEED
# bake-off problems BP1-BP4, q = p + 2 points per direction, and the largest number of elements of one process in their
# benchmark script (at most 3 * 2^20 nodes)
# quad_64: use: p = 2, 4^3 points, 2^18 elements
quad_64:       n=16777216 avg=64 len=64 seed=134
# quad_512: use: p = 6, 8^3 points, 2^13 elements
quad_512:      n=4194304 avg=512 len=512 seed=135
# quad_1000: use: p = 8, 10^3 points, 2^12 elements
quad_1000:     n=4096000 avg=1000 len=1000 seed=136
```

</details>

<details>
<summary><code>scripts/segment_regions_fixed_core.txt</code> (30 lines)</summary>

```yaml
# The core set of the segment layouts of the benchmarks of reduce_by_segment with fixed-length segments: the regions
# of segment_regions_fixed.txt the performance is judged on, at the sizes of their core points
# (run_compiled_benchmarks.sh -g segment_regions_fixed_core.txt), and two documented uses at exact sizes, one segment
# and the largest input. Every region line is the one of segment_regions_fixed.txt with only n narrowed, so its
# points are the same; the comments are those of segment_regions_fixed.txt.

# == Core points ==
# fixed_1: core at n = 2^24: L = 1 with 16.8M segments, the batched sum of CuPy reported slow (cupy#8092); also 11 of
# the 26 embedding features of MLPerf DLRM-DCNv2 (C1)
fixed_1:      n=2^24 avg=1 len=1 seed=21
# fixed_2: core at n = 2^20 and 2000000: L = 2, 1M segments at 2000000, a sum over the last axis reported much slower
# than a manual add
# (cccl#921); network-flow LP columns, exactly 2 entries, the ends of an arc, reduced per column by cuOpt PDLP (G2a)
fixed_2:      n={2^20,2000000} avg=2 len=2 seed=22
# fixed_7: core at n = 7340032: the 7-point 3D stencil, about 10^6 rows (A10)
fixed_7:        n=7340032 avg=7 len=7 seed=76
# vocab_32000: core at n = 2048000 (64 rows): Llama-2
vocab_32000:  n=2048000 avg=32000 len=32000 seed=91
# vocab_128256: core at n = 8208384 (64 rows): Llama-3
vocab_128256: n=8208384 avg=128256 len=128256 seed=93
# rmsnorm_4096: core at n = 8388608 (2048 tokens): the hidden size of Llama-2-7B, Llama-3-8B and Mistral-7B
rmsnorm_4096:  n=8388608 avg=4096 len=4096 seed=123
# reads_150: core at n = 9830400 (65536 reads): reads of 150 bases
reads_150:     n=9830400 avg=150 len=150 seed=132

# == Documented uses at exact sizes ==
# fixed_table: use: one table of 196608 buckets, the default config of the recsys-examples embedding benchmark (G1d)
fixed_table:     n=196608 m=1 len=196608 seed=87
# fixed_2^22_m96: use: 96 Airbender trace columns of 2^22 rows, 402653184 elements (H1)
fixed_2^22_m96: n=402653184 avg=4194304 len=4194304 seed=70
```

</details>

## Tables

- [Table 1. The matrices of the Williams and Bell–Garland set](#table-1)
- [Table 2. Two SNAP graphs](#table-2)
- [Table 3. Sources of matrices and graphs](#table-3)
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
- [Table 14. Documented uses of segments of one length, by class of length](#table-14)
- [Table 15. The core set of the fixed-length benchmarks](#table-15)
- [Table 16. The keys of a region](#table-16)
- [Table 17. Shapes and placements](#table-17)
- [Table 18. The core regions](#table-18)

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
    https://doi.org/10.1090/dimacs/074; D. A. Bader, H. Meyerhenke, P. Sanders and D. Wagner (eds.). *Graph Partitioning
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
31. <a id="ref-31"></a>NVIDIA. *CCCL: CUB device-wide segmented reduction and its benchmarks.*
    https://github.com/NVIDIA/cccl (`cub/benchmarks/bench/segmented_reduce`)
32. <a id="ref-32"></a>*Quantum chromodynamics.* Wikipedia. https://en.wikipedia.org/wiki/Quantum_chromodynamics
33. <a id="ref-33"></a>J. Leskovec and A. Krevl. *SNAP Datasets: Stanford Large Network Dataset Collection.* 2014.
    https://snap.stanford.edu/data
34. <a id="ref-34"></a>NVIDIA CCCL issue #11250. *[FEA]: collect segmented reduce benchmarks.* 2026.
    https://github.com/NVIDIA/cccl/issues/11250
35. <a id="ref-35"></a>NVIDIA CCCL issue #11251. *[SPIKE]: Investigate a distribution-based workload model for segmented
    algorithm benchmarks.* 2026. https://github.com/NVIDIA/cccl/issues/11251
36. <a id="ref-36"></a>NVIDIA CCCL issue #11024. *[FEA]: Add SuiteSparse Matrix Market workloads for segmented reduce.*
    2026. https://github.com/NVIDIA/cccl/issues/11024
37. <a id="ref-37"></a>NVIDIA CCCL issue #11313. *[FEA]: Collect representative DeviceSegmentedReduce workloads.* 2026.
    https://github.com/NVIDIA/cccl/issues/11313
38. <a id="ref-38"></a>NVIDIA CCCL issue #11315. *[SPIKE]: Characterize real segmented-workload distributions.* 2026.
    https://github.com/NVIDIA/cccl/issues/11315
39. <a id="ref-39"></a>*Gini coefficient.* Wikipedia. https://en.wikipedia.org/wiki/Gini_coefficient
40. <a id="ref-40"></a>*Entropy (information theory).* Wikipedia.
    https://en.wikipedia.org/wiki/Entropy_(information_theory)
41. <a id="ref-41"></a>NVIDIA CCCL issue #11317. *[SPIKE]: Compare real and modeled segmented-algorithm performance.*
    2026. https://github.com/NVIDIA/cccl/issues/11317
42. <a id="ref-42"></a>*Percentile.* Wikipedia. https://en.wikipedia.org/wiki/Percentile
43. <a id="ref-43"></a>*Coefficient of variation.* Wikipedia. https://en.wikipedia.org/wiki/Coefficient_of_variation
44. <a id="ref-44"></a>*Spearman's rank correlation coefficient.* Wikipedia.
    https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient
45. <a id="ref-45"></a>S. Vigna. *xoshiro / xoroshiro generators and the PRNG shootout* (reference code of
    `xoshiro256**` and splitmix64). https://prng.di.unimi.it/
46. <a id="ref-46"></a>*Total variation distance of probability measures.* Wikipedia.
    https://en.wikipedia.org/wiki/Total_variation_distance_of_probability_measures
47. <a id="ref-47"></a>CuPy issue #8092. *Batched cupy.sum on short reduction axes are slow.* 2024.
    https://github.com/cupy/cupy/issues/8092
48. <a id="ref-48"></a>MLCommons. *DLRM-DCNv2 benchmark (retired), README.*
    https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/retired_benchmarks/recommendation_v2/torchrec_dlrm/README.MD
49. <a id="ref-49"></a>MLCommons. *multi_hot.py of the DLRM-DCNv2 benchmark (retired).*
    https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/retired_benchmarks/recommendation_v2/torchrec_dlrm/multi_hot.py
50. <a id="ref-50"></a>NVIDIA CCCL issue #921. *Performance of small sums could be improved.* 2023.
    https://github.com/NVIDIA/cccl/issues/921
51. <a id="ref-51"></a>NVIDIA. *cuOpt.* The linear programs of its benchmarks (instances from
    https://plato.asu.edu/ftp/lptestset/):
    https://github.com/NVIDIA/cuopt/blob/4fdae250cb6727434da3855816f5be15cbb112ce/benchmarks/linear_programming/utils/get_datasets.py;
    the scaling of the constraint matrix column by column in PDLP, one block of threads per column:
    https://github.com/NVIDIA/cuopt/blob/4fdae250cb6727434da3855816f5be15cbb112ce/cpp/src/pdlp/initial_scaling_strategy/initial_scaling.cu#L236-L257
52. <a id="ref-52"></a>LAMMPS. *Benchmark log and data of the rhodopsin problem.*
    https://raw.githubusercontent.com/lammps/lammps/298d74992c38296279a7d13cf96c0a706dd4eca6/bench/log.15Jul25.rhodo.fixed.g++.1,
    https://github.com/lammps/lammps/blob/298d74992c38296279a7d13cf96c0a706dd4eca6/bench/data.rhodo
53. <a id="ref-53"></a>CERN Open Data Portal. *CMS Open Data record 31313: SingleMuon PFNano Run2016G.*
    https://opendata.cern.ch/record/31313
54. <a id="ref-54"></a>CERN Open Data Portal. *CMS Open Data record 30563: SingleMuon Run2016H NanoAODv9.*
    https://opendata.cern.ch/record/30563 (DOI 10.7483/OPENDATA.CMS.4BUS.64MV)
55. <a id="ref-55"></a>GraphSAGE project. *Protein-protein interaction graph (ppi.zip).*
    http://snap.stanford.edu/graphsage/ppi.zip
56. <a id="ref-56"></a>Open Graph Benchmark. *Graph property prediction* (ogbg-molhiv).
    https://ogb.stanford.edu/docs/graphprop/
57. <a id="ref-57"></a>SNAP. *web-Google: Google web graph.* https://snap.stanford.edu/data/web-Google.html
58. <a id="ref-58"></a>*SuiteSparse Matrix Collection, University of Florida mirror: matrices ASIC_680k and lp_osa_60.*
    https://www.cise.ufl.edu/research/sparse/MM/ (`MM/<group>/<name>.tar.gz`)
59. <a id="ref-59"></a>D. Merrill. *merge-spmv README* (statistics of Circuit5M).
    https://github.com/dumerrill/merge-spmv/blob/18895571ce9af960ee207dae541b0ffc701ea4bb/README.md
60. <a id="ref-60"></a>Open Graph Benchmark. *Molecule example main_pyg.py.*
    https://github.com/snap-stanford/ogb/blob/61e9784ca76edeaa6e259ba0f836099608ff0586/examples/graphproppred/mol/main_pyg.py#L76
61. <a id="ref-61"></a>PyTorch Geometric. *examples/reddit.py.*
    https://github.com/pyg-team/pytorch_geometric/blob/d1f2f8642387b6e0563d6aee227c39130746c738/examples/reddit.py#L21-L26
62. <a id="ref-62"></a>PyTorch Geometric. *examples/ogbn_train.py.*
    https://github.com/pyg-team/pytorch_geometric/blob/d1f2f8642387b6e0563d6aee227c39130746c738/examples/ogbn_train.py#L47-L53
63. <a id="ref-63"></a>Hugging Face. *Model configurations (vocabulary sizes)*: Llama-2
    https://huggingface.co/NousResearch/Llama-2-7b-hf/raw/8efe6c9b93655b934e27bd9981e3ec13e55aee9d/config.json, Llama-3
    https://huggingface.co/NousResearch/Meta-Llama-3-8B/raw/315b20096dc791d381d514deb5f8bd9c8d6d3061/config.json, BERT
    https://huggingface.co/google-bert/bert-base-uncased/raw/86b5e0934494bd15c9632b12f734a8a67f723594/config.json, GPT-2
    https://huggingface.co/openai-community/gpt2/raw/607a30d783dfa663caf39e06633721c8d4cfcd7e/config.json, Qwen2.5
    https://huggingface.co/Qwen/Qwen2.5-0.5B/raw/060db6499f32faf8b98477b0a26969ef7d8b9987/config.json, Gemma-2
    https://huggingface.co/unsloth/gemma-2-9b/raw/9145841c83add11c48155cd7bb87d8656703f997/config.json
64. <a id="ref-64"></a>NVIDIA. *NVBench.* Stopping criterion, noise and timeout:
    https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/docs/cli_help.md;
    cold measurement with the L2 flush and the blocking kernel:
    https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold.cu,
    https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold.cuh;
    the flush of the L2 cache, a memset of a buffer of its size:
    https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/l2flush.cuh#L46-L74
65. <a id="ref-65"></a>AMD. *primbench*, the benchmark library of rocPRIM (directory `shared/primbench` of the
    rocm-libraries repository).
    https://github.com/ROCm/rocm-libraries/blob/4c9884839ab5f59e3b44aa8b5520df0a9ef13a0d/shared/primbench/README.md;
    the flush of the cache, a memset of a buffer of 256 MiB by default:
    https://github.com/ROCm/rocm-libraries/blob/4c9884839ab5f59e3b44aa8b5520df0a9ef13a0d/shared/primbench/primbench.hpp#L83-L84,
    https://github.com/ROCm/rocm-libraries/blob/4c9884839ab5f59e3b44aa8b5520df0a9ef13a0d/shared/primbench/primbench.hpp#L2355-L2364
66. <a id="ref-66"></a>AMD. *rocPRIM benchmarks* (Google Benchmark) at the tag `rocm-6.4.0`, e.g. the segmented
    reduction benchmark:
    https://github.com/ROCm/rocPRIM/blob/rocm-6.4.0/benchmark/benchmark_device_segmented_reduce.cpp
67. <a id="ref-67"></a>Hugging Face Transformers. *The RMSNorm of the Llama models* (`LlamaRMSNorm`,
    `hidden_states.pow(2).mean(-1, keepdim=True)`):
    https://github.com/huggingface/transformers/blob/bdc94eee07d5198917c6f1a6fbe7d9dfa49c272b/src/transformers/models/llama/modeling_llama.py;
    DeepSeek-V3, `q_a_layernorm` and `kv_a_layernorm` over `q_lora_rank` and `kv_lora_rank`:
    https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/modeling_deepseek.py
68. <a id="ref-68"></a>Hugging Face. *Model configurations (hidden sizes)*: GPT-2
    https://huggingface.co/openai-community/gpt2/raw/607a30d783dfa663caf39e06633721c8d4cfcd7e/config.json, GPT-2 XL
    https://huggingface.co/openai-community/gpt2-xl/raw/15ea56dee5df4983c59b2538573817e1667135e2/config.json, BERT-base
    https://huggingface.co/google-bert/bert-base-uncased/raw/86b5e0934494bd15c9632b12f734a8a67f723594/config.json,
    Qwen2.5-7B https://huggingface.co/Qwen/Qwen2.5-7B/raw/d149729398750b98c0af14eb82c78cfe92750796/config.json,
    Gemma-2-9B https://huggingface.co/unsloth/gemma-2-9b/raw/9145841c83add11c48155cd7bb87d8656703f997/config.json,
    Gemma-2-27B https://huggingface.co/unsloth/gemma-2-27b/raw/ae96b425538ec2e31f9111dbe83f4a705f1eacaa/config.json,
    Llama-2-7B
    https://huggingface.co/NousResearch/Llama-2-7b-hf/raw/8efe6c9b93655b934e27bd9981e3ec13e55aee9d/config.json,
    Llama-2-13B
    https://huggingface.co/NousResearch/Llama-2-13b-hf/raw/4b54e9fdd2ebd8db0901d37b98d3a53bbfaa4503/config.json,
    Llama-2-70B
    https://huggingface.co/NousResearch/Llama-2-70b-hf/raw/d955dd853c3a2e520ba165462ae3208e7ddbe1e7/config.json,
    Llama-3-8B
    https://huggingface.co/NousResearch/Meta-Llama-3-8B/raw/315b20096dc791d381d514deb5f8bd9c8d6d3061/config.json,
    Llama-3-70B
    https://huggingface.co/NousResearch/Meta-Llama-3-70B/raw/fdbf133d993d2b8157e518bfc8bc4570b2d31c45/config.json,
    Mistral-7B
    https://huggingface.co/mistralai/Mistral-7B-v0.1/raw/27d67f1b5f57dc0953326b2601d68371d40ea8da/config.json,
    DeepSeek-V3 https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/e815299b0bcbac849fa540c768ef21845365c9eb/config.json
69. <a id="ref-69"></a>vLLM. *Scheduler configuration* (`DEFAULT_MAX_NUM_BATCHED_TOKENS = 2048`, the default of
    `max_num_batched_tokens`):
    https://github.com/vllm-project/vllm/blob/5fc22b6b6bee85ad159fc6d760948651d77573f2/vllm/config/scheduler.py;
    the defaults by usage and device:
    https://github.com/vllm-project/vllm/blob/05a3e0ef245f1fcea2514a23544726722d639a7b/vllm/engine/arg_utils.py#L3020-L3119
70. <a id="ref-70"></a>E3SM. *The vertically integrated precipitable water `TMQ` of the atmosphere model*:
    https://github.com/E3SM-Project/E3SM/blob/f4552203b85f148b0c1c9c5831c5d9b45b7622e2/components/eam/src/physics/cam/cam_diagnostics.F90#L1333-L1339;
    the levels of the configurations of `ne30np4` (among them 72):
    https://github.com/E3SM-Project/E3SM/blob/f4552203b85f148b0c1c9c5831c5d9b45b7622e2/components/eam/bld/namelist_files/namelist_defaults_eam.xml;
    the 21,600 columns of `ne30np4.pg2`:
    https://github.com/E3SM-Project/E3SM/blob/f4552203b85f148b0c1c9c5831c5d9b45b7622e2/components/eam/bld/config_files/horiz_grid.xml#L53
71. <a id="ref-71"></a>ECMWF. *L137 model level definitions*:
    https://confluence.ecmwf.int/display/UDOC/L137+model+level+definitions; *ERA5: data documentation* (the vertical
    integrals): https://confluence.ecmwf.int/display/CKB/ERA5%3A+data+documentation; *ERA5: What is the spatial
    reference* (1,440 points of longitude at 0.25°):
    https://confluence.ecmwf.int/display/CKB/ERA5%3A+What+is+the+spatial+reference
72. <a id="ref-72"></a>S. Andrews. *FastQC: per sequence quality scores* (the mean quality of every read).
    https://github.com/s-andrews/FastQC/blob/fb935dbae29b6d262471b3c80cf81340f3ed3fd3/uk/ac/babraham/FastQC/Modules/PerSequenceQualityScores.java#L93-L104
73. <a id="ref-73"></a>Illumina. *NovaSeq X Series specifications* (read lengths of 2 × 50 to 2 × 300 bases).
    https://www.illumina.com/systems/sequencing-platforms/novaseq-x-plus/specifications.html
74. <a id="ref-74"></a>MFEM. *The errors per element of a grid function* (`ComputeElementLpErrors`).
    https://github.com/mfem/mfem/blob/1d76b9947f2bf1aa95025573d9c2b9a3eb0de157/fem/gridfunc.cpp
75. <a id="ref-75"></a>CEED. *Bake-off problems* (`q = p + 2` quadrature points per direction for BP1 to BP4):
    https://ceed.exascaleproject.org/bps/; the numbers of elements of the libCEED benchmark script:
    https://github.com/CEED/libCEED/blob/d5737f0cb68aa0e8b2fe81fe7fe95b13769abf4d/benchmarks/petsc-bps.sh#L21-L28
76. <a id="ref-76"></a>NVIDIA. *CCCL: the fixed-size segmented reduction of CUB.* The benchmark:
    https://github.com/NVIDIA/cccl/blob/93f95c1a51762bb7814611e9ce6533cbb38c8a55/cub/benchmarks/bench/segmented_reduce/fixed_size_base.cuh;
    the mappings (a thread, a warp or a block per segment):
    https://github.com/NVIDIA/cccl/blob/afde9a4f81883a2efb2fe4b8b7a11a107e4d205a/cub/cub/device/dispatch/kernels/kernel_segmented_reduce.cuh;
    the two passes for long segments:
    https://github.com/NVIDIA/cccl/blob/c74fcd9013d0cda846eb650d2afe396704dc1cf9/cub/cub/device/dispatch/dispatch_segmented_reduce.cuh
