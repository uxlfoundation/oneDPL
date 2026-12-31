# Benchmarking segmented reduction

**Separate offset and fixed-length benchmarks**

Table of contents:

- [1. Introduction](#1-introduction)
- [2. Problem statement](#2-problem-statement)
- [3. Proposal overview](#3-proposal-overview)
  - [3.1 Decisions requested](#31-decisions-requested)
- [4. Workload characterization](#4-workload-characterization)
  - [4.1 Source data](#41-source-data)
  - [4.2 Classes of the distributions and layout kinds](#42-classes-of-the-distributions-and-layout-kinds)
  - [4.3 Spread and concentration](#43-spread-and-concentration)
  - [4.4 Length classes and size tiers](#44-length-classes-and-size-tiers)
  - [4.5 Limits of synthetic modeling](#45-limits-of-synthetic-modeling)
  - [4.6 Empty segments and ordering](#46-empty-segments-and-ordering)
  - [4.7 Fixed-length workloads in practice](#47-fixed-length-workloads-in-practice)
  - [4.8 Additional evidence from library call sites (#2902)](#48-additional-evidence-from-library-call-sites-2902)
  - [4.9 Key findings and recommendations for benchmark
    design](#49-key-findings-and-recommendations-for-benchmark-design)
- [5. Benchmark design](#5-benchmark-design)
  - [5.1 Benchmark architecture](#51-benchmark-architecture)
  - [5.2 Offsets generator](#52-offsets-generator)
    - [5.2.1 Selection of the workload generation approach](#521-selection-of-the-workload-generation-approach)
    - [5.2.2 Generation inputs and outputs](#522-generation-inputs-and-outputs)
    - [5.2.3 Generator contract](#523-generator-contract)
  - [5.3 Workload selection](#53-workload-selection)
    - [5.3.1 Proposed core benchmark inputs](#531-proposed-core-benchmark-inputs)
    - [5.3.2 Controlled comparisons](#532-controlled-comparisons)
    - [5.3.3 Numerical calibration](#533-numerical-calibration)
    - [5.3.4 Exact synthetic presets and diagnostics](#534-exact-synthetic-presets-and-diagnostics)
    - [5.3.5 Offset-based segments](#535-offset-based-segments)
    - [5.3.6 Fixed-length segments: parameters and core benchmark
      selection](#536-fixed-length-segments-parameters-and-core-benchmark-selection)
    - [5.3.7 Core benchmark coverage and limitations](#537-core-benchmark-coverage-and-limitations)
    - [5.3.8 Extended and real-data coverage](#538-extended-and-real-data-coverage)
    - [5.3.9 Types and operations: a separate benchmark axis](#539-types-and-operations-a-separate-benchmark-axis)
  - [5.4 Measurement methodology](#54-measurement-methodology)
  - [5.5 Implementation and integration](#55-implementation-and-integration)
    - [5.5.1 Reproducibility and integration](#551-reproducibility-and-integration)
    - [5.5.2 Implementation status](#552-implementation-status)
- [6. Evaluation and adoption](#6-evaluation-and-adoption)
  - [6.1 Reporting and performance metrics](#61-reporting-and-performance-metrics)
  - [6.2 Regression policy](#62-regression-policy)
  - [6.3 Benchmark validation](#63-benchmark-validation)
    - [6.3.1 Validation of the core benchmark coverage](#631-validation-of-the-core-benchmark-coverage)
    - [6.3.2 Sensitivity and redundancy study](#632-sensitivity-and-redundancy-study)
  - [6.4 Execution strategy and cost](#64-execution-strategy-and-cost)
  - [6.5 Proposed decision](#65-proposed-decision)
- [7. Open questions](#7-open-questions)
- [Appendix A. Statistics and full distributions of 16 well-known
  inputs](#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs)
  - [A.1 The inputs and their statistics](#a1-the-inputs-and-their-statistics)
  - [A.2 Full distributions](#a2-full-distributions)
  - [A.3 Synthetic copies of the inputs](#a3-synthetic-copies-of-the-inputs)
- [Appendix B. Real data files](#appendix-b-real-data-files)
  - [B.1 File format of the segments](#b1-file-format-of-the-segments)
  - [B.2 Preparation of the data, step by step](#b2-preparation-of-the-data-step-by-step)
  - [B.3 Delivery of the data](#b3-delivery-of-the-data)
  - [B.4 Reference inputs by layout kind](#b4-reference-inputs-by-layout-kind)
- [Appendix C. Proposed configuration files](#appendix-c-proposed-configuration-files)
- [Appendix D. Review of existing benchmarks of segmented
  reduction](benchmarking_existing_benchmarks.md#appendix-d-review-of-existing-benchmarks-of-segmented-reduction)
- [Appendix E. Real uses and their data](benchmarking_real_uses.md#appendix-e-real-uses-and-their-data)
- [Appendix F. Measurement methodology in
  detail](benchmarking_methodology.md#appendix-f-measurement-methodology-in-detail)
- [Appendix G. The ordering experiment](#appendix-g-the-ordering-experiment)
- [Appendix H. The SuiteSparse Matrix Collection by length class and size
  tier](#appendix-h-the-suitesparse-matrix-collection-by-length-class-and-size-tier)
  - [H.1 Method](#h1-method)
  - [H.2 The map by size range](#h2-the-map-by-size-range)
  - [H.3 Shares of the segments and of the elements](#h3-shares-of-the-segments-and-of-the-elements)
  - [H.4 Families of problems and classes of the
    distributions](#h4-families-of-problems-and-classes-of-the-distributions)
  - [H.5 Empty segments, columns and powers of two](#h5-empty-segments-columns-and-powers-of-two)
  - [H.6 Layout kinds](#h6-layout-kinds)
  - [H.7 Selection of the core benchmark points](#h7-selection-of-the-core-benchmark-points)
- [References](#references)

## 1. Introduction

The offset-based and fixed-length overloads of `reduce_by_segment`
([RFC #2848](https://github.com/uxlfoundation/oneDPL/pull/2848)) reduce each segment of an input sequence to a single
result.

A segment layout specifies how `N` input elements are partitioned into `M` contiguous segments. Each segment length
`L[i]` is a nonnegative integer. The lengths sum to `N`, and the mean length is `N/M` for `M > 0`. For the fixed-length
layouts considered here, every segment has length `L` and `N = M * L`.

A benchmark workload combines a layout with input values, data types, and a reduction operation. [Table 1](#table-1)
summarizes how the layout can affect performance.

<a id="table-1"></a>**Table 1. Segment layout properties and their effects on performance.**

| Layout property | Potential effect on performance |
|---|---|
| Input size N | Determines the working set and the relative cost of call overhead |
| Segment count M | Determines the number of outputs and the available parallelism across segments |
| Segment length distribution | Affects load balance and parallelism within segments |
| Empty segments | Require output and boundary processing even when there are no elements to reduce |
| Segment order | Affects local load balance and boundary processing |

For the offset-based overload, two layouts with the same N and M can differ substantially in performance. Even
reordering the same segment lengths can change how evenly the work is distributed.

## 2. Problem statement

The existing oneDPL benchmark suite covers the key-based overload of `reduce_by_segment`. The two overloads proposed in
RFC #2848 still need dedicated benchmarks in the suite ([Section 5.5.2](#552-implementation-status)).

Testing every combination of workload parameters is impractical. Arbitrarily chosen synthetic workloads may miss
regressions or gains from optimizations that affect real applications.

The challenge is to design a compact, reproducible benchmark suite that covers the workload characteristics relevant to
both overloads, detects practically significant performance changes, supports consistent comparisons between
implementations, and fits within the available execution time.

## 3. Proposal overview

This RFC proposes two benchmarks that share configuration processing, input value generation, correctness checks,
timing, and reporting. The offset-based benchmark generates reproducible offsets from a layout specification and a seed,
as defined in [Section 5.2.3](#523-generator-contract). The fixed-length benchmark takes L and M directly and allocates
no offsets. For each comparison, the oneDPL and CUB benchmarks use identical segment boundaries and input values.

The workload study in [Section 4](#4-workload-characterization) identifies which layout properties vary across
applications and over what ranges. These observations guide the selection of controlled comparisons that target specific
properties while holding others constant where feasible. The selection is independent of the dispatch thresholds of the
current implementation.

The [initial core benchmark](#531-proposed-core-benchmark-inputs) is the small set of configurations for routine
regression checks: 68 benchmark points ([Section 5.1](#51-benchmark-architecture)), 41 for the offset-based overload and
27 for the fixed-length overload. The points of the offset-based overload are selected by the 12 layout kinds found in a
collection of 2,904 matrices ([Table 7](#table-7)) and by the size tier of the input ([Section
4.4](#44-length-classes-and-size-tiers)). Extended workloads probe additional regimes ([Section
5.3.8](#538-extended-and-real-data-coverage)). The [validation study](#63-benchmark-validation) assesses how the
selected workloads respond to implementation changes. An optional comparison with reference inputs, real matrices of
every layout kind ([Appendix B.4](#b4-reference-inputs-by-layout-kind)), checks whether the core benchmark detects the
regressions observed on them.

Two measures describe how much of the collection the offset-based points cover. Under the proposed criterion (the same
size tier and a limit on the distance between the two layouts, [Appendix H.1](#h1-method)) they represent 90.4 % of the
eligible problems, the distinct problems of the collection with at least 256 elements. The represented problems contain
30.5 % of the elements of all eligible problems, because a few very large graphs dominate the element count. [Table
21](#table-21) reports both measures. Neither estimates how often applications call oneDPL or which fraction of the
regressions the benchmark detects ([Section 5.3.7](#537-core-benchmark-coverage-and-limitations)).

The primary metric is the completed-call latency: the elapsed time measured on the host from the start of an algorithm
call until its completion. Results are reported for individual workloads and for workload families (groups of similar
layouts, [Section 5.3.5](#535-offset-based-segments)), with a separate overall summary for each overload.

### 3.1 Decisions requested

This RFC seeks approval of the benchmark architecture, the initial workload selection, and the measurement protocol. It
also asks reviewers to decide whether to use cold-cache or warm-cache conditions for primary measurements ([Section
5.4](#54-measurement-methodology)). [Section 6.5](#65-proposed-decision) lists the proposed decisions and conditions for
initial adoption.

## 4. Workload characterization

The [usage study in #2902](https://github.com/uxlfoundation/oneDPL/pull/2902) identifies library call sites, operations,
and types. This section examines segment layouts from matrices, graphs, and other applications. A computational pattern
alone does not establish that an application calls a particular library algorithm. Neither study establishes how
frequently these workloads occur in production ([S1][s1]).

**Evidence policy.** Source tags identify the exact study, dataset, issue or code location used for a claim. They
distinguish observed layouts, documented benchmarks, application configurations or derived computational patterns, and
implementation dispatch conditions. Where available, the primary sources behind the survey in #2902 are included.
Quantities derived from published values are labeled as such. The presets, test counts, parameter sweeps, and acceptance
rules in [Section 5](#5-benchmark-design) and [Section 6](#6-evaluation-and-adoption) are proposals unless explicitly
identified as reported results. The measurements in [Section 4.5](#45-limits-of-synthetic-modeling), [Section
4.6](#46-empty-segments-and-ordering), [Appendix A.3](#a3-synthetic-copies-of-the-inputs), and [Appendix
G](#appendix-g-the-ordering-experiment) are preliminary results from a prototype of the offset-based implementation
([S49][s49]).

### 4.1 Source data

The segment layouts that this section examines come mainly from the SuiteSparse Matrix Collection ([S4][s4]): all 2,904
matrices of its index, from many application fields, among them structural problems, circuit simulation, optimization
and graphs. A CSR (compressed sparse row) row length or graph degree is interpreted as a segment length. [Table
2](#table-2) summarizes the statistics of the matrices, computed from the row lengths of the original files ([Appendix
H.1](#h1-method) describes the method). The mean, the percentiles and CV (the coefficient of variation) include the
empty segments. CV is the standard deviation divided by the mean, and max/mean is the longest segment divided by the
mean length.

Layouts that are mostly empty are rare in the collection, and layouts with one dominant segment practically do not
occur, but other applications have both. So the section also uses public data from other sources: collision events,
molecules, vertex degrees and connected components of graphs ([Table E4](benchmarking_real_uses.md#table-e4), [Table
E5](benchmarking_real_uses.md#table-e5)), the documented uses of [Table E1](benchmarking_real_uses.md#table-e1) and the
call sites of [Section 4.8](#48-additional-evidence-from-library-call-sites-2902).

[Appendix A](#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs) gives the statistics and the full
distributions of 16 well-known inputs, most of them from studies of SpMV (sparse matrix-vector multiplication). They
serve for comparison with published results and do not determine the benchmark points.

<a id="table-2"></a>**Table 2. Statistics of the 2,904 matrices of the SuiteSparse Matrix Collection.** One row per
statistic: the value that 10 %, 25 %, 50 %, 75 % and 90 % of the matrices do not exceed, and the maximum. Every row is
sorted on its own, so a column is not one matrix.

| Statistic | 10 % | 25 % | 50 % | 75 % | 90 % | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| Number of elements N | 1,544 | 6,858 | 57,162 | 662,922 | 5,158,388 | 11,588,725,964 |
| Number of segments M | 223 | 912 | 4,941 | 40,366 | 274,087 | 226,196,185 |
| Mean length | 3.4 | 4.9 | 8.2 | 21.1 | 53.4 | 43,758 |
| Median length | 3 | 4 | 6 | 16 | 45 | 43,758 |
| 99th percentile of the length (P99) | 5 | 9 | 22 | 62 | 144 | 90,951 |
| Longest segment | 5 | 13 | 44 | 274 | 2,272 | 210,795,477 |
| CV | 0.04 | 0.20 | 0.50 | 1.26 | 3.66 | 6,604 |
| Max/mean | 1.01 | 1.40 | 3.23 | 15.1 | 211 | 99,325,783 |
| Empty segments | 0 | 0 | 0 | 0 | < 0.01 % | 93.8 % |

[Figure 1](#figure-1) shows the median, P99 and the maximum of the lengths over all matrices. In half of the matrices
the median length is at most 6, P99 at most 22 and the maximum at most 44 elements, while in one matrix of ten the
maximum is 2,272 elements or more.

<a id="figure-1"></a>![Segment lengths of the collection](figures/collection_length_ranges.svg)

*Figure 1. Median, P99 and maximum segment length of the 2,904 matrices of the SuiteSparse Matrix Collection. For a
share of the matrices on the horizontal axis, a curve gives the length that this share does not exceed. Every curve is
sorted on its own, so a position on the axis is not one matrix. The lengths are on a log10 axis, and the dashed lines
separate the length classes T, S, W and D ([Section 4.4](#44-length-classes-and-size-tiers)). ([S4][s4]) [Open the
figure](figures/collection_length_ranges.svg?raw=true) to see the value under the mouse pointer.*

### 4.2 Classes of the distributions and layout kinds

The segment lengths of one input can all be equal or differ by several orders of magnitude. [Table 3](#table-3) sorts
the distributions of the segment lengths into seven classes by four statistics: CV, max/mean, the share of empty
segments and the share of the elements in the longest segment. None of them depends on the scale of the lengths. The
criteria are applied in the order dominant segment, mostly empty, extreme tail, heavy tail, fixed or nearly fixed
length, narrow, moderate spread, so every distribution belongs to exactly one class.

The edges of the classes were set at gaps between 39 distributions that this document describes with the same
statistics, taken from matrices of the collection and from other sources. [Appendix
E.5](benchmarking_real_uses.md#e5-catalog-of-the-reference-distributions) lists them and names a typical member of every
class, which [Figure E1](benchmarking_real_uses.md#figure-e1) shows. In the whole collection there are matrices close to
most of these edges: the classes are a convention, not separate groups.

<a id="table-3"></a>**Table 3. Classes of the distributions.** One row per class: its criterion, the number of matrices
of the collection in it, the range of the statistic that defines the class over the middle 80 % of these matrices (for
fixed lengths, of the mean length), examples from other sources, and the presets of the core benchmark that cover it. A
preset is a named set of parameters of the offsets generator ([Section
5.3.4](#534-exact-synthetic-presets-and-diagnostics)); the core benchmark is the small set of configurations for routine
regression checks ([Section 5.3.1](#531-proposed-core-benchmark-inputs), its presets in [Section
5.3.5](#535-offset-based-segments)). The number in parentheses after an example or a preset is its value of the same
statistic.

| Class | Criterion | Matrices of the collection | Range over the middle 80 % | Examples from other sources | Core benchmark presets |
|---|---|---:|---|---|---|
| Fixed or nearly fixed length | max/mean <= 1.1 and CV <= 0.03 | 260 (9.0 %) | mean 2 to 39, median 5 | full neighbor lists of molecular dynamics (mean 752) | fixed_4, fixed_64 |
| Narrow | max/mean < 4 and CV <= 0.3 | 703 (24.2 %) | CV 0.06 to 0.27, median 0.15 | particle-flow candidates per collision event (0.18) | narrow (0.149) |
| Moderate spread | max/mean < 20 | 1,263 (43.5 %) | max/mean 1.8 to 12.7, median 3.7 | atoms per molecule (8.7), embedding bags of a recommendation model (12.1) | broad_8 (1.88), broad_16 (1.94), broad_32 (1.97), broad (1.98), broad_512 (2.00), broad_8192 (2.00), mix_128 (3), short_mix (4) |
| Heavy tail | 20 <= max/mean < 1000 | 563 (19.4 %) | max/mean 27 to 436, median 123 | degrees of a protein interaction graph (25.5) | tail_16 (32), tail_8 (94), short_tail (96), tail_64 (192) |
| Extreme tail | max/mean >= 1000 | 83 (2.9 %) | max/mean 1,426 to about 120,500, median 4,179 | in-degrees of a citation graph (1910) | extreme_tail (1500), giants_8 (1536) |
| Mostly empty | at least 50 % of the segments are empty | 28 (1.0 %) | 53 % to 84 % empty, median 62 % | photons (81.2 %) and fat jets (92.2 %) per collision event | mostly_empty (81.25 %) |
| Dominant segment | one segment holds at least 50 % of the elements | 4 (0.1 %) | N of at most 8 | connected components of a web graph (97.7 %), a data set grouped by a categorical feature (89.6 %) | giant (90 %) |

Remarks on [Table 3](#table-3):

- **Empty segments cross the classes.** In 101 matrices 10 % to 50 % of the segments are empty, in half of these
  matrices between 16 % and 35 %. 37 of them have a moderate spread, 57 a heavy tail and 7 an extreme tail. The preset
  empty_pair covers this with 18.75 % of empty segments.
- **Classes and presets match in both directions.** Every class has a preset of the core benchmark that represents it by
  the statistic that defines the class. Every shape among the presets of the core benchmark has real distributions
  behind it; the points of tier I ([Section 5.3.5](#535-offset-based-segments)) repeat shapes of the other tiers at a
  small N.
- **A preset matches its class in one statistic only.** It reproduces neither the other statistics nor the whole range
  of the class: `broad` has max/mean 1.98, while the median over the matrices of moderate spread is 3.7. Whether the
  presets reproduce the performance behavior of the classes is the subject of the validation of [Section
  6.3.1](#631-validation-of-the-core-benchmark-coverage).
- **The classes describe shapes, not how often they occur.** The counts are those of the matrices of the collection, not
  frequencies of library calls.
- **Two more descriptions.** The classes describe the shape of a distribution, not its scale. [Section
  4.4](#44-length-classes-and-size-tiers) places a layout on the scale by its length class and the size tier of the
  input. The layout kind ([Figure 2](#figure-2), [Table 7](#table-7)) tells which length classes hold the segments and
  which hold the elements; the points of the offsets benchmark are selected by the layout kind and the size tier
  ([Section 5.3.5](#535-offset-based-segments)).

One gap remains: the longest tails. 68 of the 83 matrices with an extreme tail exceed the largest max/mean of the
presets without a dominant segment (1536 in giants_8), and the median over the class is 4,179. This justifies an
extended point with a longer tail ([Section 5.3.8](#538-extended-and-real-data-coverage)).

**Layout kinds.** The classes do not tell where on the scale the segments and the elements of an input lie. [Figure
2](#figure-2) shows this for all 2,904 matrices of the collection ([S4][s4], [Appendix
H](#appendix-h-the-suitesparse-matrix-collection-by-length-class-and-size-tier)), by the length classes of [Section
4.4](#44-length-classes-and-size-tiers): T (lengths 0 to 4), S (5 to 256), W (257 to 4K) and D (above 4K). The layout
kind of a matrix follows from two sets of length classes: those that hold at least 10 % of its segments, and those that
hold at least 10 % of its elements. 35 combinations of the two sets occur, and they form 12 kinds; [Table 7](#table-7)
gives the rule and the counts, and [Appendix H.6](#h6-layout-kinds) the combinations. The data from other sources whose
lengths are available, among them collision events, molecules and graph degrees, fall in eight of these kinds and add no
further one ([Table E5](benchmarking_real_uses.md#table-e5)).

<a id="figure-2"></a>![Layout kinds of the collection](figures/suitesparse_kinds.svg)

*Figure 2. The 12 layout kinds of the SuiteSparse Matrix Collection: the shares of the segments (bars) and of the
elements (line) by length range ([Section 4.4](#44-length-classes-and-size-tiers); dashed lines separate the length
classes T, S, W and D) of the typical matrix of every kind ([Appendix H.1](#h1-method), [Table H6](#table-h6)). The thin
lines and the band show the 10 % to 90 % range over the matrices of the kind; the number of matrices and their share of
all elements of the collection stand above every panel. The ranges do not resolve variation within a range. ([S4][s4])
[Open the figure](figures/suitesparse_kinds.svg?raw=true) to see the value under the mouse pointer.*

The bars count the segments of every length range, and the line the elements in them: every segment costs its boundary
and its output, every element a read. [Figure 2](#figure-2) shows:

- **Short segments in most matrices.** In the 2,504 matrices (86.2 %) of the kinds 1 to 5 neither W nor D holds 10 % of
  the elements.
- **Most elements in few matrices.** The 400 matrices of the kinds 6 to 12 (13.8 %) hold 64.9 % of all elements of the
  collection; the 36 matrices of kind 12 alone, among them 15 graphs, hold 32.6 %.
- **Segments and elements in different classes.** In the typical matrix of kind 12 the segments longer than 256 are
  4.8 % of the segments and hold 70.3 % of the elements.
- **What the ranges do not tell.** Fixed lengths, narrow distributions and empty segments look alike inside one range:
  kind 1 has matrices of all three. The classes of [Table 3](#table-3) tell them apart.

Neither share measures the time: whether two layouts respond differently to a change of the implementation is for the
measurements to show ([Section 6.3](#63-benchmark-validation)).

What this means for the oneDPL benchmarks:

- **Regular lengths.** The classes of fixed or nearly fixed length and of narrow lengths motivate the fixed and
  bounded-uniform primitives (the building blocks of the offsets generator, [Section 5.2](#52-offsets-generator)), and
  the class of moderate spread a wider uniform distribution.
- **Tails.** The two tail classes motivate independent controls over tail lengths and weights.
- **All layout kinds.** The benchmark suite needs inputs of every layout kind, not only of the frequent ones; [Table
  17](#table-17) gives the core points of every kind, and [Section 5.3.7](#537-core-benchmark-coverage-and-limitations)
  the share of its matrices that they represent.
- **Empty and dominant segments.** The classes with empty and dominant segments motivate the histogram weight of length
  0 and `dominant_share` (the share of the elements in one dominant segment).

### 4.3 Spread and concentration

This section looks at how much the segment lengths of one input differ among themselves. [Figure 3](#figure-3) shows two
measures of it for the matrices of every layout kind ([Table 7](#table-7)): the CV of the lengths, and max/mean, the
longest segment divided by the mean length. A CV of 0 and a max/mean of 1 mean that all segments have the same length;
the larger they are, the wider the spread and the longer the tail. The dashed lines are the values of a broad uniform
distribution, about 0.58 and 2. In the kinds 9 to 12 at least nine of ten matrices lie above both lines: some of their
segments are much longer than the mean. In the kinds 1 and 5, which lie in one length class, at least half of the
matrices lie below both. [Table 4](#table-4), after the figure, turns these observations, and those on the mean, the
size and the empty segments, into requirements on the benchmark.

<a id="figure-3"></a>![Spread of the segment lengths by layout kind](figures/collection_spread.svg)

*Figure 3. Spread of the segment lengths by layout kind: the CV (left) and max/mean (right) of the matrices of the
SuiteSparse Matrix Collection. The dot is the median over the matrices of the kind, and the bar covers 10 % to 90 % of
them; a CV below 0.01 is drawn at 0.01. The dashed lines mark a broad uniform distribution. The axes are log10.
([S4][s4]) [Open the figure](figures/collection_spread.svg?raw=true) to see the values under the mouse pointer.*

<a id="table-4"></a>**Table 4. Observations on the collection and their consequences.** One row per observation on the
2,904 matrices: what it means for the benchmark.

| Observation | Consequence for the benchmark |
|---|---|
| The middle 80 % of the mean lengths go from 3.4 to 53, and of the sizes N from about 1,500 to 5.2 million | Vary size and mean separately, subject to integer and memory constraints, with most points at short means. |
| CV <= 0.03 in 9.1 % of the matrices, and from 0.03 to 0.3 in 26.1 % | Include fixed and narrow distributions; broad uniform alone is insufficient. |
| CV from 0.3 to 1 in 34.5 % | Include moderate spread at a matched mean and count. |
| CV above 1 in 30.3 %; max/mean at least 20 in 22.9 %, and at least 1,000 in 3.0 % | Include short, skewed layouts and an extreme but sparse tail. |
| Half of the elements or more in segments longer than 256 in 3.9 % | Include long segments and low segment counts. |
| Empty rows in 10.1 %, and at least 10 % of empty rows in 4.4 % | Include empty segments and vary their placement ([Section 4.6](#46-empty-segments-and-ordering)). |

All numerical observations in [Table 4](#table-4) are calculated from the matrices of the collection ([Appendix
H](#appendix-h-the-suitesparse-matrix-collection-by-length-class-and-size-tier)). ([S4][s4]) The collection is not a
frequency-weighted survey of library calls: that 35 % of its matrices have a CV of at most 0.3 does not imply that 35 %
of all calls do. A fitted distribution is also not a performance model.

### 4.4 Length classes and size tiers

The statistics of Sections [4.1](#41-source-data) to [4.3](#43-spread-and-concentration) describe the shape of a
distribution. This section adds its scale: one ladder of edges, taken from the levels of parallel execution on a GPU in
SYCL (a work-item, a sub-group, a work-group and the whole device), classifies both the segment lengths and the size of
the input ([Table 5](#table-5)). The ladder follows the execution model, not the dispatch thresholds of an
implementation ([Section 4.9](#49-key-findings-and-recommendations-for-benchmark-design)). The edges of [Table
5](#table-5) are fixed for this version of the benchmark suite and apply to all devices, so that the classes and their
aggregates stay comparable across devices. The levels of execution explain the choice of the edges; the actual mapping
of the segments to the levels of execution and the saturation of the device depend on the hardware and the
implementation.

<a id="table-5"></a>**Table 5. Length classes and size tiers.** One row per class of the segment length or tier of the
input size: the edges that divide it into ranges, its ranges, and the level of execution that motivates its edges. Every
range includes its upper edge, and K is 1,024.

| Axis | Class or tier | Edges | Ranges (elements) | Level of execution |
|---|---|---|---|---|
| Segment length | T | 4 | 0-4 | one work-item reduces the segment; the cost of a segment outweighs that of its elements, so an empty segment and a segment of 1 to 4 elements are not told apart |
| Segment length | S | 128, 256 | 5-128, 129-256 | one sub-group of 32 work-items, with up to 4 elements per work-item for lengths up to 128 and up to 8 for lengths up to 256 |
| Segment length | W | 1K, 4K | 257-1K, 1K-4K | one work-group of up to 1,024 work-items, with up to 1 element per work-item for lengths up to 1K and up to 4 for lengths up to 4K |
| Segment length | D | 64K, ... | 4K-64K, >64K | several work-groups, or many elements per work-item |
| Input size | I | 256, 1K, 4K | <= 256, 257-1K, 1K-4K | the whole input fits one work-group; the launch and the latencies can dominate the time |
| Input size | II | 16K, 64K, 256K | 4K-16K, 16K-64K, 64K-256K | the input may occupy only a part of the device |
| Input size | III | 1M, 4M, 16M, ... | 256K-1M, 1M-4M, 4M-16M, ... | the input may expose enough parallelism to saturate the device; the bandwidth of the cache or of the memory may then become the main limit |

Notes on [Table 5](#table-5):

- **The edge 256K.** About 256K elements give every work-item of a large GPU, which runs on the order of 10<sup>5</sup>
  work-items at once, a few elements; a smaller GPU can be saturated by fewer elements, but the edge stays the same.
- **The class of a layout** is the class of its element-weighted median length: for N > 0, the smallest segment length L
  for which the segments of length at most L hold at least half of all elements (a layout without elements has the
  median 0). It shows where the work of reading the elements lies. A layout is mixed if at least two classes hold 10 %
  of its elements or more each, and homogeneous otherwise.
- **The tier of an input** is that of its number of elements N.
- **Ranges.** The shares of the segments and of the elements (defined below) are counted in the ranges of the lengths,
  and the inputs in the ranges of the sizes (powers of four). A histogram by powers of two, with the lengths 0 to 4 as
  one range, can refine the ranges of the lengths where needed; [Appendix
  H](#appendix-h-the-suitesparse-matrix-collection-by-length-class-and-size-tier) gives one for the whole collection.
  Segments longer than 64K can be divided further, e.g. at 1M and 16M.
- **Three descriptions of a layout.** The seven classes of [Section
  4.2](#42-classes-of-the-distributions-and-layout-kinds) describe the shape of a distribution ([Table 3](#table-3));
  the length class and the size tier describe its scale and give its cell ([Table 6](#table-6)); the layout kind tells
  which length classes hold its segments and which its elements ([Table 7](#table-7)). A benchmark point has all three.

For a length range B, the segment share is `count(L[i] in B) / M`; the element share is `sum(L[i] for L[i] in B) / N`.
The two describe different costs. Empty segments contribute to the first, but not to the second.

[Figure 4](#figure-4) shows the two shares for the whole collection.

<a id="figure-4"></a>![Shares of the segments and of the elements of the collection](figures/collection_shares.svg)

*Figure 4. Shares of the segments and of the elements of the SuiteSparse Matrix Collection by length range ([Table
H2](#table-h2)): the mean over the matrices, where every matrix counts once (left), and all matrices together (right).
Dashed lines separate the length classes T, S, W and D. ([S4][s4]) [Open the
figure](figures/collection_shares.svg?raw=true) to see the value under the mouse pointer.*

The two shares differ most over all matrices together: 65.9 % of all segments have at most 4 elements but hold only
6.2 % of all elements, while the segments longer than 256 are 0.8 % of all segments and hold 36.4 % of all elements. On
average over the matrices the difference is smaller: 34.2 % of the segments of a matrix and 21.6 % of its elements are
in the range 0-4. Single inputs can differ much more, as the kinds 9 to 12 of [Figure 2](#figure-2) show. ([S4][s4])

[Table 6](#table-6) places all 2,904 matrices of the SuiteSparse Matrix Collection ([S4][s4]) on the map of the length
classes and size tiers; [Appendix H](#appendix-h-the-suitesparse-matrix-collection-by-length-class-and-size-tier) gives
the details. 65.8 % of the matrices are in tiers I and II, and 79.3 % are in class S. Only 96 matrices are in class W
and 17 in class D, but in the collection as a whole the segments longer than 256 hold 36.4 % of all elements, more than
half of them in three very large graphs (`AGATHA_2015` 25.4 %, `GAP-kron` 14.8 %, `MOLIERE_2016` 13.9 % of the elements
in these segments).

<a id="table-6"></a>**Table 6. The SuiteSparse Matrix Collection on the map of the length classes and size tiers.** One
row per size tier: the number of its matrices in each length class and in total (with the share of the tier). An empty
cell is zero; no matrix of tier I can be in class D.

| Size tier | T | S | W | D | All |
|---|---:|---:|---:|---:|---:|
| I (N <= 4K) | 250 | 294 |  |  | 544 (18.7 %) |
| II (4K < N <= 256K) | 163 | 1,181 | 20 | 2 | 1,366 (47.0 %) |
| III (N > 256K) | 75 | 828 | 76 | 15 | 994 (34.2 %) |
| All | 488 (16.8 %) | 2,303 (79.3 %) | 96 (3.3 %) | 17 (0.6 %) | 2,904 |

**A general classification.** By the division of [Table 5](#table-5), the cells of the map combine into four groups,
each with a different level of execution in the foreground ([Figure 5](#figure-5)):

1. **Small inputs** (tier I; 544 matrices, 18.7 %): the whole input fits one work-group, so the launch and the latencies
   can dominate the time.
2. **Medium inputs with short segments** (tier II, classes T and S; 1,344 matrices, 46.3 %): the segments are short, and
   the input may occupy only a part of the device.
3. **Large inputs with short segments** (tier III, classes T and S; 903 matrices, 31.1 %): the segments are short; the
   input may expose enough parallelism to saturate the device, and the bandwidth of the cache or of the memory may then
   become the main limit.
4. **Long segments** (classes W and D, in tiers II and III; 113 matrices, 3.9 %): a segment needs a work-group or more.

Mixed layouts and empty segments occur in every group ([Appendix
H](#appendix-h-the-suitesparse-matrix-collection-by-length-class-and-size-tier)). The core benchmark has points in all
four groups ([Section 5.3.5](#535-offset-based-segments), [Section
5.3.6](#536-fixed-length-segments-parameters-and-core-benchmark-selection)).

<a id="figure-5"></a>![The collection on the plane of the data and segment lengths](figures/data_and_segment_lengths.svg)

*Figure 5. The SuiteSparse Matrix Collection on the plane of the data length N (horizontal) and the segment length, the
element-weighted median row length (vertical), with the edges of the size ranges and of the length ranges of [Table
5](#table-5): one point per matrix, the 43 reference inputs by layout kind ([Appendix
B.4](#b4-reference-inputs-by-layout-kind)), the core benchmark points of the offsets and of the fixed-length benchmarks,
and the four groups. No layout lies above the diagonal, where a segment would be longer than the input. Both axes are
log10. ([S4][s4]) [Open the figure](figures/data_and_segment_lengths.svg?raw=true) to see the value under the mouse
pointer for the reference inputs, the benchmark points and the groups.*

**Layout kinds.** The length class of a layout tells where half of its elements lie; its layout kind ([Figure
2](#figure-2)) tells which classes hold its segments and which hold its elements. A cell of the map does not fix the
kind: the cells II-S and III-S both contain matrices of the same nine kinds (2 to 6 and 9 to 12). [Table 7](#table-7)
gives the rule of every kind, its matrices by size tier and the core presets of the kind.

<a id="table-7"></a>**Table 7. Layout kinds of the SuiteSparse Matrix Collection.** One row per kind: the classes that
hold at least 10 % of the segments and those that hold at least 10 % of the elements, which define it; its matrices by
size tier; their share of all elements of the collection; and the presets of the core benchmark of this kind ([Section
5.3.4](#534-exact-synthetic-presets-and-diagnostics)). "With W" means that W is among the classes, "without W" that it
is not, and "any" that the column sets no condition. An empty cell is zero.

| Kind | Segments | Elements | I | II | III | All | Share of all elements | Core presets |
|---|---|---|---:|---:|---:|---:|---:|---|
| 1. All in T | T | T | 108 | 94 | 56 | 258 (8.9 %) | 4.5 % | fixed_4, mostly_empty |
| 2. Segments in T, elements in T and S | T | T, S | 35 | 34 | 6 | 75 (2.6 %) | < 0.1 % | short_mix, short_tail |
| 3. Segments and elements in T and S | T, S | T, S | 249 | 338 | 158 | 745 (25.7 %) | 0.7 % | extreme_tail |
| 4. Segments in T and S, elements in S | with T | S | 37 | 163 | 105 | 305 (10.5 %) | 11.6 % | broad_8, broad_16, empty_pair |
| 5. All in S | S | S | 106 | 546 | 469 | 1,121 (38.6 %) | 18.3 % | broad_32, fixed_64, narrow, broad |
| 6. Segments and elements in S and W | with W | S, W |  | 8 | 21 | 29 (1.0 %) | 11.4 % | mix_128 |
| 7. Elements in W | any | W |  | 8 | 20 | 28 (1.0 %) | 0.3 % | broad_512 |
| 8. Elements in D, or in W and D | any | D, or W, D |  | 2 | 21 | 23 (0.8 %) | 7.1 % | broad_8192 |
| 9. T and S with a tail into W | any | T, W, or T, S, W | 6 | 107 | 16 | 129 (4.4 %) | < 0.1 % | tail_8 |
| 10. S with a tail into W | without W | S, W | 3 | 49 | 51 | 103 (3.5 %) | 11.3 % | tail_16 |
| 11. A few giant segments in D | any | D and T or S, without W |  | 14 | 38 | 52 (1.8 %) | 2.2 % | giants_8, giant |
| 12. A tail through W up to D | any | W, D and T or S |  | 3 | 33 | 36 (1.2 %) | 32.6 % | tail_64 |
| All |  |  | 544 | 1,366 | 994 | 2,904 | 100 % |  |

What this means for the oneDPL benchmarks:

- **Control the tail.** The offsets generator needs to control both the number of tail segments and their lengths. Mean
  and CV alone cannot determine element concentration or the number of segments at a particular scale.
- **Report both views.** Report segment and element histograms, max/mean, and the share of elements in the longest 1 %
  of segments (a proposed additional diagnostic).
- **Name the class, the tier and the kind.** Give every benchmark point and every real input its length class, its size
  tier ([Table 5](#table-5)) and its layout kind ([Table 7](#table-7)), so that the coverage can be read on the map
  ([Figure 5](#figure-5)) and by kind ([Table 17](#table-17)).
- **Cover the populated cells.** Tiers I and II hold most matrices, and the segments longer than 256 hold more than a
  third of all elements, so the benchmark needs points in every populated cell of [Table 6](#table-6), not only in tier
  III.
- **Cover the layout kinds.** One cell holds several kinds, so the points of the offsets benchmark are selected by
  layout kind and size tier ([Table 17](#table-17)), and the coverage is checked by kind ([Section
  5.3.7](#537-core-benchmark-coverage-and-limitations)).

### 4.5 Limits of synthetic modeling

[NVIDIA CCCL #11251](https://github.com/NVIDIA/cccl/issues/11251) and
[#11317](https://github.com/NVIDIA/cccl/issues/11317) investigated whether fitted distributions could replace original
segment sizes. They concluded that modeled performance differed too much and that histograms saved little space.
Segmented reduction was more amenable to fitting than segmented sort, but only with a high tolerance; detailed
measurements are not public in the cited issues. ([S46][s46], [S47][s47])

A check made for this RFC on the prototype points the same way. Synthetic copies of 16 inputs, fitted to the histogram
of the segment lengths, to the placement of the empty and of the long segments and to the correlation of neighboring
lengths, were timed against their originals on one GPU. A quarter of the copies differed from their originals beyond the
noise of the runs. One possible explanation is the block structure of these inputs (rows that repeat in blocks, or
related rows that lie together), which the copies do not preserve. This is a preliminary prototype observation;
[Appendix A.3](#a3-synthetic-copies-of-the-inputs) describes it.

What this means for the oneDPL benchmarks:

- **Do not imitate real inputs.** A layout generated to match the statistics of a real input can still run at a
  different speed, so the benchmarks do not try to reproduce individual real inputs.
- **Use synthetic layouts for controlled experiments.** Each comparison targets one characteristic, such as the spread,
  the tail or the empty segments, and holds the others constant where feasible ([Section
  5.3.2](#532-controlled-comparisons)).
- **Real layouts can check the coverage.** The reference inputs of [Appendix B.4](#b4-reference-inputs-by-layout-kind)
  show whether the synthetic set covers the behavior of real data; this check is optional ([Section
  6.3.1](#631-validation-of-the-core-benchmark-coverage)).

### 4.6 Empty segments and ordering

This section looks at empty segments and at the order in which the segments follow each other. Empty segments cost work
per segment without any input elements. The order matters because the same lengths in another order can take a very
different time: in the experiment described below, one input was about ten times slower than others of its size until
its lengths were shuffled. [Table 8](#table-8) gives the longest run of consecutive empty rows in the 294 matrices of
the collection that have empty rows.

<a id="table-8"></a>**Table 8. Empty rows in the collection.** One row per range of the share of empty rows: the number
of matrices, the longest run of consecutive empty rows (its median over the matrices, the value that 90 % of them do not
exceed, and the maximum), and the number of matrices whose longest run is at least ten times as long as in a random
order.

| Empty rows | Matrices | Longest run, median | Longest run, 90 % | Longest run, maximum | Ten times a random order |
|---|---:|---:|---:|---:|---:|
| below 1 % | 91 | 1 | 3 | 1,666 | 4 |
| 1 % to 10 % | 74 | 8 | 62 | 11,326 | 17 |
| 10 % to 30 % | 69 | 23 | 6,177 | 2,613,828 | 29 |
| 30 % to 50 % | 32 | 35 | 139,648 | 3,966,262 | 11 |
| 50 % and more | 28 | 40 | 2,313 | 5,308 | 5 |

The other 2,610 matrices have no empty rows. In 66 of the 294 matrices (22 %) the longest run is at least ten times as
long as in a random order, where M rows with a share e of empty ones have an expected longest run of about `ln(M * (1 -
e)) / ln(1 / e)`: the order of real inputs is often not random. ([S4][s4]) In one CMS NanoAOD file a segment is a
collision event, and its length is the number of objects of one kind in it. For electrons about 83 % of the segments are
empty and the mean length is 0.21, so M may substantially exceed N. The other collections of that file range from 0.2 %
empty segments (jets, mean 3.8) and 0.7 % (muons, mean 1.27) to 92.2 % (fat jets) and 96.7 % (FSR photons, mean 0.033),
and 36.6 % of the vertices of the citation graph ogbn-arxiv have no incoming edge ([Table
E4](benchmarking_real_uses.md#table-e4)). ([S8][s8], [S62][s62])

[Figure 6](#figure-6) shows the share of empty rows and the longest run for each of the 294 matrices. The share does not
determine the placement: at shares near 21 % the longest run goes from a single row to more than two million rows.

<a id="figure-6"></a>![Empty rows of the collection](figures/collection_empty_runs.svg)

*Figure 6. Share of empty rows and longest run of consecutive empty rows of the 294 matrices with empty rows. The axis
of the longest run is log10, the axis of the share linear. ([S4][s4]) [Open the
figure](figures/collection_empty_runs.svg?raw=true) to see the values under the mouse pointer.*

In a prototype experiment the offsets implementation was about ten times slower on one matrix of the collection than on
other inputs of the same size ([Appendix G](#appendix-g-the-ordering-experiment) describes the experiment):

- with the same lengths shuffled, or with the empty rows removed, it ran at the speed of the other inputs;
- with the lengths sorted it was slow again.

The cause is the placement of the empty rows: this matrix has all of its about 21K empty rows (17.6 % of its rows) in
one contiguous run. Two graphs with more empty rows, but scattered ones, were fast. A later change of that
implementation removed the effect.

What this means for the oneDPL benchmarks:

- **Order is a property to test.** The experiment shows that an implementation can be sensitive to the order of the
  segments; it does not show a penalty that every implementation has.
- **Independent draws do not produce such inputs.** Generators that draw the lengths independently practically never
  produce such a run, so the order has to be set explicitly ([Section 5.2](#52-offsets-generator)).
- **Compare matched pairs.** A matched pair keeps every length and changes only the placement.
- **Record the longest run of empty segments.** It is a useful diagnostic. Neighbor correlation ([Table A3](#table-a3))
  and the clustering of long segments ([Table E4](benchmarking_real_uses.md#table-e4)) are further hypotheses for
  extended experiments.

Lengths can also follow a trend along the index. In a half neighbor list of the LAMMPS rhodopsin benchmark that stores
each pair at the atom with the lower id (a model, not the binned half list of LAMMPS), the mean length falls from 560 in
the first tenth of the atoms to 72 in the last, at an overall mean of 376. ([S9][s9])

### 4.7 Fixed-length workloads in practice

In a fixed-length layout every segment of a call has the same length L; different calls or batches may use different L.
There is no distribution to fit, so the question is which values of L and M to measure.

[Table 9](#table-9) lists the lengths that the sources document, from 1 to 4,194,304, and says for each what kind of
evidence it is: an observed layout, a size derived from an application, a published benchmark configuration or a
condition in the code. [#2902][usage] adds the library call sites. The table does not say how often these lengths occur
in production.

<a id="table-9"></a>**Table 9. Documented fixed lengths.** One row per application or computation: the lengths L that
its sources document, the kind of evidence and what it maps to.

| Application / computation | Documented L | Evidence and mapping |
|---|---:|---|
| CuPy batched axis sums | 1, 2, 4, 8, 16, and larger powers of two | Published [CuPy sweep][cupy] at N = 2<sup>24</sup>; [CCCL #921][small-sum] reports L=2, M=1,000,000 using CUB. ([S2][s2], [S3][s3]) |
| Network-flow LP; stencil; bilinear regridding | 2; 3, 5, 7, 9, 27; 4 | Matrix column/row or grid-neighbor contributions; mathematical layouts. ([S12][s12], [S7][s7], [S13][s13]) |
| DLRM embedding bags | 1-100 | Per-feature bag lengths; mixed features may have different lengths and then belong to the offsets benchmark. ([S11][s11]) |
| Lattice QCD (quantum chromodynamics) sparse matrices | 39 | In 14 matrices of the SuiteSparse collection, seven with 3,072 and seven with 49,152 rows, all rows have length 39; observed layouts. ([S4][s4]) |
| E3SM (Energy Exascale Earth System Model) / ERA5 (an ECMWF reanalysis) | 72, 137 | Vertical sums; E3SM configuration has 21,600 columns; ERA5 has 137 model levels. Logical sizes, not measured GPU launches. ([S14][s14], [S15][s15]) |
| DNA sequencing / FastQC | 50, 100, 150, 300 | Per-read mean quality; supported read lengths. M=65,536 is a proposed batch, not a measured call. ([S16][s16], [S17][s17]) |
| FEM (finite element method) quadrature / CEED (Center for Efficient Exascale Discretizations) | 64, 512, 1000 | 4<sup>3</sup>, 8<sup>3</sup>, 10<sup>3</sup> quadrature points per hexahedron; documented benchmark configurations. ([S18][s18], [S19][s19]) |
| JIDT (Java Information Dynamics Toolkit); IBM AIHWKit | 500, 1000, 2000, 4000; up to 512 | JIDT benchmark has 151 segments; AIHWKit block size from code/configuration. Both have library reduction call sites in #2902. ([S1][s1], [S20][s20], [S21][s21], [S22][s22], [S53][s53]) |
| MindSpore | >=1024 | Source-code condition for the investigated fixed-row path; not a measured distribution of L. ([S1][s1], [S23][s23]) |
| LLM (large language model) normalization | 512, 768, 1536, 1600, 3584, 4096, 4608, 5120, 7168, 8192 | Model dimensions; e.g. Llama-3-8B hidden size 4096. May be fused, so evidence of a computation pattern, not necessarily a library call. ([S24][s24], [S26][s26], [S54][s54]) |
| LLM vocabulary argmax | 30522, 32000, 50257, 128256, 151936, 256000 | One row of logits per token; argmax call sites in #2902, model sizes from the model configurations. Sum is a layout proxy, not the same operation. ([S1][s1], [S25][s25]) |
| Lattice QCD slices / correlators | 110592, 262144, 442368 | Grid geometry and SIMULATeQCD configurations; CUB/hipCUB call sites in #2902. ([S1][s1], [S27][s27], [S28][s28]) |
| DiffDVR; dynamic embeddings | 131072; 196608 | Image pixels, and the buckets of one table in the default configuration of the embedding benchmark (its configuration of 10 tables is in [Section 4.8](#48-additional-evidence-from-library-call-sites-2902)). ([S1][s1], [S33][s33], [S34][s34]) |
| Airbender trace columns | 2<sup>20</sup>-2<sup>23</sup>; representative L=2<sup>22</sup> | Library finite-field reductions, possibly strided or chunked. A contiguous float sum is only a layout proxy. ([S1][s1], [S29][s29], [S30][s30]) |

Sources: the references of each row; [#2902, workload survey][usage]; [CuPy issue][cupy]; [CCCL issue][small-sum].
[Table 9](#table-9) is a review of those sources, not a new independent measurement campaign.

**Strong benchmark anchors.**

- **CCCL #921.** A user reported about 1927 us for the CUB-backed sum of one million length-2 segments versus 56.4 us
  for a direct pairwise addition. This historical result motivates L=2 and M=1,000,000. It is not a claim about current
  CUB.
- **CuPy #8092.** It also provides an independently motivated fixed-N sweep.
- **The lattice QCD matrices.** The larger ones, with 49,152 rows of length 39, give a second exact (L,M) anchor without
  a synthetic fit. ([S2][s2], [S3][s3], [S4][s4])

The numerical lengths span several orders of magnitude, with many non-powers of two. This supports three complementary
selections:

- **Application anchors.** Documented pairs of L and M.
- **A logarithmic sweep.** It reveals trends.
- **Nearby boundary lengths.** Just below, at and just above a power of two. They expose alignment or tiling effects.

What this means for the oneDPL benchmarks:

- **N is derived.** The fixed-length benchmarks use L and M directly; N follows from their product.
- **Boundary cases stay separate.** Partial or empty trailing segments are separate boundary cases, not the regular
  performance benchmark suite.

### 4.8 Additional evidence from library call sites (#2902)

The survey [#2902][usage] complements the layout study rather than replacing it. [Table 10](#table-10) transcribes
selected reported configurations or estimates; it does not claim that a real application made a single call with exactly
these dimensions. Each row distinguishes the evidence and its consequence for the proposed benchmark. [Appendix
E](benchmarking_real_uses.md#appendix-e-real-uses-and-their-data) gives the uses and their data in more detail.

<a id="table-10"></a>**Table 10. Evidence from library call sites.** One row per application or piece of evidence of the
survey #2902: the reported dimensions or property and the consequence for the coverage.

| Application / evidence | Reported dimensions or property | Consequence for coverage |
|---|---|---|
| XGBoost ranking groups | Approx. N=20M, M=6000; median 2992, max 25360. Alternate: N=723412, M=6000; median 110, max 809. Custom tuple reduction. ([S1][s1], [S35][s35], [S51][s51], [S52][s52]) | Long and moderately long skewed segments, non-arithmetic accumulators (the accumulator is the value that holds the partial result of a segment). |
| CatBoost / Adult dataset | N=32561; 2-42 groups depending on feature. Native-country max 29170, median 55; max/N ~89.6 % (derived). Dispatch mean >=600. ([S1][s1], [S36][s36], [S37][s37]) | Motivates a dominant-segment stress case; dataset statistics do not prove a specific GPU launch. |
| GraphBLAST / soc-orkut | N ~210M, M ~3M, mean ~70, max ~27500. Benchmark dataset. ([S1][s1], [S38][s38], [S39][s39], [S40][s40]) | Larger heavy-tailed offsets layouts. |
| GraphBLAST / road_usa | N ~58M, M ~24M, mean ~2.4, max 9. Benchmark dataset. ([S1][s1], [S38][s38], [S39][s39], [S41][s41]) | Many short segments, high output and metadata traffic. |
| TensorFlow | Mean >=512 for the examined path, actual N/M unknown. ([S1][s1], [S42][s42], [S43][s43]) | Cover intermediate/long regimes, not a claim about their frequency. |
| JIDT | L=500-4000, M=151, float sum in a documented benchmark. ([S1][s1], [S20][s20], [S21][s21]) | Extended fixed-length anchors with modest M. |
| Dynamic embeddings | Survey derives L=13108, M=10, N=131080; int32 to int64. Equal-length benchmark layout, although the API accepts offsets. The single-table default of the same benchmark gives one segment of 196,608 buckets ([Section 4.7](#47-fixed-length-workloads-in-practice)). ([S1][s1], [S31][s31], [S32][s32]) | Extended equal-layout comparison and widening workload (the sum is accumulated in a wider type than the input); preserve derivation as reported by #2902. |

What this means for the oneDPL benchmarks:

- **A dispatch condition is not a frequency.** Do not infer runtime distributions from dispatch conditions.
- **Popularity is not a weight.** Do not assign production weights using repository stars or estimated launch counts;
  exclude test-only/dead paths as evidence of production demand.
- **Details.** See the #2902 survey for individual call-site details and limitations.
- **Not in the core benchmark.** The core benchmark stays at 68 points; these additional anchors are extended candidates
  until measured.

### 4.9 Key findings and recommendations for benchmark design

The workload characterization identifies several properties that the benchmarks of segmented reduction should cover:

- the input size and the segment count vary substantially across the investigated workloads;
- the segment-length distributions range from nearly uniform to highly skewed, including extreme tails and dominant
  segments;
- both the distribution of the segments by length and the concentration of the input elements affect the amount and the
  balance of the work;
- in the SuiteSparse Matrix Collection, most matrices are in the size tiers I and II and in the length class S, while
  the segments longer than 256 hold more than a third of all its elements, more than half of them in three very large
  graphs ([Section 4.4](#44-length-classes-and-size-tiers), [Appendix
  H](#appendix-h-the-suitesparse-matrix-collection-by-length-class-and-size-tier));
- the layouts of the collection form 12 kinds: in 86.2 % of the matrices neither W nor D holds 10 % of the elements, but
  the other 13.8 % hold 64.9 % of all elements ([Figure 2](#figure-2), [Table 7](#table-7));
- empty segments and their placement can strongly affect the performance;
- matching the statistical properties of synthetic and real layouts does not necessarily reproduce their performance
  behavior;
- fixed-length workloads span a wide range of segment lengths and segment counts;
- real applications use different element types, accumulator types, and reduction operations.

Based on these findings, this RFC makes the following recommendations for the benchmark design:

- cover the identified workload characteristics with a compact set of representative configurations;
- cover multiple input sizes and segment counts, using controlled comparisons where feasible;
- use controlled synthetic workloads to investigate individual performance-related properties;
- support variations in the segment-length distribution, the element concentration, the empty segments, and the segment
  ordering;
- cover every populated cell of the map of the length classes and size tiers ([Section
  4.4](#44-length-classes-and-size-tiers)), with variants of the shape of the distribution;
- cover the 12 layout kinds ([Table 7](#table-7)), and name the kinds and tiers that stay without a benchmark point;
- select the fixed-length workloads from documented applications, complemented by systematic parameter sweeps;
- consider the data types and the reduction operations independently of the segment layouts;
- ensure the reproducibility and the comparability of the benchmark inputs across implementations;
- use real reference inputs of every layout kind ([Appendix B.4](#b4-reference-inputs-by-layout-kind)), where practical,
  to investigate the limits of the coverage by synthetic workloads;
- keep the workload selection independent of the current algorithm implementation and its dispatch thresholds;
- do not use the frequencies of the classes and layout kinds among the matrices of the collection as weights of
  production workloads.

These recommendations form the basis of the benchmark design proposed in [Section 5](#5-benchmark-design).

## 5. Benchmark design

Based on the recommendations of [Section 4.9](#49-key-findings-and-recommendations-for-benchmark-design), this section
describes the two benchmarks outlined in [Section 3](#3-proposal-overview): their shared infrastructure and their
different ways of specifying the segment layouts.

```mermaid
flowchart TD
    infra["Common benchmark infrastructure<br/>configuration, input values, verification, timing, reporting"]
    offsets_bench["Offsets benchmark"]
    fixed_bench["Fixed-length benchmark"]
    offsets_gen["Offsets generator<br/>(layout from a one-line description and a seed)"]
    fixed_layout["Layout from L and M<br/>(no generator)"]
    offsets_overload["Offset-based overload"]
    fixed_overload["Fixed-length overload"]
    infra --> offsets_bench
    infra --> fixed_bench
    offsets_bench --> offsets_gen --> offsets_overload
    fixed_bench --> fixed_layout --> fixed_overload
```

### 5.1 Benchmark architecture

The offset-based and fixed-length overloads have separate benchmarks: separate executables, or separate registrations in
one executable, each with its own configuration file. The two benchmarks share parsing, parameter expansion, size
checks, value generation, correctness checking, timing and reporting. They do **not** share a runtime mode that selects
how the segments are produced: each benchmark has one way only. The fixed-length benchmark takes `len` and `m` directly
from its configuration and computes `n = len * m` with a multiplication that is checked for overflow. It allocates no
array of offsets or lengths.

<a id="table-11"></a>**Table 11. Responsibilities of the two benchmarks.** One row per responsibility: how the offsets
benchmark and the fixed-length benchmark handle it.

| Responsibility | Offsets benchmark | Fixed-length benchmark |
|---|---|---|
| Configuration file | `segment_regions.txt` | `segment_regions_fixed.txt` |
| Parameters | N, M or the target mean length (M compatible with the distribution), the distribution of the lengths, the order, the layout seed | L and M; N is not a parameter, it is computed as N = L * M |
| Parameter expansion / validation | Shared infrastructure | Shared infrastructure |
| Segment generation | `segment_generator.hpp` creates explicit offsets | Not used |
| Algorithm input | Values, M+1 offsets | Values and the fixed length L; M is taken from the validated point |
| Reporting | Realized statistics of the layout and its hash | Statistics computed from L and M, and the canonical identifier (L, M) |

Rules for the shared infrastructure:

- **Separate from the generator.** Keep the common infrastructure distinct from the offsets generator.
- **No mode.** Neither configuration file needs a `mode` field. The standalone `seggen` utility (a command-line front
  end of the generator) is for offsets only, so it needs no `--mode` parameter either.
- **Fixed files.** A shared helper that expands a line into points may be used for the fixed files independently of
  `seggen`.
- **Unsupported fields.** Reject unsupported fields rather than silently ignoring them.

**Benchmark points.** A benchmark point (a point) is one measured configuration: the overload (offsets or fixed-length),
the layout of the segments (a preset of the offsets generator with its N, the pair (L, M), or a real file), the type of
the values, the operation and the type of the offsets (by default `float` values, addition and 32-bit offsets, [Section
5.4](#54-measurement-methodology)), the device and the cache state. A point gives one reported result, the median of its
calls ([Appendix F.1](benchmarking_methodology.md#f1-measurement-protocol)), and has an identifier, e.g.
`offsets/tail_64/N=2^20` or `fixed/L=39/M=49152`. A line of a configuration file stands for one or several points.

Examples of configurations of the offsets benchmark:

```text
# segment_regions.txt (offsets benchmark)
broad_8: n=2^10,2^14,2^16,2^20,2^24 uniform=1:15
fixed_64: n=2^24 len=64
empty_pair: n=2^16,2^24 hist=0:3,64:10,128:3 order=shuffle,cluster_zero
```

A line stands for all combinations of the listed values. For example, the line `empty_pair` above expands to four
points: two values of `n` and two orders.

Rules for the fixed-length benchmark:

- **No generation.** The fixed-length executable does not generate lengths or offsets, even for validation of its own
  regular layout or for hashing.
- **Comparing the two overloads.** To compare the two overloads, give the same pair (L, M) to the offsets benchmark as a
  layout of one length; it builds `offset[i] = i*L` before the timing. Use the same values and the same operation.
- **Implicit offset iterator.** Offsets that an iterator computes on the fly (`i*L`) instead of reading them from an
  array, if the offsets overload supports them, are a third variant of the comparison and replace neither of the two.
- **Not required.** The fixed-length benchmark needs no generator and no separate API that builds a description of the
  segments.

Examples of configurations of the fixed-length benchmark:

```text
# segment_regions_fixed.txt (fixed-length benchmark)
fixed_39: len=39 m=64,49152
fixed_2: len=2 m=64,1000000
fixed_4096: len=4096 m=64,2048
```

In the same way, the line `fixed_39` above expands to two points, one for each value of `m`.

[Appendix C](#appendix-c-proposed-configuration-files) gives complete proposed configuration files for the core
benchmark sets, `segment_regions_core.txt` and `segment_regions_fixed_core.txt`, the core benchmark subsets of the two
files above.

### 5.2 Offsets generator

#### 5.2.1 Selection of the workload generation approach

The segment layouts can be provided in four ways ([Table 12](#table-12)). They were compared by five criteria:

1. **Real uses.** The data represent documented uses.
2. **Reproducible.** A layout is the same on every machine.
3. **Scalability.** The same layout model can be evaluated at multiple input sizes, subject to its distribution and
   integer-count constraints.
4. **No data files.** Nothing has to be delivered to the benchmark machines.
5. **Identical inputs for oneDPL and CUB.** Both can be given the same inputs.

<a id="table-12"></a>**Table 12. Options for the benchmark data.** One row per option: its strengths, its weaknesses and
the verdict.

| Option | Strengths | Weaknesses | Verdict |
|---|---|---|---|
| Distributions fitted to real data, as models of it | cheap, any size, easy to reason about | miss the irregular shapes of real data; the times of inputs drawn from fitted distributions differ from those of the real inputs ([Section 4.5](#45-limits-of-synthetic-modeling)) | not used as models of single inputs; a preset stands for a layout kind or targets one characteristic in a controlled comparison ([Section 5.3.3](#533-numerical-calibration)) |
| Real files: the row offsets of matrices and graphs from public collections | real shapes, the common practice of the SpMV literature ([Appendix D](benchmarking_existing_benchmarks.md#appendix-d-review-of-existing-benchmarks-of-segmented-reduction)) | one size per file, hundreds of MB to download and convert, few kinds of applications | not in the routine benchmark suite; used to validate the coverage and on demand ([Appendix B](#appendix-b-real-data-files)) |
| Recorded workloads of applications, as planned for the CUB benchmarks ([Appendix D.5](benchmarking_existing_benchmarks.md#d5-real-workloads-in-the-cub-benchmarks)) | the exact data of the users | not public | not available |
| The offsets generator: segment layouts, each described by one line of text | the shapes of its primitives at many sizes, within their integer-count constraints, reproducible from a seed, no data files, the same segments for oneDPL and CUB | imitates real data only up to its parameters | chosen for the offsets benchmark |

The offsets generator is chosen because it gives explicit control over the performance-relevant workload characteristics
while meeting criteria 2 to 5:

- **Reproducible.** A layout is defined by one line of text and a layout seed: the seed given in the line, or the
  documented default seed.
- **Scalability.** The same description works for 2<sup>16</sup> and for 2<sup>28</sup> elements where its integer
  counts allow it: e.g. extreme_tail needs a multiple of 2<sup>17</sup> elements ([Section
  5.3.5](#535-offset-based-segments)).
- **No data files.** Nothing has to be downloaded, converted or stored.
- **Identical inputs for oneDPL and CUB.** The CUB counterpart of the benchmark is built on the same harness and the
  same generator.

It meets criterion 1 only in part. A generated layout reproduces what its parameters describe: the distribution of the
lengths, the empty segments, the order and a dominant segment. Whatever else a real input has is lost. The offsets
generator thus shares the weakness of any synthetic data: its times need not equal those of real inputs. Real data are
nevertheless not delivered to the benchmark machines for the routine benchmark suite, which runs generated layouts only.
Instead, the offsets benchmark can load the offsets of a layout from a file, in the format in which the offsets
generator writes its layouts ([Appendix B.1](#b1-file-format-of-the-segments)). A real layout can then be run where it
is needed, e.g. for the validation of [Section 6.3.1](#631-validation-of-the-core-benchmark-coverage).

#### 5.2.2 Generation inputs and outputs

The offsets generator turns the description of a layout into the offsets that are passed to the algorithm:

- **Input.** One benchmark point: the input size N, the number of segments M or the target mean length, the distribution
  of the lengths (one fixed length, a uniform range or a histogram, optionally with one dominant segment), the order of
  the segments and a seed. [Table 13](#table-13) lists these controls.
- **Output.** An array of M+1 offsets: offset i is the position in the input at which segment i begins, the first offset
  is 0 and the last is N. With it come N, M and the diagnostics of the layout (the realized statistics and both
  histograms).
- **Reproducibility.** The same input always gives the same offsets, in the oneDPL and in the CUB build ([Section
  5.2.3](#523-generator-contract)).

The offsets generator is used **only by the offsets-based benchmark**. It creates explicit offsets for arbitrary
nonnegative lengths, including the special case of equal lengths. Fixed-length configuration is described in [Section
5.1](#51-benchmark-architecture). The design is a proposal motivated by the evidence in [Section
4](#4-workload-characterization).

Keep the input controls separate from the computed diagnostics. [Table 13](#table-13) lists the controls of the offsets
generator. For each control, it gives the empirical motivation and the initial choice.

<a id="table-13"></a>**Table 13. Controls of the offsets generator.** One row per control: the observation that
motivates it and the initial choice.

| Control | Empirical motivation | Initial choice |
|---|---|---|
| `N` | From about 1,500 to 5.2 million elements in the middle 80 % of the matrices of the collection, up to 11.6 billion ([S4][s4], [Table 2](#table-2)) | By size tier ([Section 5.3.5](#535-offset-based-segments)): 2<sup>10</sup> or 2<sup>12</sup> (I), 2<sup>14</sup> and 2<sup>16</sup> (II), 2<sup>20</sup> and 2<sup>24</sup> (III); larger extended points |
| `M` or target mean | Mean lengths of 3.4 to 53 in the middle 80 % of the matrices, up to 43,758, and below 1 in event data ([S4][s4], [S8][s8]) | Means 0.25, 4, 8, 16, 32, 64, 128, 512, 8192 in the core benchmark; extended logarithmic sweep |
| `fixed(L)` | Regular and nearly regular layouts ([S4][s4]) | Exact length |
| `uniform(a,b)` | Narrow and moderate spread ([S4][s4]) | [1, 2m - 1] at the means m = 8, 16, 32, 64, 512 and 8192; [48, 80] at the mean 64 |
| `histogram(length:weight)` | Zeros, multiple length scales, and long tails ([S4][s4], [S5][s5]) | Named exact-weight presets; vary weights and lengths in extended tests |
| `dominant_share` | A few segments may contain most elements ([S5][s5], [S1][s1], [S37][s37]) | 90 % in one segment; extended 50 %, 99 % |
| `order` | Equal histograms can have different runtimes ([Section 4.6](#46-empty-segments-and-ordering)) | Shuffle, cluster zeros; other orderings only if justified |
| `seed` | Reproducible permutation and sampling | Fixed, documented default seeds for the core benchmark unless explicitly overridden; extra seeds on demand |

#### 5.2.3 Generator contract

The contract states what every layout of the offsets generator must satisfy and how each property is checked ([Table
14](#table-14)). The generator takes one validated point of the offsets benchmark and produces an ordered array of M+1
offsets, with N, M and the diagnostics ([Section 5.2](#52-offsets-generator)). It works with the segment lengths
internally; the algorithm receives only the offsets. A real layout can be loaded from a file instead of being generated
([Appendix B.1](#b1-file-format-of-the-segments)).

<a id="table-14"></a>**Table 14. Contract of the offsets generator.** One row per required property: the check that
accepts it.

| Required property | Acceptance check |
|---|---|
| Exact N and M | Offsets size M+1, nondecreasing, first 0, last N |
| Exact histogram | Integer counts proportional to the weights; reject an M that is not a multiple of the sum of the weights |
| Uniform | `a*M <= N <= b*M`; after the deterministic correction every length is within [a,b] and the sum is exactly N; report the realized CV and extrema |
| Reproducibility | Same specification, layout seed and generator version yield the same ordered lengths and offsets |
| Order independent of the lengths | Reordering preserves the multiset of the lengths, N and M |
| Implementation independence | No dependency on dispatch thresholds, sub-group width or algorithm internals |
| Diagnostics | Record the realized statistics and both histograms (of the segments and of the elements by length); mark undefined ratios N/A |

The oneDPL and the CUB builds of the benchmark must produce exactly the same layouts:

- **Identical offsets.** The same specification, layout seed and generator version must produce identical offsets (the
  same values, whatever the width of the offset type) in the oneDPL and CUB benchmark builds, independently of the
  compiler and standard library implementation.
- **Specified algorithms.** Specify the random-number generator, the mapping of its output to a range and the
  permutation algorithm. The distributions and the shuffle of the C++ standard library cannot be used: their algorithms
  are not specified and differ between implementations.
- **Hash check.** Verify equality using a canonical layout hash, computed over a serialization that does not depend on
  the width of the offset type (the file format of [Appendix B.1](#b1-file-format-of-the-segments)).
- **Fixed-length benchmark.** The fixed-length benchmark uses the canonical (L, M) identifier and does not materialize
  offsets.

The prototype of the offsets generator shows what exact agreement takes:

- **The problem.** The oneDPL and the CUB benchmarks are built by different compilers, and the fast floating-point
  models of some compilers contract a multiply and an add into one fused operation whatever the pragmas of the generator
  say.
- **The rule.** Steps with real numbers must therefore keep a fixed order of operations and use only correctly rounded
  operations, or the generator must use integer arithmetic only.
- **Integer arithmetic is possible.** The primitives of [Section 5.2](#52-offsets-generator) allow it: the lengths are
  scaled to the sum N in exact integer arithmetic, so that every length is the floor or the ceiling of its exact share;
  for a uniform, the correction below can then move a length further, to keep it within the bounds.
- **The prototype result.** In the prototype, an independent Python implementation of the generator and builds with
  several compilers gave byte-identical layouts; a self-check compares the hashes of a set of test layouts with built-in
  values, and the runner (the script that starts the benchmark binaries and collects their results) skips the generated
  layouts when the check fails.
- **The CUDA build.** Built by the CUDA compiler, the generator passes the same self-check.

The primitives are built by these rules:

- **Uniforms.** A uniform on [a,b] requires `1 <= a <= b` (empty segments are given by the weights of a histogram,
  [Section 5.3.3](#533-numerical-calibration)) and `a*M <= N <= b*M`; other points are rejected. Draw the M initial
  lengths independently from the discrete uniform distribution on [a,b], then scale them to the sum N in integer
  arithmetic, as described above; in the prototype the rounding is that of the running sum, `s_i = floor(P_i * N / T) -
  floor(P_(i-1) * N / T)`, where `P_i` is the sum of the first i initial lengths and T their total. The scaling alone
  can leave the bounds: for [48,80], M = 3 and N = 192, the draw [48,48,80] has the scaled shares [52.36,52.36,87.27]
  (rounded to two decimals). Therefore clamp every length to [a,b]; then, while the sum differs from N, spread the
  residual over the lengths that still have capacity in the required direction, cap every move at that capacity, and
  repeat with the residual that is left. The generator version specifies the rounding, the order in which the remaining
  units are assigned and the tie-break; in the prototype, every pass gives each length with capacity an equal share of
  the residual, the remaining units go by the remainders of the exact shares, and ties by the index. The draw above
  gives [56,56,80]. For [1,10], M = 4 and N = 30, the draw [10,6,2,2] scales to [15,9,3,3], is clamped to [10,9,3,3] and
  corrected to [10,10,6,4]: the first pass cannot give 9 more than one unit. The final lengths are within the bounds and
  sum exactly to N, so the mean N/M is exact. The initial draws are independent; enforcing the sum makes the final
  lengths dependent. The realized CV and extrema are reported. The test vectors of the generator must cover positive and
  negative residuals, N = a*M, N = b*M, ties and the two examples above.
- **Histograms.** Use exact integer histogram counts for the core benchmark. Reject an M that is not a multiple of the
  sum of the weights rather than silently changing the last segment.
- **Dominant segment.** The dominant segment gets `dominant_share * N` elements, rounded; the remaining elements are
  distributed as evenly as possible over the other segments.
- **`cluster_zero`.** For `cluster_zero`, start from the shuffled layout and move all empty segments into one contiguous
  run, keeping the order of the other segments.
- **Varying the empty share.** Since `mean = (1 - empty_share) * mean_positive`, where `mean_positive` is the mean
  length of the non-empty segments, varying the share of empty segments at fixed N and M requires changing the positive
  lengths.
- **Optional extensions.** Fitting arbitrary real layouts and further distribution primitives are optional extensions.

### 5.3 Workload selection

#### 5.3.1 Proposed core benchmark inputs

This section proposes the inputs of the core benchmark: the comparisons that the core benchmark must allow ([Section
5.3.2](#532-controlled-comparisons)), the points of the offsets benchmark ([Section 5.3.5](#535-offset-based-segments))
and of the fixed-length benchmark ([Section 5.3.6](#536-fixed-length-segments-parameters-and-core-benchmark-selection)),
and the optional coverage beyond the core benchmark ([Section 5.3.8](#538-extended-and-real-data-coverage)). The core
benchmark has 68 points: 41 of the offsets benchmark and 27 of the fixed-length benchmark. The points of the offsets
benchmark are selected by layout kind and size tier ([Table 7](#table-7), [Table 17](#table-17)), those of the
fixed-length benchmark by documented lengths ([Table 20](#table-20)); together they cover every populated cell of the
map of the length classes and size tiers ([Table 6](#table-6)).

#### 5.3.2 Controlled comparisons

A controlled comparison targets one characteristic of the input and holds the other characteristics constant where
feasible. Choose such matched pairs before adding more combinations. A change of one property may force a change of
another: e.g. with more empty segments at the same N and M the other segments are longer. When several characteristics
change together, interpret the timing difference as their combined effect. [Table 15](#table-15) states for every
question what is changed and what really stays constant.

<a id="table-15"></a>**Table 15. Controlled comparisons.** One row per question: what is changed and what is held
constant.

| Question | Change | Hold constant |
|---|---|---|
| Size of the input | broad_8 at N = 2<sup>10</sup>, 2<sup>14</sup>, 2<sup>16</sup>, 2<sup>20</sup> and 2<sup>24</sup> (tiers I to III) | The mean and the shape; M grows with N |
| Mean length | broad_8, broad_16, broad_32 (class S), broad_512 (W), broad_8192 (D) at N = 2<sup>20</sup> | N, the shape (uniform on [1, 2m - 1] for the mean m), type, operation; M falls as the mean grows |
| Spread | fixed_64, narrow, broad at N = 2<sup>24</sup> | N, M, the mean 64, type, operation; CV and max/mean change together |
| Tail | Mean 4: short_mix, short_tail at N = 2<sup>16</sup> and 2<sup>20</sup>; fixed_4, extreme_tail at 2<sup>24</sup>. Mean 8: broad_8, tail_8, giants_8 at 2<sup>16</sup> and 2<sup>20</sup>. Mean 16: broad_16, tail_16 at 2<sup>16</sup> and 2<sup>20</sup> | N, M, the mean; CV and max/mean change together |
| Empty fraction | fixed_64 versus empty_pair at N = 2<sup>24</sup> | N, M; the non-empty segments are longer to make up for the empty ones |
| Ordering | shuffle versus cluster_zero of empty_pair at N = 2<sup>16</sup> and 2<sup>24</sup> | Exact multiset of the lengths, N, M; the relative order of the non-empty segments |
| Concentration | giant versus fixed_64 at N = 2<sup>24</sup> | N, M; tail and spread also change |

The comparison of the concentration changes several correlated statistics at once, so it does not isolate the effect of
CV or of max/mean. Use further matched histograms in extended experiments if separation is necessary.

#### 5.3.3 Numerical calibration

For a discrete uniform distribution on [a,b], the mean is `(a+b)/2` and the variance is `((b-a+1)^2-1)/12`.

The presets serve two purposes. Most of them represent the matrices of the collection: every layout kind ([Table
7](#table-7)) has one or more presets whose segment lengths are close to those of its matrices. The others are the sides
of the matched comparisons of [Table 15](#table-15). A benchmark point represents a matrix if both belong to the same
size tier and the distance d between their layouts is at most 1 ([Appendix H.1](#h1-method)). [Appendix
H.7](#h7-selection-of-the-core-benchmark-points) describes the selection and gives the number of matrices that every
preset represents.

- **Uniform distributions.** broad_8, broad_16, broad_32, broad_512 and broad_8192 have one shape, uniform on [1, 2m -
  1] with a CV of 0.54 to 0.58, at the means m = 8, 16, 32, 512 and 8192. The first three are close to most matrices of
  the kinds 4 and 5, whose elements lie in class S. broad_512 and broad_8192 carry the shape into the classes W and D:
  their analytical element-weighted medians, 724 and 11,585, are within a factor of 1.2 of those of the cells III-W and
  III-D (about 650 and 10,200).
- **Histograms by kind.** mix_128, tail_8, tail_16, giants_8 and tail_64 stand for the kinds 6, 9, 10, 11 and 12, in
  which few long segments hold a large share of the elements. Each has five to seven lengths with integer weights,
  chosen to be close to the median profile of the matrices of its kind ([Appendix
  H.7](#h7-selection-of-the-core-benchmark-points)).
- **Presets of mean 4.** short_mix is a layout of class T with 25 % of its elements in class S, like most mixed matrices
  of class T (219 of 230 combine only T and S). short_tail has the same mean and a tail up to 384 elements. fixed_4 and
  extreme_tail are the two ends of the tail comparison at this mean.
- **Comparison at mean 64.** fixed_64, narrow and broad have a CV of 0, 0.149 and 0.573: equal lengths, the median CV of
  the narrow matrices of the collection (0.15) and about that of its matrices of moderate spread (0.60). The endpoints
  of narrow and broad keep the mean and M identical.
- **Empty segments.** The empty share of empty_pair, 3/16 = 18.75 %, allows exact counts and lies between the lower
  quartile (16 %) and the median (23 %) of the 101 matrices with 10 % to 50 % of empty rows. mostly_empty has 13/16 =
  81.25 % of empty segments and the mean 0.25, close to the collections of collision events of [Section
  4.6](#46-empty-segments-and-ordering), not an exact fit. ([S4][s4], [S8][s8]) Encode zeros as histogram weights, not a
  redundant independent API parameter.
- **Extreme tail.** In extreme_tail one segment of 32,768 has 6,000 elements (max/mean 1500), in giants_8 one of 8,192
  has 12,288 (max/mean 1536), which are 18.75 % of all elements. 71 matrices of the collection without a dominant
  segment have a longer tail ([Section 5.3.7](#537-core-benchmark-coverage-and-limitations)).
- **90 % dominant segment.** giant is a stress point: in the collection only four matrices, all with at most 8 elements,
  have a segment that holds half of the elements or more. The motivation is the giant connected component of a web graph
  (97.73 % of its vertices) and the CatBoost dataset example of [Section
  4.8](#48-additional-evidence-from-library-call-sites-2902) (about 89.6 % of the elements in one segment). ([S4][s4],
  [S5][s5], [S1][s1], [S37][s37])

The values of the presets (lengths, ranges and weights) are proposed by this RFC; none of them is fitted to a single
input. Their statistics (mean, CV, max/mean) are derived from these values by arithmetic. The selected values of N are
close to typical sizes of the tiers ([Section 5.3.5](#535-offset-based-segments)) and show the overhead of a call (small
N) as well as its throughput (large N). A regular run of the benchmark suite does not cover the full Cartesian product
of presets and sizes.

#### 5.3.4 Exact synthetic presets and diagnostics

All weighted histograms below specify `length:weight` with integer weights. [Table 16](#table-16) gives analytical
targets before measurement; uniform CV is a population target. The realized integer statistics of a generated layout,
which every point records ([Section 5.5.1](#551-reproducibility-and-integration)), can differ from them. Exact histogram
counts require M to be a multiple of the sum of weights.

<a id="table-16"></a>**Table 16. Presets of the offsets benchmark.** One row per preset, in the order of the mean
length: its definition, its analytical mean, CV and max/mean, its layout kind ([Table 7](#table-7)), and its length
class, the class of its element-weighted median length ([Table 5](#table-5)).

| Preset | Definition | Mean | CV | Max / mean | Kind | Class |
|---|---|---:|---:|---:|---:|---|
| mostly_empty | 0:13, 1:2, 2:1 | 0.25 | 2.236 | 8 | 1 | T |
| fixed_4 | 4 | 4 | 0 | 1 | 1 | T |
| short_mix | 2:12, 4:18, 16:2 | 4 | 0.810 | 4 | 2 | T |
| short_tail | 2:960, 16:48, 64:14, 128:1, 384:1 | 4 | 3.672 | 96 | 2 | S |
| extreme_tail | 2:22844, 8:9923, 6000:1 | 4 | 8.310 | 1500 | 3 | S |
| broad_8 | uniform 1-15 | 8 | 0.540 | 1.88 | 4 | S |
| tail_8 | 2:216, 4:176, 8:72, 24:44, 192:3, 752:1 | 8 | 4.545 | 94 | 9 | S |
| giants_8 | 4:5820, 8:2136, 48:221, 96:13, 1024:1, 12288:1 | 8 | 17.048 | 1536 | 11 | S |
| broad_16 | uniform 1-31 | 16 | 0.559 | 1.94 | 4 | S |
| tail_16 | 2:104, 6:328, 32:58, 96:14, 256:5, 512:3 | 16 | 3.005 | 32 | 10 | S |
| broad_32 | uniform 1-63 | 32 | 0.568 | 1.97 | 5 | S |
| fixed_64 | 64 | 64 | 0 | 1 | 5 | S |
| narrow | uniform 48-80 | 64 | 0.149 | 1.25 | 5 | S |
| broad | uniform 1-127 | 64 | 0.573 | 1.98 | 5 | S |
| empty_pair | 0:3, 64:10, 128:3 | 64 | 0.612 | 2 | 4 | S |
| tail_64 | 2:246, 4:373, 32:314, 256:73, 1024:12, 2048:5, 12288:1 | 64 | 6.650 | 192 | 12 | W |
| giant | one segment of 0.9 N, rounded; the remaining elements distributed as evenly as possible over the other segments | 64 | 460.8 at N = 2<sup>24</sup> | about 0.9 M (0.9 times the number of segments) | 11 | D |
| mix_128 | 32:4, 64:4, 128:5, 256:1, 384:2 | 128 | 0.875 | 3 | 6 | S |
| broad_512 | uniform 1-1023 | 512 | 0.577 | 2.00 | 7 | W |
| broad_8192 | uniform 1-16383 | 8192 | 0.577 | 2.00 | 8 | D |

The two orderings of `empty_pair` (shuffle, a random order, and cluster_zero, the same order with all empty segments
moved into one contiguous run) are two layouts of one histogram. The points of tier I run some of these presets at a
small N ([Section 5.3.5](#535-offset-based-segments)).

[Figure 7](#figure-7) shows the tails of presets with the same mean, 8 or 64: for every length, the share of the
segments that are at least that long.

<a id="figure-7"></a>![Synthetic length CCDF](figures/synthetic_ccdf.svg)

*Figure 7. Exact theoretical CCDFs (complementary cumulative distribution functions) of presets of mean 8 (left) and of
mean 64 (right). The curves follow the definitions of [Table 16](#table-16), not measured data. All axes are log10.
[Open the figure](figures/synthetic_ccdf.svg?raw=true) to see the value under the mouse pointer.*

Presets with the same mean segment length can exhibit substantially different tail behavior. For example, narrow, broad
and tail_64 all have a mean length of 64, while their theoretical maximum lengths are 80, 127 and 12,288, respectively;
the realized extrema of a generated layout are reported. Such differences may lead to different load balancing and
parallelization requirements ([Table 1](#table-1)), even with the same N and M.

The share of long segments alone does not determine the share of the elements that they hold: [Figure 8](#figure-8)
shows how the segments and the elements of the preset tail_64 are spread over its lengths. The horizontal axis is not a
numeric scale: it has one position for each of the seven lengths of the preset (2, 4, 32, 256, 1024, 2048 and 12288).

<a id="figure-8"></a>![Segments and elements of tail_64](figures/synthetic_heavy_tail.svg)

*Figure 8. In tail_64, 1.76 % of the segments are longer than 256 and hold 53.1 % of the elements. Max/mean and
concentration are distinct characteristics. [Open the figure](figures/synthetic_heavy_tail.svg?raw=true) to see the
value under the mouse pointer.*

#### 5.3.5 Offset-based segments

This subsection lists the benchmark points of the offsets overload. Each row of [Table 17](#table-17) gives one layout
kind: for every size tier, its presets with the numbers of elements N at which they run. The notes below the table
explain the choice of N.

<a id="table-17"></a>**Table 17. Core benchmark points of the offsets overload.** One row per layout kind ([Table
7](#table-7)): its presets ([Table 16](#table-16)) with their N in every size tier. "none" means that the collection has
matrices of the kind in this tier, but that the core benchmark has no point of the kind there; [Table 22](#table-22)
shows how many of them the points of the other kinds represent. An empty cell means that the collection has no such
matrices.

| Layout kind | Tier I | Tier II | Tier III |
|---|---|---|---|
| 1. All in T | none | none | mostly_empty (2<sup>20</sup>); fixed_4 (2<sup>24</sup>) |
| 2. Segments in T, elements in T and S | short_mix (2<sup>10</sup>); short_tail (2<sup>12</sup>) | short_mix (2<sup>14</sup>, 2<sup>16</sup>); short_tail (2<sup>16</sup>) | short_mix, short_tail (2<sup>20</sup>) |
| 3. Segments and elements in T and S | none | none | extreme_tail (2<sup>24</sup>) |
| 4. Segments in T and S, elements in S | broad_8, broad_16 (2<sup>10</sup>) | broad_8 (2<sup>14</sup>, 2<sup>16</sup>); broad_16, empty_pair in two orderings (2<sup>16</sup>) | broad_8 (2<sup>20</sup>, 2<sup>24</sup>); broad_16 (2<sup>20</sup>); empty_pair in two orderings (2<sup>24</sup>) |
| 5. All in S | none | broad_32 (2<sup>16</sup>) | broad_32 (2<sup>20</sup>, 2<sup>24</sup>); fixed_64, narrow, broad (2<sup>24</sup>) |
| 6. Segments and elements in S and W |  | mix_128 (2<sup>16</sup>) | mix_128 (2<sup>20</sup>) |
| 7. Elements in W |  | broad_512 (2<sup>16</sup>) | broad_512 (2<sup>20</sup>) |
| 8. Elements in D, or in W and D |  | none | broad_8192 (2<sup>20</sup>) |
| 9. T and S with a tail into W | none | tail_8 (2<sup>16</sup>) | tail_8 (2<sup>20</sup>) |
| 10. S with a tail into W | none | tail_16 (2<sup>16</sup>) | tail_16 (2<sup>20</sup>) |
| 11. A few giant segments in D |  | giants_8 (2<sup>16</sup>) | giants_8 (2<sup>20</sup>); giant (2<sup>24</sup>) |
| 12. A tail through W up to D |  | none | tail_64 (2<sup>20</sup>) |

**41 offset-based points.** Notes on the choice of N and on reporting:

- **N by tier.** The sizes are close to the median sizes of the matrices of the tiers, which are about 2<sup>10.5</sup>,
  2<sup>15</sup> and 2<sup>20.7</sup>. Tier I runs at 2<sup>10</sup>, or at 2<sup>12</sup> for short_tail, whose
  histogram has 4,096 elements. Tier II runs at 2<sup>16</sup>, and at 2<sup>14</sup> as well for broad_8 and short_mix,
  the two presets that represent the most matrices. Tier III runs at 2<sup>20</sup>.
- **Comparisons at N = 2<sup>24</sup>.** Ten more points of tier III serve the matched comparisons of [Table
  15](#table-15) at a large size: fixed_4 and extreme_tail at the mean 4, fixed_64, narrow, broad, the two orderings of
  empty_pair and giant at the mean 64, and broad_8 and broad_32 for the scale. 27 % of the matrices of tier III have an
  N within a factor of four of 2<sup>24</sup>.
- **Blocks of the histograms.** The weights of a histogram are exact only if M is a multiple of their sum. One
  repetition has 128 elements in short_mix, 2,048 in mix_128, 4,096 in short_tail and tail_8, 8,192 in tail_16, 65,536
  in giants_8 and tail_64, and 131,072 in extreme_tail. The largest length of a histogram remains the same as N grows;
  the number of its rare long segments scales with M.
- **N of mostly_empty.** It runs at 2<sup>20</sup>, not at 2<sup>24</sup>: with a mean of 0.25 the number of segments is
  M = 4N, and the smaller N limits the memory of the offsets and of the output.
- **Few long segments.** broad_512 has only 128 segments at 2<sup>16</sup>, and broad_8192 at 2<sup>20</sup>: these
  points probe limited inter-segment parallelism.
- **Tier I.** Group the points of tier I separately in reporting: their time is mostly the fixed cost of a call.
- **Report by kind.** Report the points by layout kind and size tier ([Section
  6.1](#61-reporting-and-performance-metrics)); the groupings below are secondary.
- **Real data.** [Table E2](benchmarking_real_uses.md#table-e2) maps the families of real data to these presets.

**Profiles of the presets.** The presets are compared with the reference workloads by both shares:

- **Two profiles.** For every offsets layout compute the shares of the segments and of the elements in the length ranges
  of [Figure 2](#figure-2), from the realized lengths after the corrections of the generator, and record the share of
  empty segments and the share of the elements in the largest segment. Compare these profiles with the layout kinds and
  the classes of [Section 4.2](#42-classes-of-the-distributions-and-layout-kinds). The ordering pair of empty_pair
  stays: the order of the segments changes neither profile.
- **The range 0-4.** The shortest range shows how far the two shares can differ: it holds 93.75 % of the segments and
  46.88 % of the elements of short_tail, 76.56 % and 27.73 % of tail_8, and 60.45 % and 3.03 % of tail_64.
- **From a difference to a point.** A difference selects an extended experiment ([Section
  5.3.8](#538-extended-and-real-data-coverage)). A core point is added or replaced only by the review of [Section
  6.3](#63-benchmark-validation), when the experiment shows a practically significant response that the existing points
  miss, at an acceptable cost.

The same shapes are grouped in four ways in this document, each for its own purpose:

- **Layout kinds of [Table 7](#table-7).** They group the layouts by the length classes that hold their segments and
  their elements, and select the points of [Table 17](#table-17).
- **Classes of [Section 4.2](#42-classes-of-the-distributions-and-layout-kinds).** They group the distributions by their
  shape.
- **Families of [Table E2](benchmarking_real_uses.md#table-e2).** They group the real data by where it occurs.
- **Rows of the template of [Section 6.3.2](#632-sensitivity-and-redundancy-study).** They combine groups of presets.

[Table 18](#table-18) relates the four.

<a id="table-18"></a>**Table 18. The groups of presets and the groupings.** One row per group of presets with the same
class, family and row of the template: their layout kinds ([Table 7](#table-7)), the class of [Section
4.2](#42-classes-of-the-distributions-and-layout-kinds) that they represent, the family of [Table
E2](benchmarking_real_uses.md#table-e2), and the row of the template of [Section
6.3.2](#632-sensitivity-and-redundancy-study).

| Presets | Layout kinds | Class ([Section 4.2](#42-classes-of-the-distributions-and-layout-kinds)) | Family ([Table E2](benchmarking_real_uses.md#table-e2)) | Row of [Section 6.3.2](#632-sensitivity-and-redundancy-study) |
|---|---|---|---|---|
| fixed_4, fixed_64 | 1: fixed_4; 5: fixed_64 | Fixed or nearly fixed length | Fixed length | Regular short / fixed |
| narrow | 5 | Narrow | Narrow | Narrow / broad |
| short_mix, broad_8, broad_16, broad_32, broad | 2: short_mix; 4: broad_8, broad_16; 5: broad_32, broad | Moderate spread | Moderate spread | Narrow / broad |
| mix_128, broad_512, broad_8192 | 6: mix_128; 7: broad_512; 8: broad_8192 | Moderate spread | A few long or giant segments | Intermediate / long length |
| short_tail, tail_8, tail_16, tail_64 | 2: short_tail; 9: tail_8; 10: tail_16; 12: tail_64 | Heavy tail | Heavy tail with hubs | Heavy / extreme tail |
| extreme_tail, giants_8 | 3: extreme_tail; 11: giants_8 | Extreme tail | Heavy tail with hubs | Heavy / extreme tail |
| empty_pair | 4 | none: an empty share of 10 % to 50 % occurs across the classes | Many empty segments | Empty / clustered |
| mostly_empty | 1 | Mostly empty | Many empty segments | Empty / clustered |
| giant | 11 | Dominant segment | A few long or giant segments | Dominant segment |

#### 5.3.6 Fixed-length segments: parameters and core benchmark selection

On a layout whose segments all have one length, a call of a fixed-length overload differs from a call of the offsets
overload in three ways:

- **No offsets are read.** The call moves `(M + 1) * sizeof(offset_type)` fewer bytes than the offsets overload
  (`B_fixed` and `B_offsets` of [Appendix F.4](benchmarking_methodology.md#f4-metrics-and-reporting)); for L = 1 with
  `float` values and 32-bit offsets `B_fixed` is two thirds of `B_offsets`.
- **The bounds of a segment are computed from its index,** so no work-item has to search for the segment of an element,
  and all segments have the same length, so the work of the segments is balanced.
- **The mapping can be chosen on the host,** before the launch, from M and L. RFC #2848 names four mappings: a
  work-item, a sub-group, a work-group or several work-groups per segment ([S48][s48]). The fixed-size overload of CUB
  has the same four: a thread, a warp or a block per segment, and for a segment of at least the tile of a block two
  passes with several blocks per segment ([S50][s50]).

The benchmark therefore covers lengths for every mapping and compares the fixed-length overloads with the offsets
overload on the same layouts, which shows what the known length gains.

Use `L` and `M` as independent controls. `N=M*L` is derived.

- **L** controls the work per output element and the room for parallelism inside a segment.
- **M** controls the number of independent reductions and the size of the output.
- **Changing M at fixed L changes N as well.** A fixed-N sweep changes L and M together, so neither sweep alone isolates
  all effects.

The points can be selected in four ways ([Table 19](#table-19)).

<a id="table-19"></a>**Table 19. Ways to select fixed-length points.** One row per selection: the question it answers
and how to run it.

| Selection | What it answers | How to run |
|---|---|---|
| Application anchor | Are important documented layouts covered? | Use observed (L,M) where available; otherwise choose a representative M and state it. |
| Fixed-N sweep | How do different segment lengths behave at the same input volume? | N=2<sup>16</sup> and 2<sup>24</sup>; L=2<sup>k</sup> for 0<=k<=22 where L divides N; M=N/L. |
| Fixed-L sweep | How do parallelism and total work scale for a given segment length? | L selected from the core benchmark; M=1, 4, 16, 64, 256, 1024, 4096, ... subject to memory and time budget. |
| Boundary sweep | Do small changes in length cause performance cliffs? | L=2<sup>k</sup>-1, 2<sup>k</sup>, 2<sup>k</sup>+1 (e.g. 7/8/9, 31/32/33, 63/64/65, 255/256/257); hold M constant. |

Core benchmark points are a compact initial subset, not the Cartesian product of these axes.

- **Anchors and powers of two.** An application anchor is a pair (L, M) taken from a documented use; its length is often
  not a power of two (7, 39, 150, 32,000 and 128,256 in the core benchmark). Lengths that are powers of two are added as
  a regular scale, on which the results of different lengths can be compared.
- **Boundary experiments.** They are device-independent stress tests, not copies of the dispatch thresholds of an
  implementation.
- **Non-power-of-two L in a fixed-N comparison.** Either choose an N that every compared L divides, or report the exact
  N=M*L of every point; never silently truncate a segment.
- **Sources of the anchors.** [Appendix E.3](benchmarking_real_uses.md#e3-uses-of-segments-of-one-length) lists the
  documented uses behind the application anchors.

<a id="table-20"></a>**Table 20. Core benchmark points of the fixed-length overload.** One row per length L: its length
class, the numbers of segments M with the size tier of N = L * M ([Table 5](#table-5)), and the basis for including it.

| L | Class | M (tier of N) | Basis for inclusion |
|---:|---|---|---|
| 1 | T | 64 (I); 16,777,216 (III) | CuPy sweep; minimal reduction work per output ([S2][s2]) |
| 2 | T | 64 (I); 1,000,000 (III) | Exact published CCCL #921 reproducer ([S3][s3]) |
| 4 | T | 8,192 (II); 4,194,304 (III) | Edge of class T; the length of all rows in 38 matrices of the collection ([S4][s4]) |
| 7 | S | 64 (I); 1,048,576 (III) | 3D stencil length; representative grid size ([S7][s7]) |
| 32 | S | 64 (I); 524,288 (III) | CuPy power-of-two sweep; scale/alignment reference ([S2][s2]) |
| 39 | S | 64 (I); 49,152 (III) | Row length of the lattice QCD matrices; at M = 49,152 the exact layout of seven of them ([S4][s4]) |
| 150 | S | 64 (II); 65,536 (III) | Sequencing reads; proposed batch size ([S16][s16], [S17][s17]) |
| 512 | W | 64 (II); 8,192 (III) | Quadrature / AIHWKit scale; CEED benchmark size ([S1][s1], [S18][s18], [S19][s19], [S22][s22]) |
| 1,024 | W | 4 (I); 64 (II); 16,384 (III) | MindSpore path condition and intermediate sweep point; at M = 4 the whole input of tier I is four segments of one work-group each ([S1][s1], [S23][s23], [S2][s2]) |
| 4,096 | W | 64 (II); 2,048 (III) | LLM normalization; model dimension, representative token batch ([S24][s24], [S26][s26], [S54][s54]) |
| 32,000 | D | 1 (II); 64 (III) | Vocabulary-sized rows; illustrative batches ([S25][s25]) |
| 128,256 | D | 1 (II); 64 (III) | Larger vocabulary; illustrative batches ([S25][s25]) |
| 4,194,304 | D | 1 (III); 4 (III) | Trace-column scale; memory-bounded stress points ([S1][s1], [S29][s29], [S30][s30]) |

**27 fixed-length core benchmark points.** What the points rest on, and what they do not show:

- **Anchors and other M values.** The exact documented anchors are the CuPy sweep at L=1 and 32, the CCCL L=2
  reproducer, the lattice QCD layout with L=39, and the CEED L=512 benchmark configuration; other M values are
  representative choices or application-scale configurations, not measured production calls. ([S2][s2], [S3][s3],
  [S4][s4], [S19][s19])
- **L=1024.** It is the threshold of a code path (the MindSpore condition of [Table 20](#table-20)), not evidence that
  this exact length is frequent.
- **Points of L = 4,194,304.** These are trace columns of the Airbender prover. The points deliberately use fewer
  columns (M = 1 and 4) than the cited proof tree of 12 to 192 columns; a larger point at M=12 or 96 belongs to the
  extended set and is run only where the memory allows.
- **Vocabulary and normalization cases.** They show that such layouts exist, not that those applications reduce them by
  a sum.
- **Small M of 64.** It is one value for most lengths up to 4096: like the 128 segments of broad_512 at N =
  2<sup>16</sup> ([Section 5.3.5](#535-offset-based-segments)), it probes limited inter-segment parallelism. It is a
  chosen value, not a documented one. The point L = 4, M = 8,192 and the point L = 1,024, M = 4 fill the cells II-T and
  I-W.
- **Longer lengths.** The longer lengths take M = 1 as their small point.

[Figure 9](#figure-9) shows the proposed core benchmark configurations as points (L, M), together with the length
classes of L, the size tiers of N = L * M and the lines of the fixed-N sweeps.

<a id="figure-9"></a>![Fixed-length workload parameter space](figures/fixed_parameter_space.svg)

*Figure 9. Proposed core benchmark configurations (L,M), colored by the size tier of N = L * M, with the length classes
T, S, W and D of L (dashed vertical lines), the edges of the tiers N = 4K and N = 256K (dashed diagonals) and the
fixed-N sweep lines. The points are planned benchmark configurations, not observed production frequencies. Both axes are
log10. [Open the figure](figures/fixed_parameter_space.svg?raw=true) to see the value under the mouse pointer.*

Compare the fixed-length results as follows:

- **M=1.** Compare with the ordinary `reduce` where the operation, the initial value, the data and what is timed are
  equivalent.
- **Fixed-length CUB.** Compare fixed-length oneDPL with fixed-length CUB where available.
- **Offsets overload.** Compare the fixed-length overload of oneDPL with its offsets overload on identical segment
  boundaries; the offsets overload reads the array of offsets in addition, by design.
- **Offsets computed on the fly.** Runs of the offsets overload with offsets that an iterator computes ([Section
  5.1](#51-benchmark-architecture)) are reported separately.
- **Reporting.** Group the fixed-length results by the length class of L (T, S, W, D), and give for every point the size
  tier of N = L * M ([Table 5](#table-5)); these are not dispatch thresholds.
- **Coverage of the map.** Every length class has points in at least two size tiers (T 6, S 8, W 7 and D 6 of the 27
  points), and every cell that a fixed length can reach has a point; a length above 4K cannot be in tier I. A layout of
  one length can only be of four kinds ([Table 7](#table-7)): kind 1 for L up to 4, kind 5 for L from 5 to 256, kind 7
  for L from 257 to 4K and kind 8 above 4K; the other kinds need the offsets benchmark.

#### 5.3.7 Core benchmark coverage and limitations

**Sufficiency argument.** That the 68 points are sufficient cannot be proved: sufficiency is relative to the real data
and to the implementations considered, and a future implementation may change its behavior between two core benchmark
points. The proposal therefore states the claim, gives the part of the argument that can be checked before any
measurement, and names the known gaps.

- **Claim.** The core benchmark is sufficient for a set of reference workloads and a set of implementation changes when,
  for each practically significant regression that a change causes on a reference workload, at least one relevant core
  benchmark point exhibits a regression that is distinguishable from measurement noise and sufficiently large to trigger
  investigation (the criterion of [Section 6.3.1](#631-validation-of-the-core-benchmark-coverage)). Measurements can
  refute this claim; they cannot establish it for all implementations.
- **Coverage by design.** Each of the five layout properties of [Table 1](#table-1) is varied by at least one matched
  comparison of [Section 5.3.2](#532-controlled-comparisons). Each of the seven classes of [Table 3](#table-3) has a
  preset that represents it by the statistic that defines the class. Each of the 12 layout kinds of [Table 7](#table-7)
  has points of the offsets benchmark ([Table 17](#table-17)). Every populated cell of the map of [Table 6](#table-6)
  has points: the offsets benchmark covers all of them except II-D, which holds two matrices, and the fixed-length
  benchmark covers every cell that a fixed length can reach, among them II-D ([Table 20](#table-20)). [Table
  23](#table-23) compares the ranges of the statistics.
- **Coverage of the collection.** A benchmark point represents a matrix if both belong to the same size tier and the
  distance d between their layouts is at most 1 ([Appendix H.1](#h1-method)). The points of the offsets benchmark
  represent 2,231 of the 2,467 distinct problems of the collection with at least 256 elements (90.4 %, [Table
  21](#table-21) and, by layout kind, [Table 22](#table-22)). If the numbers of elements N must also be within a factor
  of four, they represent 2,093 (84.8 %). The shares depend on the limit of d: 79.4 % of the problems are represented at
  0.75 and 94.5 % at 1.25 ([Table H9](#table-h9)). These numbers use the analytical distributions of the presets.
  [Appendix H.7](#h7-selection-of-the-core-benchmark-points) gives them for every preset and compares them with the best
  selection of 41 points. At d <= 1 the generated layouts of the 41 points represented 2,226 to 2,231 problems across
  the 100 tested seeds, compared with 2,231 for the analytical distributions. With the further condition on N the counts
  were 2,088 to 2,093, compared with 2,093. In both comparisons the largest observed shortfall was five problems.
- **Empirical check.** The validation of [Section 6.3.1](#631-validation-of-the-core-benchmark-coverage), where step 3
  is run, tests the claim on the reference inputs; the sensitivity study of [Section
  6.3.2](#632-sensitivity-and-redundancy-study) tests it on several implementation variants, and for the fixed-length
  part of the core benchmark on its documented anchors and sweeps.

<a id="table-21"></a>**Table 21. Coverage of the collection by the points of the offsets benchmark.** One row per
measure: the part that the points represent, the total, and their ratio. The problems are the distinct problems of the
collection with at least 256 elements; the elements are those of these problems.

| Measure | Represented | Total | Share |
|---|---:|---:|---:|
| Problems | 2,231 | 2,467 | 90.4 % |
| Problems, with N within a factor of four | 2,093 | 2,467 | 84.8 % |
| Elements, in billions | 17.93 | 58.89 | 30.5 % |
| Elements, with N within a factor of four, in billions | 4.11 | 58.89 | 7.0 % |
| Elements of the 2,406 problems with N up to 2<sup>26</sup>, in billions | 4.67 | 5.45 | 85.8 % |

In the rows of the problems every problem counts once. In the rows of the elements it counts with its elements, so a few
large graphs dominate: the 61 problems with more than 2<sup>26</sup> elements hold 91 % of all elements. No row tells
how often an application calls oneDPL or which share of the performance regressions the benchmark detects.

<a id="table-22"></a>**Table 22. Matrices represented by the core benchmark points of the offsets overload.** One row
per layout kind: for every size tier and in all, the number of matrices that at least one point of their tier
represents, the number of matrices, and the ratio of the two in percent. Counted are the distinct problems of the
collection with at least 256 elements ([Appendix H.7](#h7-selection-of-the-core-benchmark-points)). An empty cell means
that there are no such matrices.

| Layout kind | Tier I | Tier II | Tier III | All |
|---|---:|---:|---:|---:|
| 1. All in T | 57 of 70 (81 %) | 86 of 92 (93 %) | 56 of 56 (100 %) | 199 of 218 (91 %) |
| 2. Segments in T, elements in T and S | 17 of 21 (81 %) | 32 of 34 (94 %) | 6 of 6 (100 %) | 55 of 61 (90 %) |
| 3. Segments and elements in T and S | 144 of 146 (99 %) | 264 of 268 (99 %) | 155 of 157 (99 %) | 563 of 571 (99 %) |
| 4. Segments in T and S, elements in S | 25 of 30 (83 %) | 138 of 159 (87 %) | 79 of 103 (77 %) | 242 of 292 (83 %) |
| 5. All in S | 91 of 94 (97 %) | 495 of 501 (99 %) | 409 of 411 (100 %) | 995 of 1,006 (99 %) |
| 6. Segments and elements in S and W |  | 7 of 8 (88 %) | 17 of 21 (81 %) | 24 of 29 (83 %) |
| 7. Elements in W |  | 4 of 8 (50 %) | 11 of 20 (55 %) | 15 of 28 (54 %) |
| 8. Elements in D, or in W and D |  | 0 of 2 (0 %) | 3 of 21 (14 %) | 3 of 23 (13 %) |
| 9. T and S with a tail into W | 2 of 4 (50 %) | 31 of 38 (82 %) | 10 of 14 (71 %) | 43 of 56 (77 %) |
| 10. S with a tail into W | 2 of 3 (67 %) | 33 of 48 (69 %) | 30 of 51 (59 %) | 65 of 102 (64 %) |
| 11. A few giant segments in D |  | 9 of 12 (75 %) | 11 of 35 (31 %) | 20 of 47 (43 %) |
| 12. A tail through W up to D |  | 1 of 3 (33 %) | 6 of 31 (19 %) | 7 of 34 (21 %) |
| All | 338 of 368 (92 %) | 1,100 of 1,173 (94 %) | 793 of 926 (86 %) | 2,231 of 2,467 (90 %) |

The kinds 1, 3 and 5, which hold 73 % of these matrices, are represented almost completely (91 % to 99 %), the kinds 8,
12 and 11 least (13 %, 21 % and 43 %).

<a id="table-23"></a>**Table 23. Ranges of the statistics: the collection and the core benchmark presets.** One row per
statistic: its range over the 2,904 matrices of the SuiteSparse Matrix Collection, with the range over the middle 80 %
of them in parentheses ([Table 2](#table-2)), its range over the presets of the offsets part of the core benchmark, and
what lies outside the presets, in the collection and in the data from other sources ([Table
E5](benchmarking_real_uses.md#table-e5)). A dominant segment and a tail of several rare long segments stress different
behavior. So max/mean is compared for the layouts without a dominant segment, and a dominant segment is compared by its
share of the elements.

| Statistic | Collection | Core benchmark presets | Outside the presets |
|---|---|---|---|
| Mean length | 0.6 to 43,758 (3.4 to 53) | 0.25 to 8,192 | five matrices above; three collections of collision events below (0.03 to 0.21) |
| Max / mean, layouts without a dominant segment | 1 to about 99 million (1.01 to 211) | 1 to 1,536 | 71 matrices with a longer tail |
| Share of empty segments | 0 to 93.8 % (0 to < 0.01 %) | 0 to 81.25 % | three matrices (84.1 % to 93.8 %) and three collections of collision events (83.0 % to 96.7 %) |
| Share of the longest segment, layouts with a dominant segment | only in four matrices with at most 8 elements | 90 % | in the data from other sources 89.6 %, represented approximately by 90 %, and 97.7 % |
| Number of elements N | 1 to about 11.6 billion (about 1,500 to 5.2 million) | 2<sup>10</sup> to 2<sup>24</sup> | 224 matrices below (7.7 %) and 171 above (5.9 %) |

The argument leaves these gaps; each is closed, in part or in full, outside the core benchmark:

- **Kinds that a few presets cannot represent.** Of the distinct problems of the kinds 8, 11 and 12 the points represent
  3 of 23, 20 of 47 and 7 of 34. The layouts of such a kind differ much from one another: in tier III even the best
  single matrix of kind 12 represents only 6 of its 31 problems. The three kinds have 111 of the 2,904 matrices, but
  hold 41.9 % of all elements. The reference inputs by layout kind ([Appendix B.4](#b4-reference-inputs-by-layout-kind))
  include 13 matrices of these kinds and represent 68 of the 104 problems.
- **The largest graphs.** The represented matrices hold only 30.5 % of the elements ([Table 21](#table-21)): the largest
  graphs of the collection are mostly among the others, and three of them hold 38 % of all elements. An optional
  experiment can cover large graphs where the device memory permits it ([Section
  5.3.8](#538-extended-and-real-data-coverage)).
- **Empty segments.** mostly_empty follows the collision events of [Section 4.6](#46-empty-segments-and-ordering): its
  non-empty segments have one or two elements. The 28 mostly empty matrices of the collection, 24 of them directed
  graphs, have longer non-empty rows; of the 25 distinct problems among them the points represent one. Of the 92
  problems with 10 % to 50 % of empty rows they represent 55. The extended set has other empty shares ([Section
  5.3.8](#538-extended-and-real-data-coverage)).
- **The dominant segment.** giant has 90 % of the elements in one segment; the two documented examples have 89.6 % and
  97.7 %. The extended value of 99 % ([Section 5.2](#52-offsets-generator)) reaches further.
- **Between spread and tail.** No preset has a max/mean between 4 and 32, where 711 of the 2,904 matrices lie (24.5 %).
  By their segment lengths most of them are represented (562 of 638 distinct problems), but single segments of 4 to 32
  times the mean length can affect the balance of the work. An extended comparison near max/mean 8 to 10 could test
  whether that gap affects the sensitivity to implementation changes; it stays optional until measurements justify a
  core benchmark point.
- **Tails beyond max/mean 1536.** 71 matrices of the collection without a dominant segment have a longer tail. The large
  max/mean of giant comes from its one dominant segment and does not cover a tail of several rare long segments. The
  extended set extends the tail further ([Section 5.3.8](#538-extended-and-real-data-coverage)).
- **Placement of the lengths.** The core benchmark controls only the placement of the empty segments, by the matched
  ordering pair (the two layouts of empty_pair). It does not reproduce the block structure of real inputs ([Section
  4.5](#45-limits-of-synthetic-modeling)) or the correlation of neighboring lengths ([Table A3](#table-a3)); these are
  covered by the real files ([Appendix B](#appendix-b-real-data-files)) and by the extended orderings ([Section
  5.3.8](#538-extended-and-real-data-coverage)).
- **Combinations of properties.** The comparisons at one mean length target individual layout properties where feasible.
  Some properties vary together, and the core benchmark covers only selected combinations: only the ordering pair keeps
  the same lengths and changes their order, while the comparisons of the spread and of the tail compare different
  distributions. A heavy tail together with empty segments (a max/mean of at least 20 and at least 10 % of empty rows,
  82 matrices of the collection), or a mean above 1,000 together with a tail (a max/mean of at least 4, 12 matrices),
  occurs only in the real files.
- **Values between the core benchmark points.** Most presets run at one or two sizes, and no preset has a mean between
  128 and 512 or between 512 and 8192; the sweeps of the extended set fill these intervals ([Section
  5.3.8](#538-extended-and-real-data-coverage)).

#### 5.3.8 Extended and real-data coverage

This subsection lists the axes that go beyond the core benchmark points of [Section 5.3.5](#535-offset-based-segments)
and [Section 5.3.6](#536-fixed-length-segments-parameters-and-core-benchmark-selection). Each row of [Table
24](#table-24) names an additional axis and gives the reason for it or what it covers. These axes are optional.

<a id="table-24"></a>**Table 24. Extended coverage.** One row per additional axis: what it covers and the reason for it.

| Additional axis | Content and reason |
|---|---|
| Mean / N sweeps | Cover transition regions and larger inputs: 171 matrices of the collection (5.9 %) have more than 2<sup>24</sup> elements; add GraphBLAST-scale points if memory permits. ([S4][s4], [S1][s1], [S38][s38]) |
| Large graphs | Optional, where the device memory permits it: real graphs of the collection, or presets of the kinds 6, 10 and 12, with 2<sup>28</sup> elements or more. Report them separately from the routine suite, and state the device memory budget: with 64-bit offsets an input of `float` values takes 4N + 8(M + 1) bytes and its output 4M bytes, e.g. 18.5 GB for a graph with 4.2 billion elements in 134 million segments. ([S4][s4]) |
| Fixed-length sweeps and application anchors | L=2<sup>0</sup>..2<sup>22</sup> at fixed N; fixed-L M sweeps; boundary triplets; E3SM (L=72, M=21,600), JIDT (L=500/1000/2000/4000, M=151), L=137, 768, 1536, 8192, dynamic embeddings (L=13,108, M=10), and larger QCD/trace layouts, subject to budget. ([S14][s14], [S15][s15], [S24][s24], [S54][s54], [S1][s1], [S21][s21], [S32][s32]) |
| Tail weights and lengths | Separate extreme maximum from element concentration; extend to max/mean >1536, which 71 matrices of the collection exceed without a dominant segment ([Section 5.3.7](#537-core-benchmark-coverage-and-limitations)) |
| Element shares at a fixed mean | The extended presets shifted and multi_scale complement broad_8: all three have the mean length 8 and differ in how their elements are spread over the length classes; the comparison is described below the table, the configurations are in [Appendix C](#appendix-c-proposed-configuration-files) |
| Regular lengths and a one-length tail | fixed_2, fixed_4096, narrow_1024, narrow_8192 and heavy_tail ([Appendix C](#appendix-c-proposed-configuration-files)): equal or narrowly spread lengths at the means 2, 1024, 4096 and 8192, and at the mean 64 a tail of one length (2752) with 67 % of the elements. The core points represent the matrices close to these layouts already, or there are few such matrices, but other data have such lengths: narrow_1024 is a scale between the neighbor lists of molecular dynamics and the particle-flow candidates per collision event (means 752 and 1606, CV 0.03 and 0.18). ([S9][s9], [S10][s10]) |
| Empty fraction and order | Empty shares of about 12 %, 18 % and 83 %; runs of empty segments of a limited length, long segments placed together, correlated neighboring lengths |
| Real layouts | Run the 43 reference inputs by layout kind ([Table B1](#table-b1)), which have every kind in every tier where it occurs, among them the kinds that the core points represent least; they are loaded from files ([Appendix B.1](#b1-file-format-of-the-segments)); keep the checksums of the data and the records of their license and origin |
| Type / operation | Selected mixed precision, wider types and nontrivial operations motivated by #2902. ([S1][s1]) |

**Element shares at a fixed mean.** broad_8, shifted and multi_scale are compared at the same N and M (8,192 segments at
N = 2<sup>16</sup> and 2,097,152 at 2<sup>24</sup>). All three have the mean length 8 and are in class S by their
analytical element-weighted medians (11, 16 and 16), but they spread their elements differently over the length classes
([Table C1](#table-c1)): shifted approximates the shares of the range 0-4 of a web graph (56.25 % of the segments,
14.06 % of the elements) without its empty segments and its small tail, and multi_scale puts elements into all four
length classes, a stress case, not a fit of a real input. For each N, run the same implementation change on the same
device with the same input values, types, operation, ordering, seeds and cache mode, and compare the ratio of the old
time to the new time of each preset with that of broad_8 by the criteria of noise and of practical significance of
[Section 6.3.1](#631-validation-of-the-core-benchmark-coverage). A longer absolute time alone does not establish a
coverage gap. The core presets tail_8 and giants_8 have the mean length 8 as well; all five can be compared at N =
2<sup>16</sup>.

How to proceed with the extended set:

- **Start small.** There is no requirement to implement every optional control up front. Start with the primitives
  fixed, uniform, histogram and dominant segment and with the two orderings.
- **Add on evidence.** Add further primitives only if real-data validation reveals missing behavior.
- **No random sampling in the core benchmark.** Avoid Latin hypercube sampling (a scheme that spreads random sample
  points evenly over the parameter space) in the core benchmark.
- **Supporting material.** The real-data files ([Appendix B](#appendix-b-real-data-files)) and the region files of the
  prototype remain supporting material.

#### 5.3.9 Types and operations: a separate benchmark axis

The core benchmark of [Section 5.3.1](#531-proposed-core-benchmark-inputs) varies only the layout of the segments. The
[#2902 survey][usage] shows that real uses also differ in the types of the input values, of the accumulator and of the
result (e.g. `int32` values summed into `int64`) and in the operation. These form a separate axis of the benchmark. Keep
the type and the operation in the settings of the benchmark, not in the offsets generator or in the configuration of the
fixed-length layouts. A value seed is independent of the offsets layout seed. [Table 25](#table-25) proposes extended
cases; they depend on the support of the API and of the backend and are not combined with every one of the 68 core
benchmark layouts.

<a id="table-25"></a>**Table 25. Type and operation coverage.** One row per piece of evidence of the survey #2902: the
proposed coverage of types and operations.

| Evidence from #2902 | Proposed type / operation coverage |
|---|---|
| TensorFlow and PyTorch: FP16 and BF16 (16-bit floating-point formats), float, double; TensorFlow widening to float. ([S1][s1], [S42][s42], [S44][s44]) | float and double sum; FP16 or BF16 values accumulated in float, where supported. |
| Dynamic embeddings: int32 to int64; Digital Twin Brain: uint8 to uint32. ([S1][s1], [S31][s31]) | Widening integer sum, where the overload supports it. |
| XGBoost custom tuple; CuMesh float3; Grid objects up to 256 bytes. ([S1][s1], [S35][s35], [S45][s45], [S27][s27]) | Associative custom 16-32 byte accumulator; larger 64-256 byte cases as extended stress tests, if the type is device copyable (SYCL can copy it to the device as bytes) and the API allows it. |
| CuPy, TensorFlow, CatBoost, AIMET: sum, min/max or product; OneFlow/AITemplate/Jittor arg reductions. ([S1][s1], [S42][s42], [S36][s36]) | min/max and product with controlled values; optionally, and only if supported, an associative argmax over pairs of a value and its index, with a defined rule for equal values. |

Use a few representative layouts per overload: short and long regular layouts for fixed length; short, heavy-tail and
dominant-segment layouts for offsets. Further rules for these cases:

- **Pairs.** Select meaningful type/operation pairs (not every combination) and include both the path for arithmetic
  types and the generic path (for all other types).
- **Record and verify.** Record the actual types of the input, of the accumulator and of the output and the operation,
  and verify the identity elements, the conversions and the numeric tolerances.
- **Values.** Avoid integer overflow and products that are trivially zero.
- **Semantics.** If the values are widened or transformed before they are reduced, this must be done as the measured
  overload does it; do not silently substitute a different API.
- **Validation.** The exact 16-bit types and the supported custom accumulators have to be validated with the
  implementation.
- **Count.** Additional type/operation configurations are extended measurements, not part of the 68 core benchmark
  layout count.

### 5.4 Measurement methodology

Measure **one completed algorithm call** on data that are already on the device. This includes the cost visible to the
caller, rather than only the throughput of the main kernel (the function that runs on the device). [Appendix
F](benchmarking_methodology.md#appendix-f-measurement-methodology-in-detail) details the methodology; where this section
and [Appendix F](benchmarking_methodology.md#appendix-f-measurement-methodology-in-detail) differ, this section applies.
[Table 26](#table-26) lists the decisions of the protocol with their reasons; the rules after it say how the existing
harness is used and what is compared with what.

<a id="table-26"></a>**Table 26. Decisions of the measurement protocol.** One row per decision: its rationale.

| Decision | Rationale |
|---|---|
| Host elapsed time, wait for completion | Includes launch, internal dispatch, synchronization and internal allocations |
| Inputs and outputs on device | Excludes application transfers |
| Preparation, compilation, warm-up and verification outside the timing | Isolates the call in its steady state (after the kernels are compiled and the first calls are made); the check of correctness remains mandatory |
| Complete the earlier work of the SYCL queue or of the CUDA stream before the timing | Prevents unrelated asynchronous work contaminating the result |
| Repeated calls; median, sample count and spread | Reduces sensitivity to outliers and identifies instability |
| Same values, types, operation, initial value and layout | Lets a difference in an A/B comparison be attributed to the implementation |
| Separate cold and warm cache runs | Keeps apart whether the input is in the cache and how fast the algorithm is |

Use the existing harness and document what it actually reports as the latency (its estimator). The rules:

- **Samples.** The target protocol excludes all warm-up calls (the first calls of a run, made before the timed ones)
  from the reported latency statistics and from the count of timed samples; the existing harness still includes them in
  the reported median ([Section 5.5.2](#552-implementation-status)). If the sample count is insufficient (the candidate
  procedure of [Appendix F.5](benchmarking_methodology.md#f5-how-results-are-judged) uses a minimum of 10 timed calls),
  remeasure with a suitable time budget or report an inconclusive result; do not infer a regression from the sample
  count alone.
- **Cold and warm cache.** Use cold-cache measurements as the primary regular protocol, with warm-cache measurements as
  a separate diagnostic on selected points ([Section 6.4](#64-execution-strategy-and-cost)). The cache state of the
  primary measurements is one of the requested decisions ([Section 6.5](#65-proposed-decision)).
- **Eviction.** The eviction is the flush of the cache before a cold call. Record its method and the size of its buffer,
  and finish it before the timing starts. A flush that reads its buffer is preferred to one that writes it, but it is
  not required. [Appendix F.1](benchmarking_methodology.md#f1-measurement-protocol) describes the flush, what it does
  not guarantee and why reading is preferred.
- **Excluded.** Benchmark setup, input generation, transfers, caller-managed allocations and cache preparation are
  excluded.
- **Included.** All host-side and device-side work performed within the algorithm call is included.

Start with `float` values, addition, and 32-bit offsets where they can represent N.

Comparison rules:

- **CUB temporary storage.** For CUB, query and allocate the temporary storage, which the caller manages, outside the
  timed interval and reuse it; the internal allocations of oneDPL stay inside the timing of its public API. Document
  this difference of the API contracts, and optionally measure the latency of CUB with the allocation included,
  separately.
- **Fixed-length overloads.** For the fixed-length overloads, the CUB counterpart is its fixed-size segmented reduction,
  with its own benchmark ([S50][s50]).
- **Role of CUB.** CUB is a useful external reference on a comparable NVIDIA device, not a universal acceptance
  threshold across different hardware.
- **Timing kind.** Do not mix times measured on the host until completion with times of the kernels alone measured by
  device events ([Appendix D.8](benchmarking_existing_benchmarks.md#d8-how-the-libraries-measure-segmented-reduction)).
- **Key-based comparisons.** Comparisons with the key-based `reduce_by_segment` require equivalent layouts; a reduction
  by keys cannot represent empty segments.

### 5.5 Implementation and integration

#### 5.5.1 Reproducibility and integration

This section lists what a benchmark checks before it allocates its input, what it records for every point so that a
result can be reproduced, and how the benchmarks fit into the existing benchmark suite.

Checks before the allocation:

- **Fixed-length points.** L and M are positive, and N = M * L is computed with a check for overflow.
- **Offsets points.** The number of offsets is M+1.
- **All points.** The index ranges, the memory limits and the representability of the sizes in the types used.
- **Boundary cases.** Cases such as L=0, M=0, incomplete final segments and excess output segments belong in
  API-specific correctness and boundary tests according to the agreed semantics of RFC #2848 ([S48][s48]). They must not
  appear among the regular measurements through silent rounding of the parameters.

Every point records:

- **Layout identity.** The generator version and the layout hash ([Section 5.2.3](#523-generator-contract)) for an
  offsets point, and the canonical identifier (L, M) for a fixed-length point.
- **Statistics.** N, M, the mean, the CV, the extrema, the share of empty segments, the longest run of empty segments,
  the histograms of the segments and of the elements, and the concentration of the elements, as applicable. For a
  fixed-length point the statistics are computed from L and M.
- **Seeds.** Two seeds, recorded separately so that either can be changed without the other: the seed of the layout,
  from which the offsets generator draws the lengths and their order, and the seed of the values, from which the input
  values are generated. A fixed-length point has only the seed of the values. The core benchmark uses fixed, documented
  default seeds for the layouts and for the values unless they are explicitly overridden; the defaults are defined with
  the configuration files, and every point records its effective seeds. Both orderings of empty_pair use the same layout
  seed.

A/B comparisons (the old and the new implementation on the same input) and comparisons of the two overloads must use
identical values and identical segment boundaries.

Integration into the existing benchmark suite:

- **Reuse.** Reuse the region files (the configuration files of the benchmarks, `segment_regions*.txt`), the runner
  option `-g` (it selects the region file), `segment_generator.hpp` and `seggen` of the prototype ([Section
  5.5.2](#552-implementation-status)) where practical. Refactor common parsing/expansion only if necessary.
- **Outside the measured interval.** The generation of the input and of the offsets (offsets benchmark only), the
  transfers, the allocations made by the benchmark and the verification against a reference take place outside the
  measured interval; the costs inside the algorithm stay included.
- **Status of the details.** The implementation details of the prototype are outside this RFC; the configuration syntax
  shown in [Section 5.1](#51-benchmark-architecture) is illustrative and is fixed with the implementation.

#### 5.5.2 Implementation status

[Table 27](#table-27) gives the state of every part that the two benchmarks need. A part is in one of three states: it
exists in the oneDPL benchmark suite, it exists in a prototype that is not merged, or it is new, i.e. still to be
written. The benchmark suite has the runner, the measurement harness and a benchmark of the key-based
`reduce_by_segment`; everything else is in the prototype or is new.

<a id="table-27"></a>**Table 27. Implementation status.** One row per area: its status.

| Area | Status |
|---|---|
| Offsets generator (`segment_generator.hpp`, `seggen`) | Unmerged prototype; to be reduced to the primitives of [Section 5.2](#52-offsets-generator) and then checked again for identical offsets in the oneDPL and CUB builds ([Section 5.2.3](#523-generator-contract)). Writing a layout to a file ([Appendix B.1](#b1-file-format-of-the-segments)) is new |
| Common configuration infrastructure | In the prototype: parsing and expansion of the region files; to be shared by the two benchmarks |
| Offsets benchmark, oneDPL and CUB | Unmerged prototype; it can load a layout from a file ([Appendix B.1](#b1-file-format-of-the-segments)) |
| Fixed-length benchmark, oneDPL and CUB | Unmerged prototype; it takes L and M directly, generates only the values and allocates no offsets |
| Core benchmark configuration files | The prototype has files of an earlier set of points; files for the 41 + 27 points of [Appendix C](#appendix-c-proposed-configuration-files) in the syntax of the parser are new |
| Measurement harness | Exists: warm-up, target time, cold and warm builds. It differs from the target protocol in two things: the reported median still includes the warm-up calls, and the cold build writes the buffer that it goes through before every call to evict the input from the cache, instead of reading it ([Section 5.4](#54-measurement-methodology), [Appendix F.1](benchmarking_methodology.md#f1-measurement-protocol)) |
| Runner and reporting | The runner exists. In the prototype: its options for the region file, for a timeout and for a strict exit status (a failed or skipped run fails the whole run). New: the selection of the core benchmark or the extended set, the matching of the results by layout identifier, and the results per family |
| Validation | New: coverage, with real data as an option ([Section 6.3.1](#631-validation-of-the-core-benchmark-coverage)), optimization sensitivity ([Section 6.3.2](#632-sensitivity-and-redundancy-study)), execution cost of the benchmark suite in elapsed time ([Section 6.4](#64-execution-strategy-and-cost)) |

Which sets run weekly, which in the A/B runs of a change, which locally and which on demand is not decided here: it is
decided together with the time budget, from the measured elapsed time ([Section 6.4](#64-execution-strategy-and-cost)),
not from the number of layout points.

## 6. Evaluation and adoption

This section says what is reported for every point and for a change ([Section
6.1](#61-reporting-and-performance-metrics)), how a regression is judged ([Section 6.2](#62-regression-policy)), how the
coverage of the core benchmark is validated (Sections [6.3.1](#631-validation-of-the-core-benchmark-coverage) and
[6.3.2](#632-sensitivity-and-redundancy-study)), what the benchmark suite costs to execute ([Section
6.4](#64-execution-strategy-and-cost)) and which decisions are requested ([Section 6.5](#65-proposed-decision)).

### 6.1 Reporting and performance metrics

For every point report the latency T, the throughputs in elements per second (N/T) and in segments per second (M/T), the
number of samples and their spread, the identifier or the hash of the layout, its cell and its layout kind, N, M, the
mean length, the type, the operation, the cache mode, the device and the revision of the software. The throughputs are
computed from T; they are not additional independent measurements.

The speedup of a change is `S = T_old / T_new` and its latency ratio is `R = T_new / T_old`, on the same device, with
the same workloads and the same protocol. A value above one is a gain for S and a slowdown for R.

For a family of k points, report the geometric mean `G_S = exp(sum(log(S_i)) / k)`; the geometric mean of the latency
ratios is `G_R = exp(sum(log(R_i)) / k)`. The families are:

- **Offsets overload.** The layout kinds, i.e. the rows of [Table 17](#table-17), over the points of the tiers II and
  III; the four points of tier I form one more family, because their time is mostly the fixed cost of a call ([Section
  5.3.5](#535-offset-based-segments)).
- **Fixed-length overloads.** The length classes T, S, W and D of the fixed-length points, one family each; the size
  tier is reported with every point ([Table 20](#table-20), [Section
  5.3.6](#536-fixed-length-segments-parameters-and-core-benchmark-selection)).

The report of a change contains:

- **Every measured point.**
- **The geometric mean of every family.**
- **The overall geometric mean of each overload.** It gives equal weight to each core benchmark point of the overload.
- **The worst signed latency change.** It is `max(R_i) - 1`, with the identifier of its point; a negative value means
  that every matched point improved. With no valid matched point it is N/A.

When results are incomplete:

- **Matched points only.** Compute speedups only for points with valid, matched baseline and candidate results.
- **Incomplete aggregates.** Mark a family or overload aggregate as incomplete if any of its required points is missing,
  invalid or inconclusive.
- **Counts.** Report the identifiers of the included points and the measured and expected numbers of points.
- **Identical sets.** Compare partial aggregates only over identical sets of points.
- **Scheduled subsets.** Label a scheduled subset ([Section 6.4](#64-execution-strategy-and-cost)) separately from the
  full core benchmark.

Do not combine cache modes, devices or overloads into one score. The aggregate describes the chosen points; it is not
weighted by how often the layouts occur in production.

### 6.2 Regression policy

How a change is checked for a regression:

- **Match the runs.** Use matched A/B runs with the same build and benchmark configuration, except for the
  implementation under test.
- **Control drift and noise.** Alternate the order of the old and the new version across the repetitions to reduce drift
  (a slow change of the timings during a run); remeasure suspicious or noisy points. Use repeated A/A runs (two runs of
  the same implementation) to establish noise before setting an automatic pass/fail threshold.
- **Report every case.** Report missing, failed or unstable cases explicitly; never count a missing result as a speedup
  or silently exclude it.
- **Decide by review.** Start with reporting and reviewer assessment rather than a universal numerical gate (a threshold
  that accepts or rejects a change automatically). In the initial protocol, reviewers accept or reject a change on the
  basis of the report described in [Section 6.1](#61-reporting-and-performance-metrics), and no numerical bound decides
  automatically.

What is required:

- **Required protocol.** Sections [5.4](#54-measurement-methodology) and [6](#6-evaluation-and-adoption) define the
  required initial measurement and reporting protocol.
- **[Appendix F](benchmarking_methodology.md#appendix-f-measurement-methodology-in-detail) is optional.** The
  statistical procedure in [Appendix F](benchmarking_methodology.md#appendix-f-measurement-methodology-in-detail) is an
  optional candidate for future automation and does not impose acceptance gates or mandatory A/A rounds on the initial
  implementation.
- **Baseline.** The baseline is the version that a change is compared with. For the first fixed-length implementation,
  use the offsets overload on identical regular layouts as the baseline; subsequent changes use the previous
  implementation of the same overload.

Performance regressions are evaluated against the baseline on the same device. Cross-device comparisons with CUB are
descriptive only. Cross-device normalization (the scaling of the results of one device to another) is outside the scope
of the initial proposal.

The report of a change is the one described in [Section 6.1](#61-reporting-and-performance-metrics). Extended sweeps are
diagnostic and do not enter the core benchmark aggregate or initial acceptance gates. Fixed-length families are reported
separately even if no family-specific numerical gate is used.

A gain in one family must not automatically compensate for a loss in another. For example, 1.30x on one family and 0.85x
on another give a geometric mean of about 1.05x if equally weighted, despite a 17.6 % increase in time in the second
family. The results per family and the worst regression show such a case.

### 6.3 Benchmark validation

#### 6.3.1 Validation of the core benchmark coverage

This section describes how to check that the core benchmark covers the performance behavior of real data. [Table
28](#table-28) lists five steps and the evidence that each step requires. Steps 1 and 2 check the setup and the timings.
Steps 3 and 4 compare the core benchmark with real reference inputs and with implementation variants. Step 3 is
optional: it needs the real files, which are not part of the routine benchmark suite ([Appendix
B](#appendix-b-real-data-files)), and it does not hold up the core benchmark. Step 5 changes the benchmark suite if
needed. The text after the table says what counts as validated coverage.

<a id="table-28"></a>**Table 28. Steps of the validation of the coverage.** One row per step: the evidence it requires.

| Step | Evidence required |
|---|---|
| 1. Setup checks | Offsets generator: exact N and M, valid offsets, reproducibility, and the same multiset of lengths in the two layouts of the ordering pair (empty_pair). Fixed-length benchmark: validated L and M, N=L*M checked for overflow, no allocation of offsets. Both: the same values and the same segment boundaries in the comparisons of the two overloads. |
| 2. Baseline runs | Stable timings and the measured elapsed time of the benchmark suite on the supported devices |
| 3. Real-data validation (optional) | Where the real files are available, compare the ratios of the old time to the new time on the reference inputs by layout kind ([Table B1](#table-b1)) and on the synthetic families; investigate regressions or performance regimes not reproduced by the core benchmark |
| 4. Optimization experiments | Evaluate implementation alternatives or disable optional optimizations; record which workloads distinguish them |
| 5. Review the benchmark suite | Add or replace points for the coverage gaps and the missed regimes of practical relevance; remove redundant points only with evidence |

The validation target is **coverage of performance behavior**, not a requirement for a synthetic point to match the
absolute runtime of a particular real layout. A similar response to a change (the ratio of the old time to the new time)
on a few implementations is evidence, not proof of universal equivalence.

The initial core benchmark can be adopted for routine measurement (see [Section 6.5](#65-proposed-decision)) once the
setup checks of step 1 pass and the baseline runs of step 2 establish stable timings and an acceptable execution cost.
Its sensitivity to implementation changes is validated through the optimization experiments of step 4 and the subsequent
review of the benchmark suite in step 5. The coverage of the real workload behavior is considered validated only when
the optional step 3 has been run and the following criterion holds for the implementation changes of steps 3 and 4.

For each practically significant performance regression observed on a reference workload, at least one relevant core
benchmark point should exhibit a regression that is distinguishable from measurement noise and sufficiently large to
trigger investigation. Exact agreement in the magnitude of the regression is not required. Validate this property across
several relevant implementation changes and devices. Treat inconclusive measurements as insufficient evidence of
coverage.

The terms and the scope of this requirement are the following:

- **Reference workload.** A reference workload is one of the reference inputs by layout kind of step 3 ([Appendix
  B.4](#b4-reference-inputs-by-layout-kind)); its size tier and length class give its cell ([Table 5](#table-5)).
- **Relevant core benchmark point.** Before the measurement, identify for each reference workload and change under test
  its relevant core benchmark points: points of the same overload that vary or hold the workload property under
  investigation. The size tier, the length class and the layout kind of the workload ([Table 17](#table-17), [Table
  20](#table-20), [Table 7](#table-7)) and its families ([Table E2](benchmarking_real_uses.md#table-e2)) select the
  candidates; membership in the same cell or kind alone does not establish relevance. For example, for a large input of
  class S whose empty rows form one contiguous run ([Section 4.6](#46-empty-segments-and-ordering)), the relevant points
  are the two orderings of empty_pair, not fixed_64, although all of them are in the cell III-S.
- **Scope.** This is a requirement on the validation of the coverage, not an automated acceptance gate; the regression
  policy of [Section 6.2](#62-regression-policy) is unchanged.

Report this check by its outcomes, with the relevant points and the criteria of practical significance and of noise
fixed before the measurement:

- **Coverage gap.** No relevant core benchmark point exists for the reference workload and the change: record the gap
  separately and review the selection in step 5.
- **No opportunity.** No tested change causes a qualifying regression on a reference workload: the detection coverage is
  untested for that scope, not validated.
- **Detected.** At least one relevant core benchmark point shows a qualifying regression for the same change on the same
  device as the reference regression.
- **Missed.** At least one relevant core benchmark point exists, all relevant comparisons are conclusive, and none
  detects the qualifying reference regression. Record this as a missed regime and review the benchmark selection in
  step 5.
- **Inconclusive.** No relevant point detects the qualifying reference regression, and at least one relevant comparison
  remains inconclusive; it counts as neither detected nor missed. An inconclusive measurement on the reference workload
  is not an outcome of this list: it establishes no qualifying regression.

Report the coverage gaps by reference workload. Count the inconclusive reference measurements separately and exclude
them from the number of qualifying reference regressions. For each qualifying reference regression, record whether a
relevant core benchmark point was available, and report the regressions without a relevant point separately. For the
other regressions, report how many were detected, how many were missed and how many had inconclusive detection results.

**Fixed-length part of the core benchmark.** Validate the fixed-length part of the core benchmark independently using
documented (L, M) anchors and selected length, segment-count and boundary sweeps. Verify that the core benchmark detects
practically meaningful performance responses to applicable implementation variants, including vectorization and
alternative mappings of work-items, sub-groups and work-groups to segments. No increase of the core benchmark is
required before the results of this validation are available.

#### 6.3.2 Sensitivity and redundancy study

This study answers two questions: do the core benchmark points respond to a change of the implementation (sensitivity),
and do some points always respond alike, so that one of them could be dropped (redundancy)? To answer them, use selected
implementation variants as controlled perturbations, i.e. deliberate changes of a known kind: e.g. scalar instead of
vectorized loads, another way to split the input among the work-items, or another mapping of the segments to work-items,
sub-groups and work-groups.

- **Compare to one baseline.** Compare each applicable variant to the same baseline on the same device, using matched
  layouts and repeated A/B measurements.
- **Fill the table.** The rows of [Table 29](#table-29) group the presets of [Section 5.3.5](#535-offset-based-segments)
  as [Table 18](#table-18) shows. The table is a template, not measured results; populate it with the percentage change
  in latency and uncertainty, or N/A if the variant is not applicable.

<a id="table-29"></a>**Table 29. Template of the sensitivity study of the offsets overload.** One row per workload
family, one column per implementation variant; the cells (TBD, to be determined) are to be filled with measurements.

| Workload family | Scalar loads | Alternate input split | Alternate sub-group | Alternate work-group |
|---|---|---|---|---|
| Regular short / fixed | TBD | TBD | TBD | TBD |
| Narrow / broad | TBD | TBD | TBD | TBD |
| Intermediate / long length | TBD | TBD | TBD | TBD |
| Heavy / extreme tail | TBD | TBD | TBD | TBD |
| Empty / clustered | TBD | TBD | TBD | TBD |
| Dominant segment | TBD | TBD | TBD | TBD |

For the fixed-length overloads the variants and the regimes in which they are expected to respond are in [Table
30](#table-30), which is a template too. These are experimental regimes, not prescribed dispatch thresholds.

<a id="table-30"></a>**Table 30. Variants and regimes of the fixed-length overloads.** One row per implementation
variant: the parameters and regimes in which it is expected to respond.

| Implementation variant | Relevant parameters and regimes |
|---|---|
| Scalar versus vectorized loads | L, alignment and vectorization boundaries |
| Work-item per segment | Short L, large M |
| Sub-group per segment | Intermediate L |
| Work-group per segment | Intermediate and long L |
| Several work-groups per segment | Very long L, limited M |

Compare the applicable variants against a common baseline, as for the offsets overload, and use the extended workloads
([Section 5.3.8](#538-extended-and-real-data-coverage)) to investigate any missed behavior.

Rules of the study:

- **Run at point level, not just family averages.** Keep for every point its responses to the variants (its response
  vector), the estimates of its noise and the path that the implementation actually selected.
- **When a point adds value.** A point adds value when it exposes a practically important response or regression missed
  by other points.
- **When a point looks redundant.** Apparent redundancy requires repeatable agreement across multiple relevant variants
  and devices, as well as comparable coverage on original layouts. N/A and inconclusive results are not evidence of
  equivalence.
- **What must stay.** Do not remove all representatives of a family or of a layout kind ([Table 7](#table-7)), mandatory
  controls (the baselines of the matched comparisons of [Section 5.3.2](#532-controlled-comparisons): fixed_4, fixed_64,
  short_mix, broad_8 and broad_16), or the matched ordering pair.
- **Purpose.** Use these experiments for validation, not to define the offsets generator around the current
  implementation.

### 6.4 Execution strategy and cost

The benchmark suite runs in three execution modes. [Table 31](#table-31) shows the number of layout configurations and
the purpose of each mode. A layout count is not an execution cost; the list below says what multiplies it.

<a id="table-31"></a>**Table 31. Execution modes of the benchmark suite.**

| Execution mode | Layout configurations | Purpose |
|---|---|---|
| Core benchmark | 41 offsets + 27 fixed-length = 68 (in which runs it is included is not decided, [Section 5.5.2](#552-implementation-status)) | Routine regression checks once the execution cost is validated |
| Extended | Not finalized | On-demand sweeps and type/operation coverage; selected warm-cache and boundary cases |
| Real data | The real files of [Appendix B](#appendix-b-real-data-files): the 43 reference inputs by layout kind ([Table B1](#table-b1)) | Optional, on demand: validation of major implementation changes and investigation of missing regimes |

About the execution cost of these modes:

- **Measure the execution cost.** Measure the actual elapsed time of the benchmark suite, including the preparation, the
  cache eviction and the repetitions.
- **If the budget is exceeded.** If the regular budget is exceeded, reduce the secondary points or run them in turn (a
  secondary point is a second size of a preset, or one of several presets of a layout kind) while preserving every cell
  of the map that has a point ([Table 6](#table-6)), every layout kind in every size tier where it has a point ([Table
  17](#table-17)) and the matched ordering pair. Such a run is a scheduled subset and is reported as described in
  [Section 6.1](#61-reporting-and-performance-metrics).
- **Status of the 68 points.** The 68 points are proposed, not a validated CI budget or a claim of optimal coverage.
- **More executions.** Baseline/overload comparisons, warm/cold passes and repeated A/B and A/A runs increase the number
  of executions. For example, the candidate procedure of [Appendix
  F.5](benchmarking_methodology.md#f5-how-results-are-judged) needs at least 32 runs of every core benchmark point per
  device (see Execution cost there).
- **Layouts are not time.** Layout counts are not execution counts or elapsed time.
- **Next step.** Measure the elapsed time for equivalent devices, repetitions, cache modes, preparation and baselines
  before fixing the budget. The proposal itself only simplifies the requirements of the offsets generator and the
  selection of the routine points; it does not fix a budget.

### 6.5 Proposed decision

This RFC asks for the following decisions.

- **Approve the structure.** Approve two independent benchmarks with separate configuration files, the offsets generator
  for the offsets overload only, and the shared benchmark configuration infrastructure.
- **Approve the matrix and the protocol.** Approve the initial benchmark matrix ([Section
  5.3.1](#531-proposed-core-benchmark-inputs)), including the fixed-length selection strategy, and the common
  measurement protocol (Sections [5.4](#54-measurement-methodology) and [6](#6-evaluation-and-adoption)), subject to the
  initial adoption criteria of [Section 6.3.1](#631-validation-of-the-core-benchmark-coverage).
- **Decide the cache state.** Decide the cache state of the primary measurements: cold, as [Section
  5.4](#54-measurement-methodology) proposes, with warm-cache measurements as a diagnostic on selected points, or warm.
- **Keep the evidence in this RFC.** Keep the workload evidence of [Section 4](#4-workload-characterization) and the
  supporting studies of the appendices in this RFC. The configuration syntax of [Section
  5.1](#51-benchmark-architecture) and [Appendix C](#appendix-c-proposed-configuration-files) is illustrative and is
  fixed with the implementation.
- **Adopt and validate the core benchmark.** Adopt the initial core benchmark after the setup checks and the baseline
  runs (see [Section 6.3.1](#631-validation-of-the-core-benchmark-coverage)). Refine the benchmark suite based on the
  sensitivity and redundancy study (see [Section 6.3.2](#632-sensitivity-and-redundancy-study)). Validation against real
  inputs is optional and is not a prerequisite for the initial adoption.
- **Leave out of scope.** Advanced fitting, exhaustive sweeps and detailed statistical gating stay out of the initial
  proposal and can be separate proposals.

## 7. Open questions

This RFC leaves the following questions open. They are grouped by what they concern.

Data and inputs:

- **Real files on demand.** Whether the real files of [Appendix B](#appendix-b-real-data-files) should become part of
  the benchmark suite for runs on demand. This needs a review of the licenses of the SuiteSparse and SNAP (Stanford
  Network Analysis Project) data, because the files would be downloaded to the benchmark machines.
- **More reference inputs.** Whether the optional validation on real data should use more inputs than the 43 matrices of
  [Appendix B.4](#b4-reference-inputs-by-layout-kind), one or more for every layout kind in every size tier in which it
  occurs, e.g. the whole SuiteSparse collection, as Merrill and Garland do ([S56][s56]). [Table B2](#table-b2) gives the
  number of inputs for higher minima. For the description of the workloads, [Appendix
  H](#appendix-h-the-suitesparse-matrix-collection-by-length-class-and-size-tier) already covers the whole collection;
  the question concerns only the real files that the benchmark measures ([Appendix B](#appendix-b-real-data-files)).
- **Values of the real inputs.** Whether to take the values of the real inputs from the matrices instead of generating
  them: for a sum of floating-point values this is not expected to change the performance, but for operations whose work
  depends on the values (e.g. the minimum with its position) it may.
- **Mixture of experts.** Whether to keep the mixture of experts among the uses ([Table
  E1](benchmarking_real_uses.md#table-e1)): its segments are documented, but no call of a segmented reduction that is
  actually reached was found for it, and its load imbalance is an assumption.
- **Host policies.** Whether the same layouts should also be used in the benchmarks of the host policies (the execution
  policies that run on the CPU).

Execution cost:

- **What to drop first.** What to drop first if the measured execution cost on a device exceeds the budget, e.g. the
  warm-cache pass or the secondary points ([Section 6.4](#64-execution-strategy-and-cost)).

Procedure:

- **Repeating the A/A run.** How often to repeat the A/A run that gives the noise of a point, e.g. after a change of the
  device driver, the runtime or the compiler.
- **Local checks.** How a local check judges a change on a device that has no A/A run, i.e. no measured noise.
- **Changes that need an A/B run.** Which changes need an A/B run, e.g. whether a change of a component shared with
  other algorithms does, and who starts it.
- **A fixed reference version.** Whether to compare periodically with a fixed reference version, so that changes
  accepted one by one with a small loss in a family do not add up unseen.

Responsibilities:

- **Changes of the core benchmark.** Who reviews a change of the core benchmark, since a new core benchmark point or a
  changed size changes the baseline of every later A/B run.
- **Comparable devices.** Who maintains the list of the comparable devices for the CUB comparison.
- **Validation.** Who runs the validation of [Section 6.3.1](#631-validation-of-the-core-benchmark-coverage), and who
  decides that the coverage is sufficient.

[usage]: https://github.com/uxlfoundation/oneDPL/pull/2902
[cupy]: https://github.com/cupy/cupy/issues/8092
[small-sum]: https://github.com/NVIDIA/cccl/issues/921


## Appendix A. Statistics and full distributions of 16 well-known inputs

### A.1 The inputs and their statistics

This appendix describes 16 inputs that earlier studies use. They are a reference for comparisons with published results;
they do not determine the benchmark points, which follow from the whole collection ([Appendix
H.7](#h7-selection-of-the-core-benchmark-points)).

- **The inputs.** The 13 real matrices and the generated dense matrix (`dense2`) of the SpMV matrix set of Williams et
  al. and Bell and Garland, and two graphs of the SNAP collection (Stanford Network Analysis Project). ([S6][s6],
  [S7][s7], [S4][s4], [S5][s5])
- **Why these inputs.** They were chosen by precedent, not by their coverage of segment layouts. Williams et al.
  selected 14 matrices that span properties relevant to SpMV: the dimensions of the matrix, the nonzeros per row, dense
  blocks and the concentration of the nonzeros near the diagonal. Bell and Garland used the same set, and ModernGPU,
  CSR5 and Merrill and Garland use it as well, so results on it can be compared with published ones ([S6][s6], [S7][s7],
  [S56][s56], [Appendix D.3](benchmarking_existing_benchmarks.md#d3-real-sparse-matrices-spmv-literature)). The two SNAP
  graphs add a web graph and a social network, with heavy-tailed degrees and empty rows. All 15 real inputs are small
  enough to be downloaded and measured on demand ([Appendix B](#appendix-b-real-data-files)).
- **What they cover.** All 16 inputs are in size tier III: one in the range 256K-1M (`scircuit`), eight in 1M-4M, six in
  4M-16M and one in 64M-256M (`soc-LiveJournal1`). By the length classes, `mc2depi` and `webbase-1M` are in class T,
  `dense2` in W, `rail4284` in D and the other twelve inputs in S. The 15 real inputs belong to six of the 12 layout
  kinds ([Table 7](#table-7)), seven of them to kind 5, and to five of the seven classes of [Table 3](#table-3): none is
  mostly empty or has a dominant segment.
- **What they do not show.** The historical selection gives no quantitative guarantee of the coverage of segment
  layouts. Dense blocks and the concentration near the diagonal are properties of the column indices, and these do not
  enter a segmented reduction with offsets: changing them while the row lengths and the input values stay fixed leaves
  its input unchanged. The counts of a set chosen for diversity do not describe the collection that it comes from
  either. By the distance of [Appendix H.1](#h1-method) the 15 real inputs represent 30.0 % of the distinct problems of
  the collection with at least 256 elements, the points of the offsets benchmark 90.4 % ([Appendix
  H.7](#h7-selection-of-the-core-benchmark-points)) and the reference inputs of [Appendix
  B.4](#b4-reference-inputs-by-layout-kind) 86.7 %.

All values are computed from the row lengths of the real files ([Appendix B](#appendix-b-real-data-files)). [Table
A1](#table-a1) gives the distribution of the lengths over the segments, [Table A2](#table-a2) the share of the elements
by length range together with the class of every input, and the observations after them summarize both.

The columns of [Table A1](#table-a1) that need an explanation:

- The percentiles ([S59][s59]) are over all segments, including the empty ones; where a percentile falls between two
  neighboring values, the higher one is taken (no interpolation).
- CV is the coefficient of variation ([S60][s60]) of the length: the standard deviation divided by the average.
- Gini is the Gini coefficient ([S58][s58]) of the lengths: 0 when all segments have the same length, close to 1 when a
  few segments hold most of the elements.
- "Length 1" is the share of the segments of one element.
- "Longest empty run" is the largest number of consecutive empty segments.

<a id="table-a1"></a>**Table A1. Distribution of the segment lengths of the 16 inputs.** Sorted by CV.

| Input | Elements | Segments | Length: avg | p10 / p50 / p90 / p99 | max | CV | Gini | Length 1 | Empty segments | Longest empty run |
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

The time of a segmented reduction depends on both its elements and its segments ([S56][s56], [S57][s57]). The cost has
three parts:

- **Elements.** Every element is read and combined.
- **Segments.** Every segment adds work of its own: at least reading its bounds and writing its result, and often more,
  depending on how the implementation handles segments of different lengths.
- **Calls.** On top of that, every call has a fixed cost.

How much each part weighs differs between implementations and inputs, so the statistics describe both the segments and
the elements. [Table A1](#table-a1) describes the segments. [Table A2](#table-a2) shows how the elements are spread over
the segments of different lengths, as the share of the elements, in percent, that lie in the segments of each length
range of [Section 4.4](#44-length-classes-and-size-tiers); its last column gives the element-weighted median length and
the class of the input.

<a id="table-a2"></a>**Table A2. Share of the elements by length range, in percent, and the class of the input.** In the
order of [Table A1](#table-a1). Every range includes its upper edge, K is 1,024, and the range 0-4 includes the empty
segments, which hold no elements. An empty cell is zero, and <1 is a nonzero share below 1 %. The last two columns give
the element-weighted median length with its class ([Section 4.4](#44-length-classes-and-size-tiers)).

| Input | 0-4 | 5-128 | 129-256 | 257-1K | 1K-4K | 4K-64K | >64K | Median (class) | Kind |
|---|---|---|---|---|---|---|---|---|---:|
| dense2 |  |  |  |  | 100 |  |  | 2,000 (W) | 7 |
| conf5_4-8x8-05 |  | 100 |  |  |  |  |  | 39 (S) | 5 |
| mc2depi | 100 |  |  |  |  |  |  | 4 (T) | 1 |
| pwtk | <1 | >99 | <1 |  |  |  |  | 54 (S) | 5 |
| shipsec1 |  | >99 |  |  |  |  |  | 54 (S) | 5 |
| cant | <1 | >99 |  |  |  |  |  | 74 (S) | 5 |
| consph | <1 | >99 |  |  |  |  |  | 81 (S) | 5 |
| pdb1HYS |  | 44 | 56 |  |  |  |  | 132 (S) | 5 |
| rma10 | <1 | >99 | <1 |  |  |  |  | 59 (S) | 5 |
| cop20k_A |  | 100 |  |  |  |  |  | 23 (S) | 4 |
| mac_econ_fwd500 | 22 | 78 |  |  |  |  |  | 8 (S) | 3 |
| scircuit | 33 | 67 | <1 | <1 |  |  |  | 6 (S) | 3 |
| web-Google | 14 | 85 | <1 | <1 |  |  |  | 11 (S) | 3 |
| rail4284 | <1 | <1 | <1 | 6 | 28 | 65 |  | 6,511 (D) | 8 |
| soc-LiveJournal1 | 6 | 75 | 11 | 8 | <1 | <1 |  | 44 (S) | 4 |
| webbase-1M | 66 | 23 | 3 | 3 | 5 | <1 |  | 2 (T) | 2 |

Observations:

- **Averages and sizes.** The averages range from 3 to about 2,600, five of them below 10, and the input sizes from
  about 1 million to 69 million elements; the rank correlation ([S61][s61]) between the two is moderate (0.45), so the
  length and the size are swept separately.
- **Spread and empty segments.** Half of the inputs are much narrower than the uniform distribution `[1, 2 * avg]`,
  whose CV is about 0.58: eight have a CV of at most 0.27, three practically a single length. Thirteen inputs have no
  empty segments; the empty rows of the other three are described in [Appendix G](#appendix-g-the-ordering-experiment).
- **Heavy tails.** Four inputs (`scircuit`, `web-Google`, `soc-LiveJournal1`, `webbase-1M`) have a maximum of 60 to
  1,500 times the average; a maximum likelihood fit of a power law ([S55][s55]) to the lengths of at least 10 gives
  exponents from about 2 to 3.4 (a rough estimate). The Gini coefficient characterizes the overall inequality of the
  segment lengths, and the share of the elements held by the longest segments is a complementary measure of
  concentration: `webbase-1M` has an extreme maximum but a moderate Gini (0.35), `soc-LiveJournal1` a high one (0.72).
- **Neighboring lengths.** [Table A3](#table-a3) gives the correlation of neighboring lengths, i.e. the correlation
  coefficient of each length with the next one. It is high (0.72 to 0.93) for the finite-element and similar matrices,
  whose neighboring rows are alike, and low (at most 0.23) for `mac_econ_fwd500`, `mc2depi`, `scircuit` and
  `web-Google`; a layout with independently drawn lengths has a correlation near zero.
- **What the statistics leave out.** They do not depend on the order of the lengths along the input, which matters as
  well: distributions fitted to the lengths alone were judged insufficient ([Section
  4.5](#45-limits-of-synthetic-modeling), [Appendix
  D.5](benchmarking_existing_benchmarks.md#d5-real-workloads-in-the-cub-benchmarks)), and the placement of the empty
  segments and the correlation of neighboring lengths can change the time of a call ([Section
  4.6](#46-empty-segments-and-ordering), [Appendix G](#appendix-g-the-ordering-experiment)).

<a id="table-a3"></a>**Table A3. Correlation of neighboring lengths of the 16 inputs.** In the order of [Table
A1](#table-a1); "one length" marks a constant sequence of lengths, for which the correlation is undefined.

| Input | Correlation of neighboring lengths |
|---|---|
| dense2 | one length |
| conf5_4-8x8-05 | one length |
| mc2depi | 0.16 |
| pwtk | 0.92 |
| shipsec1 | 0.88 |
| cant | 0.89 |
| consph | 0.72 |
| pdb1HYS | 0.92 |
| rma10 | 0.85 |
| cop20k_A | 0.93 |
| mac_econ_fwd500 | 0.04 |
| scircuit | 0.23 |
| web-Google | 0.04 |
| rail4284 | 0.55 |
| soc-LiveJournal1 | 0.39 |
| webbase-1M | 0.50 |

### A.2 Full distributions

This section shows the full distributions behind [Table A1](#table-a1) and [Table A2](#table-a2), with one panel per
input. [Figure A1](#figure-a1) shows the shares of the segments and of the elements by segment length. [Figure
A2](#figure-a2) shows how many of the non-empty segments are at least as long as x, for each length x. The text after
each figure explains how to read it.

<a id="figure-a1"></a>**Figure A1. Shares of the segments and of the elements by length range.** One panel per input, in
the order of [Table A1](#table-a1): the bars are the shares of the segments in the ranges of [Table A2](#table-a2),
whose first range 0-4 includes the empty segments, and the line is the share of the elements ([Table A2](#table-a2));
dashed lines separate the length classes T, S, W and D ([Section 4.4](#44-length-classes-and-size-tiers)), and the
vertical axis gives both shares in percent. Opened on its own in a browser ([the figure
file](figures/segment_lengths_hist.svg?raw=true)), the figure shows the values of the bar or the point under the mouse.
([S4][s4], [S5][s5])

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/segment_lengths_hist_dark.svg">
  <img alt="Sixteen small charts, one per input: the shares of the segments and of the elements by segment length" src="figures/segment_lengths_hist.svg">
</picture>

How to read [Figure A1](#figure-a1):

- **Bars and line peak in the same range.** The elements are spread over the lengths like the segments, as for the fixed
  and narrow lengths of the first eight panels (the inputs with CV up to 0.27); in `pdb1HYS`, whose lengths straddle the
  edge 128, the two peaks fall into neighboring ranges.
- **The line lies to the right of the bars.** A few long segments hold a large share of the elements, and these elements
  dominate the work of reading the data. Examples:
  - In `webbase-1M`, 94.9 % of the segments have at most 4 elements but hold only 65.8 % of the elements, while the
    segments of 1K to 4K elements, too few to show as bars, hold 5.2 %.
  - In `soc-LiveJournal1`, about half of the segments have at most 4 elements, but three quarters of the elements lie in
    segments of 5 to 128.
  - In `rail4284`, the segments peak at 1K to 4K and the elements at 4K to 64K.
- **The leftmost bar.** It includes the empty segments: in `cop20k_A` the range 0-4 consists of its empty segments only
  (17.6 %), and in the two SNAP graphs 11 to 19 % of the segments are empty. Empty segments hold no elements, but each
  still costs the work of a segment.

<a id="figure-a2"></a>**Figure A2. The lengths of the non-empty segments, as the share of the segments with a length of
at least x.** One panel per input, in the same order, on log10 axes: the blue curve is the input, the gray curves are
the other inputs for comparison. Opened on its own in a browser ([the figure
file](figures/segment_lengths_ccdf.svg?raw=true)), the figure shows the share at the point of the curve under the mouse.
([S4][s4], [S5][s5])

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/segment_lengths_ccdf_dark.svg">
  <img alt="Sixteen small charts, one per input: the share of the non-empty segments with a length of at least x, on log10 axes" src="figures/segment_lengths_ccdf.svg">
</picture>

How to read [Figure A2](#figure-a2):

- **Ends of a curve.** Every curve starts at 1, since every non-empty segment has a length of at least 1. It ends at the
  longest segment of the input.
- **A vertical drop.** All segments have about one length: 2,000 in `dense2`, 39 in `conf5_4-8x8-05`, 4 in `mc2depi`.
- **A steep fall after a plateau.** The lengths are narrow, as in the finite-element matrices.
- **A long straight decline.** A long, approximately straight decline on these log10 axes is consistent with a power-law
  tail, as in `scircuit`, `web-Google` and `soc-LiveJournal1`. For a power-law probability mass function with the
  exponent `alpha`, the asymptotic slope of the CCDF on log-log axes is `-(alpha - 1)`;
  [A.1](#a1-the-inputs-and-their-statistics) gives rough estimates of `alpha`.
- **The height of a curve at a length.** It is the share of the segments at least that long: in `soc-LiveJournal1`,
  1.1 % of the non-empty segments have 142 elements or more, and the longest has 20,293.
- **Two special cases.** `rail4284` lies far to the right: most of its segments are long. `webbase-1M` falls sharply at
  the shortest lengths but keeps a thin tail up to 4,700.

### A.3 Synthetic copies of the inputs

This section describes the check of [Section 4.5](#45-limits-of-synthetic-modeling). For each of the 16 inputs a
synthetic copy was fitted to three statistics of the input:

- the histogram of the segment lengths by powers of two (at most 1.3 % of the segments of a copy fall into another
  bucket);
- the share and the placement of the empty and of the long segments;
- the correlation of the lengths of neighboring segments.

Each copy and its original were timed in the same rounds on one GPU, and their median times were compared. Twelve copies
were close to their originals. Four differed beyond the noise of the runs: `rail4284`, `rma10`, `soc-LiveJournal1` and
`webbase-1M`. These inputs have a block structure (rows that repeat in blocks, or related rows that lie together), which
the statistics above do not capture; one possible explanation of the differences is that the copies do not preserve this
structure. Further experiments are needed to establish its contribution. This is a preliminary prototype observation:
its measurements are not published with this RFC, so the size of the differences and their uncertainty are not given
here.

## Appendix B. Real data files

Real matrices and graphs are the reference for the generated layouts. The use of real files described here is not part
of the proposed routine benchmark suite: the files serve for the optional validation of the coverage on real layouts
([Section 6.3.1](#631-validation-of-the-core-benchmark-coverage)) and for runs on demand. This appendix describes the
file format of the segments, how the data are prepared, how they would be delivered to the benchmarks, and which
matrices are the reference inputs ([B.4](#b4-reference-inputs-by-layout-kind)).

### B.1 File format of the segments

A segments file is little-endian binary. It holds, in this order:

- the 8-byte magic `ONEDPLSG`;
- a `uint64` version (1);
- a `uint64` number of segments `m`;
- a `uint64` number of elements `nnz`;
- `m + 1` `int64` offsets with `offsets[0] = 0` and `offsets[m] = nnz`.

The offsets must be non-decreasing; equal consecutive offsets represent empty segments. The value of `nnz` must fit in
`int64`, because the final offset equals `nnz`. A reader must reject a file that violates these invariants.

Other facts about the files:

- **Conversion.** A conversion script produces the file from the Matrix Market files of SuiteSparse, including the SNAP
  graphs mirrored there, and, optionally, from the edge lists of SNAP. It expands symmetric matrices to both triangles
  and keeps empty rows.
- **Manifest.** It records the source URL, the checksum of the source archive and of the result, the application and the
  reason the input is in the set, and the statistics of the rows: `m`, `nnz`, the number of empty rows, and the minimum,
  average, median, 99th percentile and maximum row length.
- **Size.** The segments files of the 43 reference inputs ([B.4](#b4-reference-inputs-by-layout-kind)) take about 191
  MiB in total, those of the 16 inputs of [Appendix
  A](#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs) about 64 MiB.
- **Generated layouts.** The offsets generator utility is to write a generated layout in the same format, so that a
  generated and a real layout are loaded in the same way.

In the prototype, the benchmark selects a file through an environment variable (`ONEDPLBENCH_SEGMENTS_FILE`); the input
size is then taken from the file. The same mechanism serves the key-based `reduce_by_segment`, whose keys are derived
from the offsets, and the CUB counterpart, so that the offset-based, the key-based and the CUB benchmarks run on
identical segments (the key-based version only on the inputs without empty rows).

### B.2 Preparation of the data, step by step

A script prepares the data once. It runs these steps:

1. It downloads the archives into a cache: those of [Table B1](#table-b1) and, for the inputs of [Appendix
   A](#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs), those of the 13 real matrices of the
   Williams and Bell-Garland set and of the two SNAP graphs. The source is the SuiteSparse collection through its
   University of Florida mirror (`https://www.cise.ufl.edu/research/sparse/MM/<group>/<name>.tar.gz`). Behind a proxy,
   `http_proxy` and `https_proxy` must be set.
2. It verifies their checksums.
3. It converts every Matrix Market file into a segments file as above, with symmetric matrices expanded to both
   triangles and rows without entries giving empty segments.
4. It generates `dense2` of [Appendix A](#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs), 2,000
   segments of 2,000 elements.
5. It writes the manifest.

### B.3 Delivery of the data

Two options are considered:

- **A separate data repository included as a git submodule.** It holds the converted offsets files, the conversion
  script and the manifest, pinned by the submodule commit, so every run uses the same data. It requires hosting a new
  repository and a review of the licenses of the third-party data (the SuiteSparse Matrix Collection is distributed
  under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and asks for a citation of the papers of the
  collection ([S4][s4]); the terms of the SNAP datasets must be checked).
- **Download on the benchmark machine with a persistent cache.** The runner downloads the archives once per machine,
  verifies their checksums and converts them. It needs no new repository, but depends on the availability of the
  external servers on the first run of every machine.

Downloading on every run is not proposed, for two reasons:

- **Size.** The archives of [Table B1](#table-b1) total about 342 MB; those of the 15 real inputs of [Appendix
  A](#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs) about 0.5 GB, of which the 13 matrix
  archives take about 260 MB and the two SNAP archives the rest.
- **Availability.** An unavailable server would break the runs.

What this means for the oneDPL benchmarks:

- Since the routine benchmark suite runs only generated layouts, the files are needed only for the coverage validation
  and for runs on demand. So the second option suffices and no data repository is needed.

### B.4 Reference inputs by layout kind

For the optional validation on real data (step 3 of [Section 6.3.1](#631-validation-of-the-core-benchmark-coverage)),
[Table B1](#table-b1) gives the reference inputs: 43 matrices of the SuiteSparse Matrix Collection. The inputs of
earlier studies cannot take this role: the 15 real inputs of [Appendix
A](#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs) are all in tier III and in six of the 12
layout kinds ([Table 7](#table-7)). One rule, without manual choices, selects the 43 matrices so that every layout kind
has real inputs in every size tier in which it occurs:

- **Population.** The 2,467 distinct problems with at least 256 elements ([Appendix H.1](#h1-method)). Only those with
  at most 2<sup>27</sup> elements can become inputs.
- **Represented matrices.** An input represents a matrix if both belong to the same size tier and the distance d between
  their layouts is at most 1, as for the benchmark points ([Appendix H.1](#h1-method)).
- **First input.** The 12 kinds occur in 31 combinations of a kind and a size tier. Every combination gets its typical
  matrix: the matrix c with the smallest mean of `d(c, x) + |log2(N_c / N_x)| / 2` over the matrices x of the
  combination, where N_c and N_x are their numbers of elements.
- **Further inputs.** While the inputs of a combination represent less than half of its matrices, the matrix of the
  combination that represents the most of its matrices not yet represented is added. A tie goes to the matrix that comes
  first in the index of the collection ([S4][s4]).
- **Result.** The 43 inputs represent 86.7 % of the population. In every combination they represent at least 52.9 % of
  the problems, and of every kind over its tiers at least 60.7 %. The 15 real inputs of [Appendix
  A](#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs) represent 30.0 % of the population.
- **Preparation.** The archives take about 342 MB; they are prepared as in
  [B.2](#b2-preparation-of-the-data-step-by-step), from the same source. `rail4284` is also one of the inputs of
  [Appendix A](#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs).

<a id="table-b1"></a>**Table B1. Reference inputs by layout kind.** One row per matrix: its layout kind ([Table
7](#table-7)) and size tier, its name in the collection, the type of its problem, its numbers of elements N and of
segments M, its mean and its longest segment, and the size of its archive. ([S4][s4])

| Kind | Tier | Matrix | Problem | N | M | Mean length | Longest | Archive |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | I | `Rommes/M10PI_n1` | eigenvalue / model reduction | 1,317 | 528 | 2.5 | 8 | 11 KB |
| 1 | II | `JGD_Homology/cis-n4c6-b3` | combinatorial | 23,880 | 5,970 | 4.0 | 4 | 72 KB |
| 1 | III | `DIMACS10/hugetrace-00000` | undirected graph | 13,758,266 | 4,588,484 | 3.0 | 3 | 43.4 MB |
| 2 | I | `LPnetlib/lpi_box1` | linear programming | 651 | 231 | 2.8 | 34 | 4 KB |
| 2 | II | `Pajek/Erdos982` | undirected graph | 14,750 | 5,822 | 2.5 | 61 | 68 KB |
| 2 | III | `Mittelmann/sgpf5y6` | linear programming | 831,976 | 246,077 | 3.4 | 61 | 3.1 MB |
| 3 | I | `LPnetlib/lpi_bgdbg1` | linear programming | 1,662 | 348 | 4.8 | 29 | 7 KB |
| 3 | II | `Hollinger/jan99jac020` | economic | 38,692 | 6,774 | 5.7 | 68 | 292 KB |
| 3 | III | `DIMACS10/nm2010` | undirected weighted graph | 830,970 | 168,609 | 4.9 | 206 | 5.0 MB |
| 4 | I | `JGD_Forest/TF11` | combinatorial | 1,607 | 216 | 7.4 | 20 | 5 KB |
| 4 | II | `LPnetlib/lp_80bau3b` | linear programming | 23,264 | 2,262 | 10.3 | 113 | 120 KB |
| 4 | III | `Hollinger/g7jac180` | economic | 747,276 | 53,370 | 14.0 | 153 | 7.5 MB |
| 4 | III | `Mulvey/finan512` | economic | 596,992 | 74,752 | 8.0 | 55 | 3.6 MB |
| 5 | I | `HB/dwt_209` | structural | 1,743 | 209 | 8.3 | 17 | 3 KB |
| 5 | II | `ML_Graph/YaleB_10NN` | undirected weighted graph | 34,808 | 2,414 | 14.4 | 53 | 208 KB |
| 5 | III | `VLSI/nv1` | semiconductor device | 2,449,194 | 75,468 | 32.5 | 122 | 15.5 MB |
| 6 | II | `HB/mbeacxc` | economic | 49,920 | 496 | 100.6 | 484 | 269 KB |
| 6 | III | `Mycielski/mycielskian13` | undirected graph | 1,227,742 | 6,143 | 199.9 | 3,071 | 1.5 MB |
| 7 | II | `JGD_BIBD/bibd_14_7` | combinatorial | 72,072 | 91 | 792.0 | 792 | 154 KB |
| 7 | II | `Meszaros/air02` | linear programming | 61,555 | 50 | 1,231.1 | 3,729 | 154 KB |
| 7 | III | `JGD_Groebner/c8_mat11` | combinatorial | 2,462,970 | 4,562 | 539.9 | 1,255 | 13.2 MB |
| 7 | III | `Meszaros/t0331-4l` | linear programming | 430,982 | 664 | 649.1 | 1,936 | 1.1 MB |
| 8 | II | `LPnetlib/lp_fit2d` | linear programming | 129,042 | 25 | 5,161.7 | 10,500 | 336 KB |
| 8 | III | `Mittelmann/rail4284` | linear programming | 11,284,032 | 4,284 | 2,634.0 | 56,182 | 28.8 MB |
| 8 | III | `Mittelmann/rail582` | linear programming | 402,290 | 582 | 691.2 | 8,920 | 1.0 MB |
| 9 | I | `LPnetlib/lp_standata` | linear programming | 3,230 | 359 | 9.0 | 745 | 13 KB |
| 9 | II | `Schenk_IBMNA/c-33` | optimization | 56,123 | 6,317 | 8.9 | 986 | 231 KB |
| 9 | III | `Schenk_IBMNA/c-67` | optimization | 531,935 | 57,975 | 9.2 | 2,346 | 2.4 MB |
| 10 | I | `VDOL/tumorAntiAngiogenesis_2` | optimal control | 2,699 | 305 | 8.8 | 301 | 20 KB |
| 10 | II | `Bates/Chem97Zt` | statistical / mathematical | 62,044 | 2,541 | 24.4 | 969 | 130 KB |
| 10 | II | `DIMACS10/vsp_c-30_data_data` | random unweighted graph | 124,368 | 11,023 | 11.3 | 2,109 | 147 KB |
| 10 | III | `PARSEC/Ga10As10H30` | quantum chemistry | 6,115,633 | 113,081 | 54.1 | 698 | 24.7 MB |
| 10 | III | `PowerSystem/power197k` | power network | 3,698,357 | 197,156 | 18.8 | 1,000 | 13.4 MB |
| 11 | II | `Shen/shermanACb` | 2D/3D | 145,149 | 18,510 | 7.8 | 10,405 | 774 KB |
| 11 | III | `Sandia/ASIC_320k` | circuit simulation | 2,635,364 | 321,821 | 8.2 | 203,800 | 11.3 MB |
| 11 | III | `QY/case39` | power network | 1,042,160 | 40,216 | 25.9 | 20,024 | 70.8 MB |
| 11 | III | `MAWI/mawi_201512012345` | undirected weighted graph | 38,040,320 | 18,571,154 | 2.0 | 16,399,896 | 54.1 MB |
| 12 | II | `LPnetlib/lp_d6cube` | linear programming | 37,704 | 415 | 90.9 | 6,184 | 113 KB |
| 12 | III | `DIMACS10/kron_g500-logn16` | undirected multigraph | 4,912,469 | 65,536 | 75.0 | 17,998 | 8.2 MB |
| 12 | III | `TSOPF/TSOPF_FS_b300` | power network | 4,400,122 | 29,214 | 150.6 | 13,942 | 16.4 MB |
| 12 | III | `Gupta/gupta1` | optimization | 2,164,210 | 31,802 | 68.1 | 8,413 | 2.9 MB |
| 12 | III | `Kamvar/Stanford` | directed graph | 2,312,497 | 281,903 | 8.2 | 38,606 | 9.7 MB |
| 12 | III | `LPnetlib/lp_osa_14` | linear programming | 317,097 | 2,337 | 135.7 | 38,336 | 1.2 MB |

**Why 43 matrices.** The number follows from the rule: one matrix for each of the 31 combinations, and 12 more in the
eight combinations in which one matrix represents less than half of the problems. [Table B2](#table-b2) gives the result
for other limits; the list below it gives the reasons for the limits and their effect.

<a id="table-b2"></a>**Table B2. The selection with other limits.** One row per setting, for which the whole rule was
run again; the first row is the proposed setting. The columns give the limit of the distance d, the minimum share of the
problems of every combination that the inputs must represent, the number of selected matrices, the share of the 2,467
problems that they represent at this limit of d, and the share of the layout kind that they represent least, with the
kind in parentheses. Every minimum in the table can be met with inputs of at most 2<sup>27</sup> elements.

| d at most | Minimum per combination | Matrices | Represented problems | Least represented kind |
|---:|---:|---:|---:|---:|
| 1 | 50 % | 43 | 86.7 % | 60.7 % (7) |
| 1 | 30 % | 36 | 83.6 % | 32.1 % (7) |
| 1 | 40 % | 40 | 84.2 % | 57.4 % (11) |
| 1 | 60 % | 50 | 88.6 % | 60.7 % (7) |
| 1 | 70 % | 64 | 90.8 % | 73.9 % (8) |
| 1 | 80 % | 80 | 96.6 % | 82.4 % (12) |
| 0.5 | 50 % | 84 | 70.8 % | 52.2 % (8) |
| 0.75 | 50 % | 55 | 80.2 % | 55.9 % (12) |
| 1.25 | 50 % | 38 | 93.0 % | 65.2 % (8) |
| 1.5 | 50 % | 35 | 96.0 % | 64.7 % (12) |

- **At least 256 elements in the population.** Smaller matrices are more than a factor of four below the smallest
  benchmark point (2<sup>10</sup> elements), and the time of a call for them is mostly its fixed cost. With the 107
  smaller distinct problems included the 43 inputs represent 87.1 % of 2,574 problems.
- **At most 2<sup>27</sup> elements in an input.** This limits the archives and the device memory (512 MiB of `float`
  values). It does not change the result: without the limit the rule selects the same 43 matrices. 35 problems of the
  population are larger.
- **The factor 1/2 of the size ratio.** With it a factor of four in N counts as much as d = 1; the same factor of four
  is the condition on N in [Appendix H.7](#h7-selection-of-the-core-benchmark-points). With the factors 0, 1/4, 1 and 2
  the rule selects 42 to 44 matrices, 23 to 38 of them the same, which represent 86.2 % to 87.4 % of the problems.
- **At least half of every combination.** The inputs then represent the majority of every combination. Higher minima
  need many more inputs: 64 for 70 % and 80 for 80 %. A minimum of 90 % cannot be met: in tier III the matrices with at
  most 2<sup>27</sup> elements represent only 87.1 % of the problems of kind 12.
- **Random sets as a baseline.** 1,000 sets of 43 matrices were drawn uniformly, without replacement within a set, from
  the 2,432 problems of the population with at most 2<sup>27</sup> elements (NumPy `default_rng`, seed 0). For the
  population as a whole they are as good as the selected set: they represent 86.3 % on average (standard deviation 2.2
  percentage points, range 74.3 % to 90.8 %), and 496 of them represent at least as many problems, because the frequent
  kinds 3 and 5 decide this number. The rule pays off in the rare kinds. Of the 319 problems of the kinds 6 to 12 the 43
  inputs represent 72.4 %, the random sets 35.8 % on average and 50.8 % at most. Of the kind that they represent least,
  the random sets represent 1.9 % on average and 23.5 % at most, the 43 inputs 60.7 %.

## Appendix C. Proposed configuration files

Proposed configuration files for the two benchmarks, in the syntax of the examples of [Section
5.1](#51-benchmark-architecture): the offsets part of the core benchmark from [Section
5.3.5](#535-offset-based-segments), its fixed-length part from [Section
5.3.6](#536-fixed-length-segments-parameters-and-core-benchmark-selection), seven extended presets of the offsets
benchmark ([Section 5.3.8](#538-extended-and-real-data-coverage)) and three extended application anchors of the
fixed-length benchmark.

`segment_regions_core.txt` (offsets benchmark, 41 points):

```text
# Proposed core benchmark, offsets overload (41 points); illustrative syntax, not parser-tested.
# No line sets seed=: every point uses the default layout seed and the default value seed; the report records both.
# The layout kinds of Table 17; tier I at n=2^10 and 2^12, tier II at 2^14 and 2^16, tier III at 2^20 and 2^24.
# Kind 1: all in T
fixed_4: n=2^24 len=4
mostly_empty: n=2^20 hist=0:13,1:2,2:1
# Kind 2: segments in T, elements in T and S
short_mix: n=2^10,2^14,2^16,2^20 hist=2:12,4:18,16:2
short_tail: n=2^12,2^16,2^20 hist=2:960,16:48,64:14,128:1,384:1
# Kind 3: segments and elements in T and S
extreme_tail: n=2^24 hist=2:22844,8:9923,6000:1
# Kind 4: segments in T and S, elements in S
broad_8: n=2^10,2^14,2^16,2^20,2^24 uniform=1:15
broad_16: n=2^10,2^16,2^20 uniform=1:31
empty_pair: n=2^16,2^24 hist=0:3,64:10,128:3 order=shuffle,cluster_zero
# Kind 5: all in S
broad_32: n=2^16,2^20,2^24 uniform=1:63
fixed_64: n=2^24 len=64
narrow: n=2^24 uniform=48:80
broad: n=2^24 uniform=1:127
# Kind 6: segments and elements in S and W
mix_128: n=2^16,2^20 hist=32:4,64:4,128:5,256:1,384:2
# Kind 7: elements in W
broad_512: n=2^16,2^20 uniform=1:1023
# Kind 8: elements in D, or in W and D
broad_8192: n=2^20 uniform=1:16383
# Kind 9: T and S with a tail into W
tail_8: n=2^16,2^20 hist=2:216,4:176,8:72,24:44,192:3,752:1
# Kind 10: S with a tail into W
tail_16: n=2^16,2^20 hist=2:104,6:328,32:58,96:14,256:5,512:3
# Kind 11: a few giant segments in D
giants_8: n=2^16,2^20 hist=4:5820,8:2136,48:221,96:13,1024:1,12288:1
giant: n=2^24 avg=64 dominant_share=0.9
# Kind 12: a tail through W up to D
tail_64: n=2^20 hist=2:246,4:373,32:314,256:73,1024:12,2048:5,12288:1
```

`segment_regions_extended.txt` (offsets benchmark, extended presets, 14 points):

```text
# Proposed extended presets; not in the core benchmark; illustrative syntax, not parser-tested.
# Regular lengths and a one-length tail (Section 5.3.8).
fixed_2: n=2^16,2^24 len=2
fixed_4096: n=2^16,2^24 len=4096
narrow_1024: n=2^17,2^24 uniform=768:1280
narrow_8192: n=2^17,2^24 uniform=6144:10240
heavy_tail: n=2^16,2^24 hist=4:48,32:8,128:7,2752:1
# Mean 8: compare each with broad_8 at the same n and M (Section 5.3.8).
shifted: n=2^16,2^24 hist=2:9,15:2,16:5
multi_scale: n=2^16,2^24 hist=2:6656,16:1408,160:112,384:15,6016:1
```

[Table C1](#table-c1) checks shifted and multi_scale against broad_8: one block of shifted has 16 segments and 128
elements, one block of multi_scale 8,192 segments and 65,536 elements, and both repeat exactly at both sizes. The row of
broad_8 is the exact uniform distribution on [1,15]; a report gives the realized shares of every measured layout.

<a id="table-c1"></a>**Table C1. Presets of mean 8.** One row per preset: its number of segments M at N = 2<sup>16</sup>
and at N = 2<sup>24</sup>, the shares of its elements in the length classes, in percent, and its layout kind ([Table
7](#table-7)).

| Preset | M at N = 2<sup>16</sup> | M at N = 2<sup>24</sup> | T | S | W | D | Kind |
|---|---:|---:|---:|---:|---:|---:|---:|
| broad_8 | 8,192 | 2,097,152 | 8.33 | 91.67 | 0.00 | 0.00 | 4 |
| shifted | 8,192 | 2,097,152 | 14.06 | 85.94 | 0.00 | 0.00 | 3 |
| multi_scale | 8,192 | 2,097,152 | 20.31 | 61.72 | 8.79 | 9.18 | 3 |

`segment_regions_fixed_core.txt` (fixed-length benchmark, 27 points):

```text
# Proposed core benchmark, fixed-length overload (27 points); illustrative syntax, not parser-tested.
# No line sets a seed: every point uses the default value seed; the report records it.
# Class T
fixed_1: len=1 m=64,16777216
fixed_2: len=2 m=64,1000000
fixed_4: len=4 m=8192,4194304
# Class S
fixed_7: len=7 m=64,1048576
fixed_32: len=32 m=64,524288
fixed_39: len=39 m=64,49152
fixed_150: len=150 m=64,65536
# Class W
fixed_512: len=512 m=64,8192
fixed_1024: len=1024 m=4,64,16384
fixed_4096: len=4096 m=64,2048
# Class D
fixed_32000: len=32000 m=1,64
fixed_128256: len=128256 m=1,64
fixed_4194304: len=4194304 m=1,4
```

`segment_regions_fixed_extended.txt` (fixed-length benchmark, extended application anchors):

```text
# Proposed additional application anchors; not in the core benchmark.
# JIDT: #2902, S20/S21.
jidt: len=500,1000,2000,4000 m=151
# Dynamic embeddings: #2902, S31/S32.
embedding: len=13108 m=10
# E3SM: S14.
e3sm: len=72 m=21600
```

## Appendix D. Review of existing benchmarks of segmented reduction

This appendix is a separate file: [benchmarking_existing_benchmarks.md](benchmarking_existing_benchmarks.md).

## Appendix E. Real uses and their data

This appendix is a separate file: [benchmarking_real_uses.md](benchmarking_real_uses.md).

## Appendix F. Measurement methodology in detail

This appendix is a separate file: [benchmarking_methodology.md](benchmarking_methodology.md).

## Appendix G. The ordering experiment

This is a preliminary prototype observation. A prototype of the offsets implementation ([S49][s49]) was run on the 16
inputs of [Appendix A](#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs) besides synthetic layouts.
On one of them, `cop20k_A`, it was about an order of magnitude slower on a GPU than on the other inputs of the same
size; the CPU device was not affected, nor was the earlier implementation of the algorithm. The synthetic layouts of the
time, like those of the ModernGPU and CUB benchmarks ([Appendix
D](benchmarking_existing_benchmarks.md#appendix-d-review-of-existing-benchmarks-of-segmented-reduction)), draw the
lengths independently and did not show the effect.

**Method.** The times were medians of repeated calls in the oneDPL benchmark harness ([Section
5.4](#54-measurement-methodology), [F.1](benchmarking_methodology.md#f1-measurement-protocol)), on the real files of
[Appendix B](#appendix-b-real-data-files) and on synthetic layouts of 100,000 non-empty segments of lengths 1 to 40,
drawn independently, with an additional contiguous run of R empty segments inserted after the first 20,000 non-empty
segments, so that the total number of segments was 100,000 + R, on a GPU and on the CPU device. The prototype was the
implementation of PR #2875 at that time ([S49][s49]); the change that removed the effect is part of the same pull
request.

**Variants.** To separate the distribution of the lengths from their placement, the input was run in four variants with
the same elements: the original order of the rows; the same row lengths shuffled; the same row lengths sorted; and the
rows without the empty ones. Shuffled, or without its empty rows, the input ran at the speed of the other inputs;
sorted, it was slow again. The cause was therefore not the distribution of the lengths but their placement.

**Cause.** `cop20k_A` has all of its 21,349 empty rows (17.6 %) in one contiguous run ([Table A1](#table-a1), "Longest
empty run"). `web-Google` and `soc-LiveJournal1` have more empty rows, but in short runs (at most 9 and 84), and were
fast. A synthetic check with one run of R empty segments among short ones, R from 0 to 2<sup>20</sup> (1,048,576),
reproduced the effect: the time grew in proportion to R. The implementation was then changed to skip a long run of empty
segments: it searches the end of the run near its start and writes the initial values of the run with wide stores. After
the change the time no longer depended on the length of the run in the studied range, R up to 2<sup>20</sup>.

**Lessons.** Generators that draw the lengths independently practically never produce such a run, so the benchmarks need
controls of the placement (the matched ordering pair and the clustered zeros of [Section 5.2](#52-offsets-generator))
and the real inputs as a check of the coverage ([Section 6.3.1](#631-validation-of-the-core-benchmark-coverage)). This
is also why studies of sparse matrix-vector multiplication use real matrices besides synthetic inputs: the Williams and
Bell-Garland set is used by ModernGPU, CSR5 and Merrill and Garland ([Appendix
D](benchmarking_existing_benchmarks.md#appendix-d-review-of-existing-benchmarks-of-segmented-reduction)). Once a pattern
like this is found, it can be turned into a cheap synthetic layout, here a long run of empty segments; the real data
mainly serves to discover such cases.

## Appendix H. The SuiteSparse Matrix Collection by length class and size tier

This appendix places all 2,904 matrices of the SuiteSparse Matrix Collection ([S4][s4]) on the map of the length classes
and size tiers of [Section 4.4](#44-length-classes-and-size-tiers) and groups them into the 12 layout kinds of [Table
7](#table-7). [Appendix H.7](#h7-selection-of-the-core-benchmark-points) shows how the points of the offsets benchmark
follow from them.

### H.1 Method

- **Data.** All 2,904 matrices of the index of the collection (of 31 October 2023, [S4][s4]) were downloaded in the
  Matrix Market format and read as a stream; the files were not kept.
- **Segments.** As in [Appendix B](#appendix-b-real-data-files), a row is a segment, an entry stored in one triangle of
  a symmetric matrix counts in both rows, and the explicit zeros stored in the files count as elements. The number of
  the elements of every matrix equals the number of the entries of its pattern in the index, and the 15 real inputs of
  [Appendix A](#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs) are among the matrices, with the
  same distributions of the row lengths.
- **Class and tier.** Every matrix has the length class of its element-weighted median row length and the size tier of
  its number of elements ([Table 5](#table-5)); it is mixed if at least two classes hold 10 % of its elements or more
  each.
- **Weights.** A count of matrices counts every matrix once. The shares of all segments and of all elements are taken
  over the segments and the elements of all matrices together, so the largest matrices dominate them.
- **Medians of a tier and of a cell.** The median N of a tier ([Section 5.3.5](#535-offset-based-segments)) and the
  median length of a cell ([Section 5.3.3](#533-numerical-calibration)) are medians over their matrices: of the numbers
  of elements N and of the element-weighted median row lengths. Every matrix gives one observation to each median; for
  an even number of observations the two middle values are averaged.
- **Distinct problems.** The index marks 330 matrices as subsequent problems of a sequence or as duplicates; the counts
  of distinct problems leave them out.
- **Layout kinds.** A length class holds the segments, or the elements, of a matrix if at least 10 % of them are in it.
  The two sets of classes of a matrix form one of 35 combinations, and the rule of [Table 7](#table-7) groups them into
  12 kinds ([Appendix H.6](#h6-layout-kinds)).
- **Range of a kind.** The thin lines and the band of [Figure 2](#figure-2) are the 10th and the 90th percentile of the
  share in every length range over the matrices of the kind.
- **Distance of two layouts.** Let x = log2(L + 1). The distance d approximates the average of two one-dimensional
  Wasserstein-1 distances on this axis: between the distributions in which every segment has the same weight, and
  between those in which the weight of a segment is its length. `d = (sum |S1(x) - S2(x)| + sum |E1(x) - E2(x)|) / 16`
  over x = 0, 1/8, 2/8, ..., 32, where S(x) and E(x) are the shares of the segments and of the elements, as fractions
  from 0 to 1, in segments with log2(L + 1) at most x. The factor 1/16 combines the grid spacing 1/8 with the equal
  weight 1/2 of the two distances. A value of d = 1 is an average displacement of one octave on this axis; the two
  distributions can contribute to it unequally. One octave is a doubling of L + 1: about a factor of two between long
  segments, but a factor of three between the lengths 1 and 3.
- **Represented matrices.** A benchmark point represents a matrix if both belong to the same size tier and the distance
  d between their layouts is at most 1. The same definition holds for the reference inputs of [Appendix
  B.4](#b4-reference-inputs-by-layout-kind). The further condition that N is within a factor of four is stated wherever
  it is used.
- **Typical matrix of a layout kind.** The matrix that [Figure 2](#figure-2) shows is the distinct problem of the kind
  with the smallest mean distance d to the other distinct problems of the kind.
- **Kinds of problems.** The kinds of the index are grouped into families: every kind of graph is one family, and the
  words "subsequent", "duplicate" and "sequence" of a kind are ignored.

### H.2 The map by size range

<a id="table-h1"></a>**Table H1. Matrices by size range and length class.** One row per range of the number of elements
of [Table 5](#table-5), with its tier: the number of matrices in each length class, of all its matrices and of its
distinct problems. An empty cell is zero.

| Tier | Elements of the matrix | T | S | W | D | All | Distinct problems |
|---|---|---:|---:|---:|---:|---:|---:|
| I | <= 256 | 69 | 38 |  |  | 107 | 107 |
| I | 257-1K | 49 | 68 |  |  | 117 | 117 |
| I | 1K-4K | 132 | 188 |  |  | 320 | 251 |
| II | 4K-16K | 66 | 409 | 1 |  | 476 | 329 |
| II | 16K-64K | 56 | 404 | 8 | 1 | 469 | 448 |
| II | 64K-256K | 41 | 368 | 11 | 1 | 421 | 396 |
| III | 256K-1M | 20 | 359 | 16 | 3 | 398 | 363 |
| III | 1M-4M | 16 | 232 | 19 | 4 | 271 | 253 |
| III | 4M-16M | 12 | 113 | 25 | 4 | 154 | 147 |
| III | 16M-64M | 19 | 81 | 8 | 2 | 110 | 102 |
| III | 64M-256M | 5 | 25 | 4 |  | 34 | 34 |
| III | 256M-1G | 3 | 11 | 1 | 1 | 16 | 16 |
| III | 1G-4G |  | 5 | 3 | 1 | 9 | 9 |
| III | 4G-16G |  | 2 |  |  | 2 | 2 |

Observations:

- **Four groups.** The groups of [Section 4.4](#44-length-classes-and-size-tiers) hold 544, 1,344, 903 and 113 matrices
  ([Figure 5](#figure-5)).
- **Small inputs are many.** 544 matrices (18.7 %) have at most 4K elements, all in the classes T and S, and 1,366
  (47.0 %) have 4K to 256K.
- **Long classes need large inputs.** The classes W and D occur from about 4K elements on and are most frequent in tier
  III (76 and 15 matrices).
- **Mixed layouts.** 877 of the 2,303 matrices of class S and 230 of the 488 of class T are mixed, mostly with T and S
  together; in the classes W and D most matrices are mixed (68 of 96 and 11 of 17).

### H.3 Shares of the segments and of the elements

<a id="table-h2"></a>**Table H2. Shares of the segments and of the elements by length range, in percent.** One row per
range of [Table 5](#table-5): the mean over the matrices of their segment and element shares (every matrix counts once),
the shares of all segments and of all elements of the collection together, and the number of matrices that hold at least
10 % of their elements in the range.

| Range | Segments, mean over the matrices | Elements, mean over the matrices | All segments | All elements | Matrices with at least 10 % of their elements |
|---|---:|---:|---:|---:|---:|
| 0-4 | 34.2 | 21.6 | 65.9 | 6.2 | 1,235 |
| 5-128 | 62.8 | 70.0 | 32.1 | 45.7 | 2,558 |
| 129-256 | 1.3 | 2.6 | 1.2 | 11.7 | 220 |
| 257-1K | 1.1 | 2.9 | 0.7 | 14.7 | 206 |
| 1K-4K | 0.4 | 1.5 | 0.1 | 8.1 | 176 |
| 4K-64K | 0.3 | 1.1 | 0.0 | 8.7 | 88 |
| >64K | 0.0 | 0.2 | 0.0 | 4.9 | 31 |

Observations:

- **Every matrix once.** On average a matrix holds 21.6 % of its elements in the range 0-4 and 70.0 % in 5-128; the
  lengths above 256 hold 5.8 %.
- **All elements together.** 65.9 % of all 3,045,420,810 segments of the collection have at most 4 elements, but the
  segments longer than 256 hold 36.4 % of all 59,133,997,537 elements, more than half of them in three very large graphs
  (`AGATHA_2015` 25.4 %, `GAP-kron` 14.8 %, `MOLIERE_2016` 13.9 % of the elements in these segments).

### H.4 Families of problems and classes of the distributions

<a id="table-h3"></a>**Table H3. Length classes by family of problems.** One row per family, in the order of the number
of matrices: the number of its matrices in each length class, of all its matrices and of its mixed ones. An empty cell
is zero.

| Family | T | S | W | D | All | Mixed |
|---|---:|---:|---:|---:|---:|---:|
| graph | 108 | 424 | 22 | 4 | 558 | 244 |
| linear programming | 57 | 254 | 23 | 8 | 342 | 226 |
| structural | 29 | 271 | 2 |  | 302 | 29 |
| combinatorial | 101 | 183 | 10 | 5 | 299 | 25 |
| circuit simulation | 64 | 199 |  |  | 263 | 257 |
| optimization | 9 | 216 | 4 |  | 229 | 103 |
| CFD | 9 | 176 |  |  | 185 | 32 |
| 2D/3D | 27 | 100 | 9 |  | 136 | 36 |
| model reduction | 19 | 63 |  |  | 82 | 22 |
| economic | 4 | 62 | 5 |  | 71 | 53 |
| power network | 21 | 39 | 10 |  | 70 | 51 |
| chemical process | 18 | 47 | 5 |  | 70 | 42 |
| quantum chemistry |  | 56 | 5 |  | 61 | 12 |
| electromagnetics |  | 52 | 1 |  | 53 | 12 |
| semiconductor |  | 49 |  |  | 49 | 6 |
| other | 9 | 27 |  |  | 36 | 13 |
| thermal | 1 | 30 |  |  | 31 | 1 |
| materials | 5 | 23 |  |  | 28 | 6 |
| least squares | 6 | 20 |  |  | 26 | 12 |
| acoustics | 1 | 12 |  |  | 13 | 4 |

<a id="table-h4"></a>**Table H4. Classes of the distributions and length classes.** One row per class of [Table
3](#table-3), with its criteria applied to the row lengths of every matrix in the same order: the number of matrices in
it in each length class and of all of them. An empty cell is zero.

| Class of the distribution | T | S | W | D | All |
|---|---:|---:|---:|---:|---:|
| Fixed or nearly fixed length | 126 | 124 | 5 | 5 | 260 |
| Narrow | 96 | 601 | 6 |  | 703 |
| Moderate spread | 212 | 1,002 | 46 | 3 | 1,263 |
| Heavy tail | 33 | 490 | 32 | 8 | 563 |
| Extreme tail | 13 | 65 | 4 | 1 | 83 |
| Mostly empty | 5 | 20 | 3 |  | 28 |
| Dominant segment | 3 | 1 |  |  | 4 |

Observations:

- **The long classes in a few families.** Most matrices of the classes W and D are in the families linear programming
  (31), graph (26) and combinatorial (15) ([Table H3](#table-h3)).
- **Layout kinds in families.** Kind 9 ([Table 7](#table-7)) is mostly circuit simulation (74 of 129 matrices); kind 12
  has 15 graphs and 7 optimization problems among its 36 matrices.
- **Shape and scale capture different properties.** Every class of the distributions occurs in length class S, and most
  of them in all four length classes ([Table H4](#table-h4)), so the length class alone does not determine the shape of
  a distribution. The two are not independent: the share of class S is 47.7 % for the fixed or nearly fixed lengths (124
  of 260), 85.5 % for the narrow ones (601 of 703), 79.3 % for the moderate spread (1,002 of 1,263) and 87.0 % for the
  heavy tails (490 of 563). The benchmark points therefore represent both: the shape is a second axis, next to the
  length class and the size tier.

### H.5 Empty segments, columns and powers of two

- **Empty segments.** 294 matrices have empty rows, 129 of them at least 10 % and 28 at least 50 %; the matrices with at
  least 10 % of empty rows are in all four classes (T 30, S 87, W 11, D 1).
- **Columns.** Of the 1,698 matrices stored without symmetry, 435 have another length class for their columns than for
  their rows; the columns are the segments of the transposed matrix, so one matrix can give two layouts.
- **Powers of two.** [Table H5](#table-h5) refines the ranges of [Table H2](#table-h2) by powers of two.

<a id="table-h5"></a>**Table H5. Shares of the segments and of the elements by power-of-two length, in percent.** One
row per range; every range includes its upper edge, the lengths 0 to 4 form one range, and K is 1,024, M 1,024 K. The
columns are those of [Table H2](#table-h2).

| Length | Segments, mean over the matrices | Elements, mean over the matrices | All segments | All elements | Matrices with at least 10 % of their elements |
|---|---:|---:|---:|---:|---:|
| 0-4 | 34.2 | 21.6 | 65.9 | 6.2 | 1,235 |
| 5-8 | 23.6 | 22.6 | 7.0 | 2.2 | 1,380 |
| 9-16 | 15.0 | 16.9 | 5.0 | 3.1 | 1,158 |
| 17-32 | 10.7 | 12.4 | 10.4 | 13.4 | 908 |
| 33-64 | 9.6 | 12.3 | 7.4 | 16.3 | 761 |
| 65-128 | 3.8 | 5.8 | 2.4 | 10.7 | 420 |
| 129-256 | 1.3 | 2.6 | 1.2 | 11.7 | 220 |
| 257-512 | 0.7 | 1.7 | 0.6 | 9.2 | 127 |
| 513-1K | 0.4 | 1.2 | 0.1 | 5.6 | 84 |
| 1K-2K | 0.2 | 1.0 | 0.1 | 3.9 | 130 |
| 2K-4K | 0.1 | 0.5 | 0.0 | 4.2 | 46 |
| 4K-8K | 0.1 | 0.5 | 0.0 | 3.5 | 46 |
| 8K-16K | 0.1 | 0.3 | 0.0 | 1.9 | 25 |
| 16K-32K | 0.0 | 0.2 | 0.0 | 2.2 | 18 |
| 32K-64K | 0.1 | 0.2 | 0.0 | 1.1 | 14 |
| 64K-128K | 0.0 | 0.1 | 0.0 | 1.1 | 13 |
| 128K-256K | 0.0 | 0.0 | 0.0 | 0.7 | 3 |
| 256K-512K | 0.0 | 0.0 | 0.0 | 0.6 | 4 |
| 512K-1M | 0.0 | 0.0 | 0.0 | 0.9 | 1 |
| 1M-2M | 0.0 | 0.0 | 0.0 | 0.6 | 1 |
| 2M-4M | 0.0 | 0.0 | 0.0 | 0.2 | 0 |
| 4M-8M | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| 8M-16M | 0.0 | 0.0 | 0.0 | 0.0 | 1 |
| 16M-32M | 0.0 | 0.0 | 0.0 | 0.1 | 1 |
| 32M-64M | 0.0 | 0.0 | 0.0 | 0.1 | 1 |
| 64M-128M | 0.0 | 0.0 | 0.0 | 0.2 | 1 |
| 128M-256M | 0.0 | 0.0 | 0.0 | 0.4 | 1 |

### H.6 Layout kinds

[Table H6](#table-h6) gives the typical matrix of every layout kind, which [Figure 2](#figure-2) shows, and the
combinations of length classes that the rule of [Table 7](#table-7) groups into the kind.

<a id="table-h6"></a>**Table H6. Typical matrices and combinations of the layout kinds.** One row per kind: its typical
matrix ([Appendix H.1](#h1-method)) with its numbers of elements N and of segments M and its longest segment, and the
combinations with their numbers of matrices. A combination names the classes with at least 10 % of the segments, and
after the slash those with at least 10 % of the elements.

| Kind | Typical matrix | N | M | Longest | Combinations |
|---:|---|---:|---:|---:|---|
| 1 | `AG-Monien/airfoil1_dual` | 23,626 | 8,034 | 3 | T / T: 258 |
| 2 | `LPnetlib/lpi_box1` | 651 | 231 | 34 | T / T, S: 75 |
| 3 | `DIMACS10/wy2010` | 427,586 | 86,204 | 136 | T, S / T, S: 745 |
| 4 | `LPnetlib/lp_80bau3b` | 23,264 | 2,262 | 113 | T, S / S: 305 |
| 5 | `DIMACS10/rgg_n_2_24_s0` | 265,114,400 | 16,777,216 | 40 | S / S: 1,121 |
| 6 | `HB/psmigr_1` | 543,162 | 3,140 | 2,294 | S, W / S, W: 21; T, S, W / S, W: 8 |
| 7 | `LPnetlib/lp_fit1d` | 13,427 | 24 | 1,027 | S, W / W: 13; W / W: 8; T, W / W: 6; T, S, W / W: 1 |
| 8 | `Mittelmann/rail4284` | 11,284,032 | 4,284 | 56,182 | S, W / W, D: 7; D / D: 5; W, D / W, D: 4; S, W, D / W, D: 4; T, S, W / W, D: 1; W, D / D: 1; T, S, W, D / W, D: 1 |
| 9 | `Schenk_IBMNA/c-67` | 531,935 | 57,975 | 2,346 | T, S / T, S, W: 112; T / T, S, W: 11; T / T, W: 6 |
| 10 | `Bates/Chem97Zt` | 62,044 | 2,541 | 969 | T, S / S, W: 53; S / S, W: 49; T / S, W: 1 |
| 11 | `Sandia/ASIC_100k` | 954,163 | 99,340 | 99,029 | T, S / T, S, D: 15; S / S, D: 14; T, S / S, D: 14; T / T, D: 8; T / S, D: 1 |
| 12 | `DIMACS10/kron_g500-logn18` | 21,165,908 | 262,144 | 49,163 | T, S / S, W, D: 14; S / S, W, D: 9; T, S / T, S, W, D: 5; T, S, W / S, W, D: 5; T / S, W, D: 2; S, W / S, W, D: 1 |

### H.7 Selection of the core benchmark points

This section describes how the points of the offsets benchmark ([Table 17](#table-17)) follow from the collection.
[Table H7](#table-h7) gives the number of matrices that every preset represents.

- **Population.** The 2,467 distinct problems with at least 256 elements: 368 in tier I, 1,173 in tier II and 926 in
  tier III.
- **Represented matrices.** A benchmark point represents a matrix if both belong to the same size tier and the distance
  d between their layouts is at most 1 ([Appendix H.1](#h1-method)). The further condition on N is stated where it is
  used.
- **Distributions of the presets.** The selection of the points with its integer program ([Table H8](#table-h8)), the
  coverage ([Table 21](#table-21), [Table 22](#table-22), [Table H7](#table-h7)) and its sensitivity to the limit of d
  ([Table H9](#table-h9)) use the analytical distributions of the presets ([Table 16](#table-16)). The real matrices,
  among them the reference inputs, enter with their actual row lengths. A generated layout with a fixed length, a
  histogram or a dominant segment has exactly the analytical distribution. The lengths of a uniform preset are drawn at
  random and then corrected to the sum N ([Section 5.2.3](#523-generator-contract)), so its generated distribution
  differs from the analytical one.
- **Choice of the presets.** Every layout kind has at least one preset. The candidates were fixed lengths, uniform
  distributions, layouts with a dominant segment and histograms of a few lengths. Two properties decided between them:
  how many matrices a preset represents that the other presets leave out, and whether it takes part in a matched
  comparison of [Table 15](#table-15).
- **Histograms by kind.** The histograms mix_128, tail_8, tail_16, giants_8 and tail_64 come from an integer program
  that fits a few lengths with integer weights to the median profile of a layout kind ([Table H8](#table-h8)). The
  median profile consists of the medians of the shares S(x) and E(x) of [Appendix H.1](#h1-method), taken separately for
  every x over the distinct problems of the kind in the tiers II and III: 29, 52, 99, 47 and 34 problems for the kinds
  6, 9, 10, 11 and 12.
- **Result.** The 41 points represent 2,231 of the 2,467 problems (90.4 %). If N must also be within a factor of four,
  they represent 2,093 (84.8 %). The 31 points with N up to 2<sup>20</sup> alone represent 2,196 problems (89.0 %); the
  ten points at N = 2<sup>24</sup> serve the comparisons.
- **Comparison with the best selection.** A second integer program ([Table H8](#table-h8)) gives the largest number of
  problems that any 41 points from 79 candidate presets at eight sizes can represent with N within a factor of four:
  2,207 of the 2,467 (89.5 %), proved optimal by the solver. The proposed points represent 114 fewer. They were not
  chosen by this count alone: every layout kind has a preset, most presets of a tier run at one size, where they can be
  compared at the same N, and the ordering pair runs at two sizes. A preset for every kind costs one problem (the
  maximum is then 2,206). With the 20 presets and the six sizes of the core benchmark the best assignment represents
  2,191 problems, so 98 of the 114 depend on which preset runs at which size.
- **Check with generated layouts.** The count was repeated with the layouts that the prototype of the generator
  (version 2) gives for the layout seeds 1 to 100, with the same seed for all points of a set. The 41 points then
  represent 2,226 to 2,231 problems (90.2 % to 90.4 %), and 2,088 to 2,093 (84.6 % to 84.8 %) if N must also be within a
  factor of four. The best selection was not optimized again for the seeds: the selection that is optimal for the
  analytical distributions was held fixed and evaluated with each of the 100 seeds. With N within a factor of four it
  represents 2,202 to 2,208 problems. The ranges are over the seeds; nothing is averaged. The generated layouts farthest
  from their analytical distributions, with d of up to 0.19 octaves, are broad_16 at N = 2<sup>10</sup>, broad_512 at
  2<sup>16</sup> and broad_8192 at 2<sup>20</sup>, which have only 64 or 128 segments. Every point records the
  histograms of its segments and of its elements ([Section 5.5.1](#551-reproducibility-and-integration)), so these
  differences can be assessed for every run.

<a id="table-h7"></a>**Table H7. Matrices represented by every preset.** One row per preset, by layout kind: the number
of distinct problems with at least 256 elements that its points represent in every size tier and in all. An empty cell
means that the preset has no point in the tier. The last row counts every matrix once; the rows above add up to more,
because one matrix can be close to several presets. giant is a stress point and represents no matrix.

| Preset | Kind | Tier I | Tier II | Tier III | All |
|---|---:|---:|---:|---:|---:|
| fixed_4 | 1 |  |  | 248 | 248 |
| mostly_empty | 1 |  |  | 12 | 12 |
| short_mix | 2 | 267 | 506 | 259 | 1,032 |
| short_tail | 2 | 20 | 67 | 28 | 115 |
| extreme_tail | 3 |  |  | 197 | 197 |
| broad_8 | 4 | 230 | 666 | 308 | 1,204 |
| broad_16 | 4 | 75 | 374 | 187 | 636 |
| empty_pair | 4 |  | 29 | 90 | 119 |
| broad_32 | 5 |  | 196 | 226 | 422 |
| fixed_64 | 5 |  |  | 180 | 180 |
| narrow | 5 |  |  | 194 | 194 |
| broad | 5 |  |  | 173 | 173 |
| mix_128 | 6 |  | 22 | 58 | 80 |
| broad_512 | 7 |  | 6 | 18 | 24 |
| broad_8192 | 8 |  |  | 2 | 2 |
| tail_8 | 9 |  | 101 | 71 | 172 |
| tail_16 | 10 |  | 49 | 38 | 87 |
| giants_8 | 11 |  | 18 | 20 | 38 |
| giant | 11 |  |  | 0 | 0 |
| tail_64 | 12 |  |  | 7 | 7 |
| All presets |  | 338 | 1,100 | 793 | 2,231 |

**The two integer programs.** [Table H8](#table-h8) describes both programs, and the listing below it their inputs. The
data are the row lengths of the matrices ([Appendix H.1](#h1-method)).

<a id="table-h8"></a>**Table H8. The two integer programs.** One row per property. The histogram program ran five times;
its values are in the order mix_128, tail_8, tail_16, giants_8, tail_64. "The proposal" is the preset of [Table
16](#table-16), or the 41 points of [Table 17](#table-17).

| Property | Histogram of a layout kind | Selection of the points |
|---|---|---|
| Decisions | The integer weight of every allowed length | Which presets run at which sizes |
| Allowed values | The lengths 1, 2, 3, 4, 6, 8, 12, ..., 32,768 (2<sup>k</sup> and 1.5 * 2<sup>k</sup>), up to a quarter of the elements of one block | 79 candidate presets at N = 2<sup>10</sup>, 2<sup>12</sup>, ..., 2<sup>24</sup> |
| Objective | The least sum over x = 0, 1/8, ..., 17 of the absolute differences of S(x) and of E(x) between the histogram and the median profile, plus 0.001 for every length used | The most problems represented by at least one chosen point, with N within a factor of four |
| Totals | Exactly 16, 512, 512, 8,192 and 1,024 segments with 2,048, 4,096, 8,192, 65,536 and 65,536 elements in one block, so the mean is exact | At most 41 points; empty_pair counts as two |
| Further constraints | At most 5, 6, 6, 6 and 7 lengths; the shares that define the layout kind, with a margin (listing below) | fixed_4, extreme_tail, fixed_64, narrow, broad, empty_pair and giant are fixed at N = 2<sup>24</sup> for the comparisons of [Table 15](#table-15); a preset runs only at the sizes at which it can be generated (listing below); 474 combinations remain: the seven fixed ones and every other one that represents at least one problem |
| Solver | `scipy.optimize.milp` of SciPy 1.18.1 with HiGHS 1.12.0 | the same |
| Termination | The presets: at a relative gap of 1 % or after 22 seconds. Repeated for this table: at a relative gap of 0.01 % | At a relative gap of 0 |
| Status | Optimal in all five repeated runs | Optimal |
| Objective value and best bound | 6.736, 4.433, 10.197, 6.413 and 7.383; the bounds are equal within 0.01 % | 2,207; the bound is 2,207 |
| Value of the proposal | 6.736, 4.452, 10.224, 6.436 and 7.688 | 2,093 |

```text
# Candidate presets (79) in the syntax of Appendix C; m is the mean length.
fixed_L (16):    len=L, L = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768
narrow_m (17):   uniform=0.75m:1.25m, m = 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512,
                 1024, 2048, 4096, 8192, 16384
broad_m (19):    uniform=1:2m-1, m = 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192,
                 256, 512, 1024, 2048, 4096, 8192
dominant (16):   avg=m dominant_share=s, m = 4, 8, 16, 32, 64 with s = 0.1, 0.2, 0.5; m = 64 with s = 0.9 (giant)
histograms (11): mostly_empty, short_mix, short_tail, extreme_tail, empty_pair, mix_128, tail_8, tail_16, giants_8,
                 tail_64, heavy_tail
# Sizes at which a candidate runs, and its number of segments M.
fixed_L:            N is a multiple of L and at least 4 L; M = N / L
narrow_m, broad_m:  N is at least 4 times the longest segment; M = N / m, rounded to the nearest integer
histograms:         N is a multiple of the elements of one block, so the weights are exact; M = N / m
dominant:           every N; M = N / m
# Shares that a fitted histogram must have, in percent; T, S, W, D are the length classes.
mix_128  (kind 6):  segments in W >= 12; elements in S >= 12, W >= 12, T <= 8, D <= 5
tail_8   (kind 9):  elements in T >= 12, W >= 15, D <= 5
tail_16  (kind 10): segments in W <= 8; elements in S >= 12, W >= 15, T <= 8, D <= 5
giants_8 (kind 11): elements in S >= 12, D >= 15, W <= 8
tail_64  (kind 12): elements in S >= 12, W >= 15, D >= 15
```

- **Candidates that can be generated.** N is a power of two, so a fixed length of 3 * 2<sup>k</sup> elements has no
  integer number of segments, and only powers of two are candidates. For a uniform preset on [a,b] the generator
  requires a*M <= N <= b*M ([Section 5.2.3](#523-generator-contract)); this holds for all 259 combinations of a uniform
  preset and a size. Where N / m is not an integer, the realized mean N / M differs from m: by 6.7 % for narrow_192 at
  N = 2<sup>10</sup>, which has five segments, and by at most 3.1 % in the other combinations. For every uniform preset
  of the core benchmark N / m is an integer, so its mean is exactly m.
- **Rounding of tail_8.** The program returned `2:214,4:175,8:77,24:42,192:3,768:1`. The weights of the four shortest
  lengths were rounded to multiples of four, and the longest segment was set to 752, which keeps the 512 segments and
  the 4,096 elements. The other four histograms are used as returned.
- **Check of the histograms.** The mean and the layout kind in [Table 16](#table-16) are computed again from the weights
  of every preset. The presets are within 0.4 % of the proved least values of [Table H8](#table-h8), except tail_64 with
  4.1 %, whose first run was stopped by the time limit. Their distances d to the median profile of their kind are 0.42,
  0.28, 0.64, 0.40 and 0.48 octaves.

**Sensitivity to the limit of the distance.** [Table H9](#table-h9) repeats the count for other limits of d. The 2,467
problems, the size tiers and the sets of layouts stay the same, so the table shows the effect of the definition alone.

<a id="table-h9"></a>**Table H9. Represented problems by the limit of the distance d.** One row per limit: for each set
of layouts the share of the 2,467 problems that it represents, and in parentheses the share of the layout kind that it
represents least. The last column adds the condition that N is within a factor of four.

| d at most | 15 real inputs of [Appendix A](#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs) | 43 reference inputs of [Appendix B.4](#b4-reference-inputs-by-layout-kind) | 41 points | 41 points, N within a factor of four |
|---:|---:|---:|---:|---:|
| 0.5 | 16.4 % (0 %, kinds 7, 11 and 12) | 47.5 % (17.9 %, kind 7) | 37.7 % (0 %, kinds 8, 11 and 12) | 32.2 % |
| 0.75 | 25.1 % (0 %, kinds 7 and 12) | 74.2 % (39.3 %, kind 7) | 79.4 % (0 %, kind 8) | 73.2 % |
| 1 | 30.0 % (0 %, kinds 7 and 12) | 86.7 % (60.7 %, kind 7) | 90.4 % (13.0 %, kind 8) | 84.8 % |
| 1.25 | 32.5 % (0 %, kind 7) | 93.3 % (64.3 %, kind 7) | 94.5 % (26.1 %, kind 8) | 90.0 % |
| 1.5 | 33.2 % (0 %, kind 7) | 96.7 % (65.2 %, kind 8) | 97.4 % (47.1 %, kind 12) | 93.0 % |

- **The limit sets the level.** Between the limits 0.75 and 1.5 the share of the 41 points rises from 79.4 % to 97.4 %.
  The limit of one octave is a convention of this RFC, so a share has a meaning only together with its limit.
- **Generated layouts.** The table uses the analytical distributions of the presets. With the generated layouts of the
  seeds 1 to 100 the shares of the 41 points differ from it by at most 1.3 percentage points at the limits 0.5 and 0.75
  and by at most 0.3 from the limit 1 on.
- **The order of the sets changes at 0.5.** There the 43 inputs represent more problems than the points (1,173 against
  930). The kinds 1 and 3 account for 175 of the 243 problems: their segments have few elements, so one element more or
  less is a large step on the axis, and other real matrices match such lengths more closely than the presets. From 0.75
  on the points represent more problems, because of the most frequent kind 5 (263 problems more at 0.75).
- **Rare kinds.** At every limit the 43 inputs represent their least represented kind better than the points represent
  theirs.
- **The 15 real inputs.** All of them are in tier III, which holds 37.5 % of the problems, so no limit can bring them
  above this share.

What this means for the oneDPL benchmarks:

- **Small and medium inputs.** Most matrices have at most 256K elements, so the core benchmark needs points in the tiers
  I and II, not only large inputs.
- **Class S first, but every class.** Most matrices are in class S, often mixed with T, while the segments longer than
  256 hold a large share of the elements of the largest inputs; every populated cell of [Table 6](#table-6) needs a
  point.
- **Mixed layouts and shapes.** Mixed layouts and every class of the distributions occur within the cells, so the points
  of a cell vary the shape and the mixture of classes.
- **Layout kinds.** One cell holds up to nine layout kinds, and the 400 matrices of the kinds 6 to 12 hold 64.9 % of all
  elements, so the core points of the offsets benchmark are selected by kind and size tier ([Table 17](#table-17)), and
  the coverage is read by kind ([Table 22](#table-22)).
- **Counts are not frequencies of use.** The collection gathers matrices from many fields; it is not a sample of the
  calls of a library ([Section 4.2](#42-classes-of-the-distributions-and-layout-kinds)).

## References

The links below are the cited sources, not a claim that every upstream repository has been independently executed or
revalidated. S1 preserves the usage survey of #2902; the other items identify supporting data, code and issues. For
every call-site row and its embedded source links, follow S1. Statistical summaries taken from S1 are reported/derived
evidence; the statistics of the reference inputs and of the other data sets are computed from the cited data; design
choices in this RFC are proposals.

Every file of this RFC lists and numbers the sources that it cites on its own, so a source may have another number in
another file of this RFC.

- **S1.** [oneDPL PR #2902](https://github.com/uxlfoundation/oneDPL/pull/2902), [usage_pattern_study.md at commit
  11039f5](https://github.com/uxlfoundation/oneDPL/blob/11039f5f1809dff27e4d8cde5dddd5a8eabd3bf9/rfcs/proposed/segmented_reduce/usage_pattern_study.md).
  AI-assisted secondary survey of library call sites and workload information.
- **S2.** [CuPy #8092: fixed-N power-of-two sweep](https://github.com/cupy/cupy/issues/8092)
- **S3.** [CCCL #921: one million length-2 sums, historical measurements](https://github.com/NVIDIA/cccl/issues/921)
- <a id="s4"></a>**S4.** T. A. Davis and Y. Hu, The University of Florida Sparse Matrix Collection, ACM Transactions on
  Mathematical Software 38(1), 2011: [the paper](https://doi.org/10.1145/2049662.2049663); [the SuiteSparse Matrix
  Collection](https://sparse.tamu.edu); [the index of the collection](https://sparse.tamu.edu/files/ssstats.csv) (of 31
  October 2023).
- **S5.** [J. Leskovec and A. Krevl, SNAP Datasets: Stanford Large Network Dataset Collection,
  2014](https://snap.stanford.edu/data)
- **S6.** [Williams et al., Optimization of Sparse Matrix-Vector Multiplication on Emerging Multicore Platforms, SC07
  (the matrix set)](https://doi.org/10.1145/1362622.1362674)
- **S7.** [Bell and Garland, Efficient Sparse Matrix-Vector Multiplication on CUDA, NVIDIA Technical Report NVR-2008-004
  (the matrix set; 3-, 5-, 7-, 9- and 27-point stencils)](https://www.nvidia.com/docs/IO/66889/nvr-2008-004.pdf)
- **S8.** [CMS Open Data NanoAOD (SingleMuon Run2016H): objects per event](https://opendata.cern.ch/record/30563)
- <a id="s9"></a>**S9.** LAMMPS rhodopsin benchmark: [the
  log](https://raw.githubusercontent.com/lammps/lammps/298d74992c38296279a7d13cf96c0a706dd4eca6/bench/log.15Jul25.rhodo.fixed.g++.1);
  [the data](https://github.com/lammps/lammps/blob/298d74992c38296279a7d13cf96c0a706dd4eca6/bench/data.rhodo).
- **S10.** [CMS Open Data PFNano (SingleMuon Run2016G): particle-flow candidates per
  event](https://opendata.cern.ch/record/31313)
- **S11.** [MLCommons DLRM-DCNv2 multi-hot feature
  sizes](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/retired_benchmarks/recommendation_v2/torchrec_dlrm/multi_hot.py)
- <a id="s12"></a>**S12.** NVIDIA cuOpt: [the linear programs of its
  benchmarks](https://github.com/NVIDIA/cuopt/blob/4fdae250cb6727434da3855816f5be15cbb112ce/benchmarks/linear_programming/utils/get_datasets.py);
  [the column-by-column scaling of the constraint matrix in
  PDLP](https://github.com/NVIDIA/cuopt/blob/4fdae250cb6727434da3855816f5be15cbb112ce/cpp/src/pdlp/initial_scaling_strategy/initial_scaling.cu#L236-L257).
- **S13.** [E3SM mapping files (bilinear maps, at most 4 source cells per target
  cell)](https://web.lcrc.anl.gov/public/e3sm/mapping/maps/)
- <a id="s14"></a>**S14.** E3SM: [the vertically integrated precipitable water `TMQ` of the atmosphere
  model](https://github.com/E3SM-Project/E3SM/blob/f4552203b85f148b0c1c9c5831c5d9b45b7622e2/components/eam/src/physics/cam/cam_diagnostics.F90#L1333-L1339);
  [the levels of the `ne30np4` configurations (among them
  72)](https://github.com/E3SM-Project/E3SM/blob/f4552203b85f148b0c1c9c5831c5d9b45b7622e2/components/eam/bld/namelist_files/namelist_defaults_eam.xml);
  [the 21,600 columns of
  `ne30np4.pg2`](https://github.com/E3SM-Project/E3SM/blob/f4552203b85f148b0c1c9c5831c5d9b45b7622e2/components/eam/bld/config_files/horiz_grid.xml#L53).
- <a id="s15"></a>**S15.** ECMWF: [L137 model level
  definitions](https://confluence.ecmwf.int/display/UDOC/L137+model+level+definitions); [ERA5 data documentation
  (vertical integrals)](https://confluence.ecmwf.int/display/CKB/ERA5%3A+data+documentation); [ERA5: What is the spatial
  reference (1,440 points of longitude at 0.25
  deg)](https://confluence.ecmwf.int/display/CKB/ERA5%3A+What+is+the+spatial+reference).
- **S16.** [FastQC per-read mean quality
  implementation](https://github.com/s-andrews/FastQC/blob/fb935dbae29b6d262471b3c80cf81340f3ed3fd3/uk/ac/babraham/FastQC/Modules/PerSequenceQualityScores.java#L93-L104)
- **S17.** [Illumina NovaSeq X supported read
  lengths](https://www.illumina.com/systems/sequencing-platforms/novaseq-x-plus/specifications.html)
- **S18.** [CEED bake-off quadrature configurations](https://ceed.exascaleproject.org/bps/)
- **S19.** [libCEED benchmark
  sizes](https://github.com/CEED/libCEED/blob/d5737f0cb68aa0e8b2fe81fe7fe95b13769abf4d/benchmarks/petsc-bps.sh#L21-L28)
- **S20.** [JIDT GPU sum call
  site](https://github.com/jlizier/jidt/blob/1ca832235e64ae5b3a482dc0ead6f9b2ff2a0456/cuda/gpuKnnLibrary.c#L588-L610)
- **S21.** [JIDT published benchmark
  dimensions](https://github.com/jlizier/jidt/blob/1ca832235e64ae5b3a482dc0ead6f9b2ff2a0456/demos/java/infodynamics/demos/Example10GPUBenchmark.java#L70-L98)
- **S22.** [AIHWKit default mapping
  size](https://github.com/IBM/aihwkit/blob/b5aeea78859a4a028975519e154088d3ae0efeaf/src/aihwkit/simulator/parameters/mapping.py#L79-L91)
- **S23.** [MindSpore fixed-row dispatch
  path](https://github.com/mindspore-ai/mindspore/blob/bd3c5dd1236bb5f2199b7f5ac2f2e6452879128f/mindspore/ccsrc/plugin/device/gpu/kernel/cuda_impl/cuda_ops/reduce_impl.cu#L638-L665)
- <a id="s24"></a>**S24.** LLM normalization: [`LlamaRMSNorm`, `hidden_states.pow(2).mean(-1,
  keepdim=True)`](https://github.com/huggingface/transformers/blob/bdc94eee07d5198917c6f1a6fbe7d9dfa49c272b/src/transformers/models/llama/modeling_llama.py);
  [DeepSeek-V3 `q_a_layernorm` and `kv_a_layernorm` over `q_lora_rank` (1536) and `kv_lora_rank`
  (512)](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/modeling_deepseek.py).
- <a id="s25"></a>**S25.** Model vocabulary sizes: [BERT,
  30522](https://huggingface.co/google-bert/bert-base-uncased/raw/86b5e0934494bd15c9632b12f734a8a67f723594/config.json);
  [Llama-2,
  32000](https://huggingface.co/NousResearch/Llama-2-7b-hf/raw/8efe6c9b93655b934e27bd9981e3ec13e55aee9d/config.json);
  [GPT-2, 50257](https://huggingface.co/openai-community/gpt2/raw/607a30d783dfa663caf39e06633721c8d4cfcd7e/config.json);
  [Llama-3,
  128256](https://huggingface.co/NousResearch/Meta-Llama-3-8B/raw/315b20096dc791d381d514deb5f8bd9c8d6d3061/config.json);
  [Qwen2.5, 151936](https://huggingface.co/Qwen/Qwen2.5-0.5B/raw/060db6499f32faf8b98477b0a26969ef7d8b9987/config.json);
  [Gemma-2, 256000](https://huggingface.co/unsloth/gemma-2-9b/raw/9145841c83add11c48155cd7bb87d8656703f997/config.json).
- <a id="s26"></a>**S26.** vLLM: [`DEFAULT_MAX_NUM_BATCHED_TOKENS = 2048`, the default of
  `max_num_batched_tokens`](https://github.com/vllm-project/vllm/blob/5fc22b6b6bee85ad159fc6d760948651d77573f2/vllm/config/scheduler.py);
  [the defaults by usage and
  device](https://github.com/vllm-project/vllm/blob/05a3e0ef245f1fcea2514a23544726722d639a7b/vllm/engine/arg_utils.py#L3020-L3119).
- **S27.** [Grid lattice slice reduction call
  site](https://github.com/paboyle/Grid/blob/3232b438f2cf729e515c185e2dbf29d7cc276bb7/Grid/lattice/Lattice_slicesum_core.h#L44-L93)
- **S28.** [RBC and UKQCD, Domain wall QCD with physical quark masses (48<sup>3</sup> x 96 and 64<sup>3</sup> x 128
  ensembles)](https://arxiv.org/abs/1411.7017)
- **S29.** [Airbender CUB reduction call
  site](https://github.com/matter-labs/zksync-airbender/blob/6ec4ea725d654c5e4fd3a122d571ca37804f9abd/gpu_prover/native/ops_cub/device_reduce.cu#L35-L49)
- **S30.** [Airbender trace length
  configuration](https://github.com/matter-labs/zksync-airbender/blob/6ec4ea725d654c5e4fd3a122d571ca37804f9abd/circuit_defs/risc_v_cycles/src/lib.rs#L12)
- **S31.** [NVIDIA dynamic embeddings reduction call
  site](https://github.com/NVIDIA/recsys-examples/blob/6b983fc950ac49bd131e0411d6e72968e9f343bf/corelib/dynamicemb/src/index_calculation.cu#L54-L71)
- **S32.** [NVIDIA dynamic embeddings benchmark dimensions (see also #2902
  derivation)](https://github.com/NVIDIA/recsys-examples/blob/6b983fc950ac49bd131e0411d6e72968e9f343bf/corelib/dynamicemb/benchmark/benchmark_batched_dynamicemb_tables.py#L1695-L1735)
- **S33.** [DiffDVR camera optimization test, a 256 x 512
  image](https://github.com/shamanDevel/DiffDVR/blob/c0230313a54a0887f55dc261c0b87532a5ba6e75/pytests/tests/camera/test_camera_optimization.py#L29-L30)
- <a id="s34"></a>**S34.** NVIDIA dynamic embeddings benchmark defaults: [24 * 1024 * 1024 rows per
  table](https://github.com/NVIDIA/recsys-examples/blob/6b983fc950ac49bd131e0411d6e72968e9f343bf/corelib/dynamicemb/benchmark/benchmark_batched_dynamicemb_tables.py#L164-L166);
  [128 rows per
  bucket](https://github.com/NVIDIA/recsys-examples/blob/6b983fc950ac49bd131e0411d6e72968e9f343bf/corelib/dynamicemb/benchmark/benchmark_batched_dynamicemb_tables.py#L398).
- **S35.** [XGBoost ranking custom
  reduction](https://github.com/dmlc/xgboost/blob/d3fbc502938b0f466df73471860c1620b7cc3c08/src/objective/lambdarank_obj.cu#L212-L234)
- **S36.** [CatBoost segmented reduction path and
  threshold](https://github.com/catboost/catboost/blob/bacae19eb57f2d07c92ff168c5c8f961d5d3053d/catboost/cuda/cuda_util/kernel/reduce.cu#L255-L375)
- **S37.** [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult)
- **S38.** [GraphBLAST row
  reduction](https://github.com/gunrock/graphblast/blob/f56f9677276c574c6fe4f1cc104d51f13717e165/graphblas/backend/cuda/reduce.hpp#L105-L140)
- **S39.** [GraphBLAST benchmark
  script](https://github.com/gunrock/graphblast/blob/f56f9677276c574c6fe4f1cc104d51f13717e165/run_pr.sh#L13-L19)
- **S40.** [Network Repository soc-orkut](https://networkrepository.com/soc-orkut.php)
- **S41.** [Network Repository road_usa](https://networkrepository.com/road-road-usa.php)
- **S42.** [TensorFlow GPU segmented reduction
  helpers](https://github.com/tensorflow/tensorflow/blob/906aed82f1e0c0bbad7daafbb001b6ddc04a4752/tensorflow/core/kernels/gpu_prim_helpers.h#L214-L250)
- **S43.** [TensorFlow mean-length dispatch
  condition](https://github.com/tensorflow/tensorflow/blob/906aed82f1e0c0bbad7daafbb001b6ddc04a4752/tensorflow/core/kernels/segment_reduction_ops_gpu.cu.h#L641-L645)
- **S44.** [PyTorch CUDA
  SegmentReduce](https://github.com/pytorch/pytorch/blob/3374f39c8319c124db51929ef85273e5ca9585c5/aten/src/ATen/native/cuda/SegmentReduce.cu#L498-L569)
- **S45.** [CuMesh reduction
  calls](https://github.com/JeffreyXiang/CuMesh/blob/12289e1062f0603f2f0d0771b02e1395d247f26f/src/atlas.cu#L561-L661)
- **S46.** [NVIDIA distribution-based benchmark investigation](https://github.com/NVIDIA/cccl/issues/11251)
- **S47.** [NVIDIA real versus modeled performance investigation](https://github.com/NVIDIA/cccl/issues/11317)
- **S48.** [oneDPL segmented reduction API RFC #2848](https://github.com/uxlfoundation/oneDPL/pull/2848)
- **S49.** [oneDPL offsets implementation PR #2875](https://github.com/uxlfoundation/oneDPL/pull/2875)
- <a id="s50"></a>**S50.** NVIDIA CCCL, the fixed-size segmented reduction of CUB: [the
  benchmark](https://github.com/NVIDIA/cccl/blob/93f95c1a51762bb7814611e9ce6533cbb38c8a55/cub/benchmarks/bench/segmented_reduce/fixed_size_base.cuh);
  [the mappings (a thread, a warp or a block per
  segment)](https://github.com/NVIDIA/cccl/blob/afde9a4f81883a2efb2fe4b8b7a11a107e4d205a/cub/cub/device/dispatch/kernels/kernel_segmented_reduce.cuh);
  [the two passes for long
  segments](https://github.com/NVIDIA/cccl/blob/c74fcd9013d0cda846eb650d2afe396704dc1cf9/cub/cub/device/dispatch/dispatch_segmented_reduce.cuh).
- **S51.** [XGBoost ranking group
  configuration](https://github.com/dmlc/xgboost/blob/d3fbc502938b0f466df73471860c1620b7cc3c08/src/common/ranking_utils.cu#L158-L168)
- **S52.** [MSLR-WEB10k statistics cited
  by #2902](https://datasets-server.huggingface.co/statistics?dataset=philipphager/MSLR-WEB10k&config=default&split=train)
- **S53.** [AIHWKit batch maximum reduction call
  site](https://github.com/IBM/aihwkit/blob/b5aeea78859a4a028975519e154088d3ae0efeaf/src/rpucuda/cuda/maximizer.cu#L331-L360)
- <a id="s54"></a>**S54.** Model hidden sizes: [GPT-2,
  768](https://huggingface.co/openai-community/gpt2/raw/607a30d783dfa663caf39e06633721c8d4cfcd7e/config.json); [GPT-2
  XL, 1600](https://huggingface.co/openai-community/gpt2-xl/raw/15ea56dee5df4983c59b2538573817e1667135e2/config.json);
  [BERT-base,
  768](https://huggingface.co/google-bert/bert-base-uncased/raw/86b5e0934494bd15c9632b12f734a8a67f723594/config.json);
  [Qwen2.5-7B, 3584](https://huggingface.co/Qwen/Qwen2.5-7B/raw/d149729398750b98c0af14eb82c78cfe92750796/config.json);
  [Gemma-2-9B,
  3584](https://huggingface.co/unsloth/gemma-2-9b/raw/9145841c83add11c48155cd7bb87d8656703f997/config.json);
  [Gemma-2-27B,
  4608](https://huggingface.co/unsloth/gemma-2-27b/raw/ae96b425538ec2e31f9111dbe83f4a705f1eacaa/config.json);
  [Llama-2-7B,
  4096](https://huggingface.co/NousResearch/Llama-2-7b-hf/raw/8efe6c9b93655b934e27bd9981e3ec13e55aee9d/config.json);
  [Llama-2-13B,
  5120](https://huggingface.co/NousResearch/Llama-2-13b-hf/raw/4b54e9fdd2ebd8db0901d37b98d3a53bbfaa4503/config.json);
  [Llama-2-70B,
  8192](https://huggingface.co/NousResearch/Llama-2-70b-hf/raw/d955dd853c3a2e520ba165462ae3208e7ddbe1e7/config.json);
  [Llama-3-8B,
  4096](https://huggingface.co/NousResearch/Meta-Llama-3-8B/raw/315b20096dc791d381d514deb5f8bd9c8d6d3061/config.json);
  [Llama-3-70B,
  8192](https://huggingface.co/NousResearch/Meta-Llama-3-70B/raw/fdbf133d993d2b8157e518bfc8bc4570b2d31c45/config.json);
  [Mistral-7B,
  4096](https://huggingface.co/mistralai/Mistral-7B-v0.1/raw/27d67f1b5f57dc0953326b2601d68371d40ea8da/config.json);
  [DeepSeek-V3,
  7168](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/e815299b0bcbac849fa540c768ef21845365c9eb/config.json).
- **S55.** A. Clauset, C. R. Shalizi and M. E. J. Newman. [Power-Law Distributions in Empirical
  Data](https://doi.org/10.1137/070710111). SIAM Review 51(4), 2009 (power laws, Zipf and Pareto distributions, heavy
  tails, the maximum likelihood fit with a lower bound).
- <a id="s56"></a>**S56.** D. Merrill and M. Garland. *Merge-Based Parallel Sparse Matrix-Vector Multiplication.*
  Proceedings of SC'16, 2016. <https://doi.org/10.1109/SC.2016.57>, abstract and preprint:
  <https://github.com/dumerrill/merge-spmv>
- <a id="s57"></a>**S57.** S. Baxter. *ModernGPU.* NVIDIA Research. <https://github.com/moderngpu/moderngpu> (version
  1.1: `benchmarksegreduce`, `benchmarkspmvcsr`); segmented reduction: <https://moderngpu.github.io/segreduce.html>
- **S58.** [Gini coefficient](https://en.wikipedia.org/wiki/Gini_coefficient). Wikipedia.
- **S59.** [Percentile](https://en.wikipedia.org/wiki/Percentile). Wikipedia.
- **S60.** [Coefficient of variation](https://en.wikipedia.org/wiki/Coefficient_of_variation). Wikipedia.
- **S61.** [Spearman's rank correlation
  coefficient](https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient). Wikipedia.
- **S62.** Open Graph Benchmark. [Node property prediction](https://ogb.stanford.edu/docs/nodeprop/) (ogbn-arxiv).

[s1]: https://github.com/uxlfoundation/oneDPL/blob/11039f5f1809dff27e4d8cde5dddd5a8eabd3bf9/rfcs/proposed/segmented_reduce/usage_pattern_study.md
[s2]: https://github.com/cupy/cupy/issues/8092
[s3]: https://github.com/NVIDIA/cccl/issues/921
[s4]: #s4
[s5]: https://snap.stanford.edu/data
[s6]: https://doi.org/10.1145/1362622.1362674
[s7]: https://www.nvidia.com/docs/IO/66889/nvr-2008-004.pdf
[s8]: https://opendata.cern.ch/record/30563
[s9]: #s9
[s10]: https://opendata.cern.ch/record/31313
[s11]: https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/retired_benchmarks/recommendation_v2/torchrec_dlrm/multi_hot.py
[s12]: #s12
[s13]: https://web.lcrc.anl.gov/public/e3sm/mapping/maps/
[s14]: #s14
[s15]: #s15
[s16]: https://github.com/s-andrews/FastQC/blob/fb935dbae29b6d262471b3c80cf81340f3ed3fd3/uk/ac/babraham/FastQC/Modules/PerSequenceQualityScores.java#L93-L104
[s17]: https://www.illumina.com/systems/sequencing-platforms/novaseq-x-plus/specifications.html
[s18]: https://ceed.exascaleproject.org/bps/
[s19]: https://github.com/CEED/libCEED/blob/d5737f0cb68aa0e8b2fe81fe7fe95b13769abf4d/benchmarks/petsc-bps.sh#L21-L28
[s20]: https://github.com/jlizier/jidt/blob/1ca832235e64ae5b3a482dc0ead6f9b2ff2a0456/cuda/gpuKnnLibrary.c#L588-L610
[s21]: https://github.com/jlizier/jidt/blob/1ca832235e64ae5b3a482dc0ead6f9b2ff2a0456/demos/java/infodynamics/demos/Example10GPUBenchmark.java#L70-L98
[s22]: https://github.com/IBM/aihwkit/blob/b5aeea78859a4a028975519e154088d3ae0efeaf/src/aihwkit/simulator/parameters/mapping.py#L79-L91
[s23]: https://github.com/mindspore-ai/mindspore/blob/bd3c5dd1236bb5f2199b7f5ac2f2e6452879128f/mindspore/ccsrc/plugin/device/gpu/kernel/cuda_impl/cuda_ops/reduce_impl.cu#L638-L665
[s24]: #s24
[s25]: #s25
[s26]: #s26
[s27]: https://github.com/paboyle/Grid/blob/3232b438f2cf729e515c185e2dbf29d7cc276bb7/Grid/lattice/Lattice_slicesum_core.h#L44-L93
[s28]: https://arxiv.org/abs/1411.7017
[s29]: https://github.com/matter-labs/zksync-airbender/blob/6ec4ea725d654c5e4fd3a122d571ca37804f9abd/gpu_prover/native/ops_cub/device_reduce.cu#L35-L49
[s30]: https://github.com/matter-labs/zksync-airbender/blob/6ec4ea725d654c5e4fd3a122d571ca37804f9abd/circuit_defs/risc_v_cycles/src/lib.rs#L12
[s31]: https://github.com/NVIDIA/recsys-examples/blob/6b983fc950ac49bd131e0411d6e72968e9f343bf/corelib/dynamicemb/src/index_calculation.cu#L54-L71
[s32]: https://github.com/NVIDIA/recsys-examples/blob/6b983fc950ac49bd131e0411d6e72968e9f343bf/corelib/dynamicemb/benchmark/benchmark_batched_dynamicemb_tables.py#L1695-L1735
[s33]: https://github.com/shamanDevel/DiffDVR/blob/c0230313a54a0887f55dc261c0b87532a5ba6e75/pytests/tests/camera/test_camera_optimization.py#L29-L30
[s34]: #s34
[s35]: https://github.com/dmlc/xgboost/blob/d3fbc502938b0f466df73471860c1620b7cc3c08/src/objective/lambdarank_obj.cu#L212-L234
[s36]: https://github.com/catboost/catboost/blob/bacae19eb57f2d07c92ff168c5c8f961d5d3053d/catboost/cuda/cuda_util/kernel/reduce.cu#L255-L375
[s37]: https://archive.ics.uci.edu/dataset/2/adult
[s38]: https://github.com/gunrock/graphblast/blob/f56f9677276c574c6fe4f1cc104d51f13717e165/graphblas/backend/cuda/reduce.hpp#L105-L140
[s39]: https://github.com/gunrock/graphblast/blob/f56f9677276c574c6fe4f1cc104d51f13717e165/run_pr.sh#L13-L19
[s40]: https://networkrepository.com/soc-orkut.php
[s41]: https://networkrepository.com/road-road-usa.php
[s42]: https://github.com/tensorflow/tensorflow/blob/906aed82f1e0c0bbad7daafbb001b6ddc04a4752/tensorflow/core/kernels/gpu_prim_helpers.h#L214-L250
[s43]: https://github.com/tensorflow/tensorflow/blob/906aed82f1e0c0bbad7daafbb001b6ddc04a4752/tensorflow/core/kernels/segment_reduction_ops_gpu.cu.h#L641-L645
[s44]: https://github.com/pytorch/pytorch/blob/3374f39c8319c124db51929ef85273e5ca9585c5/aten/src/ATen/native/cuda/SegmentReduce.cu#L498-L569
[s45]: https://github.com/JeffreyXiang/CuMesh/blob/12289e1062f0603f2f0d0771b02e1395d247f26f/src/atlas.cu#L561-L661
[s46]: https://github.com/NVIDIA/cccl/issues/11251
[s47]: https://github.com/NVIDIA/cccl/issues/11317
[s48]: https://github.com/uxlfoundation/oneDPL/pull/2848
[s49]: https://github.com/uxlfoundation/oneDPL/pull/2875
[s50]: #s50
[s51]: https://github.com/dmlc/xgboost/blob/d3fbc502938b0f466df73471860c1620b7cc3c08/src/common/ranking_utils.cu#L158-L168
[s52]: https://datasets-server.huggingface.co/statistics?dataset=philipphager/MSLR-WEB10k&config=default&split=train
[s53]: https://github.com/IBM/aihwkit/blob/b5aeea78859a4a028975519e154088d3ae0efeaf/src/rpucuda/cuda/maximizer.cu#L331-L360
[s54]: #s54
[s55]: https://doi.org/10.1137/070710111
[s56]: #s56
[s57]: #s57
[s58]: https://en.wikipedia.org/wiki/Gini_coefficient
[s59]: https://en.wikipedia.org/wiki/Percentile
[s60]: https://en.wikipedia.org/wiki/Coefficient_of_variation
[s61]: https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient
[s62]: https://ogb.stanford.edu/docs/nodeprop/
