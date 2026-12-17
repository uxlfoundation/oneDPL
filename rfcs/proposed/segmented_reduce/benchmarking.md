# Benchmarking segmented reduction

**Separate offset and fixed-length benchmarks**

Table of contents:

- [1. Motivation and scope](#1-motivation-and-scope)
  - [1.1 Decisions requested](#11-decisions-requested)
- [2. Observed segment-length distributions](#2-observed-segment-length-distributions)
  - [2.1 Reference layouts](#21-reference-layouts)
  - [2.2 Classes of the reference distributions and their typical
    members](#22-classes-of-the-reference-distributions-and-their-typical-members)
  - [2.3 Spread and concentration](#23-spread-and-concentration)
  - [2.4 Segment shares and element shares](#24-segment-shares-and-element-shares)
  - [2.5 Limits of synthetic modeling](#25-limits-of-synthetic-modeling)
  - [2.6 Empty segments and ordering](#26-empty-segments-and-ordering)
  - [2.7 Fixed-length workloads in practice](#27-fixed-length-workloads-in-practice)
  - [2.8 Additional evidence from library call sites (#2902)](#28-additional-evidence-from-library-call-sites-2902)
- [3. Offsets generator requirements](#3-offsets-generator-requirements)
  - [3.1 Options for the benchmark data](#31-options-for-the-benchmark-data)
  - [3.2 Numerical calibration](#32-numerical-calibration)
  - [3.3 Exact synthetic presets and diagnostics](#33-exact-synthetic-presets-and-diagnostics)
  - [3.4 Offsets generator contract](#34-offsets-generator-contract)
  - [3.5 Two benchmarks, shared configuration infrastructure](#35-two-benchmarks-shared-configuration-infrastructure)
  - [3.6 Reproducibility and integration](#36-reproducibility-and-integration)
  - [3.7 Implementation status](#37-implementation-status)
- [4. Proposed core benchmark inputs](#4-proposed-core-benchmark-inputs)
  - [4.1 Controlled comparisons](#41-controlled-comparisons)
  - [4.2 Offset-based segments](#42-offset-based-segments)
  - [4.3 Fixed-length segments: parameters and core selection](#43-fixed-length-segments-parameters-and-core-selection)
  - [4.4 Extended and real-data coverage](#44-extended-and-real-data-coverage)
- [5. Measurement methodology](#5-measurement-methodology)
  - [5.1 Types and operations: a separate benchmark axis](#51-types-and-operations-a-separate-benchmark-axis)
- [6. Evaluation and adoption](#6-evaluation-and-adoption)
  - [6.1 Regression policy](#61-regression-policy)
  - [6.2 Validate coverage before finalizing the core](#62-validate-coverage-before-finalizing-the-core)
  - [6.3 Sensitivity and redundancy study](#63-sensitivity-and-redundancy-study)
  - [6.4 Suite cost](#64-suite-cost)
  - [6.5 Proposed decision](#65-proposed-decision)
- [7. Open questions](#7-open-questions)
- [Appendix A. Statistics and full distributions of the reference
  inputs](#appendix-a-statistics-and-full-distributions-of-the-reference-inputs)
  - [A.1 Statistics of the reference inputs](#a1-statistics-of-the-reference-inputs)
  - [A.2 Full distributions](#a2-full-distributions)
- [Appendix B. Real data files](#appendix-b-real-data-files)
  - [B.1 File format of the segments](#b1-file-format-of-the-segments)
  - [B.2 Preparation of the data, step by step](#b2-preparation-of-the-data-step-by-step)
  - [B.3 Delivery of the data](#b3-delivery-of-the-data)
- [Appendix C. Proposed configuration files](#appendix-c-proposed-configuration-files)
- [Appendix D. Review of existing benchmarks of segmented
  reduction](#appendix-d-review-of-existing-benchmarks-of-segmented-reduction)
  - [D.1 Uniform lengths with a swept average (ModernGPU)](#d1-uniform-lengths-with-a-swept-average-moderngpu)
  - [D.2 Fixed and bounded-uniform lengths (CUB)](#d2-fixed-and-bounded-uniform-lengths-cub)
  - [D.3 Real sparse matrices (SpMV literature)](#d3-real-sparse-matrices-spmv-literature)
  - [D.4 Real graphs (SNAP)](#d4-real-graphs-snap)
  - [D.5 Real workloads in the CUB benchmarks](#d5-real-workloads-in-the-cub-benchmarks)
  - [D.6 Synthetic power-law graphs (R-MAT, Graph500)](#d6-synthetic-power-law-graphs-r-mat-graph500)
  - [D.7 Data sources and their users](#d7-data-sources-and-their-users)
  - [D.8 How the libraries measure segmented reduction](#d8-how-the-libraries-measure-segmented-reduction)
  - [D.9 Summary](#d9-summary)
- [Appendix E. Real uses and their data](#appendix-e-real-uses-and-their-data)
  - [E.1 Important uses and their data](#e1-important-uses-and-their-data)
  - [E.2 Families of segment lengths](#e2-families-of-segment-lengths)
  - [E.3 Uses of segments of one length](#e3-uses-of-segments-of-one-length)
  - [E.4 Concentration and placement of long segments in further
    data](#e4-concentration-and-placement-of-long-segments-in-further-data)
  - [E.5 Catalog of the reference distributions](#e5-catalog-of-the-reference-distributions)
- [Appendix F. Measurement methodology in detail](#appendix-f-measurement-methodology-in-detail)
  - [F.1 Measurement protocol](#f1-measurement-protocol)
  - [F.2 What the time of a call consists of](#f2-what-the-time-of-a-call-consists-of)
  - [F.3 Normalization of the times across devices](#f3-normalization-of-the-times-across-devices)
  - [F.4 Metrics and reporting](#f4-metrics-and-reporting)
  - [F.5 How results are judged](#f5-how-results-are-judged)
  - [F.6 Measurement of the fixed-length overloads](#f6-measurement-of-the-fixed-length-overloads)
  - [F.7 Judging the fixed-length overloads](#f7-judging-the-fixed-length-overloads)
- [Appendix G. The cop20k_A ordering experiment](#appendix-g-the-cop20k_a-ordering-experiment)
- [References and provenance](#references-and-provenance)

## 1. Motivation and scope

The goal is to detect performance regressions and evaluate implementation choices for the offset-based and fixed-length
overloads of `reduce_by_segment` ([RFC #2848](https://github.com/uxlfoundation/oneDPL/pull/2848)). The benchmark suite
should cover the important ways in which real workloads differ, without trying to reproduce every application or every
possible distribution.

**Proposal in brief.** Use observed segment-length distributions to identify workload characteristics, generate a small
set of controlled synthetic layouts, and validate their coverage; a check against the original reference layouts is
optional. The layouts of the offsets benchmark come from an offsets generator: a part of the benchmark that builds the
offsets of a layout from a one-line description with a seed (the number that starts its random-number generator: the
same seed gives the same layout), so that no data files are needed and oneDPL and CUB get the same segments ([Section
3](#3-offsets-generator-requirements)). The fixed-length benchmark needs no generator: its layout is given by L and M.
Use completed-call latency (the time on the host from the call until it has completed) as the primary metric; report
performance per workload and per family (a group of similar layouts, [Section 4.2](#42-offset-based-segments)) as well
as overall. Keep the suite independent of the current implementation and its dispatch thresholds.

For a contiguous partition, `N` is the input size, `M` the number of segments, and `L[i]` the length of segment `i`. The
lengths are nonnegative integers, `sum(L) = N`, and their mean is `N/M` for `M > 0`. Only two of `N`, `M`, and mean
length are independent. The regular fixed-length case has `N = M * L`.

<a id="table-1"></a>**Table 1. Workload properties and their effect on performance.** One row per property of a
workload: why it matters for the time of a call.

| Workload property | Why it matters for performance |
|---|---|
| Input size N | Call overhead, cache capacity and throughput |
| Segment count M | Output and boundary-processing costs; available inter-segment parallelism |
| Length distribution | Load balance and intra-segment parallelism |
| Empty segments | Segment-level work without input elements |
| Ordering | Local imbalance and boundary processing |

The [usage study in #2902](https://github.com/uxlfoundation/oneDPL/pull/2902) identifies actual library call sites,
operations and types. [Section 2](#2-observed-segment-length-distributions) characterizes layouts from matrices, graphs
and other applications. Neither establishes the frequency of these workloads in production. A mathematical reduction
pattern is not necessarily a call to a library algorithm. ([S1][s1])

**Evidence policy.** Source tags identify the exact study, dataset, issue or code location used for a claim. A source
may be (a) observed layout, (b) documented benchmark, (c) application configuration or derived computational pattern, or
(d) dispatch condition (the predicate selecting a code path). These are not interchangeable. All new presets, test
counts, sweeps (series of points along one parameter) and acceptance rules in Sections
[3](#3-offsets-generator-requirements)-[6](#6-evaluation-and-adoption) are proposals unless explicitly described as
reported evidence; arithmetic derived from source values is labeled as such. #2902 is a secondary code/workload survey;
its primary links are included where available. The prototype observations of Sections
[2.5](#25-limits-of-synthetic-modeling) and [2.6](#26-empty-segments-and-ordering) and of [Appendix
G](#appendix-g-the-cop20k_a-ordering-experiment) are earlier, preliminary measurements made with a prototype of the
offsets implementation ([S49][s49]).

### 1.1 Decisions requested

- Approve two independent benchmarks, an offsets generator for the offsets overload only, and shared benchmark
  configuration infrastructure.
- Approve the initial benchmark matrix and a common measurement protocol, subject to validation of coverage and suite
  cost.
- Retain the workload study, the distributions and the real-data preparation instructions as supporting material in the
  appendices. Keep advanced fitting, exhaustive sweeps and statistical gating (automatic acceptance or rejection of a
  change by a statistical test) out of the initial core proposal.
- Decide the cache state of the primary measurements: cold, as this RFC proposes, with warm-cache measurements as a
  diagnostic on selected points ([Section 5](#5-measurement-methodology)), or warm. In the cold state the cache is
  flushed before every call, so that the call reads its input from memory; in the warm state an input that fits into the
  cache may stay there between the calls.

The appendices keep the supporting studies:

- [Appendix A](#appendix-a-statistics-and-full-distributions-of-the-reference-inputs) gives the full statistics and
  distributions of the reference inputs;
- [Appendix B](#appendix-b-real-data-files) describes the preparation of the real data files;
- [Appendix C](#appendix-c-proposed-configuration-files) gives the proposed configuration files;
- [Appendix D](#appendix-d-review-of-existing-benchmarks-of-segmented-reduction) reviews the existing benchmarks of
  segmented reduction;
- [Appendix E](#appendix-e-real-uses-and-their-data) collects the real uses and their data;
- [Appendix F](#appendix-f-measurement-methodology-in-detail) details the measurement methodology;
- [Appendix G](#appendix-g-the-cop20k_a-ordering-experiment) describes the `cop20k_A` ordering experiment.

## 2. Observed segment-length distributions

### 2.1 Reference layouts

[Table 2](#table-2) gives the summary statistics of 16 reference inputs: the 13 real matrices and the generated dense
matrix (`dense2`) of the SpMV (sparse matrix-vector multiplication) matrix set of Williams et al. and Bell and Garland,
and two graphs of the SNAP collection (Stanford Network Analysis Project). The statistics are computed from the row
lengths of the original files ([Appendix B](#appendix-b-real-data-files)). A CSR (compressed sparse row) row length or
graph degree is interpreted as a segment length. Mean, percentiles and CV (the coefficient of variation) include empty
segments. CV is the standard deviation divided by the mean. ([S6][s6], [S7][s7], [S4][s4], [S5][s5]) [Appendix
A](#appendix-a-statistics-and-full-distributions-of-the-reference-inputs) gives the full statistics (Tables
[A1](#table-a1) and [A2](#table-a2)) and distributions (Figures [A1](#figure-a1) and [A2](#figure-a2)).

<a id="table-2"></a>**Table 2. Summary statistics of the reference inputs.** One row per input: the input size N in
millions of elements, the number of segments M, and the mean, the median, the 99th percentile, the maximum and the CV of
the segment lengths.

| Reference input | N (million) | M | Mean | Median | P99 | Max | CV |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense2 (generated) | 4.00 | 2,000 | 2,000 | 2,000 | 2,000 | 2,000 | 0 |
| conf5_4-8x8-05 | 1.92 | 49,152 | 39 | 39 | 39 | 39 | 0 |
| mc2depi | 2.10 | 525,825 | 4.0 | 4 | 4 | 4 | 0.02 |
| pwtk | 11.63 | 217,918 | 53.4 | 54 | 66 | 180 | 0.09 |
| shipsec1 | 7.81 | 140,874 | 55.5 | 54 | 90 | 102 | 0.20 |
| cant | 4.01 | 62,451 | 64.2 | 74 | 76 | 78 | 0.22 |
| consph | 6.01 | 83,334 | 72.1 | 81 | 81 | 81 | 0.26 |
| pdb1HYS | 4.34 | 36,417 | 119 | 123 | 177 | 204 | 0.27 |
| rma10 | 2.37 | 46,835 | 50.7 | 46 | 115 | 145 | 0.55 |
| cop20k_A | 2.62 | 121,192 | 21.7 | 23 | 55 | 81 | 0.64 |
| mac_econ_fwd500 | 1.27 | 206,500 | 6.2 | 5 | 24 | 44 | 0.72 |
| scircuit | 0.96 | 170,998 | 5.6 | 5 | 22 | 353 | 0.78 |
| web-Google | 5.11 | 916,428 | 5.6 | 3 | 23 | 456 | 1.18 |
| rail4284 | 11.28 | 4,284 | 2,634 | 1,159 | 19,700 | 56,182 | 1.60 |
| soc-LiveJournal1 | 68.99 | 4,847,571 | 14.2 | 4 | 142 | 20,293 | 2.54 |
| webbase-1M | 3.11 | 1,000,005 | 3.1 | 2 | 17 | 4,700 | 8.16 |

[Figure 1](#figure-1) shows the median, the 99th percentile and the maximum of the segment lengths of each reference
input on one logarithmic axis.

<a id="figure-1"></a>![Reference length ranges](figures/reference_length_ranges.svg)

*Figure 1. Median, P99 and maximum from [Table 2](#table-2), on a logarithmic length axis. ([S4][s4], [S5][s5]) These
are summary statistics, not reconstructed distributions. See the histograms ([Figure A1](#figure-a1)) and the CCDFs, the
complementary cumulative distribution functions ([Figure A2](#figure-a2)), of [Appendix
A](#appendix-a-statistics-and-full-distributions-of-the-reference-inputs) for the full distributions. [Open the
figure](figures/reference_length_ranges.svg?raw=true) to see the value under the mouse pointer.*

### 2.2 Classes of the reference distributions and their typical members

The classes and their typical members are derived from all 39 reference distributions and application-derived layouts
that this document describes with statistics: the 16 reference inputs ([Table 2](#table-2)), the further data of [Table
E4](#table-e4), the uses of [Table E1](#table-e1) and the call sites of [Section
2.8](#28-additional-evidence-from-library-call-sites-2902). [Table E5](#table-e5) lists them with the same statistics:
the mean, CV, max/mean (the longest segment divided by the mean length), the share of empty segments and the share of
the elements in the longest segment. Of the 39, 37 are observed data, one is generated (`dense2`) and one is a model
(the half neighbor lists of molecular dynamics). The statistics of 34 of them are computed from the public data; those
of the other five are published or derived from published values.

The distributions fall into seven classes, separated at gaps in these statistics ([Table 3](#table-3)). Within a class,
the typical member is its medoid (an actual member of the class, unlike an average): the distribution with the smallest
total distance to the other members, measured on the logarithms of the mean and of max/mean, the share of empty segments
and the share of the longest segment ([Appendix E.5](#e5-catalog-of-the-reference-distributions) gives the exact
distance). Two of these choices are close and depend on how the statistics are scaled: in the narrow class `cant` is
almost as central as `shipsec1`, and in the heavy-tail class `scircuit` takes the place of the PPI (protein-protein
interaction) graph under other scalings. The classes, their ranges and the presets do not depend on which member is
named typical. The range gives the members with the smallest and the largest value of the statistic that defines the
class. The criteria are applied in the order dominant segment, mostly empty, extreme tail, heavy tail, one length,
narrow, moderate spread; a distribution without a published CV is classed by max/mean alone.

<a id="table-3"></a>**Table 3. Classes of the reference distributions.** One row per class: its criterion, the number of
known distributions in it, its typical member, the range over its members, and the presets of the core that cover it. A
preset is a named set of parameters of the offsets generator ([Section
3.3](#33-exact-synthetic-presets-and-diagnostics)); the core is the small set of benchmark configurations for routine
regression checks ([Section 4](#4-proposed-core-benchmark-inputs), its presets in [Section
4.2](#42-offset-based-segments)). The number in parentheses after a preset is its value of the statistic that defines
the class.

| Class | Criterion | Known distributions | Typical member | Range over the class | Core presets |
|---|---|---:|---|---|---|
| One length | max/mean <= 1.1 and CV <= 0.03 | 4 | `conf5_4-8x8-05` (mean 39) | mean 4 (`mc2depi`) to 2000 (`dense2`) | fixed_2, fixed_4, fixed_64, fixed_4096 |
| Narrow | max/mean < 4 and CV <= 0.3 | 7 | `shipsec1` (CV 0.20) | CV 0.09 (`pwtk`) to 0.27 (`pdb1HYS`) | narrow, narrow_1024 |
| Moderate spread | max/mean < 20 | 9 | atoms per molecule of ogbg-molhiv (CV 0.47, max/mean 8.7) | max/mean 2.1 (half neighbor lists of molecular dynamics) to 12.1 (embedding bags of DLRM-DCNv2, a deep learning recommendation model) | broad |
| Heavy tail | max/mean from 20 to 1000 | 5 | degrees of the PPI graph (CV 1.39, max/mean 25.5) | max/mean 21 (`rail4284`) to about 390 (soc-orkut) | heavy_tail (43), short_tail (96) |
| Extreme tail | max/mean >= 1000 | 8 | degrees of com-Youtube (max/mean 5461) | max/mean 1085 (in-degrees of web-Google) to about 120,000 (Circuit5M) | extreme_tail (1500) |
| Mostly empty | at least 50 % of the segments are empty | 4 | CMS (the Compact Muon Solenoid experiment) fat jets per event (92.2 % empty) | 81.2 % (photons) to 96.7 % (FSR, final-state radiation, photons) | mostly_empty (81.25 %) |
| Dominant segment | one segment holds at least 50 % of the elements | 2 | connected components of web-Google (97.7 %) | 89.6 % (CatBoost groups) to 97.7 % | giant (90 %) |

Remarks on [Table 3](#table-3):

- **Empty segments cross the classes.** Five distributions have 11 % to 37 % of empty segments: `cop20k_A`,
  `web-Google`, `soc-LiveJournal1` and the in-degrees of web-Google and of ogbn-arxiv. The preset empty_pair covers this
  with 18.75 % of empty segments. [Figure 2](#figure-2) shows `web-Google` as an example of such an input, next to the
  typical members of the seven classes.
- **Classes and presets match in both directions.** Every class has a preset of the core that represents it by the
  statistic that defines the class. Every shape among the presets of the core has real distributions behind it; the
  small-call points (two presets at N = 1024, [Section 4.2](#42-offset-based-segments)) repeat two of the shapes at a
  small N.
- **A preset matches its class in one statistic only.** It does not reproduce the other statistics of the typical
  member: `broad` has max/mean 1.98, while the typical distribution of moderate spread has 8.7. Whether the presets
  reproduce the performance behavior of the classes is the subject of the validation of [Section
  6.2](#62-validate-coverage-before-finalizing-the-core).
- **The classes describe shapes, not how often they occur.** The counts are those of the distributions examined here,
  not frequencies of library calls.

One gap remains: the longest tails. Five of the eight distributions with an extreme tail exceed the max/mean of
extreme_tail (1500): `webbase-1M` marginally (1513), and four considerably, from 1910 up to about 120,000 for Circuit5M.
In ASIC_680k one segment holds 10 % of the elements. This justifies an extended point with a longer tail ([Section
4.4](#44-extended-and-real-data-coverage)).

[Figure 2](#figure-2) shows the typical member of every class: the shares of the segments and of the elements by segment
length.

<a id="figure-2"></a>![Typical distributions of the classes](figures/significant_distributions.svg)

*Figure 2. Shares of the segments (bars) and of the elements (line) by segment length for the typical member of every
class of [Table 3](#table-3), and for `web-Google` as an input with some empty segments, at 0.1 percentage-point
precision. Bars and lines may not sum to exactly 100 % due to rounding. The bins do not resolve variation within a bin.
[Open the figure](figures/significant_distributions.svg?raw=true) to see the value under the mouse pointer.*

What this means for the oneDPL benchmarks:

- **Regular lengths.** The classes of one length and of narrow lengths motivate the fixed and bounded-uniform primitives
  (the building blocks of the offsets generator, [Section 3](#3-offsets-generator-requirements)), and the class of
  moderate spread a wider uniform distribution.
- **Tails.** The two tail classes motivate independent controls over tail lengths and weights.
- **Empty and dominant segments.** The classes with empty and dominant segments motivate the histogram weight of length
  0 and `dominant_share` (the share of the elements in one dominant segment).

### 2.3 Spread and concentration

This section looks at how much the segment lengths of one input differ among themselves. [Figure 3](#figure-3) shows the
CV of the lengths for each of the 16 reference inputs of [Table 2](#table-2): 0 means that all segments have the same
length, and the larger the CV, the wider the spread. The dashed line is the CV of a broad uniform distribution, about
0.58: the inputs far below it are close to one length, and the inputs well above it have a tail of segments much longer
than the mean. [Table 4](#table-4), after the figure, turns these observations, and those on the mean and on max/mean
from [Table 2](#table-2), into requirements on the benchmark.

<a id="figure-3"></a>![Reference length variability](figures/reference_cv.svg)

*Figure 3. Observed CV. The dashed line marks the approximate CV of a broad uniform distribution. ([S4][s4], [S5][s5])
[Open the figure](figures/reference_cv.svg?raw=true) to see the value under the mouse pointer.*

<a id="table-4"></a>**Table 4. Observations on the reference inputs and their consequences.** One row per observation:
what it means for the benchmark.

| Observation | Consequence for the benchmark |
|---|---|
| Means range from about 3 to 2634; N from about 1M to 69M | Vary size and mean separately, subject to integer and memory constraints. |
| Eight inputs have CV <= 0.27; three are nearly fixed | Include regular and narrow distributions; broad uniform alone is insufficient. |
| rma10, cop20k_A and mac_econ_fwd500 have CV 0.55-0.72 | Include moderate spread at a matched mean and count. |
| Four inputs have max/mean about 60-1500 | Include short, skewed layouts and an extreme but sparse tail. |
| rail4284 has mean 2634 and median 1159 | Include long segments and low segment counts. |

All numerical observations in [Table 4](#table-4) are calculated from the reference inputs of [Table 2](#table-2).
([S4][s4], [S5][s5]) The reference sample is not a frequency-weighted survey. In particular, eight narrow inputs do not
imply that half of all calls use narrow distributions. A fitted distribution is also not a performance model.

### 2.4 Segment shares and element shares

For a length bucket B, the segment share is `count(L[i] in B) / M`; the element share is `sum(L[i] for L[i] in B) / N`.
The two describe different costs. Empty segments contribute to the first, but not to the second.

[Figure 4](#figure-4) shows the element shares by length range for four of the reference inputs.

<a id="figure-4"></a>![Reference element shares](figures/reference_element_shares.svg)

*Figure 4. Selected element shares of the reference inputs ([Figure A1](#figure-a1)). ([S4][s4], [S5][s5]) Rounded
values below 1 % are omitted. [Open the figure](figures/reference_element_shares.svg?raw=true) to see the value under
the mouse pointer.*

[Figure 4](#figure-4) shows three of the four reference inputs whose element shares differ most from their segment
shares (`soc-LiveJournal1`, `rail4284` and `webbase-1M`; the fourth, `web-Google`, is in [Figure 2](#figure-2)), and
`cant`, where the two differ little. In `webbase-1M`, 91.6 % of segments have length 1-3, yet they hold only 61.5 % of
the elements; lengths 1024-4095 hold 5.2 %. In `soc-LiveJournal1`, most segments are shorter than 16, while about 71 %
of elements belong to lengths 16-255. In `rail4284`, approximately 65 % of elements belong to lengths 4096-65535.
([S4][s4], [S5][s5])

What this means for the oneDPL benchmarks:

- **Control the tail.** The offsets generator needs to control both the number of tail segments and their lengths. Mean
  and CV alone cannot determine element concentration or the number of segments at a particular scale.
- **Report both views.** Report segment and element histograms, max/mean, and the share of elements in the longest 1 %
  of segments (a proposed additional diagnostic, not a reported statistic for all references).

### 2.5 Limits of synthetic modeling

[NVIDIA CCCL #11251](https://github.com/NVIDIA/cccl/issues/11251) and
[#11317](https://github.com/NVIDIA/cccl/issues/11317) investigated whether fitted distributions could replace original
segment sizes. They concluded that modeled performance differed too much and that histograms saved little space.
Segmented reduction was more amenable to fitting than segmented sort, but only with a high tolerance; detailed
measurements are not public in the cited issues. ([S46][s46], [S47][s47])

A check made for this RFC on the prototype points the same way. For each of the 16 reference inputs a synthetic copy was
fitted to three statistics of the input:

- the histogram of the segment lengths by powers of two (at most 1.3 % of the segments of a copy fall into another
  bucket);
- the share and the placement of the empty and of the long segments;
- the correlation of the lengths of neighboring segments.

Each copy and its original were timed in the same rounds on one GPU, and their median times were compared. Twelve copies
were close to their originals. Four differed beyond the noise of the runs: `rail4284`, `rma10`, `soc-LiveJournal1` and
`webbase-1M`. These inputs have a block structure (rows that repeat in blocks, or related rows that lie together), which
the statistics above do not capture. This is a preliminary prototype observation.

What this means for the oneDPL benchmarks:

- **Do not imitate real inputs.** A layout generated to match the statistics of a real input can still run at a
  different speed, so the benchmarks do not try to reproduce every reference input.
- **Use synthetic layouts for controlled experiments.** They isolate one characteristic at a time, such as the spread,
  the tail or the empty segments ([Section 4.1](#41-controlled-comparisons)).
- **Real layouts can check the coverage.** The original reference inputs show whether the synthetic set covers the
  behavior of real data; this check is optional ([Section 6.2](#62-validate-coverage-before-finalizing-the-core)).

### 2.6 Empty segments and ordering

This section looks at empty segments and at the order in which the segments follow each other. Empty segments cost work
per segment without any input elements. The order matters because the same lengths in another order can take a very
different time: in the experiment described below, one input was about ten times slower than others of its size until
its lengths were shuffled. [Table 5](#table-5) gives the share of empty segments and the longest run of consecutive
empty segments for the three reference inputs that have empty segments.

<a id="table-5"></a>**Table 5. Empty segments of the reference inputs.** One row per reference input that has empty
segments: their share and the longest run of consecutive empty segments.

| Reference input | Empty share | Longest consecutive empty run |
|---|---:|---:|
| cop20k_A | 17.6 % | 21,349 |
| web-Google | 19.3 % | 9 |
| soc-LiveJournal1 | 11.1 % | 84 |

The other 13 reference inputs have no empty segments. ([S4][s4], [S5][s5]) In one CMS NanoAOD file a segment is a
collision event, and its length is the number of objects of one kind in it. For electrons about 83 % of the segments are
empty and the mean length is 0.21, so M may substantially exceed N. The other collections of that file range from 0.2 %
empty segments (jets, mean 3.8) and 0.7 % (muons, mean 1.27) to 92.2 % (fat jets) and 96.7 % (FSR photons, mean 0.033),
and 36.6 % of the vertices of the citation graph ogbn-arxiv have no incoming edge ([Table E4](#table-e4)). ([S8][s8],
[S105][s105])

[Figure 5](#figure-5) shows, for the three reference inputs that have empty segments, their share and the longest run of
consecutive empty segments.

<a id="figure-5"></a>![Reference empty segment placement](figures/reference_empty_order.svg)

*Figure 5. Empty share and longest zero run of the reference inputs. ([S4][s4], [S5][s5]) [Open the
figure](figures/reference_empty_order.svg?raw=true) to see the value under the mouse pointer.*

In a prototype experiment the offsets implementation was about ten times slower on `cop20k_A` than on other inputs of
the same size ([Appendix G](#appendix-g-the-cop20k_a-ordering-experiment) describes the experiment):

- with the same lengths shuffled, or with the empty rows removed, it ran at the speed of the other inputs;
- with the lengths sorted it was slow again.

The cause is the placement of the empty rows. `cop20k_A` has all of its about 21K empty rows in one contiguous run.
`web-Google` and `soc-LiveJournal1` have more empty rows, but scattered, and were fast. A later change of that
implementation removed the effect.

What this means for the oneDPL benchmarks:

- **Order is a property to test.** The experiment shows that an implementation can be sensitive to the order of the
  segments; it does not show a penalty that every implementation has.
- **Independent draws do not produce such inputs.** Generators that draw the lengths independently practically never
  produce such a run, so the order has to be set explicitly ([Section 3](#3-offsets-generator-requirements)).
- **Compare matched pairs.** A matched pair keeps every length and changes only the placement.
- **Record the longest run of empty segments.** It is a useful diagnostic. Neighbor correlation ([Table A3](#table-a3))
  and the clustering of long segments ([Table E4](#table-e4)) are further hypotheses for extended experiments.

Lengths can also follow a trend along the index. In a half neighbor list of the LAMMPS rhodopsin benchmark that stores
each pair at the atom with the lower id (a model, not the binned half list of LAMMPS), the mean length falls from 560 in
the first tenth of the atoms to 72 in the last, at an overall mean of 376. ([S9][s9])

### 2.7 Fixed-length workloads in practice

In a fixed-length layout every segment of a call has the same length L; different calls or batches may use different L.
There is no distribution to fit, so the question is which values of L and M to measure.

[Table 6](#table-6) lists the lengths that the sources document, from 1 to 4,194,304, and says for each what kind of
evidence it is: an observed layout, a size derived from an application, a published benchmark configuration or a
condition in the code. [#2902][usage] adds the library call sites. The table does not say how often these lengths occur
in production.

<a id="table-6"></a>**Table 6. Documented fixed lengths.** One row per application or computation: the lengths L that
its sources document, the kind of evidence and what it maps to.

| Application / computation | Documented L | Evidence and mapping |
|---|---:|---|
| CuPy batched axis sums | 1, 2, 4, 8, 16, and larger powers of two | Published [CuPy sweep][cupy] at N = 2<sup>24</sup>; [CCCL #921][small-sum] reports L=2, M=1,000,000 using CUB. ([S2][s2], [S3][s3]) |
| Network-flow LP; stencil; bilinear regridding | 2; 3, 5, 7, 9, 27; 4 | Matrix column/row or grid-neighbor contributions; mathematical layouts. ([S12][s12], [S7][s7], [S13][s13]) |
| DLRM embedding bags | 1-100 | Per-feature bag lengths; mixed features may have different lengths and then belong to the offsets benchmark. ([S11][s11]) |
| Lattice QCD (quantum chromodynamics) sparse matrix | 39 | Actual `conf5_4-8x8-05` has 49,152 rows, all length 39; observed layout. ([S4][s4]) |
| E3SM (Energy Exascale Earth System Model) / ERA5 (an ECMWF reanalysis) | 72, 137 | Vertical sums; E3SM configuration has 21,600 columns; ERA5 has 137 model levels. Logical sizes, not measured GPU launches. ([S14][s14], [S15][s15]) |
| DNA sequencing / FastQC | 50, 100, 150, 300 | Per-read mean quality; supported read lengths. M=65,536 is a proposed batch, not a measured call. ([S16][s16], [S17][s17]) |
| FEM (finite element method) quadrature / CEED (Center for Efficient Exascale Discretizations) | 64, 512, 1000 | 4<sup>3</sup>, 8<sup>3</sup>, 10<sup>3</sup> quadrature points per hexahedron; documented benchmark configurations. ([S18][s18], [S19][s19]) |
| JIDT (Java Information Dynamics Toolkit); IBM AIHWKit | 500, 1000, 2000, 4000; up to 512 | JIDT benchmark has 151 segments; AIHWKit block size from code/configuration. Both have library reduction call sites in #2902. ([S1][s1], [S20][s20], [S21][s21], [S22][s22], [S54][s54]) |
| MindSpore | >=1024 | Source-code condition for the investigated fixed-row path; not a measured distribution of L. ([S1][s1], [S23][s23]) |
| LLM (large language model) normalization | 512, 768, 1536, 1600, 3584, 4096, 4608, 5120, 7168, 8192 | Model dimensions; e.g. Llama-3-8B hidden size 4096. May be fused, so evidence of a computation pattern, not necessarily a library call. ([S24][s24], [S26][s26], [S55][s55]) |
| LLM vocabulary argmax | 30522, 32000, 50257, 128256, 151936, 256000 | One row of logits per token; argmax call sites in #2902, model sizes from the model configurations. Sum is a layout proxy, not the same operation. ([S1][s1], [S25][s25]) |
| Lattice QCD slices / correlators | 110592, 262144, 442368 | Grid geometry and SIMULATeQCD configurations; CUB/hipCUB call sites in #2902. ([S1][s1], [S27][s27], [S28][s28]) |
| DiffDVR; dynamic embeddings | 131072; 196608 | Image pixels, and the buckets of one table in the default configuration of the embedding benchmark (its configuration of 10 tables is in [Section 2.8](#28-additional-evidence-from-library-call-sites-2902)). ([S1][s1], [S33][s33], [S34][s34]) |
| Airbender trace columns | 2<sup>20</sup>-2<sup>23</sup>; representative L=2<sup>22</sup> | Library finite-field reductions, possibly strided or chunked. A contiguous float sum is only a layout proxy. ([S1][s1], [S29][s29], [S30][s30]) |

Sources: the references of each row; [#2902, workload survey][usage]; [CuPy issue][cupy]; [CCCL issue][small-sum].
[Table 6](#table-6) is a review of those sources, not a new independent measurement campaign.

**Strong benchmark anchors.**

- **CCCL #921.** A user reported about 1927 us for the CUB-backed sum of one million length-2 segments versus 56.4 us
  for a direct pairwise addition. This historical result motivates L=2 and M=1,000,000. It is not a claim about current
  CUB.
- **CuPy #8092.** It also provides an independently motivated fixed-N sweep.
- **The real conf5 matrix.** It gives a second exact (L,M) anchor without a synthetic fit. ([S2][s2], [S3][s3],
  [S4][s4])

The numerical lengths span several orders of magnitude, with many non-powers of two. This supports three complementary
selections:

- **Application anchors.** Documented pairs of L and M.
- **A logarithmic sweep.** It reveals trends.
- **Nearby boundary lengths.** Just below, at and just above a power of two. They expose alignment or tiling effects.

What this means for the oneDPL benchmarks:

- **N is derived.** The fixed-length benchmarks use L and M directly; N follows from their product.
- **Boundary cases stay separate.** Partial or empty trailing segments are separate boundary cases, not the regular
  performance suite.

### 2.8 Additional evidence from library call sites (#2902)

The survey [#2902][usage] complements the layout study rather than replacing it. [Table 7](#table-7) transcribes
selected reported configurations or estimates; it does not claim that a real application made a single call with exactly
these dimensions. Each row distinguishes the evidence and its consequence for the proposed benchmark. [Appendix
E](#appendix-e-real-uses-and-their-data) gives the uses and their data in more detail.

<a id="table-7"></a>**Table 7. Evidence from library call sites.** One row per application or piece of evidence of the
survey #2902: the reported dimensions or property and the consequence for the coverage.

| Application / evidence | Reported dimensions or property | Consequence for coverage |
|---|---|---|
| XGBoost ranking groups | Approx. N=20M, M=6000; median 2992, max 25360. Alternate: N=723412, M=6000; median 110, max 809. Custom tuple reduction. ([S1][s1], [S35][s35], [S52][s52], [S53][s53]) | Long and moderately long skewed segments, non-arithmetic accumulators (the accumulator is the value that holds the partial result of a segment). |
| CatBoost / Adult dataset | N=32561; 2-42 groups depending on feature. Native-country max 29170, median 55; max/N ~89.6 % (derived). Dispatch mean >=600. ([S1][s1], [S36][s36], [S37][s37]) | Motivates a dominant-segment stress case; dataset statistics do not prove a specific GPU launch. |
| GraphBLAST / soc-orkut | N ~210M, M ~3M, mean ~70, max ~27500. Benchmark dataset. ([S1][s1], [S38][s38], [S39][s39], [S40][s40]) | Larger heavy-tailed offsets layouts. |
| GraphBLAST / road_usa | N ~58M, M ~24M, mean ~2.4, max 9. Benchmark dataset. ([S1][s1], [S38][s38], [S39][s39], [S41][s41]) | Many short segments, high output and metadata traffic. |
| TensorFlow | Mean >=512 for the examined path, actual N/M unknown. ([S1][s1], [S42][s42], [S43][s43]) | Cover intermediate/long regimes, not a claim about their frequency. |
| JIDT | L=500-4000, M=151, float sum in a documented benchmark. ([S1][s1], [S20][s20], [S21][s21]) | Extended fixed-length anchors with modest M. |
| Dynamic embeddings | Survey derives L=13108, M=10, N=131080; int32 to int64. Equal-length benchmark layout, although the API accepts offsets. The single-table default of the same benchmark gives one segment of 196,608 buckets ([Section 2.7](#27-fixed-length-workloads-in-practice)). ([S1][s1], [S31][s31], [S32][s32]) | Extended equal-layout comparison and widening workload (the sum is accumulated in a wider type than the input); preserve derivation as reported by #2902. |

What this means for the oneDPL benchmarks:

- **A dispatch condition is not a frequency.** Do not infer runtime distributions from dispatch conditions.
- **Popularity is not a weight.** Do not assign production weights using repository stars or estimated launch counts;
  exclude test-only/dead paths as evidence of production demand.
- **Details.** See the #2902 survey for individual call-site details and limitations.
- **Not in the core.** The core stays at 54 layouts; these additional anchors are extended candidates until measured.

## 3. Offsets generator requirements

The offsets generator turns the description of a layout into the offsets that are passed to the algorithm:

- **Input.** One benchmark point: the input size N, the number of segments M or the target mean length, the distribution
  of the lengths (one fixed length, a uniform range or a histogram, optionally with one dominant segment), the order of
  the segments and a seed. [Table 8](#table-8) lists these controls.
- **Output.** An array of M+1 offsets: offset i is the position in the input at which segment i begins, the first offset
  is 0 and the last is N. With it come N, M and the diagnostics of the layout (the realized statistics and both
  histograms).
- **Reproducibility.** The same input always gives the same offsets, in the oneDPL and in the CUB build ([Section
  3.4](#34-offsets-generator-contract)).

The offsets generator is used **only by the offsets-based benchmark**. It creates explicit offsets for arbitrary
nonnegative lengths, including the special case of equal lengths. Fixed-length configuration is described in [Section
3.5](#35-two-benchmarks-shared-configuration-infrastructure). The design is a proposal motivated by the evidence in
[Section 2](#2-observed-segment-length-distributions).

Keep the input controls separate from the computed diagnostics. [Table 8](#table-8) lists the controls of the offsets
generator. For each control, it gives the empirical motivation and the initial choice.

<a id="table-8"></a>**Table 8. Controls of the offsets generator.** One row per control: the observation that motivates
it and the initial choice.

| Control | Empirical motivation | Initial choice |
|---|---|---|
| `N` | Reference input sizes span about 1M-69M ([S4][s4], [S5][s5]) | 2<sup>16</sup> and 2<sup>24</sup>, plus small and memory-limited cases; larger extended points |
| `M` or target mean | Means span 3-2634, and below 1 in event data ([S4][s4], [S5][s5], [S8][s8]) | Core means 0.25, 2, 4, 64, 1024, 4096; extended logarithmic sweep |
| `fixed(L)` | Regular and nearly regular layouts ([S4][s4]) | Exact length |
| `uniform(a,b)` | Narrow and moderate spread ([S4][s4]) | At mean 64, [48,80] and [1,127]; at 1024, [768,1280] |
| `histogram(length:weight)` | Zeros, multiple length scales, and long tails ([S4][s4], [S5][s5]) | Named exact-weight presets; vary weights and lengths in extended tests |
| `dominant_share` | A few segments may contain most elements ([S5][s5], [S1][s1], [S37][s37]) | 90 % in one segment; extended 50 %, 99 % |
| `order` | Equal histograms can have different runtimes ([Section 2.6](#26-empty-segments-and-ordering)) | Shuffle, cluster zeros; other orderings only if justified |
| `seed` | Reproducible permutation and sampling | Fixed core seed, extra seeds on demand |

### 3.1 Options for the benchmark data

The segment layouts can be provided in four ways ([Table 9](#table-9)). They were compared by five criteria:

1. **Real uses.** The data represent documented uses.
2. **Reproducible.** A layout is the same on every machine.
3. **Any size.** A layout can be measured at any size.
4. **No data files.** Nothing has to be delivered to the benchmark machines.
5. **Identical inputs for oneDPL and CUB.** Both can be given the same inputs.

<a id="table-9"></a>**Table 9. Options for the benchmark data.** One row per option: its strengths, its weaknesses and
the verdict.

| Option | Strengths | Weaknesses | Verdict |
|---|---|---|---|
| Distributions fitted to real data, as models of it | cheap, any size, easy to reason about | miss the irregular shapes of real data; the times of inputs drawn from fitted distributions differ from those of the real inputs ([Section 2.5](#25-limits-of-synthetic-modeling)) | not required; the presets isolate one characteristic each instead ([Section 3.3](#33-exact-synthetic-presets-and-diagnostics)) |
| Real files: the row offsets of matrices and graphs from public collections | real shapes, the common practice of the SpMV literature ([Appendix D](#appendix-d-review-of-existing-benchmarks-of-segmented-reduction)) | one size per file, hundreds of MB to download and convert, few kinds of applications | not in the routine suite; used to validate the coverage and on demand ([Appendix B](#appendix-b-real-data-files)) |
| Recorded workloads of applications, as planned for the CUB benchmarks ([Appendix D.5](#d5-real-workloads-in-the-cub-benchmarks)) | the exact data of the users | not public | not available |
| The offsets generator: segment layouts, each described by one line of text | any shape and size, reproducible from a seed, no data files, the same segments for oneDPL and CUB | imitates real data only up to its parameters | chosen for the offsets benchmark |

Only the offsets generator meets criteria 2 to 5:

- **Reproducible.** A layout is defined by one line of text that includes its seed.
- **Any size.** The same description works for 2<sup>16</sup> and for 2<sup>28</sup> elements.
- **No data files.** Nothing has to be downloaded, converted or stored.
- **Identical inputs for oneDPL and CUB.** The CUB counterpart of the benchmark is built on the same harness and the
  same generator.

It meets criterion 1 only in part. A generated layout reproduces what its parameters describe: the distribution of the
lengths, the empty segments, the order and a dominant segment. Whatever else a real input has is lost. The offsets
generator thus shares the weakness of any synthetic data: its times need not equal those of real inputs. Real data are
nevertheless not delivered to the benchmark machines for the routine suite, which runs generated layouts only. Instead,
the offsets benchmark can load the offsets of a layout from a file, in the format in which the offsets generator writes
its layouts ([Appendix B.1](#b1-file-format-of-the-segments)). A real layout can then be run where it is needed, e.g.
for the validation of [Section 6.2](#62-validate-coverage-before-finalizing-the-core).

### 3.2 Numerical calibration

For a discrete uniform distribution on [a,b], the mean is `(a+b)/2` and the variance is `((b-a+1)^2-1)/12`.

- **Presets at mean 64.** [48,80] gives CV 0.149 (within the observed narrow range 0.09-0.27); [1,127] gives CV 0.573
  (within the moderate range 0.55-0.72). The endpoints are chosen to keep the mean and M identical, not to fit
  particular matrices.
- **A second narrow distribution.** [768,1280] has mean 1024 and population CV 0.145. It fills the gap between means 64
  and 4096. It is motivated by the molecular-dynamics neighbor lists of the LAMMPS rhodopsin benchmark and the
  particle-flow candidates per CMS collision event (means 752 and 1606, CV 0.03 and 0.18 respectively). It is a
  representative intermediate scale, not a fit to either example. ([S9][s9], [S10][s10])

An empty share of 3/16 = 18.75 % lies within the observed 11.1-19.3 % range and allows exact counts. The high-empty
model uses 13/16 = 81.25 % and mean 0.25, close to the observed CMS example, not an exact fit. ([S4][s4], [S5][s5],
[S8][s8]) Encode zeros as histogram weights, not a redundant independent API parameter.

- **Short tail.** The short-tail model covers max/mean = 96, near the lower end of the observed long-tail regime.
- **Sparse extreme tail.** A sparse extreme-tail model covers 1500, near the upper end among the reference inputs, and
  has CV 8.31, close to the reported 8.16 of webbase-1M. Its other statistics need not match that dataset.
- **90 % dominant segment.** The 90 % dominant-segment case is a stress point motivated by the connected components of
  `web-Google` (97.73 % of the vertices in one component), not by the frequency of such cases. The CatBoost dataset
  example in [Section 2.8](#28-additional-evidence-from-library-call-sites-2902) supplies another concentration anchor
  (approximately 89.6 %). ([S4][s4], [S5][s5], [S1][s1], [S37][s37])

The presets of [Section 3.3](#33-exact-synthetic-presets-and-diagnostics) are not fitted to measured data. Their values
(lengths, ranges and weights) are proposed by this RFC, and their statistics (mean, CV, max/mean) are derived from these
values by arithmetic. The selected values of N are engineering starting points: they bracket many observed sizes and
show the overhead of a call (small N) as well as its throughput (large N). 2<sup>16</sup> is smaller than the input size
of every one of the 16 reference layouts and deliberately probes that regime. The regular suite is not a full Cartesian
product of presets and sizes.

### 3.3 Exact synthetic presets and diagnostics

All weighted histograms below specify `length:weight` with integer weights. [Table 10](#table-10) gives analytical
statistics before measurement; uniform CV is a population target. Exact histogram counts require M to be a multiple of
the sum of weights.

<a id="table-10"></a>**Table 10. Presets of the offsets benchmark.** One row per preset: its definition and its
analytical mean, CV and max/mean.

| Preset | Definition | Mean | CV | Max / mean |
|---|---|---:|---:|---:|
| fixed_64 | 64 | 64 | 0 | 1 |
| narrow | uniform 48-80 | 64 | 0.149 | 1.25 |
| broad | uniform 1-127 | 64 | 0.573 | 1.98 |
| fixed_4 | 4 | 4 | 0 | 1 |
| narrow_1024 | uniform 768-1280 | 1024 | 0.145 | 1.25 |
| heavy_tail | 4:48, 32:8, 128:7, 2752:1 | 64 | 5.326 | 43 |
| short_tail | 2:960, 16:48, 64:14, 128:1, 384:1 | 4 | 3.672 | 96 |
| extreme_tail | 2:22844, 8:9923, 6000:1 | 4 | 8.310 | 1500 |
| empty_pair | 0:3, 64:10, 128:3 | 64 | 0.612 | 2 |
| mostly_empty | 0:13, 1:2, 2:1 | 0.25 | 2.236 | 8 |
| fixed_2 | 2 | 2 | 0 | 1 |
| fixed_4096 | 4096 | 4096 | 0 | 1 |
| giant | one segment of 0.9 N, the other segments equal | 64 | 28.8 at N = 2<sup>16</sup>, 460.8 at N = 2<sup>24</sup> | 0.9 M (0.9 times the number of segments) |

The two orderings of `empty_pair` (shuffle, a random order, and cluster_zero, the same order with all empty segments
moved into one contiguous run) are two layouts of one histogram. `small_fixed_2` and `small_broad` are `fixed_2` and
`broad` at N = 1024 ([Section 4.2](#42-offset-based-segments)).

[Figure 6](#figure-6) shows the tails of selected presets: for every length, the share of the segments that are at least
that long.

<a id="figure-6"></a>![Synthetic length CCDF](figures/synthetic_ccdf.svg)

*Figure 6. Exact theoretical CCDFs for selected positive-length synthetic presets. These are stress models, not fitted
real-data curves. [Open the figure](figures/synthetic_ccdf.svg?raw=true) to see the value under the mouse pointer.*

[Figure 7](#figure-7) shows how the segments and the elements of the preset heavy_tail are spread over its lengths. The
horizontal axis is not a numeric scale: it has one position for each of the four lengths of the preset (4, 32, 128 and
2752).

<a id="figure-7"></a>![Synthetic heavy tail shares](figures/synthetic_heavy_tail.svg)

*Figure 7. In heavy_tail, 1.5625 % of segments hold 67.1875 % of elements. Max/mean and concentration are distinct
characteristics. [Open the figure](figures/synthetic_heavy_tail.svg?raw=true) to see the value under the mouse pointer.*

### 3.4 Offsets generator contract

The contract states what every layout of the offsets generator must satisfy and how each property is checked ([Table
11](#table-11)). The generator takes one validated point of the offsets benchmark and produces an ordered array of M+1
offsets, with N, M and the diagnostics ([Section 3](#3-offsets-generator-requirements)). It works with the segment
lengths internally; the algorithm receives only the offsets. A real layout can be loaded from a file instead of being
generated ([Appendix B.1](#b1-file-format-of-the-segments)).

<a id="table-11"></a>**Table 11. Contract of the offsets generator.** One row per required property: the check that
accepts it.

| Required property | Acceptance check |
|---|---|
| Exact N and M | Offsets size M+1, nondecreasing, first 0, last N |
| Exact histogram | Integer counts proportional to the weights; reject an M that is not a multiple of the sum of the weights |
| Uniform | Bounds respected after the scaling to N; report the realized CV and extrema |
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
- **Integer arithmetic is possible.** The primitives of [Section 3](#3-offsets-generator-requirements) allow it: the
  lengths are scaled to the sum N in exact integer arithmetic, so that every length is the floor or the ceiling of its
  exact share.
- **The prototype result.** In the prototype, an independent Python implementation of the generator and builds with
  several compilers gave byte-identical layouts; a self-check compares the hashes of a set of test layouts with built-in
  values, and the runner (the script that starts the benchmark binaries and collects their results) skips the generated
  layouts when the check fails.
- **The CUDA build.** Built by the CUDA compiler, the generator passes the same self-check.

The primitives are built by these rules:

- **Uniforms.** Draw the lengths of a uniform independently within its bounds, then scale them to the sum N in integer
  arithmetic, as described above, keeping every length within the bounds. The mean N/M is then exact; the realized CV is
  reported.
- **Histograms.** Use exact integer histogram counts for the core. Reject an M that is not a multiple of the sum of the
  weights rather than silently changing the last segment.
- **Dominant segment.** The dominant segment gets `dominant_share * N` elements, rounded; the remaining elements are
  distributed evenly over the other segments.
- **`cluster_zero`.** For `cluster_zero`, start from the shuffled layout and move all empty segments into one contiguous
  run, keeping the order of the other segments.
- **Varying the empty share.** Since `mean = (1 - empty_share) * mean_positive`, where `mean_positive` is the mean
  length of the non-empty segments, varying the share of empty segments at fixed N and M requires changing the positive
  lengths.
- **Optional extensions.** Fitting arbitrary real layouts and further distribution primitives are optional extensions.

### 3.5 Two benchmarks, shared configuration infrastructure

The offset-based and fixed-length overloads have separate benchmarks: separate executables, or separate registrations in
one executable, each with its own configuration file. The two benchmarks share parsing, parameter expansion, size
checks, value generation, correctness checking, timing and reporting. They do **not** share a runtime mode that selects
how the segments are produced: each benchmark has one way only. The fixed-length benchmark takes `len` and `m` directly
from its configuration and computes `n = len * m` with a multiplication that is checked for overflow. It allocates no
array of offsets or lengths.

<a id="table-12"></a>**Table 12. Responsibilities of the two benchmarks.** One row per responsibility: how the offsets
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

Examples of configurations of the offsets benchmark:

```text
# segment_regions.txt (offsets benchmark)
narrow: n=2^16,2^24 uniform=48:80
fixed_4: n=2^17,2^24 len=4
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

[Appendix C](#appendix-c-proposed-configuration-files) gives complete proposed configuration files for the core sets,
`segment_regions_core.txt` and `segment_regions_fixed_core.txt`, the core subsets of the two files above.

### 3.6 Reproducibility and integration

This section lists what a benchmark checks before it allocates its input, what it records for every point so that a
result can be reproduced, and how the benchmarks fit into the existing suite.

Checks before the allocation:

- **Fixed-length points.** L and M are positive, and N = M * L is computed with a check for overflow.
- **Offsets points.** The number of offsets is M+1.
- **All points.** The index ranges, the memory limits and the representability of the sizes in the types used.
- **Boundary cases.** Cases such as L=0, M=0, incomplete final segments and excess output segments belong in
  API-specific correctness and boundary tests according to the agreed semantics of RFC #2848 ([S48][s48]). They must not
  appear among the regular measurements through silent rounding of the parameters.

Every point records:

- **Layout identity.** The generator version and the layout hash ([Section 3.4](#34-offsets-generator-contract)) for an
  offsets point, and the canonical identifier (L, M) for a fixed-length point.
- **Statistics.** N, M, the mean, the CV, the extrema, the share of empty segments, the longest run of empty segments,
  the histograms of the segments and of the elements, and the concentration of the elements, as applicable. For a
  fixed-length point the statistics are computed from L and M.
- **Seeds.** Two seeds, recorded separately so that either can be changed without the other: the seed of the layout,
  from which the offsets generator draws the lengths and their order, and the seed of the values, from which the input
  values are generated. A fixed-length point has only the seed of the values.

A/B comparisons (the old and the new implementation on the same input) and comparisons of the two overloads must use
identical values and identical segment boundaries.

Integration into the existing suite:

- **Reuse.** Reuse the region files (the configuration files of the benchmarks, `segment_regions*.txt`), the runner
  option `-g` (it selects the region file), `segment_generator.hpp` and `seggen` of the prototype ([Section
  3.7](#37-implementation-status)) where practical. Refactor common parsing/expansion only if necessary.
- **Outside the measured interval.** The generation of the input and of the offsets (offsets benchmark only), the
  transfers, the allocations made by the benchmark and the verification against a reference take place outside the
  measured interval; the costs inside the algorithm stay included.
- **Status of the details.** The implementation details of the prototype are outside this RFC; the configuration syntax
  shown in [Section 3.5](#35-two-benchmarks-shared-configuration-infrastructure) is illustrative and is fixed with the
  implementation.

### 3.7 Implementation status

[Table 13](#table-13) gives the state of every part that the two benchmarks need. A part is in one of three states: it
exists in the oneDPL benchmark suite, it exists in a prototype that is not merged, or it is new, i.e. still to be
written. The suite has the runner, the measurement harness and a benchmark of the key-based `reduce_by_segment`;
everything else is in the prototype or is new.

<a id="table-13"></a>**Table 13. Implementation status.** One row per area: its status.

| Area | Status |
|---|---|
| Offsets generator (`segment_generator.hpp`, `seggen`) | Unmerged prototype; to be reduced to the primitives of [Section 3](#3-offsets-generator-requirements) and then checked again for identical offsets in the oneDPL and CUB builds ([Section 3.4](#34-offsets-generator-contract)). Writing a layout to a file ([Appendix B.1](#b1-file-format-of-the-segments)) is new |
| Common configuration infrastructure | In the prototype: parsing and expansion of the region files; to be shared by the two benchmarks |
| Offsets benchmark, oneDPL and CUB | Unmerged prototype; it can load a layout from a file ([Appendix B.1](#b1-file-format-of-the-segments)) |
| Fixed-length benchmark, oneDPL and CUB | Unmerged prototype; it takes L and M directly, generates only the values and allocates no offsets |
| Core configuration files | The prototype has files of an earlier set of points; files for the 30 + 24 points of [Appendix C](#appendix-c-proposed-configuration-files) in the syntax of the parser are new |
| Measurement harness | Exists: warm-up, target time, cold and warm builds. It differs from the target protocol in two things: the reported median still includes the warm-up calls, and the cold build writes the buffer that it goes through before every call to evict the input from the cache, instead of reading it ([Section 5](#5-measurement-methodology), [Appendix F.1](#f1-measurement-protocol)) |
| Runner and reporting | The runner exists. In the prototype: its options for the region file, for a timeout and for a strict exit status (a failed or skipped run fails the whole run). New: the selection of the core or the extended set, the matching of the results by layout identifier, and the results per family |
| Validation | New: coverage, with real data as an option ([Section 6.2](#62-validate-coverage-before-finalizing-the-core)), optimization sensitivity ([Section 6.3](#63-sensitivity-and-redundancy-study)), elapsed suite cost ([Section 6.4](#64-suite-cost)) |

Which sets run weekly, which in the A/B runs of a change, which locally and which on demand is not decided here: it is
decided together with the time budget, from the measured elapsed time ([Section 6.4](#64-suite-cost)), not from the
number of layout points.

## 4. Proposed core benchmark inputs

This section proposes the inputs of the core: the comparisons that the core must allow ([Section
4.1](#41-controlled-comparisons)), the points of the offsets benchmark ([Section 4.2](#42-offset-based-segments)) and of
the fixed-length benchmark ([Section 4.3](#43-fixed-length-segments-parameters-and-core-selection)), and the optional
coverage beyond the core ([Section 4.4](#44-extended-and-real-data-coverage)). The core has 54 points: 30 of the offsets
benchmark and 24 of the fixed-length benchmark.

### 4.1 Controlled comparisons

A controlled comparison changes one property of the input and keeps the others, so that a difference of the times can be
attributed to that property. Choose such matched pairs before adding more combinations. A change of one property may
force a change of another: e.g. with more empty segments at the same N and M the other segments are longer. [Table
14](#table-14) states for every question what is changed and what really stays constant.

<a id="table-14"></a>**Table 14. Controlled comparisons.** One row per question: what is changed and what is held
constant.

| Question | Change | Hold constant |
|---|---|---|
| Scale | N and M proportionally | Target mean and shape; exact multiset proportions for histograms |
| Mean length | Mean and hence M | N and comparable shape, where feasible |
| Spread | fixed_64, narrow, broad (mean 64) | N, M, type, operation |
| Tail | fixed_4, short_tail, extreme_tail | N, M, mean 4 |
| Empty fraction | fixed_64 versus empty_pair | N, M; the non-empty segments are longer to make up for the empty ones |
| Ordering | shuffle versus cluster_zero | Exact multiset of the lengths, N, M; the relative order of the non-empty segments |
| Concentration | giant versus fixed_64 | N, M; tail and spread also change |

The last comparison, of the concentration, changes several correlated statistics at once, so it does not isolate the
effect of CV or of max/mean. Use further matched histograms in extended experiments if separation is necessary.

### 4.2 Offset-based segments

This subsection lists the benchmark points of the offsets overload. Each row of [Table 15](#table-15) gives one
reporting family, the presets in it, and the number of elements N at which they are run. Where a row says "each", every
preset of the row is run at each listed N. The notes below the table explain the choice of N.

<a id="table-15"></a>**Table 15. Core points of the offsets benchmark.** One row per reporting family: its presets and
the input sizes N at which they run.

| Family | Presets | N (elements) |
|---|---|---|
| Regular | fixed_2, fixed_64, fixed_4096 | 2<sup>16</sup>, 2<sup>24</sup> each |
| Regular / tail control | fixed_4 | 2<sup>17</sup>, 2<sup>24</sup> |
| Variable spread | narrow, broad, narrow_1024 | 2<sup>16</sup>, 2<sup>24</sup> each |
| Skewed / long tail | heavy_tail | 2<sup>16</sup>, 2<sup>24</sup> |
| Skewed / short tail | short_tail | 2<sup>17</sup>, 2<sup>24</sup> |
| Skewed / extreme tail | extreme_tail | 2<sup>17</sup>, 2<sup>24</sup> |
| Empty / ordering | empty_pair (two orderings) | 2<sup>16</sup>, 2<sup>24</sup> each |
| Empty / output-heavy | mostly_empty | 2<sup>16</sup>, 2<sup>20</sup> |
| Dominant segment | giant (mean 64, 90 % in one segment) | 2<sup>16</sup>, 2<sup>24</sup> |
| Small call | small_fixed_2, small_broad (fixed_2 and broad) | 1024 each |

**30 offset-based points.** Notes on the choice of N and on reporting:

- **Lower N for fixed_4, short_tail and extreme_tail.** These three presets share the lower N of 2<sup>17</sup>, so that
  they can be compared with one another (the tail comparison of [Table 14](#table-14)). The preset fixed_4 therefore
  joins the mean-length comparison of the regular presets only at N = 2<sup>24</sup>.
- **Why 2<sup>17</sup>.** One repetition of the histogram of extreme_tail has 32768 segments and 131072 elements, so
  2<sup>17</sup> is the smallest N at which its weights are exact. The largest length of extreme_tail remains 6000 as N
  grows; the number of rare tail segments scales with M.
- **Upper N of mostly_empty.** The upper N of mostly_empty is 2<sup>20</sup>, not 2<sup>24</sup>: with a mean of 0.25
  the number of segments is M = 4N, and the smaller N limits the memory of the offsets and of the output.
- **Small-call points.** Group the small-call points separately in reporting.
- **Mean 1024.** For narrow_1024 (mean 1024), the smaller N gives 64 segments and the larger N gives 16384; this probes
  both limited and abundant inter-segment parallelism. Include fixed_1024 at the same sizes in the extended set if a
  matched spread comparison is needed.
- **Real data.** [Table E2](#table-e2) maps the families of real data to these presets.

The same shapes are grouped in four ways in this document, each for its own purpose:

- **Classes of [Section 2.2](#22-classes-of-the-reference-distributions-and-their-typical-members).** They group the
  reference distributions by their statistics.
- **Families of [Table E2](#table-e2).** They group the real data by where it occurs.
- **Reporting families above.** They group the presets.
- **Rows of the template of [Section 6.3](#63-sensitivity-and-redundancy-study).** They combine reporting families.

[Table 16](#table-16) relates the four.

<a id="table-16"></a>**Table 16. The reporting families and the other groupings.** One row per reporting family of the
offsets benchmark, or several with the same mapping: the class of [Section
2.2](#22-classes-of-the-reference-distributions-and-their-typical-members) that its presets represent, the family of
[Table E2](#table-e2), and the row of the template of [Section 6.3](#63-sensitivity-and-redundancy-study).

| Reporting family | Class ([Section 2.2](#22-classes-of-the-reference-distributions-and-their-typical-members)) | Family ([Table E2](#table-e2)) | Row of [Section 6.3](#63-sensitivity-and-redundancy-study) |
|---|---|---|---|
| Regular; Regular / tail control | One length | Fixed length | Regular short / fixed (fixed_2, fixed_4, fixed_64); Intermediate / long length (fixed_4096) |
| Variable spread | Narrow (narrow, narrow_1024); Moderate spread (broad) | Narrow; Moderate spread | Narrow / broad (narrow, broad); Intermediate / long length (narrow_1024) |
| Skewed / long tail; Skewed / short tail | Heavy tail | Heavy tail with hubs | Heavy / extreme tail |
| Skewed / extreme tail | Extreme tail | Heavy tail with hubs | Heavy / extreme tail |
| Empty / ordering | none: an empty share of 11 % to 37 % occurs across the classes | Many empty segments | Empty / clustered |
| Empty / output-heavy | Mostly empty | Many empty segments | Empty / clustered |
| Dominant segment | Dominant segment | A few long or giant segments | Dominant segment |
| Small call | none: a size, not a shape | Small inputs | none; reported separately |

### 4.3 Fixed-length segments: parameters and core selection

On a layout whose segments all have one length, a call of a fixed-length overload differs from a call of the offsets
overload in three ways:

- **No offsets are read.** The call moves `(M + 1) * sizeof(offset_type)` fewer bytes than the offsets overload
  (`B_fixed` and `B_offsets` of [Appendix F.4](#f4-metrics-and-reporting)); for L = 1 with `float` values and 32-bit
  offsets `B_fixed` is two thirds of `B_offsets`.
- **The bounds of a segment are computed from its index,** so no work-item has to search for the segment of an element,
  and all segments have the same length, so the work of the segments is balanced.
- **The mapping can be chosen on the host,** before the launch, from M and L. RFC #2848 names four mappings: a
  work-item, a sub-group, a work-group or several work-groups per segment ([S48][s48]). The fixed-size overload of CUB
  has the same four: a thread, a warp or a block per segment, and for a segment of at least the tile of a block two
  passes with several blocks per segment ([S51][s51]).

The benchmark therefore covers lengths for every mapping and compares the fixed-length overloads with the offsets
overload on the same layouts, which shows what the known length gains.

Use `L` and `M` as independent controls. `N=M*L` is derived.

- **L** controls the work per output element and the room for parallelism inside a segment.
- **M** controls the number of independent reductions and the size of the output.
- **Changing M at fixed L changes N as well.** A fixed-N sweep changes L and M together, so neither sweep alone isolates
  all effects.

The points can be selected in four ways ([Table 17](#table-17)).

<a id="table-17"></a>**Table 17. Ways to select fixed-length points.** One row per selection: the question it answers
and how to run it.

| Selection | What it answers | How to run |
|---|---|---|
| Application anchor | Are important documented layouts covered? | Use observed (L,M) where available; otherwise choose a representative M and state it. |
| Fixed-N sweep | How do different segment lengths behave at the same input volume? | N=2<sup>16</sup> and 2<sup>24</sup>; L=2<sup>k</sup> for 0<=k<=22 where L divides N; M=N/L. |
| Fixed-L sweep | How do parallelism and total work scale for a given segment length? | L selected from core; M=1, 4, 16, 64, 256, 1024, 4096, ... subject to memory and time budget. |
| Boundary sweep | Do small changes in length cause performance cliffs? | L=2<sup>k</sup>-1, 2<sup>k</sup>, 2<sup>k</sup>+1 (e.g. 7/8/9, 31/32/33, 63/64/65, 255/256/257); hold M constant. |

Core points are a compact initial subset, not the Cartesian product of these axes.

- **Anchors and powers of two.** An application anchor is a pair (L, M) taken from a documented use; its length is often
  not a power of two (7, 39, 150, 32,000 and 128,256 in the core). Lengths that are powers of two are added as a regular
  scale, on which the results of different lengths can be compared.
- **Boundary experiments.** They are device-independent stress tests, not copies of dispatch thresholds from PR #2951
  ([S50][s50]).
- **Non-power-of-two L in a fixed-N comparison.** Either choose an N that every compared L divides, or report the exact
  N=M*L of every point; never silently truncate a segment.
- **Sources of the anchors.** [Appendix E.3](#e3-uses-of-segments-of-one-length) lists the documented uses behind the
  application anchors.

<a id="table-18"></a>**Table 18. Core points of the fixed-length benchmark.** One row per length L: its small and its
large or anchor number of segments M, and the basis for including it.

| L | Small M | Large / anchor M | Basis for inclusion |
|---:|---:|---:|---|
| 1 | 64 | 16,777,216 | CuPy sweep; minimal reduction work per output ([S2][s2]) |
| 2 | 64 | 1,000,000 | Exact published CCCL #921 reproducer ([S3][s3]) |
| 7 | 64 | 1,048,576 | 3D stencil length; representative grid size ([S7][s7]) |
| 32 | 64 | 524,288 | CuPy power-of-two sweep; scale/alignment reference ([S2][s2]) |
| 39 | 64 | 49,152 | Exact conf5 matrix layout ([S4][s4]) |
| 150 | 64 | 65,536 | Sequencing reads; proposed batch size ([S16][s16], [S17][s17]) |
| 512 | 64 | 8,192 | Quadrature / AIHWKit scale; CEED benchmark size ([S1][s1], [S18][s18], [S19][s19], [S22][s22]) |
| 1,024 | 64 | 16,384 | MindSpore path condition and intermediate sweep point ([S1][s1], [S23][s23], [S2][s2]) |
| 4,096 | 64 | 2,048 | LLM normalization; model dimension, representative token batch ([S24][s24], [S26][s26], [S55][s55]) |
| 32,000 | 1 | 64 | Vocabulary-sized rows; illustrative batches ([S25][s25]) |
| 128,256 | 1 | 64 | Larger vocabulary; illustrative batches ([S25][s25]) |
| 4,194,304 | 1 | 4 | Trace-column scale; memory-bounded stress points ([S1][s1], [S29][s29], [S30][s30]) |

**24 fixed-length core points.** What the points rest on, and what they do not show:

- **Anchors and other M values.** The exact documented anchors are the CuPy sweep at L=1 and 32, the CCCL L=2
  reproducer, conf5, and the CEED L=512 benchmark configuration; other M values are representative choices or
  application-scale configurations, not measured production calls. ([S2][s2], [S3][s3], [S4][s4], [S19][s19])
- **L=1024.** It is the threshold of a code path (the MindSpore condition of [Table 18](#table-18)), not evidence that
  this exact length is frequent.
- **Points of L = 4,194,304.** These are trace columns of the Airbender prover. The points deliberately use fewer
  columns (M = 1 and 4) than the cited proof tree of 12 to 192 columns; a larger point at M=12 or 96 belongs to the
  extended set and is run only where the memory allows.
- **Vocabulary and normalization cases.** They show that such layouts exist, not that those applications reduce them by
  a sum.
- **Small M of 64.** It is one value for all lengths up to 4096: like the 64 segments of the offsets points of mean 1024
  at N = 2<sup>16</sup> ([Section 4.2](#42-offset-based-segments)), it probes limited inter-segment parallelism. It is a
  chosen value, not a documented one.
- **Longer lengths.** The longer lengths take M = 1 as their small point.

[Figure 8](#figure-8) shows the proposed core configurations as points (L, M), together with the lines of the fixed-N
sweeps.

<a id="figure-8"></a>![Fixed-length workload parameter space](figures/fixed_parameter_space.svg)

*Figure 8. Proposed core configurations (L,M) and fixed-N sweep lines. The points are planned benchmark configurations,
not observed production frequencies. Both axes are logarithmic. [Open the
figure](figures/fixed_parameter_space.svg?raw=true) to see the value under the mouse pointer.*

Compare the fixed-length results as follows:

- **M=1.** Compare with the ordinary `reduce` where the operation, the initial value, the data and what is timed are
  equivalent.
- **Fixed-length CUB.** Compare fixed-length oneDPL with fixed-length CUB where available.
- **Offsets overload.** Compare the fixed-length overload of oneDPL with its offsets overload on identical segment
  boundaries; the offsets overload reads the array of offsets in addition, by design.
- **Offsets computed on the fly.** Runs of the offsets overload with offsets that an iterator computes ([Section
  3.5](#35-two-benchmarks-shared-configuration-infrastructure)) are reported separately.
- **Reporting families.** Group fixed results into short (L<=32), medium (32<L<=4096) and long (L>4096) reporting
  families; these are not dispatch thresholds.
- **Why these bounds.** The bounds are chosen so that every family has several core points (8, 10 and 6 of the 24): 32
  is the upper bound of the first class of lengths of [Table E3](#table-e3) (1 to 32: a work-item per segment, or
  several segments per sub-group), and 4096 is the longest core length that is run with many segments (the longer core
  lengths have at most 64).

### 4.4 Extended and real-data coverage

This subsection lists the axes that go beyond the core points of [Section 4.2](#42-offset-based-segments) and [Section
4.3](#43-fixed-length-segments-parameters-and-core-selection). Each row of [Table 19](#table-19) names an additional
axis and gives the reason for it or what it covers. These axes are optional.

<a id="table-19"></a>**Table 19. Extended coverage.** One row per additional axis: what it covers and the reason for it.

| Additional axis | Content and reason |
|---|---|
| Mean / N sweeps | Cover transition regions and reference sizes up to 69M; add larger GraphBLAST-scale points if memory permits. ([S4][s4], [S5][s5], [S1][s1], [S38][s38]) |
| Fixed-length sweeps and application anchors | L=2<sup>0</sup>..2<sup>22</sup> at fixed N; fixed-L M sweeps; boundary triplets; E3SM (L=72, M=21,600), JIDT (L=500/1000/2000/4000, M=151), L=137, 768, 1536, 8192, dynamic embeddings (L=13,108, M=10), and larger QCD/trace layouts, subject to budget. ([S14][s14], [S15][s15], [S24][s24], [S55][s55], [S1][s1], [S21][s21], [S32][s32]) |
| Tail weights and lengths | Separate extreme maximum from element concentration; extend to max/mean >1500, which four real distributions exceed considerably ([Section 2.2](#22-classes-of-the-reference-distributions-and-their-typical-members)) |
| Empty fraction and order | Empty shares of about 12 %, 18 % and 83 %; runs of empty segments of a limited length, long segments placed together, correlated neighboring lengths |
| Real layouts | Run the original reference layouts, loaded from files ([Appendix B.1](#b1-file-format-of-the-segments)); keep the checksums of the data and the records of their license and origin |
| Type / operation | Selected mixed precision, wider types and nontrivial operations motivated by #2902. ([S1][s1]) |

How to proceed with the extended set:

- **Start small.** There is no requirement to implement every optional control up front. Start with the primitives
  fixed, uniform, histogram and dominant segment and with the two orderings.
- **Add on evidence.** Add further primitives only if real-data validation reveals missing behavior.
- **No random sampling in the core.** Avoid Latin hypercube sampling (a scheme that spreads random sample points evenly
  over the parameter space) in the core.
- **Supporting material.** The real-data files ([Appendix B](#appendix-b-real-data-files)) and the region files of the
  prototype remain supporting material.

## 5. Measurement methodology

Measure **one completed algorithm call** on data that are already on the device. This includes the cost visible to the
caller, rather than only the throughput of the main kernel (the function that runs on the device). [Appendix
F](#appendix-f-measurement-methodology-in-detail) details the methodology; where this section and [Appendix
F](#appendix-f-measurement-methodology-in-detail) differ, this section applies. [Table 20](#table-20) lists the
decisions of the protocol with their reasons; the rules after it say how the existing harness is used and what is
compared with what.

<a id="table-20"></a>**Table 20. Decisions of the measurement protocol.** One row per decision: its rationale.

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
  the reported median ([Section 3.7](#37-implementation-status)). If the sample count is insufficient (the candidate
  procedure of [Appendix F.5](#f5-how-results-are-judged) uses a minimum of 10 timed calls), remeasure with a suitable
  time budget or report an inconclusive result; do not infer a regression from the sample count alone.
- **Cold and warm cache.** Use cold-cache measurements as the primary regular protocol, with warm-cache measurements as
  a separate diagnostic on selected points ([Section 6.2](#62-validate-coverage-before-finalizing-the-core)). The cache
  state of the primary measurements is one of the requested decisions ([Section 1.1](#11-decisions-requested)).
- **Eviction.** The eviction is the flush of the cache before a cold call. Record its method and the size of its buffer,
  finish it before the timing starts, and avoid the bias of the write-back of modified lines where possible (a flush
  that writes leaves modified lines in the cache, and the timed call pays for writing them back to memory).
- **Reading flush.** A flush that reads its buffer avoids that bias and is preferred, but it is not required: the
  existing harness writes the buffer, and the change that reads it is not merged yet ([Appendix
  F.1](#f1-measurement-protocol)).
- **What eviction does not do.** Cache eviction aims to remove the input from the cache and to keep the write-back of
  modified lines out of the timed call; it does not guarantee a particular state of the cache, and it does not make the
  cold and the warm times of an input larger than the cache equal: these are expected to be close, not equal ([Appendix
  F.1](#f1-measurement-protocol)). Do not claim that cache eviction guarantees every access misses or makes devices
  directly comparable.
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
  with its own benchmark ([S51][s51]).
- **Role of CUB.** CUB is a useful external reference on a comparable NVIDIA device, not a universal acceptance
  threshold across different hardware.
- **Timing kind.** Do not mix times measured on the host until completion with times of the kernels alone measured by
  device events ([Appendix D.8](#d8-how-the-libraries-measure-segmented-reduction)).
- **Key-based comparisons.** Comparisons with the key-based `reduce_by_segment` require equivalent layouts; a reduction
  by keys cannot represent empty segments.

### 5.1 Types and operations: a separate benchmark axis

The core of [Section 4](#4-proposed-core-benchmark-inputs) varies only the layout of the segments. The [#2902
survey][usage] shows that real uses also differ in the types of the input values, of the accumulator and of the result
(e.g. `int32` values summed into `int64`) and in the operation. These form a separate axis of the benchmark. Keep the
type and the operation in the settings of the benchmark, not in the offsets generator or in the configuration of the
fixed-length layouts. A value seed is independent of the offsets layout seed. [Table 21](#table-21) proposes extended
cases; they depend on the support of the API and of the backend and are not combined with every one of the 54 core
layouts.

<a id="table-21"></a>**Table 21. Type and operation coverage.** One row per piece of evidence of the survey #2902: the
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
- **Count.** Additional type/operation configurations are extended measurements, not part of the 54 core layout count.

## 6. Evaluation and adoption

This section says what is reported for every point and for a change, how a regression is judged ([Section
6.1](#61-regression-policy)), how the coverage of the core is validated (Sections
[6.2](#62-validate-coverage-before-finalizing-the-core) and [6.3](#63-sensitivity-and-redundancy-study)), what the suite
costs ([Section 6.4](#64-suite-cost)) and which decisions are requested ([Section 6.5](#65-proposed-decision)).

For every point report the latency T, the throughputs in elements per second (N/T) and in segments per second (M/T), the
number of samples and their spread, the identifier or the hash of the layout, N, M, the type, the operation, the cache
mode, the device and the revision of the software. The throughputs are computed from T; they are not additional
independent measurements.

The speedup of a change is `S = T_old / T_new`, the ratio of the old time to the new time on the same device, with the
same workloads and the same protocol.

For a family of k points, report the geometric mean `G = exp(sum(log(S_i)) / k)`. The families are:

- **Offsets overload.** The rows of [Table 15](#table-15) ([Section 4.2](#42-offset-based-segments)).
- **Fixed-length overloads.** The short, medium and long reporting families of [Section
  4.3](#43-fixed-length-segments-parameters-and-core-selection).

Report the following:

- **Every point.**
- **The geometric mean of every family.**
- **The overall geometric mean.** It gives equal weight to each core point within each overload.
- **The largest individual slowdown.** It is `max(T_new/T_old - 1)`.

Do not combine cache modes, devices or overloads into one score. The aggregate describes the chosen points; it is not
weighted by how often the layouts occur in production.

### 6.1 Regression policy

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
  basis of the report described below, and no numerical bound decides automatically.

What is required:

- **Required protocol.** Sections [5](#5-measurement-methodology) and [6](#6-evaluation-and-adoption) define the
  required initial measurement and reporting protocol.
- **[Appendix F](#appendix-f-measurement-methodology-in-detail) is optional.** The statistical procedure in [Appendix
  F](#appendix-f-measurement-methodology-in-detail) is an optional candidate for future automation and does not impose
  acceptance gates or mandatory A/A rounds on the initial implementation.
- **Baseline.** The baseline is the version that a change is compared with. For the first fixed-length implementation,
  use the offsets overload on identical regular layouts as the baseline; subsequent changes use the previous
  implementation of the same overload.

Performance regressions are evaluated against the baseline on the same device. Cross-device comparisons with CUB are
descriptive only. Cross-device normalization (the scaling of the results of one device to another) is outside the scope
of the initial proposal.

The report of a change contains every measured workload, the geometric means per family and per overload for the core
points, and the worst individual slowdown. Extended sweeps are diagnostic and do not enter the core aggregate or initial
acceptance gates. Fixed-length families are reported separately even if no family-specific numerical gate is used.

A gain in one family must not automatically compensate for a loss in another. For example, 1.30x on one family and 0.85x
on another give a geometric mean of about 1.05x if equally weighted, despite a 17.6 % increase in time in the second
family. The results per family and the worst regression show such a case.

### 6.2 Validate coverage before finalizing the core

This section describes how to check, before the core is finalized, that it covers the performance behavior of real data.
[Table 22](#table-22) lists five steps and the evidence that each step requires. Steps 1 and 2 check the setup and the
timings. Steps 3 and 4 compare the core with the original reference layouts and with implementation variants. Step 3 is
optional: it needs the real files, which are not part of the routine suite ([Appendix B](#appendix-b-real-data-files)),
and it does not hold up the core. Step 5 changes the suite if needed. The text after the table says what counts as
validated coverage.

<a id="table-22"></a>**Table 22. Steps of the validation of the coverage.** One row per step: the evidence it requires.

| Step | Evidence required |
|---|---|
| 1. Setup checks | Offsets generator: exact N and M, valid offsets, reproducibility, and the same multiset of lengths in the two layouts of the ordering pair (empty_pair). Fixed-length benchmark: validated L and M, N=L*M checked for overflow, no allocation of offsets. Both: the same values and the same segment boundaries in the comparisons of the two overloads. |
| 2. Baseline runs | Stable timings and the measured elapsed time of the suite on the supported devices |
| 3. Real-data validation (optional) | Where the real files are available, compare the ratios of the old time to the new time on the original reference layouts and on the synthetic families; investigate regressions or performance regimes not reproduced by the core |
| 4. Optimization experiments | Evaluate implementation alternatives or disable optional optimizations; record which workloads distinguish them |
| 5. Review the suite | Add or replace points if they expose a practically relevant missed behavior; remove redundant points only with evidence |

The validation target is **coverage of performance behavior**, not a requirement for a synthetic point to match the
absolute runtime of a particular real layout. A similar response to a change (the ratio of the old time to the new time)
on a few implementations is evidence, not proof of universal equivalence.

The core can be finalized ([Section 6.5](#65-proposed-decision)) when the setup checks of step 1 pass and the baseline
runs of step 2 are done. The coverage is considered validated on real data when step 3 has been run and the following
holds for the implementation changes of steps 3 and 4.

For each practically significant performance regression observed on a reference workload, at least one relevant core
point should exhibit a regression that is distinguishable from measurement noise and sufficiently large to trigger
investigation. Exact agreement in the magnitude of the regression is not required. Validate this property across several
relevant implementation changes and devices. Treat inconclusive measurements as insufficient evidence of coverage.

The terms and the scope of this requirement are the following:

- **Reference workload.** A reference workload is one of the original reference layouts of step 3.
- **Relevant core point.** A core point is relevant when its preset covers one of the families to which the reference
  workload belongs ([Table E2](#table-e2) lists the reference inputs and the presets of every family).
- **Missed regime.** A reference workload without such a point shows a regime that the core misses and leads to step 5.
- **Scope.** This is a requirement on the validation of the coverage, not an automated acceptance gate; the regression
  policy of [Section 6.1](#61-regression-policy) is unchanged.

**Fixed-length core.** Validate the fixed-length core independently using documented (L, M) anchors and selected length,
segment-count and boundary sweeps. Verify that the core detects practically meaningful performance responses to
applicable implementation variants, including vectorization and alternative mappings of work-items, sub-groups and
work-groups to segments. No increase of the core is required before the results of this validation are available.

**Sufficiency argument.** That the 54 points are sufficient cannot be proved: sufficiency is relative to the real data
and to the implementations considered, and a future implementation may change its behavior between two core points. The
proposal therefore states the claim, gives the part of the argument that can be checked before any measurement, and
names the known gaps.

- **Claim.** The core is sufficient for a set of reference workloads and a set of implementation changes when, for each
  practically significant regression that a change causes on a reference workload, at least one relevant core point
  exhibits a regression that is distinguishable from measurement noise and sufficiently large to trigger investigation
  (the criterion above). Measurements can refute this claim; they cannot establish it for all implementations.
- **Coverage by design.** Each of the five workload properties of [Section 1](#1-motivation-and-scope) is varied by at
  least one matched comparison of [Section 4.1](#41-controlled-comparisons). Each of the seven classes of reference
  distributions has a preset that represents it by the statistic that defines the class ([Table 3](#table-3)). Each
  reporting family of the fixed-length benchmark has core points at two numbers of segments ([Section
  4.3](#43-fixed-length-segments-parameters-and-core-selection)). [Table 23](#table-23) compares the ranges of the
  statistics.
- **Empirical check.** The validation above, where step 3 is run, tests the claim on the reference inputs; the
  sensitivity study of [Section 6.3](#63-sensitivity-and-redundancy-study) tests it on several implementation variants,
  and for the fixed-length core on its documented anchors and sweeps.

<a id="table-23"></a>**Table 23. Ranges of the statistics: the reference distributions and the core presets.** One row
per statistic: its range over the 39 reference distributions of [Table E5](#table-e5) (for the input size, over the 16
reference inputs of [Table 2](#table-2)), its range over the presets of the offsets core, and the reference
distributions outside the range of the presets. A dominant segment and a tail of several rare long segments stress
different behavior. So max/mean is compared for the layouts without a dominant segment, and a dominant segment is
compared by its share of the elements.

| Statistic | Reference distributions | Core presets | Outside the presets |
|---|---|---|---|
| Mean length | 0.03 to 2,634 | 0.25 to 4,096 | three mostly-empty collections (0.03 to 0.21) |
| Max / mean, layouts without a dominant segment | 1 to about 120,000 | 1 to 1,500 | five distributions of the extreme-tail class ([Section 2.2](#22-classes-of-the-reference-distributions-and-their-typical-members)) |
| Share of empty segments | 0 to 96.7 % | 0 to 81.25 % | three mostly-empty collections (83.0 % to 96.7 %) |
| Share of the longest segment, layouts with a dominant segment | 89.6 % to 97.7 % | 90 % | the connected components of web-Google (97.7 %) |
| Input size N | about 0.96 to 69 million | 1,024; 2<sup>16</sup> to 2<sup>24</sup> | `soc-LiveJournal1` (69 million) |

The argument leaves these gaps; each is closed, in part or in full, outside the core:

- **The edges of two classes.** The presets mostly_empty (81.25 % empty) and giant (90 % in one segment) lie at the
  lower edge of their classes, whose members reach 96.7 % and 97.7 %. The extended values, a dominant share of 99 %
  ([Section 3](#3-offsets-generator-requirements)) and other empty shares ([Section
  4.4](#44-extended-and-real-data-coverage)), reach further, but not to 96.7 % of empty segments.
- **Tails beyond max/mean 1500.** The large max/mean of giant comes from its one dominant segment and does not cover a
  tail of several rare long segments. The extended set extends the tail beyond max/mean 1500 ([Section
  4.4](#44-extended-and-real-data-coverage)).
- **Placement of the lengths.** The core controls only the placement of the empty segments, by the matched ordering pair
  (the two layouts of empty_pair). It does not reproduce the block structure of real inputs ([Section
  2.5](#25-limits-of-synthetic-modeling)) or the correlation of neighboring lengths ([Table A3](#table-a3)); these are
  covered by the real files ([Appendix B](#appendix-b-real-data-files)) and by the extended orderings ([Section
  4.4](#44-extended-and-real-data-coverage)).
- **Combinations of properties.** The presets vary one property at a time, around the means 4 and 64. A heavy tail
  together with empty segments, as in `web-Google`, or a long mean together with a tail, as in `rail4284`, occurs only
  in the real files.
- **Values between the core points.** The presets are run at two sizes each, and no preset has a mean between 64 and
  1024; the sweeps of the extended set fill these intervals ([Section 4.4](#44-extended-and-real-data-coverage)).

The suite runs in three execution modes. [Table 24](#table-24) shows the purpose of each mode.

<a id="table-24"></a>**Table 24. Execution modes of the suite.** One row per mode: its purpose.

| Execution mode | Purpose |
|---|---|
| Core | 54 initial configurations (30 offsets, 24 fixed), for routine regression checks once cost is validated |
| Extended | On-demand sweeps and type/operation coverage; selected warm-cache and boundary cases |
| Real data | Optional, on demand: validation of major implementation changes and investigation of missing regimes |

About the cost of these modes:

- **Measure the cost.** Measure the actual elapsed time of the suite, including the preparation, the cache eviction and
  the repetitions.
- **If the budget is exceeded.** If the regular budget is exceeded, reduce the secondary points or run them in turn (a
  secondary point is a second size of a preset, or one of several presets of a family) while preserving every family and
  the matched ordering pair.
- **Status of the 54 points.** The 54 points are proposed, not a validated CI budget or a claim of optimal coverage.

Validate a numerical threshold of [Appendix F](#appendix-f-measurement-methodology-in-detail) before it is used as a
gate. Three checks are needed:

- **Noise.** Take the distribution of the noise from A/A runs on every device.
- **A change without effect.** Run a change without effect about 20 times: the new version is a rebuild of the old one,
  not the same binary. The threshold passes this check when at most one of these runs fails. Report the observed share
  of failing runs with its interval.
- **Artificial slowdowns.** Run artificial slowdowns of 2, 5 and 10 %, stating before the runs the share that has to be
  detected.

Both shares, of the failing runs and of the detected slowdowns, are counted on the final verdict of the procedure, after
its re-measurement ([Appendix F.5](#f5-how-results-are-judged)).

### 6.3 Sensitivity and redundancy study

This study answers two questions: do the core points respond to a change of the implementation (sensitivity), and do
some points always respond alike, so that one of them could be dropped (redundancy)? To answer them, use selected
implementation variants (e.g. PRs [S49][s49] and [S50][s50]) as controlled perturbations, i.e. deliberate changes of a
known kind: e.g. scalar instead of vectorized loads, another decomposition in the flat path (the path that cuts the
input into pieces independent of the segments and then joins the parts of a segment that lie in different pieces), or
another mapping of the segments to work-items, sub-groups and work-groups.

- **Compare to one baseline.** Compare each applicable variant to the same baseline on the same device, using matched
  layouts and repeated A/B measurements.
- **Fill the table.** The rows of [Table 25](#table-25) group the families of [Section 4.2](#42-offset-based-segments)
  as [Table 16](#table-16) shows. The table is a template, not measured results; populate it with the percentage change
  in latency and uncertainty, or N/A if the variant is not applicable.

<a id="table-25"></a>**Table 25. Template of the sensitivity study of the offsets overload.** One row per workload
family, one column per implementation variant; the cells (TBD, to be determined) are to be filled with measurements.

| Workload family | Scalar loads | Alternate flat | Alternate sub-group | Alternate work-group |
|---|---|---|---|---|
| Regular short / fixed | TBD | TBD | TBD | TBD |
| Narrow / broad | TBD | TBD | TBD | TBD |
| Intermediate / long length | TBD | TBD | TBD | TBD |
| Heavy / extreme tail | TBD | TBD | TBD | TBD |
| Empty / clustered | TBD | TBD | TBD | TBD |
| Dominant segment | TBD | TBD | TBD | TBD |

For the fixed-length overloads the variants and the regimes in which they are expected to respond are in [Table
26](#table-26), which is a template too. These are experimental regimes, not prescribed dispatch thresholds.

<a id="table-26"></a>**Table 26. Variants and regimes of the fixed-length overloads.** One row per implementation
variant: the parameters and regimes in which it is expected to respond.

| Implementation variant | Relevant parameters and regimes |
|---|---|
| Scalar versus vectorized loads | L, alignment and vectorization boundaries |
| Work-item per segment | Short L, large M |
| Sub-group per segment | Intermediate L |
| Work-group per segment | Intermediate and long L |
| Several work-groups per segment | Very long L, limited M |

Compare the applicable variants against a common baseline, as for the offsets overload, and use the extended workloads
([Section 4.4](#44-extended-and-real-data-coverage)) to investigate any missed behavior.

Rules of the study:

- **Run at point level, not just family averages.** Keep for every point its responses to the variants (its response
  vector), the estimates of its noise and the path that the implementation actually selected.
- **When a point adds value.** A point adds value when it exposes a practically important response or regression missed
  by other points.
- **When a point looks redundant.** Apparent redundancy requires repeatable agreement across multiple relevant variants
  and devices, as well as comparable coverage on original layouts. N/A and inconclusive results are not evidence of
  equivalence.
- **What must stay.** Do not remove all representatives of a family, mandatory controls (the baselines of the matched
  comparisons of [Section 4.1](#41-controlled-comparisons): fixed_4 and fixed_64), or the matched ordering pair.
- **Purpose.** Use these experiments for validation, not to define the offsets generator around the current
  implementation.

### 6.4 Suite cost

This section gives the size of the suite. [Table 27](#table-27) counts layout configurations: 30 offsets and 24
fixed-length layouts in the core, and an extended set that is not finalized. A layout count is not a cost. The text
after the table says what multiplies it.

<a id="table-27"></a>**Table 27. Size of the suite.** One row per set: its number of layout configurations.

| Set | Layout configurations |
|---|---:|
| Core, offsets + fixed-length | 30 + 24 = 54 (in which runs it is included is not decided, [Section 3.7](#37-implementation-status)) |
| Extended | Not finalized |

- **More executions.** Baseline/overload comparisons, warm/cold passes and repeated A/B and A/A runs increase the number
  of executions. For example, the candidate procedure of [Appendix F.5](#f5-how-results-are-judged) needs at least 32
  runs of every core point per device (see Cost there).
- **Layouts are not time.** Layout counts are not execution counts or elapsed time.
- **Next step.** Measure the elapsed time for equivalent devices, repetitions, cache modes, preparation and baselines
  before fixing the budget. The proposal itself only simplifies the requirements of the offsets generator and the
  selection of the routine points; it does not fix a budget.

### 6.5 Proposed decision

This RFC asks for the following decisions.

- **Approve the structure.** Approve two independent benchmarks with separate configuration files, the offsets generator
  for the offsets overload only, and the shared benchmark configuration infrastructure.
- **Approve the matrix and the protocol.** Approve the initial benchmark matrix ([Section
  4](#4-proposed-core-benchmark-inputs)), including the fixed-length selection strategy, and the common measurement
  protocol (Sections [5](#5-measurement-methodology) and [6](#6-evaluation-and-adoption)), subject to validation of
  coverage and suite cost.
- **Decide the cache state.** Decide the cache state of the primary measurements: cold, as [Section
  5](#5-measurement-methodology) proposes, or warm.
- **Keep the evidence in this RFC.** Keep the workload evidence of [Section 2](#2-observed-segment-length-distributions)
  and the supporting studies of the appendices in this RFC. The configuration syntax of [Section
  3.5](#35-two-benchmarks-shared-configuration-infrastructure) and [Appendix
  C](#appendix-c-proposed-configuration-files) is illustrative and is fixed with the implementation.
- **Finalize the core late.** Finalize the core only after the checks of the offsets generator and the baseline
  measurements. A validation on the original layouts is optional and is not a condition ([Section
  6.2](#62-validate-coverage-before-finalizing-the-core)).
- **Leave out of scope.** Advanced fitting, exhaustive sweeps and detailed statistical gating stay out of the initial
  proposal and can be separate proposals.

## 7. Open questions

This RFC leaves the following questions open. They are grouped by what they concern.

Data and inputs:

- **Real files on demand.** Whether the real files of [Appendix B](#appendix-b-real-data-files) should become part of
  the suite for runs on demand. This needs a review of the licenses of the SuiteSparse and SNAP data, because the files
  would be downloaded to the benchmark machines.
- **More reference inputs.** Whether to extend the reference inputs beyond the Williams and Bell-Garland matrices, e.g.
  to a sample of the SuiteSparse collection, or to the whole collection as Merrill and Garland do ([S66][s66]).
- **Values of the real inputs.** Whether to take the values of the real inputs from the matrices instead of generating
  them: for a sum of floating-point values this is not expected to change the performance, but for operations whose work
  depends on the values (e.g. the minimum with its position) it may.
- **Mixture of experts.** Whether to keep the mixture of experts among the uses ([Table E1](#table-e1)): its segments
  are documented, but no call of a segmented reduction that is actually reached was found for it, and its load imbalance
  is an assumption.
- **Host policies.** Whether the same layouts should also be used in the benchmarks of the host policies (the execution
  policies that run on the CPU).

Cost:

- **What to drop first.** What to drop first if the measured cost on a device exceeds the budget, e.g. the warm-cache
  pass or the secondary points ([Section 6.2](#62-validate-coverage-before-finalizing-the-core)).

Procedure:

- **Repeating the A/A run.** How often to repeat the A/A run that gives the noise of a point, e.g. after a change of the
  device driver, the runtime or the compiler.
- **Local checks.** How a local check judges a change on a device that has no A/A run, i.e. no measured noise.
- **Changes that need an A/B run.** Which changes need an A/B run, e.g. whether a change of a component shared with
  other algorithms does, and who starts it.
- **A fixed reference version.** Whether to compare periodically with a fixed reference version, so that changes
  accepted one by one with a small loss in a family do not add up unseen.

Responsibilities:

- **Changes of the core.** Who reviews a change of the core, since a new core point or a changed size changes the
  baseline of every later A/B run.
- **Comparable devices.** Who maintains the list of the comparable devices for the CUB comparison.
- **Validation.** Who runs the validation of [Section 6.2](#62-validate-coverage-before-finalizing-the-core), and who
  decides that the coverage is sufficient.

[usage]: https://github.com/uxlfoundation/oneDPL/pull/2902
[cupy]: https://github.com/cupy/cupy/issues/8092
[small-sum]: https://github.com/NVIDIA/cccl/issues/921


## Appendix A. Statistics and full distributions of the reference inputs

### A.1 Statistics of the reference inputs

All values are computed from the row lengths of the real files ([Appendix B](#appendix-b-real-data-files)). [Table
A1](#table-a1) gives the distribution of the lengths over the segments, [Table A2](#table-a2) the share of the elements
by segment length, and the observations after them set the ranges of the generated layouts.

The columns of [Table A1](#table-a1) that need an explanation:

- The percentiles ([S85][s85]) are over all segments, including the empty ones; where a percentile falls between two
  neighboring values, the higher one is taken (no interpolation).
- CV is the coefficient of variation ([S86][s86]) of the length: the standard deviation divided by the average.
- Gini is the Gini coefficient ([S83][s83]) of the lengths: 0 when all segments have the same length, close to 1 when a
  few segments hold most of the elements.
- "Length 1" is the share of the segments of one element.
- "Longest empty run" is the largest number of consecutive empty segments.

<a id="table-a1"></a>**Table A1. Distribution of the segment lengths of the reference inputs.** One row per input,
sorted by CV; the columns that need an explanation are explained above.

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

The time of a segmented reduction depends on both its elements and its segments ([S66][s66], [S75][s75]). The cost has
three parts:

- **Elements.** Every element is read and combined.
- **Segments.** Every segment adds work of its own: at least reading its bounds and writing its result, and often more,
  depending on how the implementation handles segments of different lengths.
- **Calls.** On top of that, every call has a fixed cost.

How much each part weighs differs between implementations and inputs, so the statistics describe both the segments and
the elements. [Table A1](#table-a1) describes the segments. [Table A2](#table-a2) shows how the elements are spread over
the segments of different lengths, as the share of the elements, in percent, that lie in the segments of each length
range.

<a id="table-a2"></a>**Table A2. Share of the elements by segment length, in percent.** One row per input, in the order
of [Table A1](#table-a1); a column is a range of segment lengths (K is 1,024, and each range ends one below the start of
the next), and a cell is the share of the elements of the input that lie in segments of that range; an empty cell is
zero, and <1 is below one percent.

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

Observations:

- **Averages and sizes.** The averages range from 3 to about 2,600, five of them below 10, and the input sizes from
  about 1 million to 69 million elements; the rank correlation ([S87][s87]) between the two is moderate (0.45), so the
  length and the size are swept separately.
- **Spread and empty segments.** Half of the inputs are much narrower than the uniform distribution `[1, 2 * avg]`,
  whose CV is about 0.58: eight have a CV of at most 0.27, three practically a single length. Thirteen inputs have no
  empty segments; the other three are described in [Section 2.6](#26-empty-segments-and-ordering).
- **Heavy tails.** Four inputs (`scircuit`, `web-Google`, `soc-LiveJournal1`, `webbase-1M`) have a maximum of 60 to
  1,500 times the average; a maximum likelihood fit of a power law ([S61][s61]) to the lengths of at least 10 gives
  exponents from about 2 to 3.4 (a rough estimate). The Gini coefficient tells what share of the elements the long
  segments hold: `webbase-1M` has an extreme maximum but a moderate Gini (0.35), `soc-LiveJournal1` a high one (0.72).
- **Neighboring lengths.** [Table A3](#table-a3) gives the correlation of neighboring lengths, i.e. the correlation
  coefficient of each length with the next one. It is high (0.72 to 0.93) for the finite-element and similar matrices,
  whose neighboring rows are alike, and low (at most 0.23) for `mac_econ_fwd500`, `mc2depi`, `scircuit` and
  `web-Google`; a layout with independently drawn lengths has a correlation near zero.
- **What the statistics set.** They set the ranges of the generated layouts. They do not set weights by frequency of
  use, which the collections do not give. Fitted distributions alone were judged insufficient ([Section
  2.5](#25-limits-of-synthetic-modeling), [Appendix D.5](#d5-real-workloads-in-the-cub-benchmarks)). So the order of the
  lengths along the input and the correlation of neighboring lengths matter as well (Sections
  [2.5](#25-limits-of-synthetic-modeling) and [2.6](#26-empty-segments-and-ordering), [Appendix
  G](#appendix-g-the-cop20k_a-ordering-experiment)).

<a id="table-a3"></a>**Table A3. Correlation of neighboring lengths of the reference inputs.** One row per input, in the
order of [Table A1](#table-a1); "one length" means that all segments have the same length, so there is no correlation.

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
reference input. [Figure A1](#figure-a1) shows the shares of the segments and of the elements by segment length. [Figure
A2](#figure-a2) shows how many of the non-empty segments are at least as long as x, for each length x. The text after
each figure explains how to read it.

<a id="figure-a1"></a>**Figure A1. Shares of the segments and of the elements by segment length.** One panel per
reference input, in the order of [Table A1](#table-a1): the bars are the shares of the segments in the ranges of lengths
of [Table A2](#table-a2) and, left of them, of the empty segments ([Table A1](#table-a1)), and the line is the share of
the elements ([Table A2](#table-a2)); the vertical axis gives both shares in percent. Opened on its own in a browser
([the figure file](figures/segment_lengths_hist.svg?raw=true)), the figure shows the values of the bar or the point
under the mouse. ([S4][s4], [S5][s5])

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/segment_lengths_hist_dark.svg">
  <img alt="Sixteen small charts, one per reference input: the shares of the segments and of the elements by segment length" src="figures/segment_lengths_hist.svg">
</picture>

How to read [Figure A1](#figure-a1):

- **Bars and line peak in the same range.** The elements are spread over the lengths like the segments, as for the fixed
  and narrow lengths of the first eight panels (the inputs with CV up to 0.27).
- **The line lies to the right of the bars.** A few long segments hold a large share of the elements, and these elements
  dominate the work of reading the data. Examples:
  - In `webbase-1M`, 91.6 % of the segments are 1 to 3 elements long but hold only 61.5 % of the elements, while the
    segments of 1K to 4K elements, too few to show as bars, hold 5.2 %.
  - In `soc-LiveJournal1`, most segments are shorter than 16, but most elements lie in segments of 16 to 255.
  - In `rail4284`, the segments peak at 1K to 4K and the elements at 4K to 16K.
- **The leftmost bar.** It is the share of the empty segments (17.6 % in `cop20k_A`, 11 to 19 % in the two SNAP graphs).
  They hold no elements, but each still costs the work of a segment.

<a id="figure-a2"></a>**Figure A2. The lengths of the non-empty segments, as the share of the segments with a length of
at least x.** One panel per reference input, in the same order, on logarithmic axes: the blue curve is the input, the
gray curves are the other inputs for comparison. Opened on its own in a browser ([the figure
file](figures/segment_lengths_ccdf.svg?raw=true)), the figure shows the share at the point of the curve under the mouse.
([S4][s4], [S5][s5])

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/segment_lengths_ccdf_dark.svg">
  <img alt="Sixteen small charts, one per reference input: the share of the non-empty segments with a length of at least x, on logarithmic axes" src="figures/segment_lengths_ccdf.svg">
</picture>

How to read [Figure A2](#figure-a2):

- **Ends of a curve.** Every curve starts at 1, since every non-empty segment has a length of at least 1. It ends at the
  longest segment of the input.
- **A vertical drop.** All segments have about one length: 2,000 in `dense2`, 39 in `conf5_4-8x8-05`, 4 in `mc2depi`.
- **A steep fall after a plateau.** The lengths are narrow, as in the finite-element matrices.
- **A long straight decline.** On these logarithmic axes it is a power-law tail, as in `scircuit`, `web-Google` and
  `soc-LiveJournal1`. Its slope is `-(alpha - 1)`, where `alpha` is the exponent of a power-law tail, estimated in the
  observations of [A.1](#a1-statistics-of-the-reference-inputs).
- **The height of a curve at a length.** It is the share of the segments at least that long: in `soc-LiveJournal1`,
  1.1 % of the non-empty segments have 142 elements or more, and the longest has 20,293.
- **Two special cases.** `rail4284` lies far to the right: most of its segments are long. `webbase-1M` falls sharply at
  the shortest lengths but keeps a thin tail up to 4,700.

## Appendix B. Real data files

The real matrices and graphs are the reference for the generated layouts. The use of real files described here is not
part of the proposed routine suite: the files serve for the optional validation of the coverage of the generated layouts
against the original layouts ([Section 6.2](#62-validate-coverage-before-finalizing-the-core)) and for runs on demand.
This appendix describes the file format of the segments, how the data are prepared, and how they would be delivered to
the benchmarks.

### B.1 File format of the segments

A segments file is little-endian binary. It holds, in this order:

- the 8-byte magic `ONEDPLSG`;
- a `uint64` version (1);
- a `uint64` number of segments `m`;
- a `uint64` number of elements `nnz`;
- `m + 1` `int64` offsets with `offsets[0] = 0` and `offsets[m] = nnz`.

Other facts about the files:

- **Conversion.** A conversion script produces the file from the Matrix Market files of SuiteSparse, including the SNAP
  graphs mirrored there, and, optionally, from the edge lists of SNAP. It expands symmetric matrices to both triangles
  and keeps empty rows.
- **Manifest.** It records the source URL, the checksum of the source archive and of the result, the application and the
  reason the input is in the set, and the statistics of the rows: `m`, `nnz`, the number of empty rows, and the minimum,
  average, median, 99th percentile and maximum row length.
- **Size.** The 16 segment files take about 68 MB together.
- **Generated layouts.** The offsets generator utility is to write a generated layout in the same format, so that a
  generated and a real layout are loaded in the same way.

In the prototype, the benchmark selects a file through an environment variable (`ONEDPLBENCH_SEGMENTS_FILE`); the input
size is then taken from the file. The same mechanism serves the key-based `reduce_by_segment`, whose keys are derived
from the offsets, and the CUB counterpart, so that the offset-based, the key-based and the CUB benchmarks run on
identical segments (the key-based version only on the inputs without empty rows).

### B.2 Preparation of the data, step by step

A script prepares the data once. It runs these steps:

1. It downloads 15 archives into a cache: the 13 real matrices of the Williams and Bell-Garland set and the two SNAP
   graphs. The source is the SuiteSparse collection through its University of Florida mirror
   (`https://www.cise.ufl.edu/research/sparse/MM/<group>/<name>.tar.gz`). Behind a proxy, `http_proxy` and `https_proxy`
   must be set.
2. It verifies their checksums.
3. It converts every Matrix Market file into a segments file as above, with symmetric matrices expanded to both
   triangles and rows without entries giving empty segments.
4. It generates `dense2`, 2,000 segments of 2,000 elements.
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

- **Size.** The archives total about 0.5 GB, of which the 13 matrix archives take about 260 MB and the two SNAP archives
  the rest. (Converted, the 16 segment files take about 68 MB.)
- **Availability.** An unavailable server would break the runs.

What this means for the oneDPL benchmarks:

- Since the routine suite runs only generated layouts, the files are needed only for the coverage validation and for
  runs on demand. So the second option suffices and no data repository is needed.

## Appendix C. Proposed configuration files

Proposed configuration files for the two benchmarks, in the syntax of the examples of [Section
3.5](#35-two-benchmarks-shared-configuration-infrastructure): the offsets core of [Section
4.2](#42-offset-based-segments), the fixed-length core of [Section
4.3](#43-fixed-length-segments-parameters-and-core-selection) and three extended application anchors.

`segment_regions_core.txt` (offsets benchmark, 30 points):

```text
# Proposed offsets core (30 points); illustrative syntax, not parser-tested.
fixed_2: n=2^16,2^24 len=2
fixed_64: n=2^16,2^24 len=64
fixed_4096: n=2^16,2^24 len=4096
fixed_4: n=2^17,2^24 len=4
narrow: n=2^16,2^24 uniform=48:80
broad: n=2^16,2^24 uniform=1:127
narrow_1024: n=2^16,2^24 uniform=768:1280
heavy_tail: n=2^16,2^24 hist=4:48,32:8,128:7,2752:1
short_tail: n=2^17,2^24 hist=2:960,16:48,64:14,128:1,384:1
extreme_tail: n=2^17,2^24 hist=2:22844,8:9923,6000:1
empty_pair: n=2^16,2^24 hist=0:3,64:10,128:3 order=shuffle,cluster_zero
mostly_empty: n=2^16,2^20 hist=0:13,1:2,2:1
giant: n=2^16,2^24 avg=64 dominant_share=0.9
small_fixed_2: n=1024 len=2
small_broad: n=1024 uniform=1:127
```

`segment_regions_fixed_core.txt` (fixed-length benchmark, 24 points):

```text
# Proposed fixed core (24 points); illustrative syntax, not parser-tested.
fixed_1: len=1 m=64,16777216
fixed_2: len=2 m=64,1000000
fixed_7: len=7 m=64,1048576
fixed_32: len=32 m=64,524288
fixed_39: len=39 m=64,49152
fixed_150: len=150 m=64,65536
fixed_512: len=512 m=64,8192
fixed_1024: len=1024 m=64,16384
fixed_4096: len=4096 m=64,2048
fixed_32000: len=32000 m=1,64
fixed_128256: len=128256 m=1,64
fixed_4194304: len=4194304 m=1,4
```

`segment_regions_fixed_extended.txt` (fixed-length benchmark, extended application anchors):

```text
# Proposed additional application anchors; not core.
# JIDT: #2902, S20/S21.
jidt: len=500,1000,2000,4000 m=151
# Dynamic embeddings: #2902, S31/S32.
embedding: len=13108 m=10
# E3SM: S14.
e3sm: len=72 m=21600
```

## Appendix D. Review of existing benchmarks of segmented reduction

This appendix reviews which data the libraries and the literature use to benchmark segmented reductions and SpMV, where
these data come from, and how the libraries measure the time.

### D.1 Uniform lengths with a swept average (ModernGPU)

ModernGPU ([S75][s75]) draws the lengths uniformly from `[1, 2 * avg]`; one series fixes the average at 500 and varies
the input size, the other fixes the input size at 20 million elements and sweeps the average over 10, 20, 50, ...,
500,000 ([S76][s76]). Its code also supports empty segments, but the benchmark program does not run them.

### D.2 Fixed and bounded-uniform lengths (CUB)

The CUB benchmarks of the CUDA Core Compute Libraries (CCCL) ([S77][s77]) measure `cub::DeviceSegmentedReduce` with
fixed segments of 2<sup>0</sup>..2<sup>16</sup> elements and with lengths uniform in `[1, MaxSegmentSize]` for
`MaxSegmentSize` = 2<sup>1</sup>..2<sup>16</sup>, on 2<sup>16</sup>..2<sup>28</sup> elements: a wide range of lengths,
but no skew and no empty segments.

### D.3 Real sparse matrices (SpMV literature)

Williams et al. ([S6][s6]) selected 14 matrices with diverse row structures for SpMV on multicore platforms; Bell and
Garland ([S7][s7]) adopted the same set for GPUs, and ModernGPU ([S75][s75]) uses it in its SpMV benchmark of the
Compressed Sparse Row (CSR) format. All of them (except a generated dense 2,000 x 2,000 matrix) come from the University
of Florida Sparse Matrix Collection, now the SuiteSparse Matrix Collection ([S4][s4]). In terms of this algorithm, a row
is a segment: "Rows" is the number of segments, "Nonzeros" is the input size, and "Row length" is the segment length,
whose average is Nonzeros / Rows.

<a id="table-d1"></a>**Table D1. The matrices of the Williams and Bell-Garland set.** One row per matrix: its domain
(FEM is the finite element method ([S74][s74]), QCD quantum chromodynamics ([S78][s78])), its numbers of rows and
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
triangles. Merrill and Garland ([S66][s66]) use the whole collection instead, several thousand matrices, at the cost of
benchmark time.

For this proposal, the set matters as a collection of length distributions rather than of matrices. Its matrices range
from practically one length to wide spreads with very long rows; [Table E2](#table-e2) groups them into families of
lengths.

### D.4 Real graphs (SNAP)

The Stanford Large Network Dataset Collection (SNAP) ([S5][s5]) provides social, web, communication and road networks
whose degree distributions ([S68][s68]) are heavy-tailed and often modeled by power laws ([S61][s61]): most rows are
short, some are empty, and a few rows have hundreds to tens of thousands of entries. Several SNAP graphs are also part
of SuiteSparse (group `SNAP`); [Table D2](#table-d2) lists two of them.

<a id="table-d2"></a>**Table D2. Two SNAP graphs.** One row per graph, as in [Table D1](#table-d1), with the number of
empty rows. The rows follow the numbering of SuiteSparse, in which 40,715 of the empty rows of web-Google are unused
ids; SNAP lists 875,713 nodes.

| Graph | Rows | Nonzeros | Row length: avg / max | Empty rows |
|---|---|---|---|---|
| web-Google | 916,428 | 5,105,039 | 6 / 456 | 176,974 |
| soc-LiveJournal1 | 4,847,571 | 68,993,773 | 14 / 20,293 | 539,119 |

### D.5 Real workloads in the CUB benchmarks

In 2026 the CUB team studied the data of the benchmarks of `DeviceSegmentedReduce` and `DeviceSegmentedSort`
([S79][s79], [S46][s46]).

- **Data.** It converted SuiteSparse matrices to segment offsets and analyzed 261 of them ([S80][s80]). For segmented
  reduction it took the SuiteSparse matrices of its segmented sort benchmarks and five customer workloads of the cuDF
  library (libcudf) ([S81][s81]).
- **Method.** It set out to characterize the segment sizes (the shares of empty and single-entry rows, the Gini
  coefficient ([S83][s83]), the entropy ([S84][s84])) ([S82][s82]). It compared the times on inputs generated from
  fitted parametric distributions with the times on the real ones.
- **Result.** The team judged the difference too large, most of all for segmented sort (for segmented reduction the
  distributions were acceptable only with a high tolerance). It stores the actual segment sizes ([S46][s46],
  [S47][s47]).
- **Availability.** Its data, harness and results are internal; only the plans and the conclusions are public.

### D.6 Synthetic power-law graphs (R-MAT, Graph500)

R-MAT ([S58][s58]) and the Kronecker generator of Graph500 ([S63][s63]) produce power-law graphs from a few parameters,
at any scale and without external data; a Zipf or Pareto distribution ([S61][s61]) with an exponent and a cap does the
same for segment lengths alone. All of them reproduce the skew of real graphs, but not their exact structure.

### D.7 Data sources and their users

Sparse and graph libraries take their real inputs from a few sources, listed below with their users.

- **Sources used as inputs.** Of these sources the subsections above use only SuiteSparse and SNAP as inputs.
- **Other roles.** LAW and DIMACS would be extensions of the reference inputs (not proposed here). Graph500 is a
  generator. Matrix Market is the input file format of the conversion.
- **Why common inputs help.** Inputs common in the literature let the oneDPL results be related to the known results for
  the same inputs. They also let other libraries, such as CUB or ModernGPU, run on exactly the same segments. The
  published numbers themselves are mostly for SpMV or graph algorithms on other hardware and are not directly
  comparable.

<a id="table-d3"></a>**Table D3. Sources of matrices and graphs.** One row per source: where to get it, what it contains
and who uses it.

| Source | Link | Content | Used, for example, by |
|---|---|---|---|
| SuiteSparse Matrix Collection ([S4][s4]) | https://sparse.tamu.edu (files also on the mirror https://www.cise.ufl.edu/research/sparse/) | about 2,900 sparse matrices from science and engineering, plus graphs mirrored from other collections | Williams et al. ([S6][s6]), Bell and Garland ([S7][s7]), ModernGPU ([S75][s75]), Merrill and Garland (CUB SpMV) ([S66][s66]), CSR5 ([S64][s64]), the benchmarks of Ginkgo through its `ssget` tool ([S70][s70]) |
| SNAP ([S5][s5]) | https://snap.stanford.edu/data | social, web, citation, communication, road and collaboration networks | graph analytics literature, Gunrock ([S67][s67]); many SNAP graphs are mirrored in SuiteSparse (group `SNAP`) |
| Laboratory for Web Algorithmics (LAW) ([S59][s59]) | https://law.di.unimi.it/datasets.php | large web and social crawls (e.g. `uk-2002`, `sk-2005`) | GAP Benchmark Suite (`sk-2005`) ([S65][s65]); several LAW graphs are mirrored in SuiteSparse (group `LAW`) |
| DIMACS Implementation Challenges, 9th and 10th ([S62][s62]) | https://sparse.tamu.edu/DIMACS10 (the 10th challenge graphs in SuiteSparse, e.g. `road_usa`; original site https://sites.cc.gatech.edu/dimacs10/) | road networks, meshes, clustering and partitioning instances | GAP Benchmark Suite (the road network of the USA from the 9th challenge) ([S65][s65]) |
| Graph500 Kronecker generator ([S63][s63]) | https://graph500.org | synthetic power-law graphs of any scale, R-MAT style ([S58][s58]) | the Graph500 ranking, GAP Benchmark Suite (`kron`) ([S65][s65]) |
| Matrix Market ([S56][s56]) | https://math.nist.gov/MatrixMarket | an older matrix collection and the coordinate file format used by SuiteSparse | most sparse libraries; the conversion of this proposal |

### D.8 How the libraries measure segmented reduction

The libraries above measure their segmented reductions with different benchmark harnesses. The harnesses differ in what
they time, in the state of the caches, and in when they stop, so the numbers of two libraries are comparable only where
these choices agree. [Table D4](#table-d4) compares the harnesses whose code is open.

<a id="table-d4"></a>**Table D4. Benchmark harnesses of the libraries.** One row per harness: how it times a call, how
many calls make one sample, the state of the caches, when it stops, and which memory traffic it counts in the reported
bandwidth.

| Harness | Timer | Calls per sample | Caches | Stop | Traffic counted |
|---|---|---|---|---|---|
| NVBench (CUB) ([S94][s94]) | CUDA events with a blocking kernel (GPU time); a host timer in addition (CPU time) | 1 (cold measurement); also a batch of calls run back to back | cold (L2 flushed by writing a buffer of its size) | relative standard deviation below 0.5 %, or a stable measurement, or a timeout | values and results, and the offsets for variable sizes |
| primbench (rocPRIM now) ([S95][s95]) | HIP events, blocking kernel | a batch, doubled up to a minimum time | cold by default (a buffer of 256 MiB written) | coefficient of variation below 1 %, or a timeout | values |
| Google Benchmark (rocPRIM before the move to primbench) ([S96][s96]) | HIP events | a batch of 10 | warm | iterations chosen by Google Benchmark | values |
| ModernGPU 1.1 ([S76][s76]) | CUDA events | a loop of 500 to 10,000 calls | warm | a fixed number of calls | elements |
| oneDPL | host steady clock | 1, synchronous | warm or cold (a buffer of 40 times the cache written; reading it instead is proposed, see [F.1](#f1-measurement-protocol); a third mode regenerates the input, not used here) | a target time after warm-up | none (time only; the report adds the effective bandwidth, see [Appendix F](#appendix-f-measurement-methodology-in-detail)) |

Two differences matter most for a comparison with oneDPL:

- **Batches hide the fixed cost.** A batch or a loop of calls queued in one stream hides most of the fixed cost of a
  call, because the launch of each call overlaps with the work of the previous one. The host timer of oneDPL includes
  this cost. The GPU time of a single NVBench call does not: the blocking kernel holds the stream until the timed work
  is queued, so the CUDA events leave out the submission of the call. NVBench records it in its separate CPU time, which
  is the counterpart of a completed-call latency ([S94][s94]).
- **Cold caches.** A cold cache gives longer times than a warm one for inputs that fit into the cache. A flush that
  writes its buffer, as these three cold harnesses do, adds a write-back cost to the next call
  ([F.1](#f1-measurement-protocol)). So the cold times also depend on how the cache is flushed and on its size.

What this means for the oneDPL benchmarks:

- The numbers of different harnesses are comparable only on large inputs, unless the same harness runs both libraries,
  as it does for the CUB counterpart of the oneDPL benchmarks.

### D.9 Summary

[Table D5](#table-d5) compares the approaches reviewed above: whether they reproduce skewed distributions and empty
segments, whether they need external data, and who uses them.

<a id="table-d5"></a>**Table D5. The reviewed approaches to the data.** One row per approach: whether it covers skewed
lengths and empty segments, whether it needs external data, and who uses it.

| Approach | Covers skew | Empty segments | External data | Used by |
|---|---|---|---|---|
| Uniform, swept average | no | supported, not run | no | ModernGPU |
| Fixed / bounded uniform | no | no | no | CUB benchmarks |
| Real matrices (Williams / Bell-Garland set) | partly | one matrix | yes, about 260 MB of archives for the 13 matrices (see [Appendix B](#appendix-b-real-data-files)) | SpMV literature, ModernGPU |
| Real graphs (SNAP) | yes | yes | yes, from tens to hundreds of MB | graph analytics literature |
| Real workloads (CUB) | yes | yes | yes, not public | CUB benchmarks (planned) |
| Power-law generators | yes | yes | no | Graph500 |

What this means for the oneDPL benchmarks:

- **No benchmark covers skew yet.** None of the benchmarks of segmented reduction reviewed in this appendix covers
  skewed lengths yet. ModernGPU runs the real matrices only in its SpMV benchmark, and the real workloads of CUB are
  planned. The segmented-reduction benchmarks use fixed or uniform lengths.
- **Where skew comes from.** Skewed lengths and empty segments come with the real matrices and graphs of the SpMV and
  graph literature or with graph generators such as Graph500.
- **Real data have costs.** Real data are common practice for irregular segments, but they come in a few fixed sizes and
  have to be downloaded.
- **Distributions of lengths are not enough.** The CUB team found the times of inputs drawn from fitted distributions
  too far from those of real data, most of all for segmented sort, and for segmented reduction acceptable only with a
  high tolerance (see [D.5 Real workloads in the CUB benchmarks](#d5-real-workloads-in-the-cub-benchmarks)). A benchmark
  needs more than the distribution of the lengths.
- **Harnesses differ.** They differ in what they count: a batch or a loop of calls hides the fixed cost of a call, and a
  cold cache lengthens the times of the inputs that fit into the cache. Numbers of different harnesses are comparable
  only on large inputs or when one harness runs both libraries.

## Appendix E. Real uses and their data

This appendix collects the documented uses of segmented reductions, the families of their segment lengths and the uses
of segments of one length; the library call-site survey of #2902 ([S1][s1]) complements it.

### E.1 Important uses and their data

The benchmark of the key-based `reduce_by_segment` in the oneDPL benchmark suite generates the segments synthetically,
with the lengths drawn from a few distributions (like the benchmarks reviewed in [Appendix
D](#appendix-d-review-of-existing-benchmarks-of-segmented-reduction)). Such regimes are easy to reason about, but they
miss the irregular shapes of real data.

Offset-defined segments describe any ragged structure: ragged tensors, groups and clusters, rows of sparse matrices and
neighborhoods of graph vertices, which are among the uses found in the survey of #2902. Sparse matrices and graphs are
well represented in real data collections and can serve as examples of real irregular length distributions. In their CSR
form ([S57][s57], [S73][s73]), the row offsets are exactly the offsets of this algorithm, and a row sum or a vertex
degree computation is a segmented reduction over them.

These data have the following kinds of rows:

- **Nearly uniform rows.** Finite element meshes ([S74][s74]).
- **Heavy-tailed rows.** Web and social graphs ([S61][s61]).
- **Empty rows.** Isolated vertices, which have no edges ([S68][s68]), and rows without nonzeros in structurally
  singular matrices ([S60][s60]).

The other uses of segmented reduction are covered by generated layouts of their documented shapes.

For example, the matrix

```
    | 1 0 2 0 |
A = | 0 0 0 0 |
    | 3 4 0 5 |
```

is stored in the CSR form as three arrays: the nonzeros row by row, the column of each of them (counted from 0), and the
offsets at which the rows start. Row 0 has 1 in column 0 and 2 in column 2, row 1 has no nonzeros, and row 2 has 3, 4
and 5 in columns 0, 1 and 3:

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
in a graph stored in this form a row is the neighborhood of a vertex. A benchmark needs only the row offsets: they
define the segments, while the values can be generated. The data collections store the matrices as lists of entries (the
Matrix Market coordinate format ([S56][s56])); the conversion described in [Appendix B](#appendix-b-real-data-files)
builds the row offsets from them.

The benchmarks should represent what applications run. The uses are chosen as follows:

- **What makes a use important.** A use counts as important when a source documents it: an application, a library or a
  benchmark that calls a segmented reduction, or the same computation, on data of a known kind. The shape of its
  segments can then be taken from the source. Its sizes can be taken from the source too or, where the source gives
  none, chosen at the scale of the application.
- **Assumed parameters.** Where a source documents the use but not a parameter of the shape (the load imbalance of a
  mixture of experts), the parameter is marked as an assumption in [Table E1](#table-e1).
- **The mixture of experts.** It is documented by the shape of its segments only: the studies give the tokens per
  expert, but the only call of a segmented reduction on them that was found, in the backward pass of an index operation
  of MegaBlocks, is never reached from its layers; it is kept for its few giant segments.
- **Domains.** The survey of #2902 and the sources of [Table E1](#table-e1) give such uses in machine learning,
  high-energy physics, molecular simulation, numerical solvers, graph analytics, circuit simulation, linear programming,
  climate modeling and genomics.
- **Coverage of the families.** Every family of lengths of [Table E2](#table-e2) has at least one of the documented uses
  of [Table E1](#table-e1):

<a id="table-e1"></a>**Table E1. The documented uses.** One row per domain: the use, its family of lengths, what a
segment is, its sizes (those of the source where it gives them, else chosen at its scale) and the main sources.

| Domain | Use | Family of lengths | A segment is | Sizes | Sources |
|---|---|---|---|---|---|
| Array libraries, linear programming | batched sums over a short last axis; columns of network-flow linear programs | fixed length | 1 or 2 elements | 2<sup>24</sup> elements of length 1; 2<sup>20</sup> and 2,000,000 of length 2 | ([S2][s2], [S3][s3], [S12][s12]) |
| Recommender systems | embedding bags of the MLPerf recommendation benchmark | fixed length | the lookups of one feature, constant lengths 1 to 100 | one batch of 65,536 samples: 14,024,704 elements | ([S88][s88], [S11][s11]) |
| Solvers of partial differential equations (PDE) | a 7-point 3D stencil | fixed length | a row of 7 elements | about 10<sup>6</sup> rows | ([S7][s7]) |
| Language models | argmax over the vocabulary | fixed length | a row of the output, 32,000 or 128,256 elements | 64 rows | ([S25][s25]) |
| Molecular dynamics | neighbor lists | narrow | the atoms within the neighbor-list distance of an atom (cutoff plus skin): mean 752 (the full list, twice the half list of the log), CV 0.03 | 2<sup>24</sup> elements | ([S9][s9]) |
| High-energy physics | particle-flow candidates, muons and electrons per collision event, summed per event as ragged arrays (such sums run as segmented reductions in Awkward Array) | narrow; many empty | the objects of an event: particle-flow candidates mean 1,606, CV 0.18; muons mean 1.27; electrons mean 0.21, none in 83 % of the events | 2<sup>26</sup> elements (about 42,000 events) for particle-flow candidates; 2<sup>18</sup> elements for muons and electrons | ([S10][s10], [S8][s8], [S100][s100]) |
| Graph learning | degrees of a protein interaction graph; one pooling call over molecules; one sampled batch | moderate spread; small inputs (the other two) | the neighbors of a vertex (mean 28.3, at most 721); the atoms of a molecule; the sampled neighbors of a seed | 2<sup>20</sup>; 816 (32 molecules of 25.5 atoms); 6,574 elements (the last one computed for this proposal; the sources give 1,024 seeds and a fan-out of 10) | ([S89][s89], [S98][s98], [S93][s93], [S101][s101], [S69][s69], [S102][s102], [S103][s103]) |
| Circuit simulation | rows of circuit matrices | heavy tail | a row; in the source matrices a heavy tail up to 10<sup>5</sup> times the average, beyond the 16 reference inputs | 2<sup>24</sup> elements, two exponents (2.1 and 2.65) | ([S91][s91], [S92][s92]) |
| Mixture of experts | tokens per expert (the shape only, no reached call found) | few giant | the tokens routed to an expert, one expert (64 experts) or four experts (256) about 11 times the mean each (assumed, after the capacity factors of up to 11 that the MegaBlocks study cites) | 524,288 and 2<sup>20</sup> tokens for 64 experts; 2<sup>26</sup> and 503,316,480 for 256 | ([S71][s71], [S99][s99], [S72][s72]) |
| Graph analytics | connected components | few giant | the vertices of a component, one holding 97.73 % | 875,713 vertices | ([S90][s90]) |

The 16 reference inputs of the review, fifteen real matrices and graphs and the generated `dense2`, are the other kind
of important data: finite element models, a wind tunnel, lattice quantum chromodynamics, a protein, an epidemic model,
economics, a linear program, a circuit, web and social graphs and a dense matrix. They are not tied to one application,
but they show the irregular shapes of real data and are the reference for the generated layouts; the domains of the
matrices are listed in [Table D1](#table-d1), and the two graphs of [Table D2](#table-d2) are a web and a social
network.

### E.2 Families of segment lengths

This section describes the shapes of the segment lengths over all the uses.

- **Statistics.** The statistics of the 16 reference inputs, which set the ranges of the generated layouts, are in
  [Appendix A](#appendix-a-statistics-and-full-distributions-of-the-reference-inputs).
- **Relation to the other classifications.** These families describe the data. [Table 16](#table-16) relates them to the
  reporting families of Sections [4.2](#42-offset-based-segments) and
  [4.3](#43-fixed-length-segments-parameters-and-core-selection) and to the classes of [Section
  2.2](#22-classes-of-the-reference-distributions-and-their-typical-members).
- **Heavy tail.** In the classes of [Section 2.2](#22-classes-of-the-reference-distributions-and-their-typical-members),
  e.g. `rail4284` and the degrees of the PPI graph are in the heavy-tail class, and the heavy-tail and extreme-tail
  classes together correspond to the family "heavy tail with hubs" below.

Two kinds of data were analyzed: the 16 reference inputs described in [Appendix
A](#appendix-a-statistics-and-full-distributions-of-the-reference-inputs), and the documented uses of segmented
reductions in applications, from the survey of #2902 and the sources of [Table E1](#table-e1). Their segment lengths
fall into a few families:

<a id="table-e2"></a>**Table E2. Families of segment lengths.** One row per family: the domains and examples where it
occurs, the reference inputs that have it, and the presets of [Section 4.2](#42-offset-based-segments) and [Appendix
C](#appendix-c-proposed-configuration-files) that cover it.

| Family | Domains and examples | Reference inputs | Covered by |
|---|---|---|---|
| Fixed length | batched sums of 1 or 2 elements (array libraries, network-flow linear programs), embedding bags of recommender models, stencils of PDE solvers, argmax over the vocabulary of a language model, normalization layers of language models, vertical columns of climate models, sequencing reads and quadrature points of finite elements | `dense2`, `conf5_4-8x8-05`, `mc2depi` (practically one length) | `fixed(L)`; in the fixed-length benchmark, `len` and `m`; mixed embedding bags: a histogram of lengths 1 to 100 (offsets benchmark) |
| Narrow | neighbor lists of molecular dynamics, particle-flow candidates per collision event | `pwtk`, `shipsec1`, `cant`, `consph`, `pdb1HYS` (CV 0.09 to 0.27) | `uniform(a,b)` in narrow bounds (`narrow`, `narrow_1024`) |
| Moderate spread | degrees of a protein interaction graph of graph learning (median 15, average 28.3, maximum 721) | `rma10`, `cop20k_A`, `mac_econ_fwd500` (CV 0.55 to 0.72) | `uniform(a,b)` with a moderate spread (`broad`) |
| Heavy tail with hubs, maximum 60 to 1,500 times the average | web and social graphs, rows of circuit matrices | `scircuit`, `web-Google`, `soc-LiveJournal1`, `webbase-1M` | exact-weight histograms (`heavy_tail`, `short_tail`, `extreme_tail`) |
| Many empty segments | objects per collision event (no electron in 83 % of the events), graphs | `web-Google`, `soc-LiveJournal1` (scattered), `cop20k_A` (one run) | a histogram with a weight of length 0 and an ordering (`empty_pair`, `mostly_empty`) |
| A few long or giant segments | tokens per expert of a mixture of experts, the giant connected component of a graph | `rail4284` | `dominant_share` (`giant`) for one dominant segment such as the giant component; `fixed_4096` and the extended long layouts for inputs of long segments such as `rail4284`; the moderate imbalance of a mixture of experts (about 17 % of the elements in the top segments) is not in the core, an extended `dominant_share` value can represent it |
| Small inputs, one call of up to a few thousand elements | pooling of the molecules of a graph neural network, one sampled batch of it | none | the presets at a small N (`small_fixed_2`, `small_broad`) |

[Table E1](#table-e1) uses the short names fixed length, narrow, moderate spread, heavy tail, many empty, few giant and
small inputs for these families.

Each family stresses a different part of the cost of a call: short and empty segments the work per segment, heavy tails
and giant segments the balance of the work, long fixed segments the reading of the data, small inputs the fixed cost of
the call. The collections and the survey show which families occur, but not how often, so every family is considered on
its own, without weights by frequency. The average length follows the input size only loosely (see [Appendix
A](#appendix-a-statistics-and-full-distributions-of-the-reference-inputs)), so the two are swept separately.

### E.3 Uses of segments of one length

A length is important when a documented use has it: an application, a library or a benchmark that reduces segments of
that length, with a source for `L` and for the number of segments or the input size. Where the source gives no number of
segments, it is chosen at the scale of the application. Documented application lengths provide the primary workload
anchors. Systematic length and segment-count sweeps complement these anchors as described in [Section
4.3](#43-fixed-length-segments-parameters-and-core-selection).

The documented lengths span 1 to 4,194,304. [Table E3](#table-e3) groups them into classes of length; each class
suggests a mapping of the segments to work-items, sub-groups or work-groups. About the classes:

- **Bounds.** The bounds of the classes are approximate: they depend on the sizes of the sub-groups and the work-groups
  of the device and on the number of elements a work-item reads, and an implementation may switch elsewhere.
- **Purpose.** The classes only make sure that every mapping has documented uses.
- **Not rules.** The classes and the suggested mappings explain possible algorithmic approaches; they do not restrict
  the choice of workloads and are not dispatch thresholds.
- **Reporting families.** They also differ from the reporting families of [Section
  4.3](#43-fixed-length-segments-parameters-and-core-selection).

<a id="table-e3"></a>**Table E3. Documented uses of segments of one length, by class of length.** One row per class: the
mapping it suggests, the uses with their lengths, and the range of the number of segments in these uses (from the
source, or chosen at the scale of the application).

| Length `L` | Mapping | Uses (lengths) | Segments `m` |
|---|---|---|---|
| 1 to 32 | a work-item per segment, or several segments per sub-group | batched sums over a short last axis (1 to 16); columns of network-flow linear programs (2); bilinear regridding (4); stencil rows (3 to 27); embedding features (1 to 27); the cuDF example (25) | 400 to 16,777,216 |
| 33 to 1,024 | a sub-group or a work-group per segment | rows of lattice-QCD matrices (39); vertical columns of climate models (72, 137); sequencing reads (50 to 300); quadrature points of finite elements (64 to 1,000); embedding features (100); normalization layers of language models (512, 768); trials of an information-theory toolkit (500, 1,000); tiles of an analog-hardware simulator (512); the classes of an image classifier (1,000) | 1 to 1,048,576 |
| 1,025 to 65,536 | a work-group per segment | normalization layers of language models (1,536 to 8,192); argmax over vocabularies (30,522 to 50,257); trials (2,000, 4,000); the dense matrix `dense2` (2,000) | 1 to 2,048 |
| above 65,536 | several work-groups per segment | argmax over vocabularies (128,256 to 256,000); slices and correlators of lattice QCD (110,592 to 442,368); an image and an embedding table as one segment (131,072, 196,608); trace columns of a prover (4,194,304) | 1 to 512 |

The uses of [Table E1](#table-e1) and of the survey of #2902 leave two gaps: few cases of many long segments, and few
lengths of 33 to 1,024 for which a source gives the number of segments. The following uses add such cases (normalization
layers of 512 to 8,192 elements, vertical columns, sequencing reads, quadrature points), with sources for the number of
segments or with sizes at the scale of the application:

- **Normalization layers of language models.** The RMSNorm of the Llama models reduces every token over the hidden size,
  `hidden_states.pow(2).mean(-1)`, and DeepSeek-V3 also normalizes its latent queries and keys and values over 1,536 and
  512 elements ([S24][s24]); the hidden sizes of models with an RMSNorm or a LayerNorm are 768 (GPT-2 and BERT-base,
  LayerNorm), 1,600 (GPT-2 XL), 3,584 (Qwen2.5-7B, Gemma-2-9B), 4,096 (Llama-2-7B, Llama-3-8B, Mistral-7B), 4,608
  (Gemma-2-27B), 5,120 (Llama-2-13B), 7,168 (DeepSeek-V3) and 8,192 (Llama-2-70B, Llama-3-70B) ([S55][s55]). A call is
  taken to process 2,048 tokens, a representative benchmark size motivated by the smallest of the defaults of
  `max_num_batched_tokens` that vLLM sets on GPUs (2,048, 8,192 and 16,384, by the use, the memory and the kind of the
  device) ([S26][s26]); it is not a confirmed size of every RMSNorm call.
- **Vertical columns of climate models.** The atmosphere of E3SM integrates the precipitable water of every column by a
  sum over its levels (the 72 levels of one configuration of E3SM), on the 21,600 columns of the `ne30np4.pg2` grid
  ([S14][s14]); the IFS and ERA5 have 137 model levels and vertical integrals among their parameters, on the 1,440
  longitudes and 721 latitudes (from -90 deg to +90 deg) of the 0.25 deg grid of ERA5 ([S15][s15]).
- **Sequencing reads.** FastQC computes the mean quality of every read over its bases ([S16][s16]), and the sequencer
  gives reads of 50, 100, 150 and 300 bases ([S17][s17]); 65,536 reads per call is a proposed batch size.
- **Quadrature points of finite elements.** MFEM computes the error of every element by a sum over its quadrature points
  ([S97][s97]); the bake-off problems of CEED use `q = p + 2` points per direction, i.e. 64, 512 and 1,000 points per
  hexahedron for the orders 2, 6 and 8, and their benchmark script runs up to 2<sup>18</sup>, 2<sup>13</sup> and
  2<sup>12</sup> elements on one process at these orders ([S18][s18], [S19][s19]).

**Real data.** A layout of one length is set by `m` and `L` alone, so a layout with the `m` and `L` of a documented use
reproduces it exactly, not as a fit, and a separate real-layout file is not needed for this purpose; an effect of the
values themselves on the performance is not excluded in general. Of the 15 real reference inputs, only `conf5_4-8x8-05`
has rows of one length; the other lattice-QCD matrices of its group, e.g. `conf5_0-4x4-10` and `conf6_0-4x4-30` with
3,072 rows and `conf6_0-8x8-30` with 49,152 rows, also have 39 entries in every row ([S4][s4]); `mc2depi` (CV 0.02) and
the others do not, and the 16th, `dense2`, is generated.

### E.4 Concentration and placement of long segments in further data

[Table E4](#table-e4) gives the concentration of the elements and the placement of the long segments in real data beyond
the 16 reference inputs. The values are computed from the public files, except those of Circuit5M, which are derived
from its published histogram of row lengths. They back the tail presets and `dominant_share` ([Section
3.2](#32-numerical-calibration)) with real maxima and concentrations, the empty shares of [Section
2.6](#26-empty-segments-and-ordering), and the orderings: the long segments of real data are often not placed at random,
but gathered at one end of the index.

<a id="table-e4"></a>**Table E4. Concentration and placement of long segments in further real data.** One row per data
set: the number of segments, the mean length, the maximum over the mean, the share of the elements in the longest 1 % of
the segments, the share of empty segments, and where the longest segments lie.

| Data and segments | Segments | Mean | Max / mean | Elements in the longest 1 % | Empty | Placement of the longest segments | Source |
|---|---|---|---|---|---|---|---|
| ASIC_680k (circuit matrix), rows | 682,862 | 5.67 | 69,712 | 24.3 % | 0 | - | ([S91][s91]) |
| Circuit5M (circuit matrix), rows | 5,558,326 | 10.7 | about 1.2 x 10<sup>5</sup> | 20 rows (6 of at least 10<sup>6</sup> elements, the longest of 1,290,501, and 14 of at least 10<sup>5</sup>) hold at least 12.9 % | 0.0 % | - | ([S92][s92]) |
| lp_osa_60 (linear program), rows | 10,280 | 137 | 1,266 | 82.8 % | 0 | about 80 % of the top 1 % of the rows lie in the last tenth of the rows | ([S91][s91]) |
| com-Youtube (social graph), degrees | 1,134,890 | 5.27 | 5,461 | 36.5 % | 0 | about 80 % of the top 0.1 % of the vertices lie in the first tenth of the ids | ([S104][s104]) |
| web-Google (web graph), in-degrees | 875,713 | 5.83 | 1,085 | 28.6 % | 18.4 % | - | ([S90][s90]) |
| ogbn-arxiv (citation graph), in-degrees | 169,343 | 6.89 | 1,910 | 39.9 % | 36.6 % | - | ([S105][s105]) |

**A mixture of fixed lengths.** The embedding bags of the MLPerf recommendation benchmark ([Table E1](#table-e1)) mix
fixed lengths: its 26 features have the constant lengths 1 (11 features), 2 (2 features), 3 (3 features), 5, 6 (2
features), 7, 8, 9, 10, 12, 27 and 100, in all 214 lookups per sample, 46.7 % of them in the feature of length 100. A
global batch of 65,536 samples gives 1,703,936 segments and 14,024,704 elements, and the segments of a feature form one
run. As an extended layout of the offsets benchmark this is the exact-weight histogram
`1:11,2:2,3:3,5:1,6:2,7:1,8:1,9:1,10:1,12:1,27:1,100:1` with the segments grouped by length, an ordering beyond shuffle
and cluster_zero ([Section 4.4](#44-extended-and-real-data-coverage)). ([S88][s88], [S11][s11])

### E.5 Catalog of the reference distributions

[Table E5](#table-e5) lists the 39 reference distributions and application-derived layouts behind [Section
2.2](#22-classes-of-the-reference-distributions-and-their-typical-members), with their classes.

- **Observed or modelled.** Thirty-seven of them are observed data; `dense2` is generated, and the half neighbor lists
  of LAMMPS are a model that stores each pair at the atom with the lower id.
- **Source of the statistics.** The statistics are computed from the public data, except for Circuit5M, the XGBoost and
  CatBoost groups and the two GraphBLAST graphs, whose values are published or derived from published values.
- **Longest segment.** The longest segment is given as its share of the elements.
- **Typical member of a class.** The typical member of a class in [Table 3](#table-3) is its medoid: the member with the
  smallest sum of Euclidean distances to the other members of its class, between the vectors `(log10(mean),
  log10(max/mean), 3 * e, 0.5 * log10(max(s, 1e-6)))`, where `e` is the share of empty segments, taken as 0 where it is
  not published, and `s` is the share of the elements in the longest segment. The weights 3 and 0.5 are a choice that
  brings the four features to comparable ranges.

<a id="table-e5"></a>**Table E5. The reference distributions and their classes.** One row per distribution, by class and
by max/mean within a class.

| Distribution | Segments | Mean | CV | Max / mean | Empty | Longest segment | Class | Source |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `conf5_4-8x8-05` | 49,152 | 39.0 | 0.00 | 1.00 | 0.0 % | < 0.01 % | One length | ([S4][s4], [Table A1](#table-a1)) |
| `dense2` | 2,000 | 2,000 | 0.00 | 1.00 | 0.0 % | 0.05 % | One length | ([S4][s4], [Table A1](#table-a1)) |
| `mc2depi` | 525,825 | 3.99 | 0.02 | 1.00 | 0.0 % | < 0.01 % | One length | ([S4][s4], [Table A1](#table-a1)) |
| LAMMPS rhodopsin, full neighbor lists | 32,000 | 752 | 0.03 | 1.10 | 0.0 % | < 0.01 % | One length | ([S9][s9]) |
| `consph` | 83,334 | 72.1 | 0.26 | 1.12 | 0.0 % | < 0.01 % | Narrow | ([S4][s4], [Table A1](#table-a1)) |
| `cant` | 62,451 | 64.2 | 0.22 | 1.22 | 0.0 % | < 0.01 % | Narrow | ([S4][s4], [Table A1](#table-a1)) |
| `pdb1HYS` | 36,417 | 119 | 0.27 | 1.71 | 0.0 % | < 0.01 % | Narrow | ([S4][s4], [Table A1](#table-a1)) |
| `shipsec1` | 140,874 | 55.5 | 0.20 | 1.84 | 0.0 % | < 0.01 % | Narrow | ([S4][s4], [Table A1](#table-a1)) |
| CMS, particle-flow candidates per event | 395,138 | 1,606 | 0.18 | 2.12 | 0.0 % | < 0.01 % | Narrow | ([S10][s10]) |
| `pwtk` | 217,918 | 53.4 | 0.09 | 3.37 | 0.0 % | < 0.01 % | Narrow | ([S4][s4], [Table A1](#table-a1)) |
| GraphBLAST, road_usa | about 24,000,000 | 2.40 | not published | 3.75 | not published | < 0.01 % | Narrow | ([S1][s1], [S39][s39], [S41][s41]) |
| LAMMPS rhodopsin, half neighbor lists (a model) | 32,000 | 376 | 0.52 | 2.10 | 0.1 % | < 0.01 % | Moderate spread | ([S9][s9]) |
| `rma10` | 46,835 | 50.7 | 0.55 | 2.86 | 0.0 % | < 0.01 % | Moderate spread | ([S4][s4], [Table A1](#table-a1)) |
| `cop20k_A` | 121,192 | 21.7 | 0.64 | 3.74 | 17.6 % | < 0.01 % | Moderate spread | ([S4][s4], [Table A1](#table-a1)) |
| CMS, jets per event | 14,113 | 3.82 | 0.55 | 4.18 | 0.2 % | 0.03 % | Moderate spread | ([S8][s8]) |
| CMS, muons per event | 14,113 | 1.27 | 0.45 | 6.28 | 0.7 % | 0.04 % | Moderate spread | ([S8][s8]) |
| XGBoost ranking groups (MSLR-WEB10k) | 6,000 | 121 | not published | 6.71 | 0.0 % | 0.11 % | Moderate spread | ([S1][s1], [S35][s35], [S53][s53]) |
| `mac_econ_fwd500` | 206,500 | 6.17 | 0.72 | 7.14 | 0.0 % | < 0.01 % | Moderate spread | ([S4][s4], [Table A1](#table-a1)) |
| ogbg-molhiv, atoms per molecule | 41,127 | 25.5 | 0.47 | 8.70 | 0.0 % | 0.02 % | Moderate spread | ([S101][s101]) |
| DLRM-DCNv2, embedding bags of 26 features | 1,703,936 | 8.23 | 2.33 | 12.1 | 0.0 % | < 0.01 % | Moderate spread | ([S88][s88], [S11][s11]) |
| `rail4284` | 4,284 | 2,634 | 1.60 | 21.3 | 0.0 % | 0.50 % | Heavy tail | ([S4][s4], [Table A1](#table-a1)) |
| PPI graph, degrees | 56,944 | 28.3 | 1.39 | 25.5 | 0.0 % | 0.04 % | Heavy tail | ([S89][s89]) |
| `scircuit` | 170,998 | 5.61 | 0.78 | 62.9 | 0.0 % | 0.04 % | Heavy tail | ([S4][s4], [Table A1](#table-a1)) |
| `web-Google` | 916,428 | 5.57 | 1.18 | 81.9 | 19.3 % | < 0.01 % | Heavy tail | ([S5][s5], [Table A1](#table-a1)) |
| GraphBLAST, soc-orkut | about 3,000,000 | 70.0 | not published | 393 | not published | 0.01 % | Heavy tail | ([S1][s1], [S39][s39], [S40][s40]) |
| web-Google, in-degrees | 875,713 | 5.83 | 6.73 | 1,085 | 18.4 % | 0.12 % | Extreme tail | ([S90][s90]) |
| lp_osa_60 | 10,280 | 137 | 21.4 | 1,266 | 0.0 % | 12.31 % | Extreme tail | ([S91][s91]) |
| `soc-LiveJournal1` | 4,847,571 | 14.2 | 2.54 | 1,426 | 11.1 % | 0.03 % | Extreme tail | ([S5][s5], [Table A1](#table-a1)) |
| `webbase-1M` | 1,000,005 | 3.11 | 8.16 | 1,513 | 0.0 % | 0.15 % | Extreme tail | ([S4][s4], [Table A1](#table-a1)) |
| ogbn-arxiv, in-degrees | 169,343 | 6.89 | 9.82 | 1,910 | 36.6 % | 1.13 % | Extreme tail | ([S105][s105]) |
| com-Youtube, degrees | 1,134,890 | 5.27 | 9.64 | 5,461 | 0.0 % | 0.48 % | Extreme tail | ([S104][s104]) |
| ASIC_680k | 682,862 | 5.67 | 116 | 69,712 | 0.0 % | 10.21 % | Extreme tail | ([S91][s91]) |
| Circuit5M | 5,558,326 | 10.7 | 127 | 120,506 | 0.0 % | 2.17 % | Extreme tail | ([S92][s92]) |
| CMS, electrons per event | 14,113 | 0.21 | 2.43 | 24.1 | 83.0 % | 0.17 % | Mostly empty | ([S8][s8]) |
| CMS, photons per event | 14,113 | 0.25 | 2.36 | 28.5 | 81.2 % | 0.20 % | Mostly empty | ([S8][s8]) |
| CMS, fat jets per event | 14,113 | 0.12 | 3.67 | 32.4 | 92.2 % | 0.23 % | Mostly empty | ([S8][s8]) |
| CMS, FSR photons per event | 14,113 | 0.03 | 5.47 | 60.1 | 96.7 % | 0.43 % | Mostly empty | ([S8][s8]) |
| CatBoost groups (Adult, native-country) | 42 | 775 | not published | 37.6 | 0.0 % | 89.59 % | Dominant segment | ([S1][s1], [S36][s36], [S37][s37]) |
| web-Google, connected components | 2,746 | 319 | 51.2 | 2,684 | 0.0 % | 97.73 % | Dominant segment | ([S90][s90]) |

## Appendix F. Measurement methodology in detail

This appendix details the measurement and judging methods behind Sections [5](#5-measurement-methodology) and
[6](#6-evaluation-and-adoption); where it and Sections [5](#5-measurement-methodology)-[6](#6-evaluation-and-adoption)
differ, Sections [5](#5-measurement-methodology)-[6](#6-evaluation-and-adoption) apply. The statistical procedure of
[F.5](#f5-how-results-are-judged) and [F.7](#f7-judging-the-fixed-length-overloads) is an optional candidate for future
automation: it does not impose acceptance gates or mandatory A/A rounds on the initial implementation, and its
thresholds are provisional until they are validated ([Section 6.2](#62-validate-coverage-before-finalizing-the-core)).
Where [F.5](#f5-how-results-are-judged) and [F.7](#f7-judging-the-fixed-length-overloads) say that a run includes
something, that a mean must not exceed a bound or that a result fails the change, they describe this candidate
procedure, not a requirement of this RFC.

### F.1 Measurement protocol

- **Timer.** Every call is timed on the host, including the wait for its completion, so its time includes the fixed cost
  of the call.
- **Repetitions.** One run of a point is one process:
  - **Warm-up.** 5 warm-up calls (`WARMUP_ITERS`).
  - **Timed calls.** Then a number of timed calls that is fixed once, after the warm-up: the target time (3 s,
    `TARGET_BENCHMARK_TIME`) divided by the mean time of the warm-up calls 2 to 5, but at least 1 and at most the option
    `-i` of the runner (default 100), so that the timed calls take about 3 s unless a bound is reached.
  - **Result of the run.** The existing harness reports as the result of the run the median of all its calls but the
    first, i.e. of the last four warm-up calls and the timed ones, together with the mean and the spread.
  - **The column `trial`.** The number of calls that the CSV reports (the column `trial`) is the number of these calls,
    i.e. 4 plus the timed calls.
  - **Target estimator.** The target estimator is that of [Section 5](#5-measurement-methodology).
- **Cache state.** Cold by default.
  - **Cold state.** The benchmarks are built with `CACHE_FLUSHING_LEVEL=1`, the build default of the harness. This build
    goes through a buffer 40 times the size of the cache that the GPU reports (on the host, a buffer of 4 MB per core,
    at most 256 MB) before every call, with the aim of flushing the last-level cache, as NVBench ([S94][s94]) and
    primbench ([S95][s95]) flush it by default.
  - **Which state is primary.** The existing workflow of the oneDPL benchmarks measures both states in its weekly run
    and the warm state by default in a run started by hand. Which state the primary measurements of these two benchmarks
    use is one of the decisions requested ([Section 1.1](#11-decisions-requested)).
  - **What the flush guarantees.** The flush aims to make every call read its input from memory, whatever the size of
    that cache, but it does not guarantee that every access misses.
  - **Read, not write.** The existing harness writes the buffer; this RFC proposes to read it instead, a change of the
    harness that is not merged yet. A flush that writes, as NVBench and primbench do (a memset of a buffer of the size
    of the L2 cache, or of 256 MiB), leaves the cache full of modified lines, and the measured call pays for writing
    them back to memory while it reads its input, for up to the size of the cache. This cost grows with the cache and
    would bring back into the cold times the difference of the caches that the cold state aims to remove
    ([F.3](#f3-normalization-of-the-times-across-devices)). The lines that a read leaves are clean, and replacing them
    needs no write-back.
  - **Warm state.** A build with `CACHE_FLUSHING_LEVEL=0` keeps an input that fits into the cache there between the
    calls, as in an application that calls the algorithm repeatedly on the same data. For an input much larger than the
    cache both states read most of the input from memory, so their times are expected to be close, though not
    necessarily equal (whether an input is larger than the cache depends on the device).
  - **A third build.** `CACHE_FLUSHING_LEVEL=2` generates the input anew before every call; it is not used here.
  - **Which times the rules use.** The rules of [F.5](#f5-how-results-are-judged) use the cold times; the warm times are
    only reported, as a separate diagnostic.
- **Types.** The values are `float`, the default of the harness build (`VALTYPE`). The offsets are `std::uint32_t` when
  the input size and the number of offsets fit into 32 bits, as in most CSR data, else of the type `SEGTYPE` (default
  `std::size_t`); the CSV records the width (`offset_bits`).
- **Included and excluded.** As defined in [Section 5](#5-measurement-methodology), with the reasons in
  [F.2](#f2-what-the-time-of-a-call-consists-of); the reads back to the host are those of the small values that the
  algorithm needs there.
- **Why.**
  - **Single synchronous calls.** Other harnesses hide the fixed cost with batches of calls; single synchronous calls
    keep the fixed cost, which dominates small inputs.
  - **Cold state.** The harnesses of CUB and rocPRIM measure the cold state by default ([Table D4](#table-d4); NVBench
    also adds a batch of calls run back to back). The cold state reduces the dependence of the times on the sizes of the
    last-level caches of different devices. A warm input somewhat larger than the cache of one device but not of the
    other is read from memory on the first and from the cache on the second.
  - **Warm state.** Near the size of the cache the warm time depends on which part of the input stays there between the
    calls, so it changes with the order of the reads, not only with the work. The warm state shows repeated calls on the
    same data.

### F.2 What the time of a call consists of

The time of a call consists of a fixed part (the preparation on the host, the allocation of temporary memory, the kernel
launches, the reads back to the host and the wait for the completion), the reading of the data, from the last-level
cache or from memory, and the computations, which overlap with the reading. The benchmarks measure all of these. They
exclude the compilation of the kernels, which the warm-up calls pay, because it is paid once per application and depends
on the compiler and on the caching of the compiled kernels rather than on the algorithm. They also exclude the transfers
of the data between the host and the device, by keeping the input in the memory of the device, because they depend on
where the application keeps its data and any implementation would pay the same for them. The CUB counterpart takes its
temporary memory from the caller, as the interface of CUB lets an application do, and the benchmark allocates it once,
outside the timed call, so the times of CUB lack this part of the fixed cost.

### F.3 Normalization of the times across devices

This section is descriptive: cross-device normalization is outside the scope of the initial proposal ([Section
6.1](#61-regression-policy)), and nothing in it is required of the initial implementation. oneDPL and CUB run on
different GPUs, so their raw times compare both the code and the GPU. Decisions use the raw times
([F.5](#f5-how-results-are-judged)); two numbers can separate the speed of the memory of a GPU from the work of the
code:

```
T_norm = T - R(B) + R_ref(B)        E = R(B) / T
```

- `T` is the measured time of a call of oneDPL, the median of a run ([F.5](#f5-how-results-are-judged) writes it `t_old`
  or `t_new`, by the version).
- `B` is the logical number of bytes the call reads and writes: `B_offsets` for the offsets overload and `B_fixed` for
  the fixed-length overloads ([F.4](#f4-metrics-and-reporting)).
- `R(B)` is the time of an ideal call on the GPU on which oneDPL runs that only moves `B` bytes: one kernel that does
  nothing but read and write them, timed like `T` in the same run, so that it includes the fixed cost of a call.
- `R_ref(B)` is the same on the paired device, the NVIDIA GPU of a comparable class on which the CUB counterpart runs.

How the two numbers read:

- **`T_norm`.** The normalized time replaces what even an ideal call needs on the GPU on which oneDPL runs with what it
  needs on the paired device, so what is left is the extra work of the code of oneDPL: more kernels, waits,
  computations. It is compared with the time of the CUB counterpart on the paired device.
- **`E`.** The efficiency needs no paired device: 1 means that the call is as fast as moving its bytes once, 0.5 that it
  takes twice as long; it can exceed 1 when the input of the call stays in the cache.
- **Limits.** Both are approximate: the ideal call `R(B)` profits from the caches of its own GPU, and on a GPU reading
  and computing overlap, so a part of the work costs no extra time. Neither enters a rule.

The cold state of [F.1](#f1-measurement-protocol) aims to take one difference of the GPUs out of the raw times: the size
of the last-level cache. A pair of devices may differ in it several times over, so the warm times compare the caches
rather than the code ([F.1](#f1-measurement-protocol), Why). In the cold state every call is meant to read its input
from memory on both, so the comparison depends less on the sizes of their caches, provided that the flush leaves no
modified lines in the cache ([F.1](#f1-measurement-protocol)). The speed of the memory and the fixed cost of a call stay
in the raw times, and the normalization above separates the first. This does not make the devices directly comparable.

### F.4 Metrics and reporting

For every point and device the benchmark reports the median time, the number of timed calls (the sample count, without
the warm-up calls; the `trial` column of the existing CSV also counts four warm-up calls,
[F.1](#f1-measurement-protocol)), the number of segments, the width of the offsets, for the offsets benchmark the
version of the generator and the layout hash, for the fixed-length benchmark the canonical (L, M) identifier (Sections
[3.5](#35-two-benchmarks-shared-configuration-infrastructure) and [3.6](#36-reproducibility-and-integration)). The
report adds the ratio to the key-based `reduce_by_segment` on the same segments and the effective bandwidth `B / T`,
with the logical byte count `B` of the call:

```text
B_offsets = N * sizeof(input_type) + (M + 1) * sizeof(offset_type)
            + M * sizeof(output_type)
B_fixed   = N * sizeof(input_type) + M * sizeof(output_type)
```

Effective bandwidth is the logical input/output byte count divided by completed-call latency. It is not a measurement of
actual device-memory traffic and excludes additional internal passes and temporary storage traffic. The report may also
give the ratio to CUB, the warm times, the estimates of the points and the thresholds `delta_i` of
[F.5](#f5-how-results-are-judged).

The key-based `reduce_by_segment` cannot express empty segments, so on inputs with empty rows it produces fewer results
and is excluded from the comparison there.

### F.5 How results are judged

In this candidate procedure (see the beginning of this appendix), results are judged against the old version of oneDPL,
the merge base of the change (for the first version of the fixed-length overloads, the offsets overload; see
[F.7](#f7-judging-the-fixed-length-overloads)), on the same device: on the core points by the geometric means per family
and over the set, and on every point of the core by a bound on a single point. The items below define the rounds and the
estimate of a point, these bounds, the re-measurement, the handling of failures, the comparison with CUB, the other
points, where the rules apply, and the reasons for the bounds. A ratio here is new / old, so the geometric mean `G`
below is the inverse of the geometric mean of the speedups `S = T_old / T_new` of [Section
6](#6-evaluation-and-adoption); cache modes, devices and overloads are not combined.

- **Rounds and a point.**
  - **Rounds.** A change is measured in at least 6 rounds, in pairs (an even number of rounds). A round runs every point
    once with the old and once with the new version, each run in its own process.
  - **Order.** The points run in a new random order in every round, all drawn from one fixed seed, which the report
    prints. The two versions of a point run back to back, the old one first in one round of a pair and the new one first
    in the other.
  - **Same conditions.** Both versions are built with the same compiler and options from the same benchmark sources,
    generator and configuration files, so that only the oneDPL headers differ (for the first version of the fixed-length
    overloads, whose old version is the offsets overload, the two versions are two benchmarks of the same headers, run
    on the same layouts), and run on the same device in the same job.
  - **Estimate.** The estimate of a point `i` is the median of its ratios new / old over its `r_i` rounds (at least 6,
    and 6 more after a re-measurement).
  - **Significantly slower.** The point is significantly slower when at least `ceil(0.8 * r_i)` of its ratios (5 of 6
    rounds) exceed `1 + delta_i`, with `delta_i = max(3 %, 3 * sigma_i)`.
  - **The noise `sigma_i`.** `sigma_i` is the sample standard deviation of `ln(t_old / t_old')`, the logarithm of the
    ratio of the two runs of the old version (`t_old` and `t_old'`) of a round, over at least 10 rounds of an A/A run of
    the point by the same scheme, in which the old version is run against itself; for small `sigma_i` it equals the
    relative noise of a ratio.
  - **Which points have an A/A run.** Every A/B run includes the A/A run of the core points; the other points, which
    have none, take `delta_i = 3 %`, which only decides whether the report calls a point significantly slower.
  - **A noisy point.** When `sigma_i` of a core point exceeds 5 %, the A/A run of that point is repeated in new rounds
    (at least 10), at most twice, and `sigma_i` is taken from the last repetition alone; until the repetition ends the
    verdict of the device is not final.
  - **A point that is not judged.** If `sigma_i` is still above 5 % after two repetitions, or if its old version fails
    in the A/A run but not in the A/B rounds, so that `sigma_i` is undefined, the point is not judged on this device: it
    leaves the means and the CUB rule, stays subject to the 10 % rule, takes `delta_i = 3 %` for the report, and the
    report lists it as a candidate for a review of the core. If the old version fails in the A/B rounds too, the rule of
    Failures applies.
  - **Use of the test.** The significantly slower points are reported; the rules below decide, some of them through this
    test.
- **A family.** The geometric mean `G` of the estimates over the core points of each family must not exceed 1.02 by more
  than its noise: with logarithms, `ln(G) <= ln(1.02) + 3 * sqrt(sum(pi/2 * sigma_i^2 / r_i)) / p` for its `p` points
  that are still in the means, `pi/2 * sigma_i^2 / r_i` being the asymptotic variance, for normal noise, of the median
  of the `r_i` logarithms of the ratios of point `i`; the errors of different points are taken as independent. So a loss
  in one family is not hidden by gains in the others.
- **The set.** The geometric mean of the estimates over the core points of an overload must not exceed 1.00 by more than
  its noise, computed in the same way, with `p` the number of core points that are still in the means (all of them when
  none has left). The families count in proportion to their numbers of points, and the bound per family protects the
  families with few points. A family or the set with no point left in the means is not judged, and the report lists it.
  The report gives, for the set and for every family, the number of its core points that are still in the means.
- **Any single point (the 10 % rule).** No point of the core, at any of its sizes, may be more than 10 % slower than in
  the old version: a point breaks the rule when at least `ceil(0.8 * r_i)` of its ratios exceed 1.10, which puts its
  estimate above 1.10 too. The report lists the worst point, the 90th percentile of the estimates of these points (the
  higher neighboring value, no interpolation, as in [Table A1](#table-a1)) and the number of significantly slower
  points.
- **Re-measurement.** All rules are first evaluated on the rounds measured. The points named by the failed rules, i.e.
  every point that breaks the 10 % rule, every core point of a family or of the set that fails, and every point whose
  CUB status changed, are measured once more in 6 new rounds, which are added to their earlier ones (`r_i = 12` when the
  first measurement had 6 rounds); then all rules are evaluated again, and this verdict is final.
- **Failures.**
  - **Repeat.** A crash or a timeout of either version on any point is run once more, right after the failure, and the
    repeat takes the place of the failed run in its round. A failed verification is not repeated (a benchmark reports a
    failed verification by the message `FAILED` that it prints to the standard error before it aborts, so the driver of
    the A/B run tells it from a crash by that message, not by the exit status).
  - **The new version fails.** A failure of the new version that recurs, or a failed verification of it, fails the
    change. The report lists every failure, also one that did not recur.
  - **Timeout.** A timeout is a process that runs longer than 600 s (the option `-t` of the runner).
  - **Verification.** The verification of `reduce_by_segment_offsets` compares every sum with a reference summed in
    `long double` within a relative 10<sup>-3</sup>, which assumes that long sums are formed from partial sums combined
    in a tree, as parallel implementations do (the input values are not negative, so a sum has no cancellation, and an
    empty segment must give exactly the initial value), and fails on a NaN or an infinity.
  - **The old version fails.** If the old version fails on a point (a crash or a timeout that recurs, or a failed
    verification), whatever the new version does there, the change does not fail through that point: the whole point is
    excluded from every rule and leaves the means, and the report lists it.
  - **Too few samples.** The number of samples of a version of a point is the number of its timed calls, without the
    warm-up calls, the smallest over its runs in the rounds of the A/B run, the re-measurement included. If either
    version has fewer than 10 samples, the rule of [Section 5](#5-measurement-methodology) applies: the point is
    remeasured or reported as inconclusive. The report lists these points.
  - **The driver.** The driver of the A/B run starts every run itself, with the benchmark binary and its configuration
    of the point, or with the runner on a configuration of one point, in a data directory of its own for every run,
    because the runner erases the earlier files of the benchmark in its data directory; with the runner it passes `-e`,
    so that a failed or skipped run shows in the exit status, and `-t 600`.
- **CUB.** This comparison is descriptive only ([Section 6.1](#61-regression-policy)); the rule below belongs to the
  candidate procedure.
  - **The rule.** A core point is slower than CUB when its time exceeds that of CUB on the paired device by more than
    `delta_i`. A change must not make slower than CUB a core point that was not slower before.
  - **Change of status.** The status of a point changes when `t_new > (1 + delta_i) * t_CUB` and `t_old <= (1 +
    delta_i) * t_CUB` and the point is significantly slower, where `t_old` and `t_new` are the medians of the times of
    the old and the new version over the rounds of the point and `t_CUB` is the cold time of the point on the paired
    device, measured by the same protocol. The number of such points therefore does not grow through a significant
    slowdown.
  - **A tripwire.** The status depends on the pair of devices, so it is a tripwire, not a property of the code ([Section
    5.1](#51-types-and-operations-a-separate-benchmark-axis)).
  - **Points without a CUB time.** The CUB times lack the allocation of the temporary memory (see
    [F.2](#f2-what-the-time-of-a-call-consists-of)); a point without a CUB time (not measured, e.g. at its full size, a
    failure of CUB, no paired device or a layout hash different from that of the oneDPL result) is not judged by this
    rule, and the report lists it.
  - **Critical points.** Points that have a CUB time, where the time of the new version, the median over its rounds, is
    at least 2x that of CUB, are critical and are addressed first; this mark does not enter the verdict, and the points
    with `n` < 2<sup>16</sup> are exempt from it, because their time in oneDPL includes the allocation of the temporary
    memory, which that of CUB does not. The status rule has no such exemption, because it needs a significant slowdown
    of the new version, which the allocation in the time of oneDPL does not cause (it is the same in both versions).
- **Other points.** The other points (the extended sweeps and the other uses) are diagnostic: they are reported, do not
  enter the means and are not bound by the rules of this procedure; a doubtful result on a layout derived from a
  reference input is checked on its real file on demand ([Appendix B](#appendix-b-real-data-files)).
- **Where the rules apply.** The rules apply in the A/B run of a change of the algorithm, on every device of the run,
  and in the local checks: a change that breaks a bound on any device needs a reason that the reviewers accept. A
  comparison of runs of the same code, taken at different times, finds regressions that come from other changes, such as
  the compiler, the runtime or shared code, and does not judge a change; its list of points more than 10 % slower is
  informative, with no noise rule: it triggers a look, not a verdict. A local check is advisory: it uses a stored
  `sigma` and does not replace the A/B run.
- **Cost.** For every core point an A/B run takes at least 6 rounds of two runs and an A/A run of at least 10 rounds of
  two runs, i.e. at least 32 runs, each a process with up to about 3 s of timed calls ([F.1](#f1-measurement-protocol)).
  For the 54 core points this is at least 1,728 runs per device and cache state, up to about 1.4 hours of timed calls
  alone, before the warm-up calls, the preparation of the inputs, the cache flushes and the re-measurements. This cost
  is one reason why the procedure is a candidate and not a part of the initial protocol ([Section 6.4](#64-suite-cost)).
- **Why these bounds.** 3 % is the floor of `delta_i`: it equals `3 * sigma_i` for `sigma_i = 1 %`, a quiet point; `3 *
  sigma_i` widens it for a noisier one. The bounds on the means, 1.02 for a family and 1.00 for the set, are tighter
  than the 10 % bound for one point because a mean of several points is less noisy. The allowance for the noise of a
  mean keeps a change without effect from failing by noise; a family of one point gets the allowance of one point. 10 %
  for one point is above the noise of a point with `sigma_i` up to 5 %, and the rule needs at least `ceil(0.8 * r_i)` of
  the ratios above 1.10, so a confirmed loss of that size is real. A gap of 2x to CUB is too large for tuning and points
  to a structural problem. The numbers of rounds (6 for an A/B run, 10 for an A/A run), the share 0.8 and the limit of
  5 % on `sigma_i` are engineering choices; the share 0.8 lets one round of six, or two of twelve, disagree with the
  verdict. These thresholds are provisional until they are validated ([Section
  6.2](#62-validate-coverage-before-finalizing-the-core)).

### F.6 Measurement of the fixed-length overloads

- **Protocol.** The protocol of [F.1](#f1-measurement-protocol), with a device execution policy: cold by default and
  also warm as a separate diagnostic, the same harness and the same values, so that the fixed-length overloads, the
  offsets overload and CUB read identical inputs, laid out as described in [Section
  3.5](#35-two-benchmarks-shared-configuration-infrastructure). As for the offsets, `num_segments` and `segment_length`
  are passed in 32 bits when the input size fits into 32 bits, else in 64 bits; the CSV records the width. The benchmark
  verifies its result as `reduce_by_segment_offsets` does (the same reference, tolerance and NaN rule; the reference
  sums the segments of the layout).
- **Comparisons.** The fixed-length overload is compared with the offsets overload on the same layout, by running the
  benchmark of the offsets overload on the same fixed-length configuration; this shows what the known length gains and
  how much the offsets overload loses on segments of one length. Where available, it is also compared with the
  fixed-size `cub::DeviceSegmentedReduce::Reduce(..., num_segments, segment_size, ...)` on the paired device. CUB has
  this overload since CCCL 3.1, so the CUB counterpart needs CCCL 3.1 or later; CUB takes a 64-bit count and an `int`
  length ([S51][s51]). The benchmark of this overload in CUB itself runs the lengths 2<sup>0</sup> to 2<sup>16</sup> at
  2<sup>16</sup> to 2<sup>28</sup> elements, one call per sample, and counts the same bytes, the input and the results
  ([S51][s51]); its numbers are comparable with those of oneDPL only with the caveats of any comparison between
  different harnesses.
- **One segment.** On the points with `m = 1` the call is also compared with `oneapi::dpl::reduce` over the whole input,
  the `reduce` benchmark of the suite on the same size: a call with one segment is a full reduction and should not be
  slower than it. The ratio is reported, not judged.
- **Metrics.** The effective bandwidth is `B_fixed / T` ([F.4](#f4-metrics-and-reporting)), and the normalization of
  [F.3](#f3-normalization-of-the-times-across-devices) uses `B_fixed` in place of `B`.
- **Not benchmarked.** Every point has `n = m * L`. A last segment that crosses the end of the input, segments beyond
  it, `num_segments <= 0`, `segment_length < 0` and `segment_length == 0` follow the semantics of the RFC (the rules for
  the types and negative values of `num_segments` and `segment_length`, and for bounding the input and negative offsets)
  and are checked by the tests of the implementation, not by these benchmarks; their cost is a few comparisons on the
  host.

### F.7 Judging the fixed-length overloads

- **The rules.** The rules of [F.5](#f5-how-results-are-judged) apply with the core points of the fixed-length benchmark
  as the core. Every A/B run of the fixed-length benchmarks includes the A/A run of their core points. The other points
  take `delta_i = 3 %`. All core points of this benchmark are judged as one set, so the bound on the set (1.00, stricter
  than the 1.02 of a family) is the mean bound that decides for the later versions; the CUB rule and the 2x mark apply
  to the core points that have a CUB time; the other points are reported only. The reporting families of [Section
  4.3](#43-fixed-length-segments-parameters-and-core-selection) (short, medium, long) are reported separately, but not
  bounded separately when they have too few core points for a mean of their own; a loss in one family shows in the mean
  of the set, and a loss of one point beyond 10 % is caught by the 10 % rule.
- **The first version.** The first implementation of these overloads for device policies has no old version: the offsets
  overload takes the place of the old version in every rule that needs one, namely the rounds, the number of timed calls
  (Too few samples), the failures, the re-measurement, the 10 % rule and the CUB rule (`t_old` is the median time of the
  offsets overload on the same layouts). `sigma_i` comes from the A/A run of the offsets overload, the old version, on
  the core points; the rules of the A/A run apply unchanged, including an old version that fails in it. Under this
  candidate procedure the first version passes when no rule of Failures fails it (a crash or a timeout that recurs, or a
  failed verification; too few timed calls make a point inconclusive, see Failures in
  [F.5](#f5-how-results-are-judged)), it is significantly slower than the offsets overload on none of the core points
  (the test of Rounds and a point in [F.5](#f5-how-results-are-judged)), and it breaks the 10 % rule on no point, a core
  point included. This covers the CUB rule, whose change of status needs a significant slowdown. A core point that is
  significantly slower than the offsets overload, and every point that breaks the 10 % rule, is measured once more in 6
  new rounds, the tests are applied again to the 12 rounds, and this verdict is final. A core point that is not judged
  on this device is subject to the 10 % rule only. The 2x mark against CUB is reported as for the later versions, on the
  core points that have a CUB time. The mean bounds do not apply to the first version. The later versions are judged
  against their old version, by all the rules.
- **Runs.** The A/B run of the first version also measures the offsets overload on the points of the benchmark, as its
  old version; that of a later version does not measure it.
- **Results.** They have the form of those of the offsets benchmark, with the widths of `num_segments` and
  `segment_length` in place of that of the offsets; the report gives, on every point where both were measured, the ratio
  of the time of the fixed-length overload to that of the offsets overload (the same direction as new / old).

## Appendix G. The cop20k_A ordering experiment

This is a preliminary prototype observation. A prototype of the offsets implementation ([S49][s49]) was run on the 16
reference inputs ([Appendix B](#appendix-b-real-data-files)) besides synthetic layouts. On one of them, `cop20k_A`, it
was about an order of magnitude slower on a GPU than on the other inputs of the same size; the CPU device was not
affected, nor was the earlier implementation of the algorithm. The synthetic layouts of the time, like those of the
ModernGPU and CUB benchmarks ([Appendix D](#appendix-d-review-of-existing-benchmarks-of-segmented-reduction)), draw the
lengths independently and did not show the effect.

**Method.** The times were medians of repeated calls in the oneDPL benchmark harness ([Section
5](#5-measurement-methodology), [F.1](#f1-measurement-protocol)), on the real files of [Appendix
B](#appendix-b-real-data-files) and on synthetic layouts of 100,000 segments of lengths 1 to 40 with one run of R empty
segments placed at 20 % of the input, on a GPU and on the CPU device. The prototype was the implementation of PR #2875
at that time ([S49][s49]); the change that removed the effect is part of the same pull request.

**Variants.** To separate the distribution of the lengths from their placement, the input was run in four variants with
the same elements: the original order of the rows; the same row lengths shuffled; the same row lengths sorted; and the
rows without the empty ones. Shuffled, or without its empty rows, the input ran at the speed of the other inputs;
sorted, it was slow again. The cause was therefore not the distribution of the lengths but their placement.

**Cause.** `cop20k_A` has all of its 21,349 empty rows (17.6 %) in one contiguous run ([Table A1](#table-a1), "Longest
empty run"). `web-Google` and `soc-LiveJournal1` have more empty rows, but in short runs (at most 9 and 84), and were
fast. A synthetic check with one run of R empty segments among short ones, R from 0 to about one million, reproduced the
effect: the time grew in proportion to R. The implementation was then changed to skip a long run of empty segments: it
searches the end of the run near its start and writes the initial values of the run with wide stores. After the change
the time no longer depended on the length of the run in the studied range, R up to about one million.

**Lessons.** Generators that draw the lengths independently practically never produce such a run, so the benchmarks need
controls of the placement (the matched ordering pair and the clustered zeros of [Section
3](#3-offsets-generator-requirements)) and the real inputs as a check of the coverage ([Section
6.2](#62-validate-coverage-before-finalizing-the-core)). This is also why studies of sparse matrix-vector multiplication
use real matrices besides synthetic inputs: the Williams and Bell-Garland set is used by ModernGPU, CSR5 and Merrill and
Garland ([Appendix D](#appendix-d-review-of-existing-benchmarks-of-segmented-reduction)). Once a pattern like this is
found, it can be turned into a cheap synthetic layout, here a long run of empty segments; the real data mainly serves to
discover such cases.

## References and provenance

The links below are the cited sources, not a claim that every upstream repository has been independently executed or
revalidated. S1 preserves the usage survey of #2902; the other items identify supporting data, code and issues. For
every call-site row and its embedded source links, follow S1. Statistical summaries taken from S1 are reported/derived
evidence; the statistics of the reference inputs and of the other data sets are computed from the cited data; design
choices in this RFC are proposals.

- **S1.** [oneDPL PR #2902](https://github.com/uxlfoundation/oneDPL/pull/2902), [usage_pattern_study.md at commit
  11039f5](https://github.com/uxlfoundation/oneDPL/blob/11039f5f1809dff27e4d8cde5dddd5a8eabd3bf9/rfcs/proposed/segmented_reduce/usage_pattern_study.md).
  AI-assisted secondary survey of library call sites and workload information.
- **S2.** [CuPy #8092: fixed-N power-of-two sweep](https://github.com/cupy/cupy/issues/8092)
- **S3.** [CCCL #921: one million length-2 sums, historical measurements](https://github.com/NVIDIA/cccl/issues/921)
- <a id="s4"></a>**S4.** T. A. Davis and Y. Hu, The University of Florida Sparse Matrix Collection, ACM Transactions on
  Mathematical Software 38(1), 2011: [the paper](https://doi.org/10.1145/2049662.2049663); [the SuiteSparse Matrix
  Collection](https://sparse.tamu.edu).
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
- **S50.** [oneDPL fixed-length implementation PR #2951](https://github.com/uxlfoundation/oneDPL/pull/2951)
- <a id="s51"></a>**S51.** NVIDIA CCCL, the fixed-size segmented reduction of CUB: [the
  benchmark](https://github.com/NVIDIA/cccl/blob/93f95c1a51762bb7814611e9ce6533cbb38c8a55/cub/benchmarks/bench/segmented_reduce/fixed_size_base.cuh);
  [the mappings (a thread, a warp or a block per
  segment)](https://github.com/NVIDIA/cccl/blob/afde9a4f81883a2efb2fe4b8b7a11a107e4d205a/cub/cub/device/dispatch/kernels/kernel_segmented_reduce.cuh);
  [the two passes for long
  segments](https://github.com/NVIDIA/cccl/blob/c74fcd9013d0cda846eb650d2afe396704dc1cf9/cub/cub/device/dispatch/dispatch_segmented_reduce.cuh).
- **S52.** [XGBoost ranking group
  configuration](https://github.com/dmlc/xgboost/blob/d3fbc502938b0f466df73471860c1620b7cc3c08/src/common/ranking_utils.cu#L158-L168)
- **S53.** [MSLR-WEB10k statistics cited
  by #2902](https://datasets-server.huggingface.co/statistics?dataset=philipphager/MSLR-WEB10k&config=default&split=train)
- **S54.** [AIHWKit batch maximum reduction call
  site](https://github.com/IBM/aihwkit/blob/b5aeea78859a4a028975519e154088d3ae0efeaf/src/rpucuda/cuda/maximizer.cu#L331-L360)
- <a id="s55"></a>**S55.** Model hidden sizes: [GPT-2,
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
- **S56.** R. F. Boisvert, R. Pozo, K. Remington, R. F. Barrett and J. J. Dongarra. [Matrix Market: A Web Resource for
  Test Matrix Collections](https://math.nist.gov/MatrixMarket). In: Quality of Numerical Software, Chapman & Hall, 1997.
- **S57.** Y. Saad. [Iterative Methods for Sparse Linear Systems](https://doi.org/10.1137/1.9780898718003). 2nd ed.,
  SIAM, 2003, Chapter 3 (storage schemes of sparse matrices).
- **S58.** D. Chakrabarti, Y. Zhan and C. Faloutsos. [R-MAT: A Recursive Model for Graph
  Mining](https://doi.org/10.1137/1.9781611972740.43). Proceedings of the SIAM International Conference on Data
  Mining, 2004.
- **S59.** P. Boldi and S. Vigna. [The WebGraph Framework I: Compression
  Techniques](https://doi.org/10.1145/988672.988752). Proceedings of WWW'04, 2004.
- **S60.** T. A. Davis. [Direct Methods for Sparse Linear Systems](https://doi.org/10.1137/1.9780898718881). SIAM, 2006
  (structural rank and structurally singular matrices).
- **S61.** A. Clauset, C. R. Shalizi and M. E. J. Newman. [Power-Law Distributions in Empirical
  Data](https://doi.org/10.1137/070710111). SIAM Review 51(4), 2009 (power laws, Zipf and Pareto distributions, heavy
  tails, the maximum likelihood fit with a lower bound).
- <a id="s62"></a>**S62.** C. Demetrescu, A. V. Goldberg and D. S. Johnson (eds.). *The Shortest Path Problem: Ninth
  DIMACS Implementation Challenge.* DIMACS Series in Discrete Mathematics and Theoretical Computer Science 74,
  AMS, 2009. <https://doi.org/10.1090/dimacs/074>; D. A. Bader, H. Meyerhenke, P. Sanders and D. Wagner (eds.). *Graph
  Partitioning and Graph Clustering: Tenth DIMACS Implementation Challenge.* Contemporary Mathematics 588, AMS, 2013.
  <https://doi.org/10.1090/conm/588>
- **S63.** R. C. Murphy, K. B. Wheeler, B. W. Barrett and J. A. Ang. [Introducing the Graph 500](https://graph500.org).
  Cray User Group, 2010.
- **S64.** W. Liu and B. Vinter. [CSR5: An Efficient Storage Format for Cross-Platform Sparse Matrix-Vector
  Multiplication](https://doi.org/10.1145/2751205.2751209). Proceedings of ICS'15, 2015.
- <a id="s65"></a>**S65.** S. Beamer, K. Asanovic and D. Patterson. *The GAP Benchmark Suite.* arXiv:1508.03619, 2015.
  <https://arxiv.org/abs/1508.03619>, <https://github.com/sbeamer/gapbs>
- <a id="s66"></a>**S66.** D. Merrill and M. Garland. *Merge-Based Parallel Sparse Matrix-Vector Multiplication.*
  Proceedings of SC'16, 2016. <https://doi.org/10.1109/SC.2016.57>, abstract and preprint:
  <https://github.com/dumerrill/merge-spmv>
- <a id="s67"></a>**S67.** Y. Wang, A. Davidson, Y. Pan, Y. Wu, A. Riffel and J. D. Owens. *Gunrock: A High-Performance
  Graph Processing Library on the GPU.* Proceedings of PPoPP'16, 2016. <https://doi.org/10.1145/2851141.2851145>,
  <https://github.com/gunrock/gunrock>
- <a id="s68"></a>**S68.** R. Diestel. *Graph Theory.* 5th ed., Springer, 2017, Chapter 1 (the degree of a vertex; a
  vertex of degree 0 is isolated). <https://doi.org/10.1007/978-3-662-53622-3>. Also: *Degree (graph theory).*
  Wikipedia. <https://en.wikipedia.org/wiki/Degree_(graph_theory)>
- **S69.** W. L. Hamilton, R. Ying and J. Leskovec. [Inductive Representation Learning on Large
  Graphs](https://arxiv.org/abs/1706.02216). Advances in Neural Information Processing Systems 30, 2017 (GraphSAGE).
- <a id="s70"></a>**S70.** H. Anzt et al. *Ginkgo: A Modern Linear Operator Algebra Framework for High Performance
  Computing.* ACM Transactions on Mathematical Software 48(1), 2022. <https://doi.org/10.1145/3480935>,
  <https://github.com/ginkgo-project/ginkgo>, `ssget`: <https://github.com/ginkgo-project/ssget>
- **S71.** T. Gale, D. Narayanan, C. Young and M. Zaharia. [MegaBlocks: Efficient Sparse Training with
  Mixture-of-Experts](https://arxiv.org/abs/2211.15841). arXiv:2211.15841, 2022.
- **S72.** DeepSeek-AI et al. [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437). arXiv:2412.19437, 2024.
- **S73.** [Sparse matrix: Compressed sparse
  row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_%28CSR,_CRS_or_Yale_format%29). Wikipedia.
- **S74.** [Finite element method](https://en.wikipedia.org/wiki/Finite_element_method). Wikipedia.
- <a id="s75"></a>**S75.** S. Baxter. *ModernGPU.* NVIDIA Research. <https://github.com/moderngpu/moderngpu> (version
  1.1: `benchmarksegreduce`, `benchmarkspmvcsr`); segmented reduction: <https://moderngpu.github.io/segreduce.html>
- <a id="s76"></a>**S76.** S. Baxter. *ModernGPU 1.1: segmented reduction benchmark and timer.*
  <https://github.com/moderngpu/moderngpu/blob/4cddabe1201a325fc630ed4ce718583d35658f8e/benchmarksegreduce/benchmarksegreduce.cu>,
  <https://github.com/moderngpu/moderngpu/blob/4cddabe1201a325fc630ed4ce718583d35658f8e/src/mgpucontext.cu>
- **S77.** NVIDIA. [CCCL: CUB device-wide segmented reduction and its benchmarks](https://github.com/NVIDIA/cccl)
  (`cub/benchmarks/bench/segmented_reduce`).
- **S78.** [Quantum chromodynamics](https://en.wikipedia.org/wiki/Quantum_chromodynamics). Wikipedia.
- **S79.** NVIDIA CCCL issue #11250. [[FEA]: collect segmented reduce
  benchmarks](https://github.com/NVIDIA/cccl/issues/11250). 2026.
- **S80.** NVIDIA CCCL issue #11024. [[FEA]: Add SuiteSparse Matrix Market workloads for segmented
  reduce](https://github.com/NVIDIA/cccl/issues/11024). 2026.
- **S81.** NVIDIA CCCL issue #11313. [[FEA]: Collect representative DeviceSegmentedReduce
  workloads](https://github.com/NVIDIA/cccl/issues/11313). 2026.
- **S82.** NVIDIA CCCL issue #11315. [[SPIKE]: Characterize real segmented-workload
  distributions](https://github.com/NVIDIA/cccl/issues/11315). 2026.
- **S83.** [Gini coefficient](https://en.wikipedia.org/wiki/Gini_coefficient). Wikipedia.
- **S84.** [Entropy (information theory)](https://en.wikipedia.org/wiki/Entropy_(information_theory)). Wikipedia.
- **S85.** [Percentile](https://en.wikipedia.org/wiki/Percentile). Wikipedia.
- **S86.** [Coefficient of variation](https://en.wikipedia.org/wiki/Coefficient_of_variation). Wikipedia.
- **S87.** [Spearman's rank correlation
  coefficient](https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient). Wikipedia.
- **S88.** MLCommons. [DLRM-DCNv2 benchmark (retired),
  README](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/retired_benchmarks/recommendation_v2/torchrec_dlrm/README.MD).
- **S89.** GraphSAGE project. [Protein-protein interaction graph (ppi.zip)](http://snap.stanford.edu/graphsage/ppi.zip).
- **S90.** SNAP. [web-Google: Google web graph](https://snap.stanford.edu/data/web-Google.html).
- **S91.** [SuiteSparse Matrix Collection, University of Florida mirror: matrices ASIC_680k and
  lp_osa_60](https://www.cise.ufl.edu/research/sparse/MM/) (`MM/<group>/<name>.tar.gz`).
- **S92.** D. Merrill. [merge-spmv
  README](https://github.com/dumerrill/merge-spmv/blob/18895571ce9af960ee207dae541b0ffc701ea4bb/README.md) (statistics
  of Circuit5M).
- **S93.** Open Graph Benchmark. [Molecule example
  main_pyg.py](https://github.com/snap-stanford/ogb/blob/61e9784ca76edeaa6e259ba0f836099608ff0586/examples/graphproppred/mol/main_pyg.py#L76).
- <a id="s94"></a>**S94.** NVIDIA. *NVBench.* Stopping criterion, noise and timeout:
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/docs/cli_help.md>; cold measurement
  with the L2 flush and the blocking kernel:
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold.cu>,
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold.cuh>; the
  order of the timers and the purpose of the blocking kernel:
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold_launch_timer_core.cuh>,
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/blocking_kernel.cuh>; the
  flush of the L2 cache, a memset of a buffer of its size:
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/l2flush.cuh#L46-L74>
- <a id="s95"></a>**S95.** AMD. *primbench*, the benchmark library of rocPRIM (directory `shared/primbench` of the
  rocm-libraries repository).
  <https://github.com/ROCm/rocm-libraries/blob/4c9884839ab5f59e3b44aa8b5520df0a9ef13a0d/shared/primbench/README.md>; the
  flush of the cache, a memset of a buffer of 256 MiB by default:
  <https://github.com/ROCm/rocm-libraries/blob/4c9884839ab5f59e3b44aa8b5520df0a9ef13a0d/shared/primbench/primbench.hpp#L83-L84>,
  <https://github.com/ROCm/rocm-libraries/blob/4c9884839ab5f59e3b44aa8b5520df0a9ef13a0d/shared/primbench/primbench.hpp#L2355-L2364>
- **S96.** AMD. [rocPRIM
  benchmarks](https://github.com/ROCm/rocPRIM/blob/rocm-6.4.0/benchmark/benchmark_device_segmented_reduce.cpp) (Google
  Benchmark) at the tag `rocm-6.4.0`, e.g. the segmented reduction benchmark.
- **S97.** MFEM. [The errors per element of a grid
  function](https://github.com/mfem/mfem/blob/1d76b9947f2bf1aa95025573d9c2b9a3eb0de157/fem/gridfunc.cpp)
  (`ComputeElementLpErrors`).
- **S98.** J. Zhang, X. Shi, J. Xie, H. Ma, I. King and D.-Y. Yeung. [GaAN: Gated Attention Networks for Learning on
  Large and Spatiotemporal Graphs](https://arxiv.org/abs/1803.07294). arXiv:1803.07294, 2018.
- **S99.** N. Muennighoff et al. [OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060).
  arXiv:2409.02060, 2024.
- **S100.** I. Osborne and M. Goyal. [Advancing Awkward Arrays for High-Performance CPU and GPU
  Processing](https://arxiv.org/abs/2607.28145). arXiv:2607.28145, 2026.
- **S101.** Open Graph Benchmark. [Graph property prediction](https://ogb.stanford.edu/docs/graphprop/) (ogbg-molhiv).
- **S102.** PyTorch Geometric.
  [examples/reddit.py](https://github.com/pyg-team/pytorch_geometric/blob/d1f2f8642387b6e0563d6aee227c39130746c738/examples/reddit.py#L21-L26).
- **S103.** PyTorch Geometric.
  [examples/ogbn_train.py](https://github.com/pyg-team/pytorch_geometric/blob/d1f2f8642387b6e0563d6aee227c39130746c738/examples/ogbn_train.py#L47-L53).
- **S104.** SNAP. [com-Youtube: Youtube social network and ground-truth
  communities](https://snap.stanford.edu/data/com-Youtube.html).
- **S105.** Open Graph Benchmark. [Node property prediction](https://ogb.stanford.edu/docs/nodeprop/) (ogbn-arxiv).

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
[s50]: https://github.com/uxlfoundation/oneDPL/pull/2951
[s51]: #s51
[s52]: https://github.com/dmlc/xgboost/blob/d3fbc502938b0f466df73471860c1620b7cc3c08/src/common/ranking_utils.cu#L158-L168
[s53]: https://datasets-server.huggingface.co/statistics?dataset=philipphager/MSLR-WEB10k&config=default&split=train
[s54]: https://github.com/IBM/aihwkit/blob/b5aeea78859a4a028975519e154088d3ae0efeaf/src/rpucuda/cuda/maximizer.cu#L331-L360
[s55]: #s55
[s56]: https://math.nist.gov/MatrixMarket
[s57]: https://doi.org/10.1137/1.9780898718003
[s58]: https://doi.org/10.1137/1.9781611972740.43
[s59]: https://doi.org/10.1145/988672.988752
[s60]: https://doi.org/10.1137/1.9780898718881
[s61]: https://doi.org/10.1137/070710111
[s62]: #s62
[s63]: https://graph500.org
[s64]: https://doi.org/10.1145/2751205.2751209
[s65]: #s65
[s66]: #s66
[s67]: #s67
[s68]: #s68
[s69]: https://arxiv.org/abs/1706.02216
[s70]: #s70
[s71]: https://arxiv.org/abs/2211.15841
[s72]: https://arxiv.org/abs/2412.19437
[s73]: https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_%28CSR,_CRS_or_Yale_format%29
[s74]: https://en.wikipedia.org/wiki/Finite_element_method
[s75]: #s75
[s76]: #s76
[s77]: https://github.com/NVIDIA/cccl
[s78]: https://en.wikipedia.org/wiki/Quantum_chromodynamics
[s79]: https://github.com/NVIDIA/cccl/issues/11250
[s80]: https://github.com/NVIDIA/cccl/issues/11024
[s81]: https://github.com/NVIDIA/cccl/issues/11313
[s82]: https://github.com/NVIDIA/cccl/issues/11315
[s83]: https://en.wikipedia.org/wiki/Gini_coefficient
[s84]: https://en.wikipedia.org/wiki/Entropy_(information_theory)
[s85]: https://en.wikipedia.org/wiki/Percentile
[s86]: https://en.wikipedia.org/wiki/Coefficient_of_variation
[s87]: https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient
[s88]: https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/retired_benchmarks/recommendation_v2/torchrec_dlrm/README.MD
[s89]: http://snap.stanford.edu/graphsage/ppi.zip
[s90]: https://snap.stanford.edu/data/web-Google.html
[s91]: https://www.cise.ufl.edu/research/sparse/MM/
[s92]: https://github.com/dumerrill/merge-spmv/blob/18895571ce9af960ee207dae541b0ffc701ea4bb/README.md
[s93]: https://github.com/snap-stanford/ogb/blob/61e9784ca76edeaa6e259ba0f836099608ff0586/examples/graphproppred/mol/main_pyg.py#L76
[s94]: #s94
[s95]: #s95
[s96]: https://github.com/ROCm/rocPRIM/blob/rocm-6.4.0/benchmark/benchmark_device_segmented_reduce.cpp
[s97]: https://github.com/mfem/mfem/blob/1d76b9947f2bf1aa95025573d9c2b9a3eb0de157/fem/gridfunc.cpp
[s98]: https://arxiv.org/abs/1803.07294
[s99]: https://arxiv.org/abs/2409.02060
[s100]: https://arxiv.org/abs/2607.28145
[s101]: https://ogb.stanford.edu/docs/graphprop/
[s102]: https://github.com/pyg-team/pytorch_geometric/blob/d1f2f8642387b6e0563d6aee227c39130746c738/examples/reddit.py#L21-L26
[s103]: https://github.com/pyg-team/pytorch_geometric/blob/d1f2f8642387b6e0563d6aee227c39130746c738/examples/ogbn_train.py#L47-L53
[s104]: https://snap.stanford.edu/data/com-Youtube.html
[s105]: https://ogb.stanford.edu/docs/nodeprop/
