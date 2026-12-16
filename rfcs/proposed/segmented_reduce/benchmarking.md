# Benchmarking segmented reduction

**Separate offset and fixed-length benchmarks**

Table of contents:

- [1. Motivation and scope](#1-motivation-and-scope)
  - [Decisions requested](#decisions-requested)
- [2. Observed segment-length distributions](#2-observed-segment-length-distributions)
  - [2.1 Reference layouts](#21-reference-layouts)
  - [2.2 Representative distributions](#22-representative-distributions)
  - [2.3 Spread and concentration](#23-spread-and-concentration)
  - [2.4 Segment shares and element shares](#24-segment-shares-and-element-shares)
  - [2.5 Limits of synthetic modeling](#25-limits-of-synthetic-modeling)
  - [2.6 Empty segments and ordering](#26-empty-segments-and-ordering)
  - [2.7 Fixed-length workloads in practice](#27-fixed-length-workloads-in-practice)
  - [2.8 Additional evidence from library call sites (#2902)](#28-additional-evidence-from-library-call-sites-2902)
- [3. Generator requirements](#3-generator-requirements)
  - [3.1 Numerical calibration](#31-numerical-calibration)
  - [3.2 Exact synthetic presets and diagnostics](#32-exact-synthetic-presets-and-diagnostics)
  - [3.3 Offsets generator contract](#33-offsets-generator-contract)
  - [3.4 Two benchmarks, shared configuration infrastructure](#34-two-benchmarks-shared-configuration-infrastructure)
  - [3.5 Reproducibility and integration](#35-reproducibility-and-integration)
- [4. Proposed core benchmark inputs](#4-proposed-core-benchmark-inputs)
  - [Controlled comparisons](#controlled-comparisons)
  - [4.1 Offset-based segments](#41-offset-based-segments)
  - [4.2 Fixed-length segments: parameters and core selection](#42-fixed-length-segments-parameters-and-core-selection)
  - [4.3 Extended and real-data coverage](#43-extended-and-real-data-coverage)
- [5. Measurement methodology](#5-measurement-methodology)
  - [5.1 Types and operations: a separate benchmark axis](#51-types-and-operations-a-separate-benchmark-axis)
- [6. Evaluation and adoption](#6-evaluation-and-adoption)
  - [6.1 Regression policy](#61-regression-policy)
  - [6.2 Validate coverage before finalizing the core](#62-validate-coverage-before-finalizing-the-core)
  - [6.3 Sensitivity and redundancy study](#63-sensitivity-and-redundancy-study)
  - [6.4 Compare suite cost fairly](#64-compare-suite-cost-fairly)
  - [6.5 Proposed decision](#65-proposed-decision)
- [Appendix A. Full segment-length distributions of the reference
  inputs](#appendix-a-full-segment-length-distributions-of-the-reference-inputs)
- [Appendix B. Real data files](#appendix-b-real-data-files)
  - [B.1 File format of the segments](#b1-file-format-of-the-segments)
  - [B.2 Preparation of the data, step by step](#b2-preparation-of-the-data-step-by-step)
  - [B.3 Delivery of the data](#b3-delivery-of-the-data)
- [Appendix C. Proposed configuration files](#appendix-c-proposed-configuration-files)
- [References and provenance](#references-and-provenance)

## 1. Motivation and scope

The goal is to detect performance regressions and evaluate implementation choices for the offset-based and fixed-length
overloads of `reduce_by_segment` ([RFC #2848](https://github.com/uxlfoundation/oneDPL/pull/2848)). The benchmark suite
should cover the important ways in which real workloads differ, without trying to reproduce every application or every
possible distribution.

**Proposal in brief.** Use observed segment-length distributions to identify workload characteristics, generate a small
set of controlled synthetic layouts, and validate their coverage against original reference layouts. Use completed-call
latency as the primary metric; report performance per workload and per family as well as overall. Keep the suite
independent of the current implementation and its dispatch thresholds.

For a contiguous partition, `N` is the input size, `M` the number of segments, and `L[i]` the length of segment `i`. The
lengths are nonnegative integers, `sum(L) = N`, and their mean is `N/M` for `M > 0`. Only two of `N`, `M`, and mean
length are independent. The regular fixed-length case has `N = M * L`.

| Workload property | Why it matters for performance |
|---|---|
| Input size N | Call overhead, cache capacity and throughput |
| Segment count M | Output and boundary-processing costs; available inter-segment parallelism |
| Length distribution | Load balance and intra-segment parallelism |
| Empty segments | Segment-level work without input elements |
| Ordering | Local imbalance and boundary processing |

The [usage study in #2902](https://github.com/uxlfoundation/oneDPL/pull/2902) identifies actual library call sites,
operations and types. Section 2 characterizes layouts from matrices, graphs and other applications. Neither establishes
the frequency of these workloads in production. A mathematical reduction pattern is not necessarily a call to a library
algorithm. ([S1][s1])

**Evidence policy.** Source tags identify the exact study, dataset, issue or code location used for a claim. A source
may be (a) observed layout, (b) documented benchmark, (c) application configuration or derived computational pattern, or
(d) dispatch condition (the predicate selecting a code path). These are not interchangeable. All new presets, test
counts, sweeps and acceptance rules in Sections 3-6 are proposals unless explicitly described as reported evidence;
arithmetic derived from source values is labelled as such. #2902 is a secondary code/workload survey; its primary links
are included where available. No production trace or GPU measurement was newly collected for this revision.

### Decisions requested

- Approve two independent benchmarks, a segment generator only for the offsets overload, and shared benchmark
  configuration infrastructure.
- Approve the initial benchmark matrix and a common measurement protocol, subject to validation of coverage and suite
  cost.
- Retain the full original workload study, distributions and real-data preparation instructions as supporting material.
  Keep advanced fitting, exhaustive sweeps and statistical gating out of the initial core proposal.

<!-- pagebreak -->
## 2. Observed segment-length distributions

### 2.1 Reference layouts

Table 1 gives the summary statistics of 16 reference inputs: the 13 real matrices and the generated dense matrix
(`dense2`) of the SpMV matrix set of Williams et al. and Bell and Garland, and two SNAP graphs. The statistics are
computed from the row lengths of the original files (Appendix B). A CSR row length or graph degree is interpreted as a
segment length. Mean, percentiles and CV include empty segments. CV is the standard deviation divided by the mean.
([S6][s6], [S7][s7], [S4][s4], [S5][s5])

| Reference input | N (million) | M | Mean | Median | P99 | Max | CV |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense2 (generated) | 4.00 | 2,000 | 2000 | 2000 | 2000 | 2000 | 0 |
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
| rail4284 | 11.28 | 4,284 | 2634 | 1159 | 19700 | 56182 | 1.60 |
| soc-LiveJournal1 | 68.99 | 4,847,571 | 14.2 | 4 | 142 | 20293 | 2.54 |
| webbase-1M | 3.11 | 1,000,005 | 3.1 | 2 | 17 | 4700 | 8.16 |

![Reference length ranges](figures/reference_length_ranges.svg)

*Figure 1. Median, P99 and maximum from Table 1, on a logarithmic length axis. ([S4][s4], [S5][s5]) These are summary
statistics, not reconstructed distributions. See the histograms (Figure A1) and CCDFs (Figure A2) of Appendix A for the
full distributions. [Open the figure](figures/reference_length_ranges.svg?raw=true) to see the value under the mouse
pointer.*

<!-- pagebreak -->
### 2.2 Representative distributions

![Observed reference distributions](figures/observed_histograms.svg)

*Figure 2. Actual binned segment and element shares for four reference inputs, from the histograms of Appendix A (Figure
A1) at 0.1 percentage-point precision. Bars and lines may not sum to exactly 100% due to rounding; zero may denote a
rounded small positive share. The last panel includes a thin tail up to length 4700 (Table 1). The bins do not resolve
variation within a bin. See the CCDFs of Appendix A (Figure A2) for the unaggregated length distributions. [Open the
figure](figures/observed_histograms.svg?raw=true) to see the value under the mouse pointer.*

Regular conf5 and narrow pwtk motivate fixed and bounded-uniform primitives. rma10 motivates a wider distribution;
webbase-1M motivates independent controls over tail lengths and weights. These examples characterize layouts, not the
frequencies of library calls. ([S4][s4], [S5][s5])

<!-- pagebreak -->
### 2.3 Spread and concentration

![Reference length variability](figures/reference_cv.svg)

*Figure 3. Observed CV. The dashed line marks the approximate CV of a broad uniform distribution. ([S4][s4], [S5][s5])
[Open the figure](figures/reference_cv.svg?raw=true) to see the value under the mouse pointer.*

| Observation | Consequence for the benchmark |
|---|---|
| Means range from about 3 to 2634; N from about 1M to 69M | Vary size and mean separately, subject to integer and memory constraints. |
| Eight inputs have CV <= 0.27; three are nearly fixed | Include regular and narrow distributions; broad uniform alone is insufficient. |
| rma10, cop20k_A and mac_econ_fwd500 have CV 0.55-0.72 | Include moderate spread at a matched mean and count. |
| Four inputs have max/mean about 60-1500 | Include short, skewed layouts and an extreme but sparse tail. |
| rail4284 has mean 2634 and median 1159 | Include long segments and low segment counts. |

All numerical observations in the preceding table are calculated from the reference inputs of Table 1. ([S4][s4],
[S5][s5]) The reference sample is not a frequency-weighted survey. In particular, eight narrow inputs do not imply that
half of all calls use narrow distributions. A fitted distribution is also not a performance model.

<!-- pagebreak -->
### 2.4 Segment shares and element shares

For a length bucket B, the segment share is `count(L[i] in B) / M`; the element share is `sum(L[i] for L[i] in B) / N`.
The two describe different costs. Empty segments contribute to the first, but not the second.

![Reference element shares](figures/reference_element_shares.svg)

*Figure 4. Selected element shares of the reference inputs (Figure A1). ([S4][s4], [S5][s5]) Rounded values below 1% are
omitted. [Open the figure](figures/reference_element_shares.svg?raw=true) to see the value under the mouse pointer.*

In `webbase-1M`, 91.6% of segments have length 1-3, yet they hold only 61.5% of the elements; lengths 1024-4095 hold
5.2%. In `soc-LiveJournal1`, most segments are shorter than 16, while about 71% of elements belong to lengths 16-255. In
`rail4284`, approximately 65% of elements belong to lengths 4096-65535. ([S4][s4], [S5][s5])

The offsets generator therefore needs to control both the number of tail segments and their lengths. Mean and CV alone
cannot determine element concentration or the number of segments at a particular scale. Report segment and element
histograms, max/mean, and the share of elements in the longest 1% of segments (a proposed additional diagnostic, not a
reported statistic for all references).

### 2.5 Limits of synthetic modeling

[NVIDIA CCCL #11251](https://github.com/NVIDIA/cccl/issues/11251) and
[#11317](https://github.com/NVIDIA/cccl/issues/11317) investigated whether fitted distributions could replace original
segment sizes. They concluded that modeled performance differed too much and that histograms saved little space.
Segmented reduction was more amenable to fitting than segmented sort, but only with a high tolerance; detailed
measurements are not public in the cited issues. ([S46][s46], [S47][s47])

For oneDPL, synthetic layouts serve a different purpose: controlled experiments that isolate a characteristic. Real
layouts remain necessary to validate coverage. No fitted twin is required for every reference input, and a statistical
match is not proof of a performance match.

<!-- pagebreak -->
### 2.6 Empty segments and ordering

| Reference input | Empty share | Longest consecutive empty run |
|---|---:|---:|
| cop20k_A | 17.6% | 21,349 |
| web-Google | 19.3% | 9 |
| soc-LiveJournal1 | 11.1% | 84 |

The other 13 reference inputs have no empty segments. ([S4][s4], [S5][s5]) The object counts of one CMS NanoAOD file
show about 83% empty electron segments and a mean length of 0.21, so M may substantially exceed N. ([S8][s8])

![Reference empty segment placement](figures/reference_empty_order.svg)

*Figure 5. Empty share and longest zero run of the reference inputs. ([S4][s4], [S5][s5]) [Open the
figure](figures/reference_empty_order.svg?raw=true) to see the value under the mouse pointer.*

In a prototype experiment, the offsets implementation was approximately an order of magnitude slower on `cop20k_A` than
on other inputs of the same size. With the same row lengths shuffled, or without its empty rows, it ran at the speed of
the other inputs; with the lengths sorted it was slow again. `cop20k_A` has all of its about 21K empty rows in one
contiguous run, while `web-Google` and `soc-LiveJournal1` have more empty rows, scattered, and were fast. Generators
that draw the lengths independently practically never produce such a run. This is evidence of sensitivity to ordering in
that implementation, not a universal penalty. A matched pair should preserve every length and change only placement.
Longest zero run is a useful diagnostic; neighbour correlation and long-segment clustering are additional hypotheses for
extended experiments.

### 2.7 Fixed-length workloads in practice

A regular fixed-length layout is a point mass at L. Within one call every segment has the same length; different calls
or batches may use different L. The important question is which values of L and M to measure, not which distribution to
fit.

The sources of the following table document lengths from 1 to 4,194,304. [#2902][usage] additionally identifies library
call sites. The following table separates observed layouts, application-derived sizes, published benchmark
configurations and code-path conditions. It does not imply measured production call frequencies.

| Application / computation | Documented L | Evidence and mapping |
|---|---:|---|
| CuPy batched axis sums | 1, 2, 4, 8, 16, and larger powers of two | Published [CuPy sweep][cupy] at N = 2^24; [CCCL #921][small-sum] reports L=2, M=1,000,000 using CUB. ([S2][s2], [S3][s3]) |
| Network-flow LP; stencil; bilinear regridding | 2; 3, 5, 7, 9, 27; 4 | Matrix column/row or grid-neighbour contributions; mathematical layouts. ([S12][s12], [S7][s7], [S13][s13]) |
| DLRM embedding bags | 1-100 | Per-feature bag lengths; mixed features may have different lengths and then belong to the offsets benchmark. ([S11][s11]) |
| Lattice QCD sparse matrix | 39 | Actual `conf5_4-8x8-05` has 49,152 rows, all length 39; observed layout. ([S4][s4]) |
| E3SM / ERA5 | 72, 137 | Vertical sums; E3SM configuration has 21,600 columns; ERA5 has 137 model levels. Logical sizes, not measured GPU launches. ([S14][s14], [S15][s15]) |
| DNA sequencing / FastQC | 50, 100, 150, 300 | Per-read mean quality; supported read lengths. M=65,536 is a proposed batch, not a measured call. ([S16][s16], [S17][s17]) |
| FEM quadrature / CEED | 64, 512, 1000 | 4^3, 8^3, 10^3 quadrature points per hexahedron; documented benchmark configurations. ([S18][s18], [S19][s19]) |
| JIDT; IBM AIHWKit | 500, 1000, 2000, 4000; up to 512 | JIDT benchmark has 151 segments; AIHWKit block size from code/configuration. Both have library reduction call sites in #2902. ([S1][s1], [S20][s20], [S21][s21], [S22][s22], [S54][s54]) |
| MindSpore | >=1024 | Source-code condition for the investigated fixed-row path; not a measured distribution of L. ([S1][s1], [S23][s23]) |
| LLM normalization | 512, 768, 1536, 1600, 3584, 4096, 4608, 5120, 7168, 8192 | Model dimensions; e.g. Llama-3-8B hidden size 4096. May be fused, so evidence of a computation pattern, not necessarily a library call. ([S24][s24], [S26][s26], [S55][s55]) |
| LLM vocabulary argmax | 30522, 32000, 50257, 128256, 151936, 256000 | One row of logits per token; argmax call sites in #2902, model sizes from the model configurations. Sum is a layout proxy, not the same operation. ([S1][s1], [S25][s25], [S56][s56]) |
| Lattice QCD slices / correlators | 110592, 262144, 442368 | Grid geometry and SIMULATeQCD configurations; CUB/hipCUB call sites in #2902. ([S1][s1], [S27][s27], [S28][s28]) |
| DiffDVR; dynamic embeddings | 131072; 196608 | Image pixels and buckets per table in documented configurations. ([S1][s1], [S33][s33], [S34][s34]) |
| Airbender trace columns | 2^20-2^23; representative L=2^22 | Library finite-field reductions, possibly strided or chunked. A contiguous float sum is only a layout proxy. ([S1][s1], [S29][s29], [S30][s30]) |

Sources: the references of each row; [#2902, workload survey][usage]; [CuPy issue][cupy]; [CCCL issue][small-sum]. The
table is a review of those sources, not a new independent measurement campaign.

**A particularly strong benchmark anchor.** In CCCL #921 a user reported about 1927 us for the CUB-backed sum of one
million length-2 segments versus 56.4 us for a direct pairwise addition. This historical result motivates L=2 and
M=1,000,000; it is not a claim about current CUB. CuPy #8092 also provides an independently motivated fixed-N sweep. The
real conf5 matrix gives a second exact (L,M) anchor without a synthetic fit. ([S2][s2], [S3][s3], [S4][s4])

The numerical lengths fall into several orders of magnitude, with many non-powers of two. This supports three
complementary selections: application anchors, a logarithmic sweep to reveal trends, and nearby boundary lengths to
expose alignment or tiling effects. The fixed-length benchmarks use L and M directly; N follows from their product.
Partial or empty trailing segments are separate boundary cases, not the regular performance suite.

<!-- pagebreak -->
### 2.8 Additional evidence from library call sites (#2902)

The survey [#2902][usage] complements the layout study rather than replacing it. The table transcribes selected reported
configurations or estimates; it does not claim that a real application made a single call with exactly these dimensions.
Each row distinguishes the evidence and its consequence for the proposed benchmark.

| Application / evidence | Reported dimensions or property | Consequence for coverage |
|---|---|---|
| XGBoost ranking groups | Approx. N=20M, M=6000; median 2992, max 25360. Alternate: N=723412, M=6000; median 110, max 809. Custom tuple reduction. ([S1][s1], [S35][s35], [S52][s52], [S53][s53]) | Long and moderately long skewed segments, non-arithmetic accumulators. |
| CatBoost / Adult dataset | N=32561; 2-42 groups depending on feature. Native-country max 29170, median 55; max/N ~89.6% (derived). Dispatch mean >=600. ([S1][s1], [S36][s36], [S37][s37]) | Motivates a dominant-segment stress case; dataset statistics do not prove a specific GPU launch. |
| GraphBLAST / soc-orkut | N ~210M, M ~3M, mean ~70, max ~27500. Benchmark dataset. ([S1][s1], [S38][s38], [S39][s39], [S40][s40]) | Larger heavy-tailed offsets layouts. |
| GraphBLAST / road_usa | N ~58M, M ~24M, mean ~2.4, max 9. Benchmark dataset. ([S1][s1], [S38][s38], [S39][s39], [S41][s41]) | Many short segments, high output and metadata traffic. |
| TensorFlow | Mean >=512 for the examined path, actual N/M unknown. ([S1][s1], [S42][s42], [S43][s43]) | Cover intermediate/long regimes, not a claim about their frequency. |
| JIDT | L=500-4000, M=151, float sum in a documented benchmark. ([S1][s1], [S20][s20], [S21][s21]) | Extended fixed-length anchors with modest M. |
| Dynamic embeddings | Survey derives L=13108, M=10, N=131080; int32 to int64. Equal-length benchmark layout, although the API accepts offsets. ([S1][s1], [S31][s31], [S32][s32]) | Extended equal-layout comparison and widening workload; preserve derivation as reported by #2902. |

Do not infer runtime distributions from dispatch conditions. Do not assign production weights using repository stars or
estimated launch counts; exclude test-only/dead paths as evidence of production demand. See the #2902 survey for
individual call-site details and limitations. The core stays at 54 layouts; these additional anchors are extended
candidates until measured.

<!-- pagebreak -->
## 3. Generator requirements

The segment generator is used **only by the offsets-based benchmark**. It creates explicit offsets for arbitrary
nonnegative lengths, including the special case of equal lengths. The fixed-length benchmark needs only L and M and does
not invoke the segment generator. Separate input controls from computed diagnostics. The following table specifies the
offsets generator controls; fixed-length configuration is described in Section 3.4. The design is a proposal motivated
by the evidence in Section 2.

| Control | Empirical motivation | Initial choice |
|---|---|---|
| `N` | Reference input sizes span about 1M-69M ([S4][s4], [S5][s5]) | 2^16 and 2^24, plus small and memory-limited cases; larger extended points |
| `M` or target mean | Means span 3-2634, and below 1 in event data ([S4][s4], [S5][s5], [S8][s8]) | Core means 0.25, 2, 4, 64, 1024, 4096; extended logarithmic sweep |
| `fixed(L)` | Regular and nearly regular layouts ([S4][s4]) | Exact length |
| `uniform(a,b)` | Narrow and moderate spread ([S4][s4]) | At mean 64, [48,80] and [1,127]; at 1024, [768,1280] |
| `histogram(length:weight)` | Zeros, multiple length scales, and long tails ([S4][s4], [S5][s5]) | Named exact-weight presets; vary weights and lengths in extended tests |
| `dominant_share` | A few segments may contain most elements ([S5][s5], [S1][s1], [S37][s37]) | 90% in one segment; extended 50%, 99% |
| `order` | Equal histograms can have different runtimes (Section 2.6) | Shuffle, cluster zeros; other orderings only if justified |
| `seed` | Reproducible permutation and sampling | Fixed core seed, extra seeds on demand |

### 3.1 Numerical calibration

For a discrete uniform distribution on [a,b], the mean is `(a+b)/2` and the variance is `((b-a+1)^2-1)/12`. At mean 64,
[48,80] gives CV 0.149 (within the observed narrow range 0.09-0.27); [1,127] gives CV 0.573 (within the moderate range
0.55-0.72). The endpoints are chosen to keep the mean and M identical, not to fit particular matrices. A second narrow
distribution [768,1280] has mean 1024 and population CV 0.145. It fills the gap between means 64 and 4096 and is
motivated by the molecular-dynamics neighbour lists of the LAMMPS rhodopsin benchmark and the particle-flow candidates
per CMS collision event (means 752 and 1606, CV 0.03 and 0.18 respectively). It is a representative intermediate scale,
not a fit to either example. ([S9][s9], [S10][s10])

An empty share of 3/16 = 18.75% lies within the observed 11.1-19.3% range and allows exact counts. The high-empty model
uses 13/16 = 81.25% and mean 0.25, close to the observed CMS example, not an exact fit. ([S4][s4], [S5][s5], [S8][s8])
Encode zeros as histogram weights, not a redundant independent API parameter.

The short-tail model covers max/mean = 96, near the lower end of the observed long-tail regime. A sparse extreme-tail
model covers 1500, near the upper end, and has CV 8.31, close to the reported 8.16 of webbase-1M. Its other statistics
need not match that dataset. The 90% dominant-segment case is a stress point motivated by the connected components of
`web-Google` (97.73% of the vertices in one component), not by the frequency of such cases. The CatBoost dataset example
in Section 2.8 supplies another concentration anchor (approximately 89.6%). ([S4][s4], [S5][s5], [S1][s1], [S37][s37])

All preset values and analytical statistics below are proposed/derived, not empirical fit results. The selected N values
are engineering starting points that bracket many observed sizes and expose overhead versus throughput; 2^16 is smaller
than the 16 reference layouts and deliberately probes that regime. The regular suite is not a full Cartesian product.

<!-- pagebreak -->
### 3.2 Exact synthetic presets and diagnostics

All weighted histograms below specify `length:integer weight`. The table gives analytical statistics before measurement;
uniform CV is a population target. Exact histogram counts require M to be a multiple of the sum of weights.

| Preset | Definition | Mean | CV | Max/mean |
|---|---|---:|---:|---:|
| fixed_64 | 64 | 64 | 0 | 1 |
| narrow | uniform 48-80 | 64 | 0.149 | 1.25 |
| broad | uniform 1-127 | 64 | 0.573 | 1.98 |
| fixed_4 | 4 | 4 | 0 | 1 |
| narrow_1024 | uniform 768-1280 | 1024 | 0.145 | 1.25 |
| heavy_tail | 4:48, 32:8, 128:7, 2752:1 | 64 | 5.326 | 43 |
| short_tail | 2:960, 16:48, 64:14, 128:1, 384:1 | 4 | 3.672 | 96 |
| extreme_tail | 2:22844, 8:9923, 6000:1 | 4 | 8.310 | 1500 |
| empty pair | 0:3, 64:10, 128:3 | 64 | 0.612 | 2 |
| mostly_empty | 0:13, 1:2, 2:1 | 0.25 | 2.236 | 8 |

![Synthetic length CCDF](figures/synthetic_ccdf.svg)

*Figure 6. Exact theoretical CCDFs for selected positive-length synthetic presets. These are stress models, not fitted
real-data curves. [Open the figure](figures/synthetic_ccdf.svg?raw=true) to see the value under the mouse pointer.*

![Synthetic heavy tail shares](figures/synthetic_heavy_tail.svg)

*Figure 7. In heavy_tail, 1.5625% of segments hold 67.1875% of elements. Max/mean and concentration are distinct
characteristics. [Open the figure](figures/synthetic_heavy_tail.svg?raw=true) to see the value under the mouse pointer.*

<!-- pagebreak -->
### 3.3 Offsets generator contract

The generator consumes one validated offsets benchmark point and produces an ordered explicit array of M+1 offsets (plus
N, M and diagnostics). Lengths are an internal representation, not an additional algorithm input. A real ordered length
sequence may be loaded as a source instead of synthesized.

| Required property | Acceptance check |
|---|---|
| Exact N and M | Offsets size M+1, nondecreasing, first 0, last N |
| Exact histogram | Integer counts proportional to weights; reject incompatible counts |
| Uniform | Bounds respected, exact mean for the selected symmetric pairs; report realized CV and extrema |
| Reproducibility | Same specification, layout seed and generator version yield the same ordered lengths and offsets |
| Independent placement | Reordering preserves the length multiset, N and M |
| Implementation independence | No dependency on dispatch thresholds, subgroup width or algorithm internals |
| Diagnostics | Record realized statistics and both histograms; undefined ratios marked N/A |

Use complementary pairs for symmetric uniforms (even M in selected points), exact integer histogram counts for the core,
and a rounded dominant length with remaining elements distributed evenly. Reject incompatible counts rather than
silently change the last segment. For `cluster_zero`, start from the shuffled layout and stably move all zeros into one
contiguous run. Since `mean = (1 - empty_share) * mean_positive`, varying zeros at fixed N and M requires changing
positive lengths. Fitting arbitrary real layouts and further distribution primitives are optional extensions.

### 3.4 Two benchmarks, shared configuration infrastructure

The offset-based and fixed-length overloads have separate benchmark executables or registrations, each with its own
parameter file. They share parsing, parameter expansion, size checks, value generation, correctness checking, timing and
reporting. They do **not** share a runtime segment-generation mode. The fixed-length benchmark obtains `len` and `m`
directly from its configuration and computes `n = len * m` with checked multiplication. It allocates no segment
metadata.

| Responsibility | Offsets benchmark | Fixed-length benchmark |
|---|---|---|
| Configuration file | `segment_regions.txt` | `segment_regions_fixed.txt` |
| Parameters | N, compatible M or shape, placement, layout seed | L and M (N derived) |
| Parameter expansion / validation | Shared infrastructure | Shared infrastructure |
| Segment generation | `segment_generator.hpp` creates explicit offsets | Not used |
| Algorithm input | Values, M+1 offsets | Values and fixed length L; M from validated point |
| Reporting | Measured layout statistics and hash | Analytical statistics and canonical (L,M) ID |

Keep the common infrastructure distinct from the offsets generator. Neither file needs `mode`, and neither benchmark
needs a runtime mode switch. The standalone `seggen` utility is for offsets only; no `--mode` parameter is needed. A
shared point-expansion helper may be used independently of `seggen` for fixed files. Reject unsupported fields rather
than silently ignoring them.

Illustrative configuration syntax (not a claim about the existing parser):

```text
# segment_regions.txt (offsets benchmark)
narrow : n=2^16,2^24 uniform=48:80
fixed4 : n=2^17,2^24 len=4
empty  : n=2^16 hist=0:3,64:10,128:3 order=shuffle,cluster_zero
```

```text
# segment_regions_fixed.txt (fixed-length benchmark)
qcd39  : len=39 m=49152
sum2   : len=2 m=1000000
norm   : len=4096 m=64,2048
```

Appendix C gives complete proposed configuration files for the core sets.

For example, `len=4,8,16 m=1024,4096` expands to six fixed benchmark points. The fixed-length executable does not
generate lengths or offsets, even for validation of its own regular layout. Compare the two overloads by passing the
same L/M pair to the offsets benchmark as a constant-length shape, generating `offset[i] = i*L` before timing. Use the
same values and operation. An implicit offset iterator, if supported, is a distinct comparator. No fixed-length
generator or separate descriptor-building API is required.

### 3.5 Reproducibility and integration

Check positive L and M for the regular fixed suite, checked N=M*L, offset count M+1 for offsets points, index ranges,
memory limits and representability before allocation. Cases such as L=0, M=0, incomplete final segments and excess
output segments belong in API-specific correctness/boundary tests according to the agreed semantics of RFC #2848
([S48][s48]), not silently rounded regular measurements.

Record generator version and ordered-length hash for offsets, and a canonical (L,M) identifier for fixed points. Record
N, M, mean, CV, extrema, zero share, longest zero run, segment and element histograms and concentration as applicable;
fixed statistics are analytical. Record the value seed separately from layout seed. Identical values and logical
boundaries are mandatory for A/B and cross-overload comparisons. The fixed-length benchmark must not allocate an offset
array merely for hashing or validation.

Reuse existing region files, runner option `-g`, `segment_generator.hpp` and `seggen` where practical. Refactor common
parsing/expansion only if necessary. Input generation, offset generation (offsets benchmark only), transfers, external
allocations and reference verification take place outside the measured interval; internal algorithm costs stay included.
Existing implementation details and proposed configuration grammar remain separate from this RFC.

## 4. Proposed core benchmark inputs

### Controlled comparisons

Choose matched pairs before adding more combinations. A change in one property may require compensating changes
elsewhere; the table states the actual invariants.

| Question | Change | Hold constant |
|---|---|---|
| Scale | N and M proportionally | Target mean and shape; exact multiset proportions for histograms |
| Mean length | Mean and hence M | N and comparable shape, where feasible |
| Spread | Fixed, narrow, broad at mean 64 | N, M, type, operation |
| Tail | fixed_4, short_tail, extreme_tail | N, M, mean 4 |
| Empty fraction | fixed_64 versus empty pair | N, M; positive lengths compensate for zeros |
| Ordering | Shuffle versus cluster_zero | Exact length multiset, N, M; positive relative order |
| Concentration | Giant versus fixed_64 | N, M; tail and spread also change |

The last comparison changes multiple correlated statistics; it does not isolate a causal effect of CV or max/mean. Use
further matched histograms in extended experiments if separation is necessary.

<!-- pagebreak -->

### 4.1 Offset-based segments

| Family | Presets | N (elements) |
|---|---|---|
| Regular | fixed_2, fixed_64, fixed_4096 | 2^16, 2^24 each |
| Regular / tail control | fixed_4 | 2^17, 2^24 |
| Variable spread | narrow, broad, narrow_1024 | 2^16, 2^24 each |
| Skewed / long tail | heavy_tail | 2^16, 2^24 |
| Skewed / short tail | short_tail | 2^17, 2^24 |
| Skewed / extreme tail | extreme_tail | 2^17, 2^24 |
| Empty / ordering | empty pair (two layouts) | 2^16, 2^24 each |
| Empty / output-heavy | mostly_empty | 2^16, 2^20 |
| Dominant segment | giant (mean 64, 90% in one segment) | 2^16, 2^24 |
| Small call | fixed_2, broad | 1024 each |

**30 offset-based points.** The lower N for fixed_4, short_tail and extreme_tail is shared to enable matched
comparisons. It is chosen for exact extreme-tail weights: the histogram contains 32768 segments and 131072 elements per
repetition. Its largest length remains 6000 as N grows; the number of rare tail segments scales with M. The mostly-empty
upper N limits offset and output memory (M = 4N). Group the small-call points separately in reporting. At mean 1024, the
smaller N gives 64 segments and the larger N gives 16384; this probes both limited and abundant inter-segment
parallelism. Include fixed_1024 at the same sizes in the extended set if a matched spread comparison is needed.

<!-- pagebreak -->
### 4.2 Fixed-length segments: parameters and core selection

Use `L` and `M` as independent controls. `N=M*L` is derived. L controls the work per output and opportunities for
intra-segment parallelism; M controls the number of independent reductions and output work. Changing M at fixed L
changes N as well. A fixed-N sweep changes L and M together, so neither sweep alone isolates all effects.

| Selection | What it answers | How to run |
|---|---|---|
| Application anchor | Are important documented layouts covered? | Use observed (L,M) where available; otherwise choose stated representative M. |
| Fixed-N sweep | How do different segment lengths behave at the same input volume? | N=2^16 and 2^24; L=2^k for 0<=k<=22 where L divides N; M=N/L. |
| Fixed-L sweep | How does parallelism and total work scale for a given segment length? | L selected from core; M=1, 4, 16, 64, 256, 1024, 4096, ... subject to memory and time budget. |
| Boundary sweep | Do small changes in length cause performance cliffs? | L=2^k-1, 2^k, 2^k+1 (e.g. 7/8/9, 31/32/33, 63/64/65, 255/256/257); hold M constant. |

Core points are a compact initial subset, not the Cartesian product of these axes. Application anchors include
non-power-of-two lengths; powers of two supply a common scale reference. Boundary experiments are device-independent
stress tests, not copies of dispatch thresholds from #2951. With non-power-of-two L in a fixed-N comparison, either
choose a shared divisible N or report the exact N=M*L; never silently truncate a segment.

| L | Small M | Large / anchor M | Basis for inclusion |
|---:|---:|---:|---|
| 1 | 64 | 16,777,216 | CuPy sweep; minimal reduction work per output ([S2][s2]) |
| 2 | 64 | 1,000,000 | Exact published CCCL #921 reproducer ([S3][s3]) |
| 7 | 64 | 1,048,576 | 3D stencil length; representative grid size ([S7][s7]) |
| 32 | 64 | 524,288 | CuPy power-of-two sweep; scale/alignment reference ([S2][s2]) |
| 39 | 64 | 49,152 | Exact conf5 matrix layout ([S4][s4]) |
| 150 | 64 | 65,536 | Sequencing reads; proposed batch size ([S16][s16], [S17][s17]) |
| 512 | 64 | 8,192 | Quadrature / AIHWKit scale; CEED benchmark size ([S1][s1], [S18][s18], [S19][s19], [S22][s22]) |
| 1024 | 64 | 16,384 | MindSpore path condition and intermediate sweep point ([S1][s1], [S23][s23], [S2][s2]) |
| 4096 | 64 | 2,048 | LLM normalization; model dimension, representative token batch ([S24][s24], [S26][s26], [S55][s55]) |
| 32000 | 1 | 64 | Vocabulary-sized rows; illustrative batches ([S25][s25]) |
| 128256 | 1 | 64 | Larger vocabulary; illustrative batches ([S25][s25]) |
| 4194304 | 1 | 4 | Trace-column scale; memory-bounded stress points ([S1][s1], [S29][s29], [S30][s30]) |

**24 fixed-length core points.** The exact documented anchors are the CuPy sweep at L=1 and 32, the CCCL L=2 reproducer,
conf5, and the CEED L=512 benchmark configuration; other M values are representative choices or application-scale
configurations, not measured production calls. ([S2][s2], [S3][s3], [S4][s4], [S19][s19]) L=1024 is a code-path
threshold, not evidence that this exact length dominates. The very long Airbender points deliberately use fewer columns
than the cited 12-192-column proof tree; a larger point at M=12 or 96 is extended and memory-gated. The vocabulary and
normalization cases establish layouts, not the use of sum in those applications.

![Fixed-length workload parameter space](figures/fixed_parameter_space.svg)

*Figure 8. Proposed core configurations (L,M) and fixed-N sweep lines. The points are planned benchmark configurations,
not observed production frequencies. Both axes are logarithmic. [Open the
figure](figures/fixed_parameter_space.svg?raw=true) to see the value under the mouse pointer.*

For M=1 compare ordinary `reduce` where operation, initial value, data and timing contract are equivalent. Compare
fixed-length oneDPL with fixed-length CUB where available, and with oneDPL offsets using identical logical boundaries;
the explicit-array baseline has additional metadata traffic by design. Report implicit-offset comparators separately.
Group fixed results into short (L<=32), medium (32<L<=4096) and long (L>4096) reporting families; these are not dispatch
thresholds.

### 4.3 Extended and real-data coverage

| Additional axis | Reason |
|---|---|
| Mean / N sweeps | Cover transition regions and reference sizes up to 69M; add larger GraphBLAST-scale points if memory permits. ([S4][s4], [S5][s5], [S1][s1], [S38][s38]) |
| Fixed-length sweeps and application anchors | L=2^0..2^22 at fixed N; fixed-L M sweeps; boundary triplets; E3SM (72,21600), JIDT (500/1000/2000/4000,151), L=137,768,1536,8192, dynamic embeddings (13108,10), and larger QCD/trace layouts, subject to budget. ([S14][s14], [S15][s15], [S24][s24], [S55][s55], [S1][s1], [S21][s21], [S32][s32]) |
| Tail weights and lengths | Separate extreme maximum from element concentration; extend to max/mean >1500 only when justified |
| Empty fraction and order | Include ~12%, ~18%, ~83%; finite zero runs, grouped long segments, neighbour correlation |
| Real layouts | Run original reference sequences; retain data checksums and licensing/provenance |
| Type / operation | Selected mixed precision, wider types and nontrivial operations motivated by #2902. ([S1][s1]) |

No requirement to implement every optional control up front. Start with fixed, uniform, histogram, dominant-segment and
two orderings. Add further primitives only if real-data validation reveals missing behavior. Avoid Latin hypercube
sampling in the core. The real-data files (Appendix B) and the existing region files remain supporting material.

<!-- pagebreak -->
## 5. Measurement methodology

Measure **one completed algorithm call** on device-resident data. This includes the cost visible to the caller, rather
than only the throughput of the main kernel.

| Decision | Rationale |
|---|---|
| Host elapsed time, wait for completion | Includes launch, internal dispatch, synchronization and internal allocations |
| Inputs and outputs on device | Excludes application transfers |
| Preparation, compilation, warm-up, verification outside timing | Isolates steady-state call execution; correctness remains mandatory |
| Complete prior queue / stream work before timing | Prevents unrelated asynchronous work contaminating the result |
| Repeated calls; median, sample count and spread | Reduces sensitivity to outliers and identifies instability |
| Same values, types, operation, init and layout | Makes A/B comparison attributable to the implementation |
| Separate cold and warm cache runs | Avoids conflating memory residency with algorithm throughput |

Use the existing harness and document its actual estimator; the target excludes warm-up samples from the reported
median. Use cold-cache measurements as the primary regular protocol, with warm-cache measurements as a separate
diagnostic. Record eviction method and buffer size, complete cache preparation before timing, and avoid dirty-line
write-back bias where possible. Do not claim that cache eviction guarantees every access misses or makes devices
directly comparable.

Start with `float` values, addition and 32-bit offsets where valid.

### 5.1 Types and operations: a separate benchmark axis

The [#2902 survey][usage] shows that layout coverage alone does not cover the variety of input, accumulation and result
types. Keep these controls in benchmark settings, not in the offsets generator or fixed-length layout configuration. A
value seed is independent of the offsets layout seed. The following are proposed extended cases, subject to API/backend
support, not a Cartesian product with the 54 core layouts.

| Evidence from #2902 | Proposed type / operation coverage |
|---|---|
| TensorFlow and PyTorch: FP16, BF16, float, double; TensorFlow widening to float. ([S1][s1], [S42][s42], [S44][s44]) | float and double sum; supported half/BF16 to float accumulation. |
| Dynamic embeddings: int32 to int64; Digital Twin Brain: uint8 to uint32. ([S1][s1], [S31][s31]) | Widening integer sum, where the overload supports it. |
| XGBoost custom tuple; CuMesh float3; Grid objects up to 256 bytes. ([S1][s1], [S35][s35], [S45][s45], [S27][s27]) | Associative custom 16-32 byte accumulator; larger 64-256 byte cases as extended stress tests, subject to device-copyability and API constraints. |
| CuPy, TensorFlow, CatBoost, AIMET: sum, min/max or product; OneFlow/AITemplate/Jittor arg reductions. ([S1][s1], [S42][s42], [S36][s36]) | min/max and product with controlled values; optional associative argmax pair (defined tie policy) only if supported. |

Use a few representative layouts per overload: short and long regular layouts for fixed length; short, heavy-tail and
dominant-segment layouts for offsets. Select meaningful type/operation pairs (not every combination), include arithmetic
and generic paths, record actual input/accumulator/output types and operation, and verify identities, conversions and
numeric tolerances. Avoid integer overflow and trivial all-zero products. Widening or transform semantics must match the
measured overload; do not silently substitute a different API. Exact 16-bit types and supported custom accumulators
require implementation validation. Additional type/operation configurations are extended measurements, not part of the
54 core layout count.

For CUB, query and allocate caller-managed temporary storage outside the timed interval and reuse it; oneDPL internal
allocations remain included in its public API timing. Document the API-contract difference and optionally measure CUB
allocation-inclusive latency separately. For the fixed-length overloads, the CUB counterpart is its fixed-size segmented
reduction, with its own benchmark ([S51][s51]). CUB is a useful external reference on the same NVIDIA device, not a
universal acceptance threshold across different hardware. Do not mix host-completion timings with kernel-only event
timings. Key-based comparisons require equivalent layouts; ordinary key-based reduction cannot represent empty segments.

## 6. Evaluation and adoption

For each point report latency T, elements/s (N/T), segments/s (M/T), sample count and spread, layout ID/hash, N, M,
type, operation, cache mode, device and software revision. Throughputs are derived diagnostics, not additional
independent measurements.

Define speedup `S = T_old / T_new` on the same device with matching workloads and protocol. For a family of k points,
report `G = exp(sum(log(S_i)) / k)`. Report every point, each family geometric mean, overall geometric mean (equal
weight per core point within each overload), and the largest individual slowdown (`max(T_new/T_old - 1)`). Do not
combine cache modes, devices or overloads into one score. The aggregate describes the selected coverage, not
production-weighted performance.

<!-- pagebreak -->
### 6.1 Regression policy

Use matched A/B runs with the same build and benchmark configuration, except for the implementation under test.
Alternate old/new order across repetitions to reduce drift; remeasure suspicious or noisy points. Use repeated A/A runs
to establish noise before setting an automatic pass/fail threshold. Report missing, failed or unstable cases explicitly;
never count a missing result as a speedup or silently exclude it. Start with reporting and reviewer assessment rather
than a universal numerical gate.

A gain in one family must not automatically compensate for a loss in another. For example, 1.30x on one family and 0.85x
on another give a geometric mean of about 1.05x if equally weighted, despite a 17.6% increase in time in the second
family. The per-family result and worst regression expose that tradeoff.

### 6.2 Validate coverage before finalizing the core

| Step | Evidence required |
|---|---|
| 1. Setup checks | Offsets generator: exact N/M, valid offsets, reproducibility and identical multiset for ordering pair. Fixed benchmark: validated L/M and checked N=L*M, no segment allocation. Both: matching values and logical boundaries for cross-overload comparisons. |
| 2. Baseline runs | Stable timings and measured wall-clock suite cost on supported devices |
| 3. Real-data validation | Compare old/new ratios on original reference layouts and synthetic families; investigate regressions or performance regimes not reproduced by the core |
| 4. Optimization experiments | Evaluate implementation alternatives or disable optional optimizations; record which workloads distinguish them |
| 5. Review the suite | Add or replace points if they expose a practically relevant missed behavior; remove redundant points only with evidence |

The validation target is **coverage of performance behavior**, not a requirement for a synthetic point to match the
absolute runtime of a particular real layout. A similar A/B response on a few implementations is evidence, not proof of
universal equivalence.

| Execution mode | Purpose |
|---|---|
| Core | 54 initial configurations (30 offsets, 24 fixed), for routine regression checks once cost is validated |
| Extended | On-demand sweeps and type/operation coverage; selected warm-cache and boundary cases |
| Real data | Validation of major implementation changes and investigation of missing regimes |

Measure actual elapsed suite cost, including preparation, cache eviction and repetitions. If the regular budget is
exceeded, reduce or rotate secondary points while preserving every family and the matched ordering pair. The 54 points
are proposed, not a validated CI budget or a claim of optimal coverage.

### 6.3 Sensitivity and redundancy study

Use selected implementation variants (e.g. PRs [S49][s49] and ([S50][s50])) as controlled perturbations (e.g. scalar
instead of vectorized loads, different flat decomposition, or alternate per-segment parallelism). Compare each
applicable variant to the same baseline on the same device, using matched layouts and repeated A/B measurements. The
table is a template, not measured results; populate it with the percentage change in latency and uncertainty, or N/A if
the variant is not applicable.

| Workload family | Scalar loads | Alternate flat | Alternate subgroup | Alternate workgroup |
|---|---|---|---|---|
| Regular short / fixed | TBD | TBD | TBD | TBD |
| Narrow / broad | TBD | TBD | TBD | TBD |
| Intermediate length | TBD | TBD | TBD | TBD |
| Heavy / extreme tail | TBD | TBD | TBD | TBD |
| Empty / clustered | TBD | TBD | TBD | TBD |
| Dominant segment | TBD | TBD | TBD | TBD |

Run at point level, not just family averages. Retain the per-point response vector, noise estimates and actual path
selected. A point adds value when it exposes a practically important response or regression missed by other points.
Apparent redundancy requires repeatable agreement across multiple relevant variants and devices, as well as comparable
coverage on original layouts. N/A and inconclusive results are not evidence of equivalence. Do not remove all
representatives of a family, mandatory controls, or the matched ordering pair. Use these experiments for validation, not
to define the generator around the current implementation.

### 6.4 Compare suite cost fairly

| Layout configurations | Proposal |
|---|---:|
| Full offset + fixed region files | Extended set not finalized |
| Planned weekly offset + fixed | 30 + 24 = 54 initial core |

Baseline/overload comparisons, warm/cold passes and repeated A/B and A/A runs increase the number of executions. Layout
counts are not execution counts or elapsed time. The proposal simplifies generator requirements and routine selection.
Measure elapsed time for equivalent devices, repetitions, cache modes, preparation and baselines before fixing the
budget.

### 6.5 Proposed decision

Approve two independent benchmarks, the offsets-only segment generator, separate parameter files, shared benchmark
infrastructure, fixed-length selection strategy and common measurement protocol. Keep the workload evidence of Section 2
and Appendix A in this RFC; keep generator implementation and configuration details separate. Finalize the core only
after generator checks, baseline measurements and validation on original layouts. Detailed statistical gating and
cross-device normalization can be separate proposals.

[usage]: https://github.com/uxlfoundation/oneDPL/pull/2902
[cupy]: https://github.com/cupy/cupy/issues/8092
[small-sum]: https://github.com/NVIDIA/cccl/issues/921


<!-- pagebreak -->
## Appendix A. Full segment-length distributions of the reference inputs

**Figure A1. Shares of the segments and of the elements by segment length.** One panel per reference input: the bars are
the shares of the segments by range of lengths and, left of them, of the empty segments, and the line is the share of
the elements; the vertical axis gives both shares in percent. Opened on its own in a browser ([the figure
file](figures/segment_lengths_hist.svg?raw=true)), the figure shows the values of the bar or the point under the mouse.
([S4][s4], [S5][s5])

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/segment_lengths_hist_dark.svg">
  <img alt="Sixteen small charts, one per reference input: the shares of the segments and of the elements by segment length" src="figures/segment_lengths_hist.svg">
</picture>

**Figure A2. The lengths of the non-empty segments, as the share of the segments with a length of at least x.** One
panel per reference input, in the same order, on logarithmic axes: the blue curve is the input, the grey curves are the
other inputs for comparison. Opened on its own in a browser ([the figure
file](figures/segment_lengths_ccdf.svg?raw=true)), the figure shows the share at the point of the curve under the mouse.
([S4][s4], [S5][s5])

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/segment_lengths_ccdf_dark.svg">
  <img alt="Sixteen small charts, one per reference input: the share of the non-empty segments with a length of at least x, on logarithmic axes" src="figures/segment_lengths_ccdf.svg">
</picture>

## Appendix B. Real data files

The real matrices and graphs are the reference for the generated layouts. The file mode described here is not part of
the proposed routine suite: the files serve to validate the coverage of the generated layouts against the original
layouts (Section 6.2) and for runs on demand. This appendix describes the file format of the segments, how the data are
prepared, and how they would be delivered to the benchmarks.

### B.1 File format of the segments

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
identical segments (the key-based version only on the inputs without empty rows).

### B.2 Preparation of the data, step by step

A script prepares the data once. It downloads 15 archives: the 13 real matrices of the Williams and Bell-Garland set and
the two SNAP graphs, from the SuiteSparse collection through its University of Florida mirror
(`https://www.cise.ufl.edu/research/sparse/MM/<group>/<name>.tar.gz`; behind a proxy, `http_proxy` and `https_proxy`
must be set), into a cache; verifies their checksums; converts every Matrix Market file into a segments file as above,
with symmetric matrices expanded to both triangles and rows without entries giving empty segments; generates `dense2`,
2,000 segments of 2,000 elements; and writes the manifest.

### B.3 Delivery of the data

Two options are considered:

- **A separate data repository included as a git submodule.** It holds the converted offsets files, the conversion
  script and the manifest, pinned by the submodule commit, so every run uses the same data. It requires hosting a new
  repository and a review of the licences of the third-party data (the SuiteSparse Matrix Collection is distributed
  under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and asks for a citation of the papers of the
  collection ([S4][s4]); the terms of the SNAP datasets must be checked).
- **Download on the benchmark machine with a persistent cache.** The runner downloads the archives once per machine,
  verifies their checksums and converts them. It needs no new repository, but depends on the availability of the
  external servers on the first run of every machine.

Downloading on every run is not proposed: the archives total about 0.5 GB, of which the 13 matrix archives take about
260 MB and the two SNAP archives the rest, and an unavailable server would break the runs. (Converted, the 16 segment
files take about 68 MB.) Since the routine suite runs only generated layouts, the files are needed only for the coverage
validation and for runs on demand, so the second option suffices and no data repository is needed.

## Appendix C. Proposed configuration files

A proposed example of complete configuration files for the generator, in the illustrative syntax of Section 3.4: the
offsets core of Section 4.1, the fixed-length core of Section 4.2 and three extended application anchors. The syntax is
not yet checked by the parser.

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

<!-- pagebreak -->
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
- **S4.** [SuiteSparse Matrix Collection (reference matrix origin)](https://sparse.tamu.edu)
- **S5.** [SNAP graph datasets](https://snap.stanford.edu/data)
- **S6.** [Williams et al., Optimization of Sparse Matrix-Vector Multiplication on Emerging Multicore Platforms, SC07
  (the matrix set)](https://doi.org/10.1145/1362622.1362674)
- **S7.** [Bell and Garland, Efficient Sparse Matrix-Vector Multiplication on CUDA, NVIDIA Technical Report NVR-2008-004
  (the matrix set; 3-, 5-, 7-, 9- and 27-point stencils)](https://www.nvidia.com/docs/IO/66889/nvr-2008-004.pdf)
- **S8.** [CMS Open Data NanoAOD (SingleMuon Run2016H): objects per event](https://opendata.cern.ch/record/30563)
- **S9.** [LAMMPS rhodopsin benchmark
  data](https://github.com/lammps/lammps/blob/298d74992c38296279a7d13cf96c0a706dd4eca6/bench/data.rhodo)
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
  (vertical integrals)](https://confluence.ecmwf.int/display/CKB/ERA5%3A+data+documentation).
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
- **S26.** [vLLM `DEFAULT_MAX_NUM_BATCHED_TOKENS = 2048`, the default of
  `max_num_batched_tokens`](https://github.com/vllm-project/vllm/blob/5fc22b6b6bee85ad159fc6d760948651d77573f2/vllm/config/scheduler.py)
- **S27.** [Grid lattice slice reduction call
  site](https://github.com/paboyle/Grid/blob/3232b438f2cf729e515c185e2dbf29d7cc276bb7/Grid/lattice/Lattice_slicesum_core.h#L44-L93)
- **S28.** [RBC and UKQCD, Domain wall QCD with physical quark masses (48^3 x 96 and 64^3 x 128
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
- **S51.** [NVIDIA CCCL: the benchmark of the fixed-size segmented reduction of
  CUB](https://github.com/NVIDIA/cccl/blob/93f95c1a51762bb7814611e9ce6533cbb38c8a55/cub/benchmarks/bench/segmented_reduce/fixed_size_base.cuh)
- **S52.** [XGBoost ranking group
  configuration](https://github.com/dmlc/xgboost/blob/d3fbc502938b0f466df73471860c1620b7cc3c08/src/common/ranking_utils.cu#L158-L168)
- **S53.** [MSLR-WEB10k statistics cited
  by #2902](https://datasets-server.huggingface.co/statistics?dataset=philipphager/MSLR-WEB10k&config=default&split=train)
- **S54.** [AIHWKit batch maximum reduction call
  site](https://github.com/IBM/aihwkit/blob/b5aeea78859a4a028975519e154088d3ae0efeaf/src/rpucuda/cuda/maximizer.cu#L331-L360)
- <a id="s55"></a>**S55.** Model hidden sizes: [GPT-2,
  768](https://huggingface.co/openai-community/gpt2/raw/607a30d783dfa663caf39e06633721c8d4cfcd7e/config.json); [GPT-2
  XL, 1600](https://huggingface.co/openai-community/gpt2-xl/raw/15ea56dee5df4983c59b2538573817e1667135e2/config.json);
  [Qwen2.5-7B, 3584](https://huggingface.co/Qwen/Qwen2.5-7B/raw/d149729398750b98c0af14eb82c78cfe92750796/config.json);
  [Gemma-2-27B,
  4608](https://huggingface.co/unsloth/gemma-2-27b/raw/ae96b425538ec2e31f9111dbe83f4a705f1eacaa/config.json);
  [Llama-2-13B,
  5120](https://huggingface.co/NousResearch/Llama-2-13b-hf/raw/4b54e9fdd2ebd8db0901d37b98d3a53bbfaa4503/config.json);
  [DeepSeek-V3,
  7168](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/e815299b0bcbac849fa540c768ef21845365c9eb/config.json);
  [Llama-2-70B,
  8192](https://huggingface.co/NousResearch/Llama-2-70b-hf/raw/d955dd853c3a2e520ba165462ae3208e7ddbe1e7/config.json).
- **S56.** [Llama-3-8B model configuration, hidden and vocabulary
  dimensions](https://huggingface.co/NousResearch/Meta-Llama-3-8B/raw/315b20096dc791d381d514deb5f8bd9c8d6d3061/config.json)

[s1]: https://github.com/uxlfoundation/oneDPL/blob/11039f5f1809dff27e4d8cde5dddd5a8eabd3bf9/rfcs/proposed/segmented_reduce/usage_pattern_study.md
[s2]: https://github.com/cupy/cupy/issues/8092
[s3]: https://github.com/NVIDIA/cccl/issues/921
[s4]: https://sparse.tamu.edu
[s5]: https://snap.stanford.edu/data
[s6]: https://doi.org/10.1145/1362622.1362674
[s7]: https://www.nvidia.com/docs/IO/66889/nvr-2008-004.pdf
[s8]: https://opendata.cern.ch/record/30563
[s9]: https://github.com/lammps/lammps/blob/298d74992c38296279a7d13cf96c0a706dd4eca6/bench/data.rhodo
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
[s26]: https://github.com/vllm-project/vllm/blob/5fc22b6b6bee85ad159fc6d760948651d77573f2/vllm/config/scheduler.py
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
[s51]: https://github.com/NVIDIA/cccl/blob/93f95c1a51762bb7814611e9ce6533cbb38c8a55/cub/benchmarks/bench/segmented_reduce/fixed_size_base.cuh
[s52]: https://github.com/dmlc/xgboost/blob/d3fbc502938b0f466df73471860c1620b7cc3c08/src/common/ranking_utils.cu#L158-L168
[s53]: https://datasets-server.huggingface.co/statistics?dataset=philipphager/MSLR-WEB10k&config=default&split=train
[s54]: https://github.com/IBM/aihwkit/blob/b5aeea78859a4a028975519e154088d3ae0efeaf/src/rpucuda/cuda/maximizer.cu#L331-L360
[s55]: #s55
[s56]: https://huggingface.co/NousResearch/Meta-Llama-3-8B/raw/315b20096dc791d381d514deb5f8bd9c8d6d3061/config.json
