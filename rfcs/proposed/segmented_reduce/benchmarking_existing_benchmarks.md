# Appendix D. Review of existing benchmarks of segmented reduction

**An appendix of the RFC [Benchmarking segmented reduction](benchmarking.md)**

Table of contents:

- [D.1 Uniform lengths with a swept average (ModernGPU)](#d1-uniform-lengths-with-a-swept-average-moderngpu)
- [D.2 Fixed and bounded-uniform lengths (CUB)](#d2-fixed-and-bounded-uniform-lengths-cub)
- [D.3 Real sparse matrices (SpMV literature)](#d3-real-sparse-matrices-spmv-literature)
- [D.4 Real graphs (SNAP)](#d4-real-graphs-snap)
- [D.5 Real workloads in the CUB benchmarks](#d5-real-workloads-in-the-cub-benchmarks)
- [D.6 Synthetic power-law graphs (R-MAT, Graph500)](#d6-synthetic-power-law-graphs-r-mat-graph500)
- [D.7 Data sources and their users](#d7-data-sources-and-their-users)
- [D.8 How the libraries measure segmented reduction](#d8-how-the-libraries-measure-segmented-reduction)
- [D.9 Summary](#d9-summary)
- [References](#references)

This appendix reviews which data the libraries and the literature use to benchmark segmented reductions and SpMV, where
these data come from, and how the libraries measure the time.

## D.1 Uniform lengths with a swept average (ModernGPU)

ModernGPU ([S20][s20]) draws the lengths uniformly from `[1, 2 * avg]`; one series fixes the average at 500 and varies
the input size, the other fixes the input size at 20 million elements and sweeps the average over 10, 20, 50, ...,
500,000 ([S21][s21]). Its code also supports empty segments, but the benchmark program does not run them.

## D.2 Fixed and bounded-uniform lengths (CUB)

The CUB benchmarks of the CUDA Core Compute Libraries (CCCL) ([S22][s22]) measure `cub::DeviceSegmentedReduce` with
fixed segments of 2<sup>0</sup>..2<sup>16</sup> elements and with lengths uniform in `[1, MaxSegmentSize]` for
`MaxSegmentSize` = 2<sup>1</sup>..2<sup>16</sup>, on 2<sup>16</sup>..2<sup>28</sup> elements: a wide range of lengths,
but no skew and no empty segments.

## D.3 Real sparse matrices (SpMV literature)

Williams et al. ([S3][s3]) selected 14 matrices with diverse row structures for SpMV on multicore platforms; Bell and
Garland ([S4][s4]) adopted the same set for GPUs, and ModernGPU ([S20][s20]) uses it in its SpMV benchmark of the
Compressed Sparse Row (CSR) format. All of them (except a generated dense 2,000 x 2,000 matrix) come from the University
of Florida Sparse Matrix Collection, now the SuiteSparse Matrix Collection ([S1][s1]). In terms of this algorithm, a row
is a segment: "Rows" is the number of segments, "Nonzeros" is the input size, and "Row length" is the segment length,
whose average is Nonzeros / Rows.

<a id="table-d1"></a>**Table D1. The matrices of the Williams and Bell-Garland set.** One row per matrix: its domain
(FEM is the finite element method ([S19][s19]), QCD quantum chromodynamics ([S23][s23])), its numbers of rows and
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
triangles. Merrill and Garland ([S15][s15]) use the whole collection instead, several thousand matrices, at the cost of
benchmark time.

For this proposal, the set matters as a collection of length distributions rather than of matrices. Its matrices range
from practically one length to wide spreads with very long rows; [Table E2](benchmarking_real_uses.md#table-e2) groups
them into families of lengths.

## D.4 Real graphs (SNAP)

The Stanford Large Network Dataset Collection (SNAP) ([S2][s2]) provides social, web, communication and road networks
whose degree distributions ([S17][s17]) are heavy-tailed and often modeled by power laws ([S10][s10]): most rows are
short, some are empty, and a few rows have hundreds to tens of thousands of entries. Several SNAP graphs are also part
of SuiteSparse (group `SNAP`); [Table D2](#table-d2) lists two of them.

<a id="table-d2"></a>**Table D2. Two SNAP graphs.** One row per graph, as in [Table D1](#table-d1), with the number of
empty rows. The rows follow the numbering of SuiteSparse, in which 40,715 of the empty rows of web-Google are unused
ids; SNAP lists 875,713 nodes.

| Graph | Rows | Nonzeros | Row length: avg / max | Empty rows |
|---|---|---|---|---|
| web-Google | 916,428 | 5,105,039 | 6 / 456 | 176,974 |
| soc-LiveJournal1 | 4,847,571 | 68,993,773 | 14 / 20,293 | 539,119 |

## D.5 Real workloads in the CUB benchmarks

In 2026 the CUB team studied the data of the benchmarks of `DeviceSegmentedReduce` and `DeviceSegmentedSort`
([S24][s24], [S5][s5]).

- **Data.** It converted SuiteSparse matrices to segment offsets and analyzed 261 of them ([S25][s25]). For segmented
  reduction it took the SuiteSparse matrices of its segmented sort benchmarks and five customer workloads of the cuDF
  library (libcudf) ([S26][s26]).
- **Method.** It set out to characterize the segment sizes (the shares of empty and single-entry rows, the Gini
  coefficient ([S28][s28]), the entropy ([S29][s29])) ([S27][s27]). It compared the times on inputs generated from
  fitted parametric distributions with the times on the real ones.
- **Result.** The team judged the difference too large, most of all for segmented sort (for segmented reduction the
  distributions were acceptable only with a high tolerance). It stores the actual segment sizes ([S5][s5], [S6][s6]).
- **Availability.** Its data, harness and results are internal; only the plans and the conclusions are public.

## D.6 Synthetic power-law graphs (R-MAT, Graph500)

R-MAT ([S8][s8]) and the Kronecker generator of Graph500 ([S12][s12]) produce power-law graphs from a few parameters, at
any scale and without external data; a Zipf or Pareto distribution ([S10][s10]) with an exponent and a cap does the same
for segment lengths alone. All of them reproduce the skew of real graphs, but not their exact structure.

## D.7 Data sources and their users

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
| SuiteSparse Matrix Collection ([S1][s1]) | https://sparse.tamu.edu (files also on the mirror https://www.cise.ufl.edu/research/sparse/) | about 2,900 sparse matrices from science and engineering, plus graphs mirrored from other collections | Williams et al. ([S3][s3]), Bell and Garland ([S4][s4]), ModernGPU ([S20][s20]), Merrill and Garland (CUB SpMV) ([S15][s15]), CSR5 ([S13][s13]), the benchmarks of Ginkgo through its `ssget` tool ([S18][s18]) |
| SNAP ([S2][s2]) | https://snap.stanford.edu/data | social, web, citation, communication, road and collaboration networks | graph analytics literature, Gunrock ([S16][s16]); many SNAP graphs are mirrored in SuiteSparse (group `SNAP`) |
| Laboratory for Web Algorithmics (LAW) ([S9][s9]) | https://law.di.unimi.it/datasets.php | large web and social crawls (e.g. `uk-2002`, `sk-2005`) | GAP Benchmark Suite (`sk-2005`) ([S14][s14]); several LAW graphs are mirrored in SuiteSparse (group `LAW`) |
| DIMACS Implementation Challenges, 9th and 10th ([S11][s11]) | https://sparse.tamu.edu/DIMACS10 (the 10th challenge graphs in SuiteSparse, e.g. `road_usa`; original site https://sites.cc.gatech.edu/dimacs10/) | road networks, meshes, clustering and partitioning instances | GAP Benchmark Suite (the road network of the USA from the 9th challenge) ([S14][s14]) |
| Graph500 Kronecker generator ([S12][s12]) | https://graph500.org | synthetic power-law graphs of any scale, R-MAT style ([S8][s8]) | the Graph500 ranking, GAP Benchmark Suite (`kron`) ([S14][s14]) |
| Matrix Market ([S7][s7]) | https://math.nist.gov/MatrixMarket | an older matrix collection and the coordinate file format used by SuiteSparse | most sparse libraries; the conversion of this proposal |

## D.8 How the libraries measure segmented reduction

The libraries above measure their segmented reductions with different benchmark harnesses. The harnesses differ in what
they time, in the state of the caches, and in when they stop, so the numbers of two libraries are comparable only where
these choices agree. [Table D4](#table-d4) compares the harnesses whose code is open.

<a id="table-d4"></a>**Table D4. Benchmark harnesses of the libraries.** One row per harness: how it times a call, how
many calls make one sample, the state of the caches, when it stops, and which memory traffic it counts in the reported
bandwidth.

| Harness | Timer | Calls per sample | Caches | Stop | Traffic counted |
|---|---|---|---|---|---|
| NVBench (CUB) ([S30][s30]) | CUDA events with a blocking kernel (GPU time); a host timer in addition (CPU time) | 1 (cold measurement); also a batch of calls run back to back | cold (L2 flushed by writing a buffer of its size) | relative standard deviation below 0.5 %, or a stable measurement, or a timeout | values and results, and the offsets for variable sizes |
| primbench (rocPRIM now) ([S31][s31]) | HIP events, blocking kernel | a batch, doubled up to a minimum time | cold by default (a buffer of 256 MiB written) | coefficient of variation below 1 %, or a timeout | values |
| Google Benchmark (rocPRIM before the move to primbench) ([S32][s32]) | HIP events | a batch of 10 | warm | iterations chosen by Google Benchmark | values |
| ModernGPU 1.1 ([S21][s21]) | CUDA events | a loop of 500 to 10,000 calls | warm | a fixed number of calls | elements |
| oneDPL | host steady clock | 1, synchronous | warm or cold (a buffer of 40 times the cache written; reading it instead is proposed, see [F.1](benchmarking_methodology.md#f1-measurement-protocol); a third mode regenerates the input, not used here) | a target time after warm-up | none (time only; the report adds the effective bandwidth, see [Appendix F](benchmarking_methodology.md#appendix-f-measurement-methodology-in-detail)) |

Two differences matter most for a comparison with oneDPL:

- **Batches hide the fixed cost.** A batch or a loop of calls queued in one stream hides most of the fixed cost of a
  call, because the launch of each call overlaps with the work of the previous one. The host timer of oneDPL includes
  this cost. The GPU time of a single NVBench call does not: the blocking kernel holds the stream until the timed work
  is queued, so the CUDA events leave out the submission of the call. NVBench records it in its separate CPU time, which
  is the counterpart of a completed-call latency ([S30][s30]).
- **Cold caches.** A cold cache gives longer times than a warm one for inputs that fit into the cache. A flush that
  writes its buffer, as these three cold harnesses do, adds a write-back cost to the next call
  ([F.1](benchmarking_methodology.md#f1-measurement-protocol)). So the cold times also depend on how the cache is
  flushed and on its size.

What this means for the oneDPL benchmarks:

- Differences in the fixed cost of a call generally matter less for large, bandwidth-bound inputs, but direct
  comparisons still require compatible timing protocols, cache states and workload configurations; the CUB counterpart
  of the oneDPL benchmarks gets them by running both libraries in the same harness.

## D.9 Summary

[Table D5](#table-d5) compares the approaches reviewed above: whether they reproduce skewed distributions and empty
segments, whether they need external data, and who uses them.

<a id="table-d5"></a>**Table D5. The reviewed approaches to the data.** One row per approach: whether it covers skewed
lengths and empty segments, whether it needs external data, and who uses it.

| Approach | Covers skew | Empty segments | External data | Used by |
|---|---|---|---|---|
| Uniform, swept average | no | supported, not run | no | ModernGPU |
| Fixed / bounded uniform | no | no | no | CUB benchmarks |
| Real matrices (Williams / Bell-Garland set) | partly | one matrix | yes, about 260 MB of archives for the 13 matrices (see [Appendix B](benchmarking.md#appendix-b-real-data-files)) | SpMV literature, ModernGPU |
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
  cold cache lengthens the times of the inputs that fit into the cache. Before comparing results, check what each
  harness times, how it prepares the cache and whether it measures individual calls or batches.

## References

This file lists and numbers the sources that it cites on its own, so a source may have another number in another file of
this RFC. The notes on the provenance of the sources are in [benchmarking.md](benchmarking.md#references).

- <a id="s1"></a>**S1.** T. A. Davis and Y. Hu, The University of Florida Sparse Matrix Collection, ACM Transactions on
  Mathematical Software 38(1), 2011: [the paper](https://doi.org/10.1145/2049662.2049663); [the SuiteSparse Matrix
  Collection](https://sparse.tamu.edu).
- **S2.** [J. Leskovec and A. Krevl, SNAP Datasets: Stanford Large Network Dataset Collection,
  2014](https://snap.stanford.edu/data)
- **S3.** [Williams et al., Optimization of Sparse Matrix-Vector Multiplication on Emerging Multicore Platforms, SC07
  (the matrix set)](https://doi.org/10.1145/1362622.1362674)
- **S4.** [Bell and Garland, Efficient Sparse Matrix-Vector Multiplication on CUDA, NVIDIA Technical Report NVR-2008-004
  (the matrix set; 3-, 5-, 7-, 9- and 27-point stencils)](https://www.nvidia.com/docs/IO/66889/nvr-2008-004.pdf)
- **S5.** [NVIDIA distribution-based benchmark investigation](https://github.com/NVIDIA/cccl/issues/11251)
- **S6.** [NVIDIA real versus modeled performance investigation](https://github.com/NVIDIA/cccl/issues/11317)
- **S7.** R. F. Boisvert, R. Pozo, K. Remington, R. F. Barrett and J. J. Dongarra. [Matrix Market: A Web Resource for
  Test Matrix Collections](https://math.nist.gov/MatrixMarket). In: Quality of Numerical Software, Chapman & Hall, 1997.
- **S8.** D. Chakrabarti, Y. Zhan and C. Faloutsos. [R-MAT: A Recursive Model for Graph
  Mining](https://doi.org/10.1137/1.9781611972740.43). Proceedings of the SIAM International Conference on Data
  Mining, 2004.
- **S9.** P. Boldi and S. Vigna. [The WebGraph Framework I: Compression
  Techniques](https://doi.org/10.1145/988672.988752). Proceedings of WWW'04, 2004.
- **S10.** A. Clauset, C. R. Shalizi and M. E. J. Newman. [Power-Law Distributions in Empirical
  Data](https://doi.org/10.1137/070710111). SIAM Review 51(4), 2009 (power laws, Zipf and Pareto distributions, heavy
  tails, the maximum likelihood fit with a lower bound).
- <a id="s11"></a>**S11.** C. Demetrescu, A. V. Goldberg and D. S. Johnson (eds.). *The Shortest Path Problem: Ninth
  DIMACS Implementation Challenge.* DIMACS Series in Discrete Mathematics and Theoretical Computer Science 74,
  AMS, 2009. <https://doi.org/10.1090/dimacs/074>; D. A. Bader, H. Meyerhenke, P. Sanders and D. Wagner (eds.). *Graph
  Partitioning and Graph Clustering: Tenth DIMACS Implementation Challenge.* Contemporary Mathematics 588, AMS, 2013.
  <https://doi.org/10.1090/conm/588>
- **S12.** R. C. Murphy, K. B. Wheeler, B. W. Barrett and J. A. Ang. [Introducing the Graph 500](https://graph500.org).
  Cray User Group, 2010.
- **S13.** W. Liu and B. Vinter. [CSR5: An Efficient Storage Format for Cross-Platform Sparse Matrix-Vector
  Multiplication](https://doi.org/10.1145/2751205.2751209). Proceedings of ICS'15, 2015.
- <a id="s14"></a>**S14.** S. Beamer, K. Asanovic and D. Patterson. *The GAP Benchmark Suite.* arXiv:1508.03619, 2015.
  <https://arxiv.org/abs/1508.03619>, <https://github.com/sbeamer/gapbs>
- <a id="s15"></a>**S15.** D. Merrill and M. Garland. *Merge-Based Parallel Sparse Matrix-Vector Multiplication.*
  Proceedings of SC'16, 2016. <https://doi.org/10.1109/SC.2016.57>, abstract and preprint:
  <https://github.com/dumerrill/merge-spmv>
- <a id="s16"></a>**S16.** Y. Wang, A. Davidson, Y. Pan, Y. Wu, A. Riffel and J. D. Owens. *Gunrock: A High-Performance
  Graph Processing Library on the GPU.* Proceedings of PPoPP'16, 2016. <https://doi.org/10.1145/2851141.2851145>,
  <https://github.com/gunrock/gunrock>
- <a id="s17"></a>**S17.** R. Diestel. *Graph Theory.* 5th ed., Springer, 2017, Chapter 1 (the degree of a vertex; a
  vertex of degree 0 is isolated). <https://doi.org/10.1007/978-3-662-53622-3>. Also: *Degree (graph theory).*
  Wikipedia. <https://en.wikipedia.org/wiki/Degree_(graph_theory)>
- <a id="s18"></a>**S18.** H. Anzt et al. *Ginkgo: A Modern Linear Operator Algebra Framework for High Performance
  Computing.* ACM Transactions on Mathematical Software 48(1), 2022. <https://doi.org/10.1145/3480935>,
  <https://github.com/ginkgo-project/ginkgo>, `ssget`: <https://github.com/ginkgo-project/ssget>
- **S19.** [Finite element method](https://en.wikipedia.org/wiki/Finite_element_method). Wikipedia.
- <a id="s20"></a>**S20.** S. Baxter. *ModernGPU.* NVIDIA Research. <https://github.com/moderngpu/moderngpu> (version
  1.1: `benchmarksegreduce`, `benchmarkspmvcsr`); segmented reduction: <https://moderngpu.github.io/segreduce.html>
- <a id="s21"></a>**S21.** S. Baxter. *ModernGPU 1.1: segmented reduction benchmark and timer.*
  <https://github.com/moderngpu/moderngpu/blob/4cddabe1201a325fc630ed4ce718583d35658f8e/benchmarksegreduce/benchmarksegreduce.cu>,
  <https://github.com/moderngpu/moderngpu/blob/4cddabe1201a325fc630ed4ce718583d35658f8e/src/mgpucontext.cu>
- **S22.** NVIDIA. [CCCL: CUB device-wide segmented reduction and its benchmarks](https://github.com/NVIDIA/cccl)
  (`cub/benchmarks/bench/segmented_reduce`).
- **S23.** [Quantum chromodynamics](https://en.wikipedia.org/wiki/Quantum_chromodynamics). Wikipedia.
- **S24.** NVIDIA CCCL issue #11250. [[FEA]: collect segmented reduce
  benchmarks](https://github.com/NVIDIA/cccl/issues/11250). 2026.
- **S25.** NVIDIA CCCL issue #11024. [[FEA]: Add SuiteSparse Matrix Market workloads for segmented
  reduce](https://github.com/NVIDIA/cccl/issues/11024). 2026.
- **S26.** NVIDIA CCCL issue #11313. [[FEA]: Collect representative DeviceSegmentedReduce
  workloads](https://github.com/NVIDIA/cccl/issues/11313). 2026.
- **S27.** NVIDIA CCCL issue #11315. [[SPIKE]: Characterize real segmented-workload
  distributions](https://github.com/NVIDIA/cccl/issues/11315). 2026.
- **S28.** [Gini coefficient](https://en.wikipedia.org/wiki/Gini_coefficient). Wikipedia.
- **S29.** [Entropy (information theory)](https://en.wikipedia.org/wiki/Entropy_(information_theory)). Wikipedia.
- <a id="s30"></a>**S30.** NVIDIA. *NVBench.* Stopping criterion, noise and timeout:
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/docs/cli_help.md>; cold measurement
  with the L2 flush and the blocking kernel:
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold.cu>,
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold.cuh>; the
  order of the timers and the purpose of the blocking kernel:
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold_launch_timer_core.cuh>,
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/blocking_kernel.cuh>; the
  flush of the L2 cache, a memset of a buffer of its size:
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/l2flush.cuh#L46-L74>
- <a id="s31"></a>**S31.** AMD. *primbench*, the benchmark library of rocPRIM (directory `shared/primbench` of the
  rocm-libraries repository).
  <https://github.com/ROCm/rocm-libraries/blob/4c9884839ab5f59e3b44aa8b5520df0a9ef13a0d/shared/primbench/README.md>; the
  flush of the cache, a memset of a buffer of 256 MiB by default:
  <https://github.com/ROCm/rocm-libraries/blob/4c9884839ab5f59e3b44aa8b5520df0a9ef13a0d/shared/primbench/primbench.hpp#L83-L84>,
  <https://github.com/ROCm/rocm-libraries/blob/4c9884839ab5f59e3b44aa8b5520df0a9ef13a0d/shared/primbench/primbench.hpp#L2355-L2364>
- **S32.** AMD. [rocPRIM
  benchmarks](https://github.com/ROCm/rocPRIM/blob/rocm-6.4.0/benchmark/benchmark_device_segmented_reduce.cpp) (Google
  Benchmark) at the tag `rocm-6.4.0`, e.g. the segmented reduction benchmark.

[s1]: #s1
[s2]: https://snap.stanford.edu/data
[s3]: https://doi.org/10.1145/1362622.1362674
[s4]: https://www.nvidia.com/docs/IO/66889/nvr-2008-004.pdf
[s5]: https://github.com/NVIDIA/cccl/issues/11251
[s6]: https://github.com/NVIDIA/cccl/issues/11317
[s7]: https://math.nist.gov/MatrixMarket
[s8]: https://doi.org/10.1137/1.9781611972740.43
[s9]: https://doi.org/10.1145/988672.988752
[s10]: https://doi.org/10.1137/070710111
[s11]: #s11
[s12]: https://graph500.org
[s13]: https://doi.org/10.1145/2751205.2751209
[s14]: #s14
[s15]: #s15
[s16]: #s16
[s17]: #s17
[s18]: #s18
[s19]: https://en.wikipedia.org/wiki/Finite_element_method
[s20]: #s20
[s21]: #s21
[s22]: https://github.com/NVIDIA/cccl
[s23]: https://en.wikipedia.org/wiki/Quantum_chromodynamics
[s24]: https://github.com/NVIDIA/cccl/issues/11250
[s25]: https://github.com/NVIDIA/cccl/issues/11024
[s26]: https://github.com/NVIDIA/cccl/issues/11313
[s27]: https://github.com/NVIDIA/cccl/issues/11315
[s28]: https://en.wikipedia.org/wiki/Gini_coefficient
[s29]: https://en.wikipedia.org/wiki/Entropy_(information_theory)
[s30]: #s30
[s31]: #s31
[s32]: https://github.com/ROCm/rocPRIM/blob/rocm-6.4.0/benchmark/benchmark_device_segmented_reduce.cpp
