# Appendix E. Real uses and their data

**An appendix of the RFC [Benchmarking segmented reduction](benchmarking.md)**

Table of contents:

- [E.1 Important uses and their data](#e1-important-uses-and-their-data)
- [E.2 Families of segment lengths](#e2-families-of-segment-lengths)
- [E.3 Uses of segments of one length](#e3-uses-of-segments-of-one-length)
- [E.4 Concentration and placement of long segments in further
  data](#e4-concentration-and-placement-of-long-segments-in-further-data)
- [E.5 Catalog of the reference distributions](#e5-catalog-of-the-reference-distributions)
- [References](#references)

This appendix collects the documented uses of segmented reductions, the families of their segment lengths and the uses
of segments of one length; the library call-site survey of #2902 ([S1][s1]) complements it.

## E.1 Important uses and their data

The benchmark of the key-based `reduce_by_segment` in the oneDPL benchmark suite generates the segments synthetically,
with the lengths drawn from a few distributions (like the benchmarks reviewed in [Appendix
D](benchmarking_existing_benchmarks.md#appendix-d-review-of-existing-benchmarks-of-segmented-reduction)). Such regimes
are easy to reason about, but they miss the irregular shapes of real data.

Offset-defined segments describe any ragged structure: ragged tensors, groups and clusters, rows of sparse matrices and
neighborhoods of graph vertices, which are among the uses found in the survey of #2902. Sparse matrices and graphs are
well represented in real data collections and can serve as examples of real irregular length distributions. In their CSR
form ([S30][s30], [S37][s37]), the row offsets are exactly the offsets of this algorithm, and a row sum or a vertex
degree computation is a segmented reduction over them.

These data have the following types of rows:

- **Nearly uniform rows.** Finite element meshes ([S38][s38]).
- **Heavy-tailed rows.** Web and social graphs ([S32][s32]).
- **Empty rows.** Isolated vertices, which have no edges ([S33][s33]), and rows without nonzeros in structurally
  singular matrices ([S31][s31]).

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
Matrix Market coordinate format ([S29][s29])); the conversion described in [Appendix
B](benchmarking.md#appendix-b-real-data-files) builds the row offsets from them.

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

<a id="table-e1"></a>**Table E1. Documented uses of segmented reduction.** Where sources omit input sizes, the proposed
sizes reflect the scale of the application.

| Domain | Use | Family of lengths | A segment is | Sizes | Sources |
|---|---|---|---|---|---|
| Array libraries, linear programming | batched sums over a short last axis; columns of network-flow linear programs | fixed length | 1 or 2 elements | 2<sup>24</sup> elements of length 1; 2<sup>20</sup> and 2,000,000 of length 2 | ([S2][s2], [S3][s3], [S11][s11]) |
| Recommender systems | embedding bags of the MLPerf recommendation benchmark | fixed length | the lookups of one feature, constant lengths 1 to 100 | one batch of 65,536 samples: 14,024,704 elements | ([S39][s39], [S10][s10]) |
| Solvers of partial differential equations (PDE) | a 7-point 3D stencil | fixed length | a row of 7 elements | about 10<sup>6</sup> rows | ([S6][s6]) |
| Language models | argmax over the vocabulary | fixed length | a row of the output, 32,000 or 128,256 elements | 64 rows | ([S19][s19]) |
| Molecular dynamics | neighbor lists | narrow | the atoms within the neighbor-list distance of an atom (cutoff plus skin): mean 752 (the full list, twice the half list of the log), CV 0.03 | 2<sup>24</sup> elements | ([S8][s8]) |
| High-energy physics | particle-flow candidates, muons and electrons per collision event, summed per event as ragged arrays (such sums run as segmented reductions in Awkward Array) | narrow; many empty | the objects of an event: particle-flow candidates mean 1,606, CV 0.18; muons mean 1.27; electrons mean 0.21, none in 83 % of the events | 2<sup>26</sup> elements (about 42,000 events) for particle-flow candidates; 2<sup>18</sup> elements for muons and electrons | ([S9][s9], [S7][s7], [S48][s48]) |
| Graph learning | degrees of a protein interaction graph; one pooling call over molecules; one sampled batch | heavy tail (the degrees); small inputs (the other two; the atoms per molecule have a moderate spread) | the neighbors of a vertex (mean 28.3, at most 721); the atoms of a molecule; the sampled neighbors of a seed | 2<sup>20</sup>; 816 (32 molecules of 25.5 atoms); 6,574 elements (the last one computed for this proposal; the sources give 1,024 seeds and a fan-out of 10) | ([S40][s40], [S46][s46], [S44][s44], [S49][s49], [S34][s34], [S50][s50], [S51][s51]) |
| Circuit simulation | rows of circuit matrices | heavy tail | a row; in the source matrices a heavy tail up to 10<sup>5</sup> times the average, beyond the 16 inputs of [Appendix A](benchmarking.md#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs) | 2<sup>24</sup> elements, two exponents (2.1 and 2.65) | ([S42][s42], [S43][s43]) |
| Mixture of experts | tokens per expert (the shape only, no reached call found) | few giant | the tokens routed to an expert, one expert (64 experts) or four experts (256) about 11 times the mean each (assumed, after the capacity factors of up to 11 that the MegaBlocks study cites) | 524,288 and 2<sup>20</sup> tokens for 64 experts; 2<sup>26</sup> and 503,316,480 for 256 | ([S35][s35], [S47][s47], [S36][s36]) |
| Graph analytics | connected components | few giant | the vertices of a component, one holding 97.73 % | 875,713 vertices | ([S41][s41]) |

Matrices and graphs from public collections are the other source of data. They are not tied to one application, but they
show the irregular shapes of real data and are the reference for the generated layouts. [Appendix
H](benchmarking.md#appendix-h-the-suitesparse-matrix-collection-by-length-class-and-size-tier) describes the whole
SuiteSparse Matrix Collection by families of problems ([Table H3](benchmarking.md#table-h3)). The 16 well-known inputs
of [Appendix A](benchmarking.md#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs) are examples:
finite element models, a wind tunnel, lattice quantum chromodynamics, a protein, an epidemic model, economics, a linear
program, a circuit, web and social graphs and the generated `dense2`; the domains of the matrices are listed in [Table
D1](benchmarking_existing_benchmarks.md#table-d1), and the two graphs of [Table
D2](benchmarking_existing_benchmarks.md#table-d2) are a web and a social network.

## E.2 Families of segment lengths

This section describes the shapes of the segment lengths over all the uses.

- **Statistics.** [Section 4.1](benchmarking.md#41-source-data) and [Appendix
  H](benchmarking.md#appendix-h-the-suitesparse-matrix-collection-by-length-class-and-size-tier) give the statistics of
  the whole collection, [Appendix
  A](benchmarking.md#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs) those of the 16 well-known
  inputs.
- **Relation to the other classifications.** These families describe the data. [Table 18](benchmarking.md#table-18)
  relates them to the groups of presets of [Section 5.3.5](benchmarking.md#535-offset-based-segments), to the layout
  kinds of the presets and to the classes of [Section
  4.2](benchmarking.md#42-classes-of-the-distributions-and-layout-kinds); the last column of [Table E2](#table-e2) gives
  their layout kinds.
- **Heavy tail.** In the classes of [Section 4.2](benchmarking.md#42-classes-of-the-distributions-and-layout-kinds),
  e.g. `rail4284` and the degrees of the PPI graph are in the heavy-tail class, and the heavy-tail and extreme-tail
  classes together correspond to the family "heavy tail with hubs" below.

Two sources of data were analyzed: the 16 well-known inputs of [Appendix
A](benchmarking.md#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs), and the documented uses of
segmented reductions in applications, from the survey of #2902 and the sources of [Table E1](#table-e1). Their segment
lengths fall into a few families:

<a id="table-e2"></a>**Table E2. Families of segment lengths.** The last column gives the layout kinds ([Table
7](benchmarking.md#table-7)) of the reference distributions of the family, for the small inputs those of the matrices of
tier I in [Table B1](benchmarking.md#table-b1). For the corresponding presets, see [Section
5.3.5](benchmarking.md#535-offset-based-segments) and [Appendix
C](benchmarking.md#appendix-c-proposed-configuration-files).

| Family | Domains and examples | Reference inputs | Covered by | Layout kinds |
|---|---|---|---|---|
| Fixed length | batched sums of 1 or 2 elements (array libraries, network-flow linear programs), embedding bags of recommender models, stencils of PDE solvers, argmax over the vocabulary of a language model, normalization layers of language models, vertical columns of climate models, sequencing reads and quadrature points of finite elements | `dense2`, `conf5_4-8x8-05`, `mc2depi` (practically one length) | `fixed(L)` (`fixed_4`, `fixed_64`); in the fixed-length benchmark, `len` and `m`; mixed embedding bags: a histogram of lengths 1 to 100 (offsets benchmark) | 1, 5, 7 |
| Narrow | neighbor lists of molecular dynamics, particle-flow candidates per collision event | `pwtk`, `shipsec1`, `cant`, `consph`, `pdb1HYS` (CV 0.09 to 0.27); the full neighbor lists of molecular dynamics (CV 0.03) are of the class "fixed or nearly fixed length" in [Table 3](benchmarking.md#table-3) | `uniform(a,b)` in narrow bounds (`narrow`; in the extended set `narrow_1024`, `narrow_8192`) | 5, 7 |
| Moderate spread | atoms per molecule in ogbg-molhiv (mean 25.5, CV 0.47, max/mean 8.70) | `rma10`, `cop20k_A`, `mac_econ_fwd500` (CV 0.55 to 0.72) | `uniform(a,b)` with a moderate spread (`broad_8`, `broad_16`, `broad_32`, `broad`); a mix of the classes T and S (`short_mix`) | 3, 4, 5 |
| Heavy tail with hubs | vertex degrees in the protein interaction (PPI) graph of graph learning (mean 28.3, maximum 721), web and social graphs, rows of circuit matrices | `scircuit`, `web-Google`, `soc-LiveJournal1`, `webbase-1M` | exact-weight histograms (`short_tail`, `tail_8`, `tail_16`, `tail_64`, `extreme_tail`, `giants_8`) | 2, 3, 4, 9, 11 |
| Many empty segments | objects per collision event (no electron in 83 % of the events), graphs | `web-Google`, `soc-LiveJournal1` (scattered), `cop20k_A` (one run) | a histogram with a weight of length 0 and an ordering (`empty_pair`, `mostly_empty`) | 1, 3, 4, 9 |
| A few long or giant segments | tokens per expert of a mixture of experts, the giant connected component of a graph | `rail4284` | `dominant_share` (`giant`) for one dominant segment such as the giant component; `mix_128`, `broad_512`, `broad_8192` and the extended `fixed_4096`, `narrow_1024`, `narrow_8192` for inputs of long segments such as `rail4284`; the moderate imbalance of a mixture of experts (about 17 % of the elements in the top segments) is not in the core benchmark: an extended `dominant_share` value can approximate a single overloaded expert, while several overloaded experts need an explicit histogram or an extension of the generator | 8 |
| Small inputs, one call of up to a few thousand elements | pooling of the molecules of a graph neural network, one sampled batch of it | none; the matrices of tier I in [Table B1](benchmarking.md#table-b1) | the points of tier I (`short_mix`, `broad_8` and `broad_16` at N = 2<sup>10</sup>, `short_tail` at 2<sup>12</sup>) | 1 to 5, 9, 10 |

[Table E1](#table-e1) uses the short names fixed length, narrow, moderate spread, heavy tail, many empty, few giant and
small inputs for these families.

Each family stresses a different part of the cost of a call: short and empty segments the work per segment, heavy tails
and giant segments the balance of the work, long fixed segments the reading of the data, small inputs the fixed cost of
the call. The collections and the survey show which families occur, but not how often, so every family is considered on
its own, without weights by frequency. The average length follows the input size only loosely (see [Appendix
A](benchmarking.md#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs)), so the two are swept
separately.

## E.3 Uses of segments of one length

A length is important when a documented use has it: an application, a library or a benchmark that reduces segments of
that length, with a source for `L` and for the number of segments or the input size. Where the source gives no number of
segments, it is chosen at the scale of the application. Documented application lengths provide the primary workload
anchors. Systematic length and segment-count sweeps complement these anchors as described in [Section
5.3.6](benchmarking.md#536-fixed-length-segments-parameters-and-core-benchmark-selection).

The documented lengths span 1 to 4,194,304. [Table E3](#table-e3) groups them into classes of length; each class
suggests a mapping of the segments to work-items, sub-groups or work-groups. About the classes:

- **Bounds.** The bounds of the classes are approximate: they depend on the sizes of the sub-groups and the work-groups
  of the device and on the number of elements a work-item reads, and an implementation may switch elsewhere.
- **Purpose.** The classes only make sure that every mapping has documented uses.
- **Not rules.** The classes and the suggested mappings explain possible algorithmic approaches; they do not restrict
  the choice of workloads and are not dispatch thresholds.
- **Not the length classes of the map.** Their bounds differ from those of the length classes T, S, W and D ([Section
  4.4](benchmarking.md#44-length-classes-and-size-tiers)), which with the size tiers give the cells of the map of
  Sections [5.3.5](benchmarking.md#535-offset-based-segments) and
  [5.3.6](benchmarking.md#536-fixed-length-segments-parameters-and-core-benchmark-selection).

<a id="table-e3"></a>**Table E3. Documented uses of fixed-length segments by length range.** Where sources omit segment
counts, the proposed counts reflect the scale of the application.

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
  512 elements ([S18][s18]); the hidden sizes of models with an RMSNorm or a LayerNorm are 768 (GPT-2 and BERT-base,
  LayerNorm), 1,600 (GPT-2 XL), 3,584 (Qwen2.5-7B, Gemma-2-9B), 4,096 (Llama-2-7B, Llama-3-8B, Mistral-7B), 4,608
  (Gemma-2-27B), 5,120 (Llama-2-13B), 7,168 (DeepSeek-V3) and 8,192 (Llama-2-70B, Llama-3-70B) ([S28][s28]). A call is
  taken to process 2,048 tokens, a representative benchmark size motivated by the smallest of the defaults of
  `max_num_batched_tokens` that vLLM sets on GPUs (2,048, 8,192 and 16,384, by the use, the memory and the kind of the
  device) ([S20][s20]); it is not a confirmed size of every RMSNorm call.
- **Vertical columns of climate models.** The atmosphere of E3SM integrates the precipitable water of every column by a
  sum over its levels (the 72 levels of one configuration of E3SM), on the 21,600 columns of the `ne30np4.pg2` grid
  ([S12][s12]); the IFS and ERA5 have 137 model levels and vertical integrals among their parameters, on the 1,440
  longitudes and 721 latitudes (from -90 deg to +90 deg) of the 0.25 deg grid of ERA5 ([S13][s13]).
- **Sequencing reads.** FastQC computes the mean quality of every read over its bases ([S14][s14]), and the sequencer
  gives reads of 50, 100, 150 and 300 bases ([S15][s15]); 65,536 reads per call is a proposed batch size.
- **Quadrature points of finite elements.** MFEM computes the error of every element by a sum over its quadrature points
  ([S45][s45]); the bake-off problems of CEED use `q = p + 2` points per direction, i.e. 64, 512 and 1,000 points per
  hexahedron for the orders 2, 6 and 8, and their benchmark script runs up to 2<sup>18</sup>, 2<sup>13</sup> and
  2<sup>12</sup> elements on one process at these orders ([S16][s16], [S17][s17]).

**Real data.** A layout of one length is set by `m` and `L` alone, so a layout with the `m` and `L` of a documented use
reproduces it exactly, not as a fit, and a separate real-layout file is not needed for this purpose; an effect of the
values themselves on the performance is not excluded in general. Of the 15 real inputs of [Appendix
A](benchmarking.md#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs), only `conf5_4-8x8-05` has rows
of one length; the other lattice-QCD matrices of its group, e.g. `conf5_0-4x4-10` and `conf6_0-4x4-30` with 3,072 rows
and `conf6_0-8x8-30` with 49,152 rows, also have 39 entries in every row ([S4][s4]); `mc2depi` (CV 0.02) and the others
do not, and the 16th, `dense2`, is generated.

## E.4 Concentration and placement of long segments in further data

[Table E4](#table-e4) gives the concentration of the elements and the placement of the long segments in real data beyond
the 16 inputs of [Appendix A](benchmarking.md#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs). The
values are computed from the public files, except those of Circuit5M, which are derived from its published histogram of
row lengths. They back the tail presets and `dominant_share` ([Section
5.3.3](benchmarking.md#533-numerical-calibration)) with real maxima and concentrations, the empty shares of [Section
4.6](benchmarking.md#46-empty-segments-and-ordering), and the orderings: the long segments of real data are often not
placed at random, but gathered at one end of the index.

<a id="table-e4"></a>**Table E4. Concentration and placement of long segments in additional datasets.**

| Data and segments | Segments | Mean | Max / mean | Elements in the longest 1 % | Empty | Placement of the longest segments | Source |
|---|---|---|---|---|---|---|---|
| ASIC_680k (circuit matrix), rows | 682,862 | 5.67 | 69,712 | 24.3 % | 0 | - | ([S42][s42]) |
| Circuit5M (circuit matrix), rows | 5,558,326 | 10.7 | about 1.2 x 10<sup>5</sup> | 20 rows (6 of at least 10<sup>6</sup> elements, the longest of 1,290,501, and 14 of at least 10<sup>5</sup>) hold at least 12.9 % | 0.0 % | - | ([S43][s43]) |
| lp_osa_60 (linear program), rows | 10,280 | 137 | 1,266 | 82.8 % | 0 | about 80 % of the top 1 % of the rows lie in the last tenth of the rows | ([S42][s42]) |
| com-Youtube (social graph), degrees | 1,134,890 | 5.27 | 5,461 | 36.5 % | 0 | about 80 % of the top 0.1 % of the vertices lie in the first tenth of the ids | ([S52][s52]) |
| web-Google (web graph), in-degrees | 875,713 | 5.83 | 1,085 | 28.6 % | 18.4 % | - | ([S41][s41]) |
| ogbn-arxiv (citation graph), in-degrees | 169,343 | 6.89 | 1,910 | 39.9 % | 36.6 % | - | ([S53][s53]) |

**A mixture of fixed lengths.** The embedding bags of the MLPerf recommendation benchmark ([Table E1](#table-e1)) mix
fixed lengths: its 26 features have the constant lengths 1 (11 features), 2 (2 features), 3 (3 features), 5, 6 (2
features), 7, 8, 9, 10, 12, 27 and 100, in all 214 lookups per sample, 46.7 % of them in the feature of length 100. A
global batch of 65,536 samples gives 1,703,936 segments and 14,024,704 elements, and the segments of a feature form one
run. As an extended layout of the offsets benchmark this is the exact-weight histogram
`1:11,2:2,3:3,5:1,6:2,7:1,8:1,9:1,10:1,12:1,27:1,100:1` with the segments grouped by length, an ordering beyond shuffle
and cluster_zero ([Section 5.3.8](benchmarking.md#538-extended-and-real-data-coverage)). ([S39][s39], [S10][s10])

## E.5 Catalog of the reference distributions

[Table E5](#table-e5) lists the 39 reference distributions and application-derived layouts that this document describes
with statistics, with their classes: the 16 inputs of [Appendix
A](benchmarking.md#appendix-a-statistics-and-full-distributions-of-16-well-known-inputs), the further data of [Table
E4](#table-e4), the uses of [Table E1](#table-e1) and the call sites of [Section
4.8](benchmarking.md#48-additional-evidence-from-library-call-sites-2902). The edges of the classes of [Table
3](benchmarking.md#table-3) were set at gaps in their statistics.

- **Observed or modelled.** Thirty-seven of them are observed data; `dense2` is generated, and the half neighbor lists
  of LAMMPS are a model that stores each pair at the atom with the lower id.
- **Source of the statistics.** The statistics are computed from the public data, except for Circuit5M, the XGBoost and
  CatBoost groups and the two GraphBLAST graphs, whose values are published or derived from published values.
- **Longest segment.** The longest segment is given as its share of the elements.
- **Missing values.** The tests of a dominant segment and of mostly empty segments come first wherever their inputs are
  available; for a distribution without a published CV the tests on CV are omitted, and the thresholds of max/mean are
  applied in the same order.
- **Typical member of a class.** The typical member of a class ([Table E6](#table-e6)) is its medoid, an actual member
  of the class, unlike an average: the member with the smallest sum of Euclidean distances to the other members of its
  class, between the vectors `(log10(mean), log10(max/mean), 3 * e, 0.5 * log10(max(s, 1e-6)))`, where `e` is the share
  of empty segments, taken as 0 where it is not published, and `s` is the share of the elements in the longest segment.
  The weights 3 and 0.5 are a choice that brings the four features to comparable ranges. In a class of two members both
  are medoids, because each has the same distance to the other; for the dominant segment the connected components of
  web-Google are named. Two of the other choices are close and depend on how the statistics are scaled: in the narrow
  class `cant` is almost as central as `shipsec1`, and in the heavy-tail class `scircuit` takes the place of the PPI
  (protein-protein interaction) graph under other scalings. The classes, their ranges and the presets do not depend on
  which member is named typical.

[Figure E1](#figure-e1) shows the typical member of every class ([Table E6](#table-e6)), and `web-Google` as an input
with some empty segments.

<a id="figure-e1"></a>![Typical distributions of the classes](figures/significant_distributions.svg)

*Figure E1. Shares of the segments (bars) and of the elements (line) by length range ([Section
4.4](benchmarking.md#44-length-classes-and-size-tiers); dashed lines separate the length classes T, S, W and D) for the
typical member of every class ([Table E6](#table-e6)), and for `web-Google` as an input with some empty segments, at 0.1
percentage-point precision. Bars and lines may not sum to exactly 100 % due to rounding; shares of several ranges
together, as quoted in the text, are computed from the counts before rounding. The ranges do not resolve variation
within a range. [Open the figure](figures/significant_distributions.svg?raw=true) to see the value under the mouse
pointer.*

The examples show five patterns, which can overlap:

- **Concentrated lengths.** In `conf5_4-8x8-05` and `shipsec1` all segments and elements are in the range 5-128; the
  ranges do not tell a fixed length from a narrow distribution inside one range.
- **Very short or empty segments.** All segments of the CMS fat jets are in the range 0-4, and 92.2 % of them are empty
  ([Table 3](benchmarking.md#table-3)); the range does not tell empty segments from segments of 1 to 4 elements.
- **A shift toward longer segments.** In `web-Google` the range 0-4 holds 56.7 % of the segments but only 14.3 % of the
  elements, and the range 5-128 holds 85.4 % of the elements.
- **A long tail over several ranges.** In the degrees of com-Youtube the segments longer than 128 are 0.4 % of the
  segments and hold 26.5 % of the elements.
- **A dominant segment.** In the connected components of web-Google one component holds 97.7 % of the elements; this
  layout is not the row lengths of `web-Google` above.

<a id="table-e5"></a>**Table E5. Reference distributions by class.** Within each class, distributions are sorted by
max/mean. The last column gives the layout kind ([Table 7](benchmarking.md#table-7)); a dash marks a distribution whose
lengths are not available.

| Distribution | Segments | Mean | CV | Max / mean | Empty | Longest segment | Class | Source | Kind |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| `conf5_4-8x8-05` | 49,152 | 39.0 | 0.00 | 1.00 | 0.0 % | < 0.01 % | Fixed or nearly fixed length | ([S4][s4], [Table A1](benchmarking.md#table-a1)) | 5 |
| `dense2` | 2,000 | 2,000 | 0.00 | 1.00 | 0.0 % | 0.05 % | Fixed or nearly fixed length | ([S4][s4], [Table A1](benchmarking.md#table-a1)) | 7 |
| `mc2depi` | 525,825 | 3.99 | 0.02 | 1.00 | 0.0 % | < 0.01 % | Fixed or nearly fixed length | ([S4][s4], [Table A1](benchmarking.md#table-a1)) | 1 |
| LAMMPS rhodopsin, full neighbor lists | 32,000 | 752 | 0.03 | 1.10 | 0.0 % | < 0.01 % | Fixed or nearly fixed length | ([S8][s8]) | 7 |
| `consph` | 83,334 | 72.1 | 0.26 | 1.12 | 0.0 % | < 0.01 % | Narrow | ([S4][s4], [Table A1](benchmarking.md#table-a1)) | 5 |
| `cant` | 62,451 | 64.2 | 0.22 | 1.22 | 0.0 % | < 0.01 % | Narrow | ([S4][s4], [Table A1](benchmarking.md#table-a1)) | 5 |
| `pdb1HYS` | 36,417 | 119 | 0.27 | 1.71 | 0.0 % | < 0.01 % | Narrow | ([S4][s4], [Table A1](benchmarking.md#table-a1)) | 5 |
| `shipsec1` | 140,874 | 55.5 | 0.20 | 1.84 | 0.0 % | < 0.01 % | Narrow | ([S4][s4], [Table A1](benchmarking.md#table-a1)) | 5 |
| CMS, particle-flow candidates per event | 395,138 | 1,606 | 0.18 | 2.12 | 0.0 % | < 0.01 % | Narrow | ([S9][s9]) | - |
| `pwtk` | 217,918 | 53.4 | 0.09 | 3.37 | 0.0 % | < 0.01 % | Narrow | ([S4][s4], [Table A1](benchmarking.md#table-a1)) | 5 |
| GraphBLAST, road_usa | about 24,000,000 | 2.40 | not published | 3.75 | not published | < 0.01 % | Narrow | ([S1][s1], [S24][s24], [S26][s26]) | 1 |
| LAMMPS rhodopsin, half neighbor lists (a model) | 32,000 | 376 | 0.52 | 2.10 | 0.1 % | < 0.01 % | Moderate spread | ([S8][s8]) | 6 |
| `rma10` | 46,835 | 50.7 | 0.55 | 2.86 | 0.0 % | < 0.01 % | Moderate spread | ([S4][s4], [Table A1](benchmarking.md#table-a1)) | 5 |
| `cop20k_A` | 121,192 | 21.7 | 0.64 | 3.74 | 17.6 % | < 0.01 % | Moderate spread | ([S4][s4], [Table A1](benchmarking.md#table-a1)) | 4 |
| CMS, jets per event | 14,113 | 3.82 | 0.55 | 4.18 | 0.2 % | 0.03 % | Moderate spread | ([S7][s7]) | 3 |
| CMS, muons per event | 14,113 | 1.27 | 0.45 | 6.28 | 0.7 % | 0.04 % | Moderate spread | ([S7][s7]) | 1 |
| XGBoost ranking groups (MSLR-WEB10k) | 6,000 | 121 | not published | 6.71 | 0.0 % | 0.11 % | Moderate spread | ([S1][s1], [S21][s21], [S27][s27]) | - |
| `mac_econ_fwd500` | 206,500 | 6.17 | 0.72 | 7.14 | 0.0 % | < 0.01 % | Moderate spread | ([S4][s4], [Table A1](benchmarking.md#table-a1)) | 3 |
| ogbg-molhiv, atoms per molecule | 41,127 | 25.5 | 0.47 | 8.70 | 0.0 % | 0.02 % | Moderate spread | ([S49][s49]) | 5 |
| DLRM-DCNv2, embedding bags of 26 features | 1,703,936 | 8.23 | 2.33 | 12.1 | 0.0 % | < 0.01 % | Moderate spread | ([S39][s39], [S10][s10]) | 3 |
| `rail4284` | 4,284 | 2,634 | 1.60 | 21.3 | 0.0 % | 0.50 % | Heavy tail | ([S4][s4], [Table A1](benchmarking.md#table-a1)) | 8 |
| PPI graph, degrees | 56,944 | 28.3 | 1.39 | 25.5 | 0.0 % | 0.04 % | Heavy tail | ([S40][s40]) | 4 |
| `scircuit` | 170,998 | 5.61 | 0.78 | 62.9 | 0.0 % | 0.04 % | Heavy tail | ([S4][s4], [Table A1](benchmarking.md#table-a1)) | 3 |
| `web-Google` | 916,428 | 5.57 | 1.18 | 81.9 | 19.3 % | < 0.01 % | Heavy tail | ([S5][s5], [Table A1](benchmarking.md#table-a1)) | 3 |
| GraphBLAST, soc-orkut | about 3,000,000 | 70.0 | not published | 393 | not published | 0.01 % | Heavy tail | ([S1][s1], [S24][s24], [S25][s25]) | - |
| web-Google, in-degrees | 875,713 | 5.83 | 6.73 | 1,085 | 18.4 % | 0.12 % | Extreme tail | ([S41][s41]) | 9 |
| lp_osa_60 | 10,280 | 137 | 21.4 | 1,266 | 0.0 % | 12.31 % | Extreme tail | ([S42][s42]) | 11 |
| `soc-LiveJournal1` | 4,847,571 | 14.2 | 2.54 | 1,426 | 11.1 % | 0.03 % | Extreme tail | ([S5][s5], [Table A1](benchmarking.md#table-a1)) | 4 |
| `webbase-1M` | 1,000,005 | 3.11 | 8.16 | 1,513 | 0.0 % | 0.15 % | Extreme tail | ([S4][s4], [Table A1](benchmarking.md#table-a1)) | 2 |
| ogbn-arxiv, in-degrees | 169,343 | 6.89 | 9.82 | 1,910 | 36.6 % | 1.13 % | Extreme tail | ([S53][s53]) | 9 |
| com-Youtube, degrees | 1,134,890 | 5.27 | 9.64 | 5,461 | 0.0 % | 0.48 % | Extreme tail | ([S52][s52]) | 9 |
| ASIC_680k | 682,862 | 5.67 | 116 | 69,712 | 0.0 % | 10.21 % | Extreme tail | ([S42][s42]) | 11 |
| Circuit5M | 5,558,326 | 10.7 | 127 | 120,506 | 0.0 % | 2.17 % | Extreme tail | ([S43][s43]) | 12 |
| CMS, electrons per event | 14,113 | 0.21 | 2.43 | 24.1 | 83.0 % | 0.17 % | Mostly empty | ([S7][s7]) | 1 |
| CMS, photons per event | 14,113 | 0.25 | 2.36 | 28.5 | 81.2 % | 0.20 % | Mostly empty | ([S7][s7]) | 1 |
| CMS, fat jets per event | 14,113 | 0.12 | 3.67 | 32.4 | 92.2 % | 0.23 % | Mostly empty | ([S7][s7]) | 1 |
| CMS, FSR photons per event | 14,113 | 0.03 | 5.47 | 60.1 | 96.7 % | 0.43 % | Mostly empty | ([S7][s7]) | 1 |
| CatBoost groups (Adult, native-country) | 42 | 775 | not published | 37.6 | 0.0 % | 89.59 % | Dominant segment | ([S1][s1], [S22][s22], [S23][s23]) | - |
| web-Google, connected components | 2,746 | 319 | 51.2 | 2,684 | 0.0 % | 97.73 % | Dominant segment | ([S41][s41]) | 8 |

<a id="table-e6"></a>**Table E6. Typical members of the classes.** One row per class of [Table
3](benchmarking.md#table-3): the number of the distributions of [Table E5](#table-e5) in it, its typical member, and the
range of the statistic that defines the class over them, with the members that have its smallest and its largest value.

| Class | Distributions | Typical member | Range over the distributions |
|---|---:|---|---|
| Fixed or nearly fixed length | 4 | `conf5_4-8x8-05` (mean 39) | mean 4 (`mc2depi`) to 2000 (`dense2`) |
| Narrow | 7 | `shipsec1` (CV 0.20) | CV 0.09 (`pwtk`) to 0.27 (`pdb1HYS`) |
| Moderate spread | 9 | atoms per molecule of ogbg-molhiv (CV 0.47, max/mean 8.7) | max/mean 2.1 (half neighbor lists of molecular dynamics) to 12.1 (embedding bags of DLRM-DCNv2, a deep learning recommendation model) |
| Heavy tail | 5 | degrees of the PPI graph (CV 1.39, max/mean 25.5) | max/mean 21 (`rail4284`) to about 390 (soc-orkut) |
| Extreme tail | 8 | degrees of com-Youtube (max/mean 5461) | max/mean 1085 (in-degrees of web-Google) to about 120,000 (Circuit5M) |
| Mostly empty | 4 | CMS (the Compact Muon Solenoid experiment) fat jets per event (92.2 % empty) | 81.2 % (photons) to 96.7 % (FSR, final-state radiation, photons) |
| Dominant segment | 2 | connected components of web-Google (97.7 %) | 89.6 % (CatBoost groups) to 97.7 % |

## References

This file lists and numbers the sources that it cites on its own, so a source may have another number in another file of
this RFC. The notes on the provenance of the sources are in [benchmarking.md](benchmarking.md#references).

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
- **S6.** [Bell and Garland, Efficient Sparse Matrix-Vector Multiplication on CUDA, NVIDIA Technical Report NVR-2008-004
  (the matrix set; 3-, 5-, 7-, 9- and 27-point stencils)](https://www.nvidia.com/docs/IO/66889/nvr-2008-004.pdf)
- **S7.** [CMS Open Data NanoAOD (SingleMuon Run2016H): objects per event](https://opendata.cern.ch/record/30563)
- <a id="s8"></a>**S8.** LAMMPS rhodopsin benchmark: [the
  log](https://raw.githubusercontent.com/lammps/lammps/298d74992c38296279a7d13cf96c0a706dd4eca6/bench/log.15Jul25.rhodo.fixed.g++.1);
  [the data](https://github.com/lammps/lammps/blob/298d74992c38296279a7d13cf96c0a706dd4eca6/bench/data.rhodo).
- **S9.** [CMS Open Data PFNano (SingleMuon Run2016G): particle-flow candidates per
  event](https://opendata.cern.ch/record/31313)
- **S10.** [MLCommons DLRM-DCNv2 multi-hot feature
  sizes](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/retired_benchmarks/recommendation_v2/torchrec_dlrm/multi_hot.py)
- <a id="s11"></a>**S11.** NVIDIA cuOpt: [the linear programs of its
  benchmarks](https://github.com/NVIDIA/cuopt/blob/4fdae250cb6727434da3855816f5be15cbb112ce/benchmarks/linear_programming/utils/get_datasets.py);
  [the column-by-column scaling of the constraint matrix in
  PDLP](https://github.com/NVIDIA/cuopt/blob/4fdae250cb6727434da3855816f5be15cbb112ce/cpp/src/pdlp/initial_scaling_strategy/initial_scaling.cu#L236-L257).
- <a id="s12"></a>**S12.** E3SM: [the vertically integrated precipitable water `TMQ` of the atmosphere
  model](https://github.com/E3SM-Project/E3SM/blob/f4552203b85f148b0c1c9c5831c5d9b45b7622e2/components/eam/src/physics/cam/cam_diagnostics.F90#L1333-L1339);
  [the levels of the `ne30np4` configurations (among them
  72)](https://github.com/E3SM-Project/E3SM/blob/f4552203b85f148b0c1c9c5831c5d9b45b7622e2/components/eam/bld/namelist_files/namelist_defaults_eam.xml);
  [the 21,600 columns of
  `ne30np4.pg2`](https://github.com/E3SM-Project/E3SM/blob/f4552203b85f148b0c1c9c5831c5d9b45b7622e2/components/eam/bld/config_files/horiz_grid.xml#L53).
- <a id="s13"></a>**S13.** ECMWF: [L137 model level
  definitions](https://confluence.ecmwf.int/display/UDOC/L137+model+level+definitions); [ERA5 data documentation
  (vertical integrals)](https://confluence.ecmwf.int/display/CKB/ERA5%3A+data+documentation); [ERA5: What is the spatial
  reference (1,440 points of longitude at 0.25
  deg)](https://confluence.ecmwf.int/display/CKB/ERA5%3A+What+is+the+spatial+reference).
- **S14.** [FastQC per-read mean quality
  implementation](https://github.com/s-andrews/FastQC/blob/fb935dbae29b6d262471b3c80cf81340f3ed3fd3/uk/ac/babraham/FastQC/Modules/PerSequenceQualityScores.java#L93-L104)
- **S15.** [Illumina NovaSeq X supported read
  lengths](https://www.illumina.com/systems/sequencing-platforms/novaseq-x-plus/specifications.html)
- **S16.** [CEED bake-off quadrature configurations](https://ceed.exascaleproject.org/bps/)
- **S17.** [libCEED benchmark
  sizes](https://github.com/CEED/libCEED/blob/d5737f0cb68aa0e8b2fe81fe7fe95b13769abf4d/benchmarks/petsc-bps.sh#L21-L28)
- <a id="s18"></a>**S18.** LLM normalization: [`LlamaRMSNorm`, `hidden_states.pow(2).mean(-1,
  keepdim=True)`](https://github.com/huggingface/transformers/blob/bdc94eee07d5198917c6f1a6fbe7d9dfa49c272b/src/transformers/models/llama/modeling_llama.py);
  [DeepSeek-V3 `q_a_layernorm` and `kv_a_layernorm` over `q_lora_rank` (1536) and `kv_lora_rank`
  (512)](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/modeling_deepseek.py).
- <a id="s19"></a>**S19.** Model vocabulary sizes: [BERT,
  30522](https://huggingface.co/google-bert/bert-base-uncased/raw/86b5e0934494bd15c9632b12f734a8a67f723594/config.json);
  [Llama-2,
  32000](https://huggingface.co/NousResearch/Llama-2-7b-hf/raw/8efe6c9b93655b934e27bd9981e3ec13e55aee9d/config.json);
  [GPT-2, 50257](https://huggingface.co/openai-community/gpt2/raw/607a30d783dfa663caf39e06633721c8d4cfcd7e/config.json);
  [Llama-3,
  128256](https://huggingface.co/NousResearch/Meta-Llama-3-8B/raw/315b20096dc791d381d514deb5f8bd9c8d6d3061/config.json);
  [Qwen2.5, 151936](https://huggingface.co/Qwen/Qwen2.5-0.5B/raw/060db6499f32faf8b98477b0a26969ef7d8b9987/config.json);
  [Gemma-2, 256000](https://huggingface.co/unsloth/gemma-2-9b/raw/9145841c83add11c48155cd7bb87d8656703f997/config.json).
- <a id="s20"></a>**S20.** vLLM: [`DEFAULT_MAX_NUM_BATCHED_TOKENS = 2048`, the default of
  `max_num_batched_tokens`](https://github.com/vllm-project/vllm/blob/5fc22b6b6bee85ad159fc6d760948651d77573f2/vllm/config/scheduler.py);
  [the defaults by usage and
  device](https://github.com/vllm-project/vllm/blob/05a3e0ef245f1fcea2514a23544726722d639a7b/vllm/engine/arg_utils.py#L3020-L3119).
- **S21.** [XGBoost ranking custom
  reduction](https://github.com/dmlc/xgboost/blob/d3fbc502938b0f466df73471860c1620b7cc3c08/src/objective/lambdarank_obj.cu#L212-L234)
- **S22.** [CatBoost segmented reduction path and
  threshold](https://github.com/catboost/catboost/blob/bacae19eb57f2d07c92ff168c5c8f961d5d3053d/catboost/cuda/cuda_util/kernel/reduce.cu#L255-L375)
- **S23.** [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult)
- **S24.** [GraphBLAST benchmark
  script](https://github.com/gunrock/graphblast/blob/f56f9677276c574c6fe4f1cc104d51f13717e165/run_pr.sh#L13-L19)
- **S25.** [Network Repository soc-orkut](https://networkrepository.com/soc-orkut.php)
- **S26.** [Network Repository road_usa](https://networkrepository.com/road-road-usa.php)
- **S27.** [MSLR-WEB10k statistics cited
  by #2902](https://datasets-server.huggingface.co/statistics?dataset=philipphager/MSLR-WEB10k&config=default&split=train)
- <a id="s28"></a>**S28.** Model hidden sizes: [GPT-2,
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
- **S29.** R. F. Boisvert, R. Pozo, K. Remington, R. F. Barrett and J. J. Dongarra. [Matrix Market: A Web Resource for
  Test Matrix Collections](https://math.nist.gov/MatrixMarket). In: Quality of Numerical Software, Chapman & Hall, 1997.
- **S30.** Y. Saad. [Iterative Methods for Sparse Linear Systems](https://doi.org/10.1137/1.9780898718003). 2nd ed.,
  SIAM, 2003, Chapter 3 (storage schemes of sparse matrices).
- **S31.** T. A. Davis. [Direct Methods for Sparse Linear Systems](https://doi.org/10.1137/1.9780898718881). SIAM, 2006
  (structural rank and structurally singular matrices).
- **S32.** A. Clauset, C. R. Shalizi and M. E. J. Newman. [Power-Law Distributions in Empirical
  Data](https://doi.org/10.1137/070710111). SIAM Review 51(4), 2009 (power laws, Zipf and Pareto distributions, heavy
  tails, the maximum likelihood fit with a lower bound).
- <a id="s33"></a>**S33.** R. Diestel. *Graph Theory.* 5th ed., Springer, 2017, Chapter 1 (the degree of a vertex; a
  vertex of degree 0 is isolated). <https://doi.org/10.1007/978-3-662-53622-3>. Also: *Degree (graph theory).*
  Wikipedia. <https://en.wikipedia.org/wiki/Degree_(graph_theory)>
- **S34.** W. L. Hamilton, R. Ying and J. Leskovec. [Inductive Representation Learning on Large
  Graphs](https://arxiv.org/abs/1706.02216). Advances in Neural Information Processing Systems 30, 2017 (GraphSAGE).
- **S35.** T. Gale, D. Narayanan, C. Young and M. Zaharia. [MegaBlocks: Efficient Sparse Training with
  Mixture-of-Experts](https://arxiv.org/abs/2211.15841). arXiv:2211.15841, 2022.
- **S36.** DeepSeek-AI et al. [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437). arXiv:2412.19437, 2024.
- **S37.** [Sparse matrix: Compressed sparse
  row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_%28CSR,_CRS_or_Yale_format%29). Wikipedia.
- **S38.** [Finite element method](https://en.wikipedia.org/wiki/Finite_element_method). Wikipedia.
- **S39.** MLCommons. [DLRM-DCNv2 benchmark (retired),
  README](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/retired_benchmarks/recommendation_v2/torchrec_dlrm/README.MD).
- **S40.** GraphSAGE project. [Protein-protein interaction graph (ppi.zip)](http://snap.stanford.edu/graphsage/ppi.zip).
- **S41.** SNAP. [web-Google: Google web graph](https://snap.stanford.edu/data/web-Google.html).
- **S42.** [SuiteSparse Matrix Collection, University of Florida mirror: matrices ASIC_680k and
  lp_osa_60](https://www.cise.ufl.edu/research/sparse/MM/) (`MM/<group>/<name>.tar.gz`).
- **S43.** D. Merrill. [merge-spmv
  README](https://github.com/dumerrill/merge-spmv/blob/18895571ce9af960ee207dae541b0ffc701ea4bb/README.md) (statistics
  of Circuit5M).
- **S44.** Open Graph Benchmark. [Molecule example
  main_pyg.py](https://github.com/snap-stanford/ogb/blob/61e9784ca76edeaa6e259ba0f836099608ff0586/examples/graphproppred/mol/main_pyg.py#L76).
- **S45.** MFEM. [The errors per element of a grid
  function](https://github.com/mfem/mfem/blob/1d76b9947f2bf1aa95025573d9c2b9a3eb0de157/fem/gridfunc.cpp)
  (`ComputeElementLpErrors`).
- **S46.** J. Zhang, X. Shi, J. Xie, H. Ma, I. King and D.-Y. Yeung. [GaAN: Gated Attention Networks for Learning on
  Large and Spatiotemporal Graphs](https://arxiv.org/abs/1803.07294). arXiv:1803.07294, 2018.
- **S47.** N. Muennighoff et al. [OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060).
  arXiv:2409.02060, 2024.
- **S48.** I. Osborne and M. Goyal. [Advancing Awkward Arrays for High-Performance CPU and GPU
  Processing](https://arxiv.org/abs/2607.28145). arXiv:2607.28145, 2026.
- **S49.** Open Graph Benchmark. [Graph property prediction](https://ogb.stanford.edu/docs/graphprop/) (ogbg-molhiv).
- **S50.** PyTorch Geometric.
  [examples/reddit.py](https://github.com/pyg-team/pytorch_geometric/blob/d1f2f8642387b6e0563d6aee227c39130746c738/examples/reddit.py#L21-L26).
- **S51.** PyTorch Geometric.
  [examples/ogbn_train.py](https://github.com/pyg-team/pytorch_geometric/blob/d1f2f8642387b6e0563d6aee227c39130746c738/examples/ogbn_train.py#L47-L53).
- **S52.** SNAP. [com-Youtube: Youtube social network and ground-truth
  communities](https://snap.stanford.edu/data/com-Youtube.html).
- **S53.** Open Graph Benchmark. [Node property prediction](https://ogb.stanford.edu/docs/nodeprop/) (ogbn-arxiv).

[s1]: https://github.com/uxlfoundation/oneDPL/blob/11039f5f1809dff27e4d8cde5dddd5a8eabd3bf9/rfcs/proposed/segmented_reduce/usage_pattern_study.md
[s2]: https://github.com/cupy/cupy/issues/8092
[s3]: https://github.com/NVIDIA/cccl/issues/921
[s4]: #s4
[s5]: https://snap.stanford.edu/data
[s6]: https://www.nvidia.com/docs/IO/66889/nvr-2008-004.pdf
[s7]: https://opendata.cern.ch/record/30563
[s8]: #s8
[s9]: https://opendata.cern.ch/record/31313
[s10]: https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/retired_benchmarks/recommendation_v2/torchrec_dlrm/multi_hot.py
[s11]: #s11
[s12]: #s12
[s13]: #s13
[s14]: https://github.com/s-andrews/FastQC/blob/fb935dbae29b6d262471b3c80cf81340f3ed3fd3/uk/ac/babraham/FastQC/Modules/PerSequenceQualityScores.java#L93-L104
[s15]: https://www.illumina.com/systems/sequencing-platforms/novaseq-x-plus/specifications.html
[s16]: https://ceed.exascaleproject.org/bps/
[s17]: https://github.com/CEED/libCEED/blob/d5737f0cb68aa0e8b2fe81fe7fe95b13769abf4d/benchmarks/petsc-bps.sh#L21-L28
[s18]: #s18
[s19]: #s19
[s20]: #s20
[s21]: https://github.com/dmlc/xgboost/blob/d3fbc502938b0f466df73471860c1620b7cc3c08/src/objective/lambdarank_obj.cu#L212-L234
[s22]: https://github.com/catboost/catboost/blob/bacae19eb57f2d07c92ff168c5c8f961d5d3053d/catboost/cuda/cuda_util/kernel/reduce.cu#L255-L375
[s23]: https://archive.ics.uci.edu/dataset/2/adult
[s24]: https://github.com/gunrock/graphblast/blob/f56f9677276c574c6fe4f1cc104d51f13717e165/run_pr.sh#L13-L19
[s25]: https://networkrepository.com/soc-orkut.php
[s26]: https://networkrepository.com/road-road-usa.php
[s27]: https://datasets-server.huggingface.co/statistics?dataset=philipphager/MSLR-WEB10k&config=default&split=train
[s28]: #s28
[s29]: https://math.nist.gov/MatrixMarket
[s30]: https://doi.org/10.1137/1.9780898718003
[s31]: https://doi.org/10.1137/1.9780898718881
[s32]: https://doi.org/10.1137/070710111
[s33]: #s33
[s34]: https://arxiv.org/abs/1706.02216
[s35]: https://arxiv.org/abs/2211.15841
[s36]: https://arxiv.org/abs/2412.19437
[s37]: https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_%28CSR,_CRS_or_Yale_format%29
[s38]: https://en.wikipedia.org/wiki/Finite_element_method
[s39]: https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/retired_benchmarks/recommendation_v2/torchrec_dlrm/README.MD
[s40]: http://snap.stanford.edu/graphsage/ppi.zip
[s41]: https://snap.stanford.edu/data/web-Google.html
[s42]: https://www.cise.ufl.edu/research/sparse/MM/
[s43]: https://github.com/dumerrill/merge-spmv/blob/18895571ce9af960ee207dae541b0ffc701ea4bb/README.md
[s44]: https://github.com/snap-stanford/ogb/blob/61e9784ca76edeaa6e259ba0f836099608ff0586/examples/graphproppred/mol/main_pyg.py#L76
[s45]: https://github.com/mfem/mfem/blob/1d76b9947f2bf1aa95025573d9c2b9a3eb0de157/fem/gridfunc.cpp
[s46]: https://arxiv.org/abs/1803.07294
[s47]: https://arxiv.org/abs/2409.02060
[s48]: https://arxiv.org/abs/2607.28145
[s49]: https://ogb.stanford.edu/docs/graphprop/
[s50]: https://github.com/pyg-team/pytorch_geometric/blob/d1f2f8642387b6e0563d6aee227c39130746c738/examples/reddit.py#L21-L26
[s51]: https://github.com/pyg-team/pytorch_geometric/blob/d1f2f8642387b6e0563d6aee227c39130746c738/examples/ogbn_train.py#L47-L53
[s52]: https://snap.stanford.edu/data/com-Youtube.html
[s53]: https://ogb.stanford.edu/docs/nodeprop/
