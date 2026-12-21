# Appendix F. Measurement methodology in detail

**An appendix of the RFC [Benchmarking segmented reduction](benchmarking.md)**

Table of contents:

- [F.1 Measurement protocol](#f1-measurement-protocol)
- [F.2 What the time of a call consists of](#f2-what-the-time-of-a-call-consists-of)
- [F.3 Normalization of the times across devices](#f3-normalization-of-the-times-across-devices)
- [F.4 Metrics and reporting](#f4-metrics-and-reporting)
- [F.5 How results are judged](#f5-how-results-are-judged)
- [F.6 Measurement of the fixed-length overloads](#f6-measurement-of-the-fixed-length-overloads)
- [F.7 Judging the fixed-length overloads](#f7-judging-the-fixed-length-overloads)
- [F.8 Validation of the thresholds](#f8-validation-of-the-thresholds)
- [References](#references)

This appendix details the measurement and judging methods behind Sections
[5.4](benchmarking.md#54-measurement-methodology) and [6](benchmarking.md#6-evaluation-and-adoption); where it and
Sections [5.4](benchmarking.md#54-measurement-methodology) and [6](benchmarking.md#6-evaluation-and-adoption) differ,
Sections [5.4](benchmarking.md#54-measurement-methodology) and [6](benchmarking.md#6-evaluation-and-adoption) apply. The
statistical procedure of [F.5](#f5-how-results-are-judged) and [F.7](#f7-judging-the-fixed-length-overloads) is an
optional candidate for future automation: it does not impose acceptance gates or mandatory A/A rounds on the initial
implementation, and its thresholds are provisional until they are validated ([F.8](#f8-validation-of-the-thresholds)).
Where [F.5](#f5-how-results-are-judged) and [F.7](#f7-judging-the-fixed-length-overloads) say that a run includes
something, that a mean must not exceed a bound or that a result fails the change, they describe this candidate
procedure, not a requirement of this RFC.

## F.1 Measurement protocol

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
  - **Target estimator.** The target estimator is that of [Section 5.4](benchmarking.md#54-measurement-methodology).
- **Cache state.** Cold by default.
  - **Cold state.** The benchmarks are built with `CACHE_FLUSHING_LEVEL=1`, the build default of the harness. This build
    goes through a buffer 40 times the size of the cache that the GPU reports (on the host, a buffer of 4 MiB per CPU
    core, at most 256 MiB) before every call, with the aim of flushing the last-level cache, as NVBench ([S3][s3]) and
    primbench ([S4][s4]) flush it by default.
  - **Which state is primary.** The existing workflow of the oneDPL benchmarks measures both states in its weekly run
    and the warm state by default in a run started by hand. Which state the primary measurements of these two benchmarks
    use is one of the decisions requested ([Section 6.5](benchmarking.md#65-proposed-decision)).
  - **What the flush guarantees.** The flush aims to make every call read its input from memory, whatever the size of
    that cache, but it does not guarantee a particular state of the cache or that every access misses, and it does not
    make devices directly comparable.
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
- **Included and excluded.** As defined in [Section 5.4](benchmarking.md#54-measurement-methodology), with the reasons
  in [F.2](#f2-what-the-time-of-a-call-consists-of); the reads back to the host are those of the small values that the
  algorithm needs there.
- **Why.**
  - **Single synchronous calls.** Other harnesses hide the fixed cost with batches of calls; single synchronous calls
    keep the fixed cost, which dominates small inputs.
  - **Cold state.** The harnesses of CUB and rocPRIM measure the cold state by default ([Table
    D4](benchmarking_existing_benchmarks.md#table-d4); NVBench also adds a batch of calls run back to back). The cold
    state reduces the dependence of the times on the sizes of the last-level caches of different devices. A warm input
    somewhat larger than the cache of one device but not of the other is read from memory on the first and from the
    cache on the second.
  - **Warm state.** Near the size of the cache the warm time depends on which part of the input stays there between the
    calls, so it changes with the order of the reads, not only with the work. The warm state shows repeated calls on the
    same data.

## F.2 What the time of a call consists of

The time of a call consists of a fixed part (the preparation on the host, the allocation of temporary memory, the kernel
launches, the reads back to the host and the wait for the completion), the reading of the data, from the last-level
cache or from memory, and the computations, which overlap with the reading. The benchmarks measure all of these. They
exclude the compilation of the kernels, which the warm-up calls pay, because it is paid once per application and depends
on the compiler and on the caching of the compiled kernels rather than on the algorithm. They also exclude the transfers
of the data between the host and the device, by keeping the input in the memory of the device, because they depend on
where the application keeps its data and any implementation would pay the same for them. The CUB counterpart takes its
temporary memory from the caller, as the interface of CUB lets an application do, and the benchmark allocates it once,
outside the timed call, so the times of CUB lack this part of the fixed cost.

## F.3 Normalization of the times across devices

This section is descriptive: cross-device normalization is outside the scope of the initial proposal ([Section
6.2](benchmarking.md#62-regression-policy)), and nothing in it is required of the initial implementation. oneDPL and CUB
run on different GPUs, so their raw times compare both the code and the GPU. Decisions use the raw times
([F.5](#f5-how-results-are-judged)); two numbers give a diagnostic estimate of the part of the time that is due to the
speed of the memory of a GPU:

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

- **`T_norm`.** The normalization estimates how the measured time would change if the reference cost of moving the data
  replaced the corresponding cost on the GPU on which oneDPL runs. The residual `T - R(B)` includes the extra work of
  the code of oneDPL (more kernels, waits, computations) as well as differences in the patterns of memory access, in the
  parallelism and in the efficiency of execution, so `T_norm` is a diagnostic only. It is compared with the time of the
  CUB counterpart on the paired device.
- **`E`.** The efficiency needs no paired device: 1 means that the call is as fast as moving its bytes once, 0.5 that it
  takes twice as long; it can exceed 1 when the input of the call stays in the cache.
- **Limits.** Both are approximate: the ideal call `R(B)` profits from the caches of its own GPU, and on a GPU reading
  and computing overlap, so a part of the work costs no extra time. Neither enters a rule.

The cold state of [F.1](#f1-measurement-protocol) aims to take one difference of the GPUs out of the raw times: the size
of the last-level cache. A pair of devices may differ in it several times over, so the warm times compare the caches
rather than the code ([F.1](#f1-measurement-protocol), Why). In the cold state every call is meant to read its input
from memory on both, so the comparison depends less on the sizes of their caches, provided that the flush leaves no
modified lines in the cache ([F.1](#f1-measurement-protocol)). The speed of the memory and the fixed cost of a call stay
in the raw times, and the normalization above estimates the first, as a diagnostic. This does not make the devices
directly comparable.

## F.4 Metrics and reporting

For every point and device the benchmark reports the median time, the number of timed calls (the sample count, without
the warm-up calls; the `trial` column of the existing CSV also counts four warm-up calls,
[F.1](#f1-measurement-protocol)), the number of segments, the width of the offsets, for the offsets benchmark the
version of the generator and the layout hash, for the fixed-length benchmark the canonical (L, M) identifier (Sections
[5.1](benchmarking.md#51-benchmark-architecture) and [5.5.1](benchmarking.md#551-reproducibility-and-integration)). The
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

## F.5 How results are judged

In this candidate procedure (see the beginning of this appendix), results are judged against the old version of oneDPL,
the merge base of the change (for the first version of the fixed-length overloads, the offsets overload; see
[F.7](#f7-judging-the-fixed-length-overloads)), on the same device: on the core benchmark points by the geometric means
per family and over the set, and on every point of the core benchmark by a bound on a single point. The items below
define the rounds and the estimate of a point, these bounds, the re-measurement, the handling of failures, the
comparison with CUB, the other points, where the rules apply, and the reasons for the bounds. A ratio here is the
latency ratio `R = T_new / T_old` of [Section 6](benchmarking.md#6-evaluation-and-adoption), and the geometric mean
below is `G_R`; with the speedup `S_i = 1 / R_i` of a point (Estimate below), the geometric mean of the speedups over
the same points is `1 / G_R`. Cache modes, devices and overloads are not combined.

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
  - **Estimate.** For the rounds j of a point `i`, `d_ij = ln(t_new_ij / t_old_ij)`. The estimate of the point is `R_i =
    exp(median_j(d_ij))` over its `r_i` rounds (at least 6, and 6 more after a re-measurement); for an even number of
    rounds the median is the mean of the two central values of `d_ij`. Its speedup is `S_i = 1 / R_i`.
  - **Significantly slower.** The point is significantly slower when at least `ceil(0.8 * r_i)` of its ratios (5 of 6
    rounds) exceed `1 + delta_i`, with `delta_i = max(3 %, 3 * sigma_i)`.
  - **The noise `sigma_i`.** `sigma_i` is the sample standard deviation of `ln(t_old / t_old')`, the logarithm of the
    ratio of the two runs of the old version (`t_old` and `t_old'`) of a round, over at least 10 rounds of an A/A run of
    the point by the same scheme, in which the old version is run against itself; for small `sigma_i` it equals the
    relative noise of a ratio.
  - **Which points have an A/A run.** Every A/B run includes the A/A run of the core benchmark points; the other points,
    which have none, take `delta_i = 3 %`, which only decides whether the report calls a point significantly slower.
  - **A noisy point.** When `sigma_i` of a core benchmark point exceeds 5 %, the A/A run of that point is repeated in
    new rounds (at least 10), at most twice, and `sigma_i` is taken from the last repetition alone; until the repetition
    ends the verdict of the device is not final.
  - **A point that is not judged.** If `sigma_i` is still above 5 % after two repetitions, or if its old version fails
    in the A/A run but not in the A/B rounds, so that `sigma_i` is undefined, the point is not judged on this device: it
    leaves the means and the CUB rule, stays subject to the 10 % rule, takes `delta_i = 3 %` for the report, and the
    report lists it as a candidate for a review of the core benchmark. If the old version fails in the A/B rounds too,
    the rule of Failures applies.
  - **Use of the test.** The significantly slower points are reported; the rules below decide, some of them through this
    test.
- **A family.** The geometric mean `G_R` of the estimates over the core benchmark points of each family must not exceed
  1.02 by more than its noise: with logarithms, `ln(G_R) <= ln(1.02) + 3 * sqrt(sum(pi/2 * sigma_i^2 / r_i)) / p` for
  its `p` points that are still in the means, `pi/2 * sigma_i^2 / r_i` being the asymptotic variance, for normal noise,
  of the median of the `r_i` logarithms of the ratios of point `i`; the errors of different points are taken as
  independent, an assumption that [F.8](#f8-validation-of-the-thresholds) has to check, because a drift of the device
  affects all points of a round alike. So a loss in one family is not hidden by gains in the others.
- **The set.** The geometric mean of the estimates over the core benchmark points of an overload must not exceed 1.00 by
  more than its noise, computed in the same way, with `p` the number of core benchmark points that are still in the
  means (all of them when none has left). The families count in proportion to their numbers of points, and the bound per
  family protects the families with few points. A family or the set with no point left in the means is not judged, and
  the report lists it. The report gives, for the set and for every family, the number of its core benchmark points that
  are still in the means.
- **Any single point (the 10 % rule).** No point of the core benchmark, at any of its sizes, may be more than 10 %
  slower than in the old version: a point breaks the rule when at least `ceil(0.8 * r_i)` of its ratios exceed 1.10,
  which puts its estimate above 1.10 too. The report lists the worst point, the 90th percentile of the estimates of
  these points (the higher neighboring value, no interpolation, as in [Table A1](benchmarking.md#table-a1)) and the
  number of significantly slower points.
- **Re-measurement.** All rules are first evaluated on the rounds measured. The points named by the failed rules, i.e.
  every point that breaks the 10 % rule, every core benchmark point of a family or of the set that fails, and every
  point whose CUB status changed, are measured once more in 6 new rounds, which are added to their earlier ones (`r_i =
  12` when the first measurement had 6 rounds); then all rules are evaluated again, and this verdict is final.
- **Failures.**
  - **Repeat.** A crash or a timeout of either version on any point is run once more, right after the failure, and the
    repeat takes the place of the failed run in its round. A failed verification is not repeated (a benchmark reports a
    failed verification by the message `FAILED` that it prints to the standard error before it aborts, so the driver of
    the A/B run tells it from a crash by that message, not by the exit status).
  - **The new version fails.** Failures are reported apart from the ratios. A failed verification of the new version
    fails the change, even if the old version fails on that point too. A crash or a timeout of the new version that
    recurs fails the change unless the old version fails there as well (Both versions fail). The report lists every
    failure, also one that did not recur.
  - **Timeout.** A timeout is a process that runs longer than 600 s (the option `-t` of the runner).
  - **Verification.** The verification of `reduce_by_segment_offsets` compares every sum with a reference summed in
    `long double` within a relative 10<sup>-3</sup>, which assumes that long sums are formed from partial sums combined
    in a tree, as parallel implementations do (the input values are not negative, so a sum has no cancellation, and an
    empty segment must give exactly the initial value), and fails on a NaN or an infinity.
  - **The old version fails.** If only the old version fails on a point (a crash or a timeout that recurs, or a failed
    verification), the change does not fail through that point: the whole point is excluded from every rule and leaves
    the means, the aggregates that contain it are marked incomplete ([Section
    6.1](benchmarking.md#61-reporting-and-performance-metrics)), and the report lists it.
  - **Both versions fail.** If both versions fail on a point and the new version does not fail its verification, the
    point is excluded in the same way; the report lists it as a shared failure, apart from the points that pass, for the
    reviewers to assess.
  - **No comparable point.** If no core benchmark point of an overload remains comparable, the performance verdict for
    that overload is inconclusive.
  - **Too few samples.** Every run of a version of a point must have at least 10 timed calls, without the warm-up calls.
    A run with fewer is repeated once with a larger time budget: the repeat takes the place of the run in its round, the
    original run is left out of every statistic, and the report records both attempts. If the repeat still has fewer
    than 10 timed calls, the point is reported as inconclusive ([Section
    5.4](benchmarking.md#54-measurement-methodology)). Such a repeat does not count towards the 6 rounds of a
    re-measurement. The report lists these points.
  - **The driver.** The driver of the A/B run starts every run itself, with the benchmark binary and its configuration
    of the point, or with the runner on a configuration of one point, in a data directory of its own for every run,
    because the runner erases the earlier files of the benchmark in its data directory; with the runner it passes `-e`,
    so that a failed or skipped run shows in the exit status, and `-t 600`.
- **CUB.** This comparison is descriptive only ([Section 6.2](benchmarking.md#62-regression-policy)); the rule below
  belongs to the candidate procedure.
  - **The rule.** A core benchmark point is slower than CUB when its time exceeds that of CUB on the paired device by
    more than `delta_i`. A change must not make slower than CUB a core benchmark point that was not slower before.
  - **Change of status.** The status of a point changes when `t_new > (1 + delta_i) * t_CUB` and `t_old <= (1 +
    delta_i) * t_CUB` and the point is significantly slower, where `t_old` and `t_new` are the medians of the times of
    the old and the new version over the rounds of the point and `t_CUB` is the cold time of the point on the paired
    device, measured by the same protocol. The number of such points therefore does not grow through a significant
    slowdown.
  - **A tripwire.** The status depends on the pair of devices, so it is a tripwire, not a property of the code
    ([F.3](#f3-normalization-of-the-times-across-devices)).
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
  reference input is checked on its real file on demand ([Appendix B](benchmarking.md#appendix-b-real-data-files)).
- **Where the rules apply.** The rules apply in the A/B run of a change of the algorithm, on every device of the run,
  and in the local checks: a change that breaks a bound on any device needs a reason that the reviewers accept. A
  comparison of runs of the same code, taken at different times, finds regressions that come from other changes, such as
  the compiler, the runtime or shared code, and does not judge a change; its list of points more than 10 % slower is
  informative, with no noise rule: it triggers a look, not a verdict. A local check is advisory: it uses a stored
  `sigma` and does not replace the A/B run.
- **Execution cost.** For every core benchmark point an A/B run takes at least 6 rounds of two runs and an A/A run of at
  least 10 rounds of two runs, i.e. at least 32 runs, each a process with up to about 3 s of timed calls
  ([F.1](#f1-measurement-protocol)). For the 54 core benchmark points this is at least 1,728 runs per device and cache
  state, up to about 1.4 hours of timed calls alone, before the warm-up calls, the preparation of the inputs, the cache
  flushes and the re-measurements. This execution cost is one reason why the procedure is a candidate and not a part of
  the initial protocol ([Section 6.4](benchmarking.md#64-execution-strategy-and-cost)).
- **Why these bounds.** 3 % is the floor of `delta_i`: it equals `3 * sigma_i` for `sigma_i = 1 %`, a quiet point; `3 *
  sigma_i` widens it for a noisier one. The bounds on the means, 1.02 for a family and 1.00 for the set, are tighter
  than the 10 % bound for one point because a mean of several points is less noisy. The allowance for the noise of a
  mean keeps a change without effect from failing by noise; a family of one point gets the allowance of one point. 10 %
  for one point is above the noise of a point with `sigma_i` up to 5 %, and the rule needs at least `ceil(0.8 * r_i)` of
  the ratios above 1.10, so a confirmed loss of that size is real. A gap of 2x to CUB is too large for tuning and points
  to a structural problem. The numbers of rounds (6 for an A/B run, 10 for an A/A run), the share 0.8 and the limit of
  5 % on `sigma_i` are engineering choices; the share 0.8 lets one round of six, or two of twelve, disagree with the
  verdict. These thresholds are provisional until they are validated ([F.8](#f8-validation-of-the-thresholds)).

## F.6 Measurement of the fixed-length overloads

- **Protocol.** The protocol of [F.1](#f1-measurement-protocol), with a device execution policy: cold by default and
  also warm as a separate diagnostic, the same harness and the same values, so that the fixed-length overloads, the
  offsets overload and CUB read identical inputs, laid out as described in [Section
  5.1](benchmarking.md#51-benchmark-architecture). As for the offsets, `num_segments` and `segment_length` are passed in
  32 bits when the input size fits into 32 bits, else in 64 bits; the CSV records the width. The benchmark verifies its
  result as `reduce_by_segment_offsets` does (the same reference, tolerance and NaN rule; the reference sums the
  segments of the layout).
- **Comparisons.** The fixed-length overload is compared with the offsets overload on the same layout, by running the
  benchmark of the offsets overload on the same fixed-length configuration; this shows what the known length gains and
  how much the offsets overload loses on segments of one length. Where available, it is also compared with the
  fixed-size `cub::DeviceSegmentedReduce::Reduce(..., num_segments, segment_size, ...)` on the paired device. CUB has
  this overload since CCCL 3.1, so the CUB counterpart needs CCCL 3.1 or later; CUB takes a 64-bit count and an `int`
  length ([S2][s2]). The benchmark of this overload in CUB itself runs the lengths 2<sup>0</sup> to 2<sup>16</sup> at
  2<sup>16</sup> to 2<sup>28</sup> elements, one call per sample, and counts the same bytes, the input and the results
  ([S2][s2]); its numbers are comparable with those of oneDPL only with the caveats of any comparison between different
  harnesses.
- **One segment.** On the points with `m = 1` the call is also compared with `oneapi::dpl::reduce` over the whole input,
  the `reduce` benchmark in the same benchmark suite on the same size: a call with one segment is a full reduction and
  should not be slower than it. The ratio is reported, not judged.
- **Metrics.** The effective bandwidth is `B_fixed / T` ([F.4](#f4-metrics-and-reporting)), and the normalization of
  [F.3](#f3-normalization-of-the-times-across-devices) uses `B_fixed` in place of `B`.
- **Not benchmarked.** Every fixed-length benchmark point satisfies `n = m * L`, with positive `m` and `L`. The tests of
  the implementation cover non-positive segment counts, negative or zero segment lengths, and segments that extend
  partially or entirely beyond the input range; these cases are outside the regular benchmark matrix. Under the
  semantics of the RFC, if `num_segments <= 0` or `segment_length < 0`, the algorithm returns immediately after
  constant-time checks on the host. If `segment_length == 0` and `m > 0`, all segments are empty, and the algorithm
  writes `init` to all `m` output elements, which requires O(m) work. Each segment entirely beyond the input range also
  receives `init`, and for a segment that crosses the end of the input the algorithm reduces only the elements within
  the input range.

## F.7 Judging the fixed-length overloads

- **The rules.** The rules of [F.5](#f5-how-results-are-judged) apply with the core benchmark points of the fixed-length
  overload as the core benchmark. Every A/B run of the fixed-length benchmarks includes the A/A run of their core
  benchmark points. The other points take `delta_i = 3 %`. All core benchmark points of the fixed-length overload are
  judged as one set, so the bound on the set (1.00, stricter than the 1.02 of a family) is the mean bound that decides
  for the later versions; the CUB rule and the 2x mark apply to the core benchmark points that have a CUB time; the
  other points are reported only. The reporting families of [Section
  5.3.6](benchmarking.md#536-fixed-length-segments-parameters-and-core-benchmark-selection) (short, medium, long) are
  reported separately but not bounded separately: the bound on the set decides; a loss in one family shows in the mean
  of the set, and a loss of one point beyond 10 % is caught by the 10 % rule.
- **The first version.** The first implementation of these overloads for device policies ([S1][s1]) has no old version:
  the offsets overload takes the place of the old version in every rule that needs one, namely the rounds, the number of
  timed calls (Too few samples), the failures, the re-measurement, the 10 % rule and the CUB rule (`t_old` is the median
  time of the offsets overload on the same layouts). `sigma_i` comes from the A/A run of the offsets overload, the old
  version, on the core benchmark points; the rules of the A/A run apply unchanged, including an old version that fails
  in it. Under this candidate procedure the first version passes when no rule of Failures fails it (a crash or a timeout
  that recurs, or a failed verification; too few timed calls make a point inconclusive, see Failures in
  [F.5](#f5-how-results-are-judged)), it is significantly slower than the offsets overload on none of the core benchmark
  points (the test of Rounds and a point in [F.5](#f5-how-results-are-judged)), and it breaks the 10 % rule on no core
  benchmark point. This covers the CUB rule, whose change of status needs a significant slowdown. A core benchmark point
  that is significantly slower than the offsets overload or breaks the 10 % rule is measured once more in 6 new rounds,
  the tests are applied again to the 12 rounds, and this verdict is final. A core benchmark point that is not judged on
  this device is subject to the 10 % rule only. The 2x mark against CUB is reported as for the later versions, on the
  core benchmark points that have a CUB time. The mean bounds do not apply to the first version. The later versions are
  judged against their old version, by all the rules, with the bound on the set as their only mean bound.
- **Runs.** The A/B run of the first version also measures the offsets overload on the points of the benchmark, as its
  old version; that of a later version does not measure it.
- **Results.** They have the form of those of the offsets benchmark, with the widths of `num_segments` and
  `segment_length` in place of that of the offsets; the report gives, on every point where both were measured, the ratio
  of the time of the fixed-length overload to that of the offsets overload (the same direction as new / old).

## F.8 Validation of the thresholds

Validate a numerical threshold of this appendix before it is used as a gate. Three checks are needed:

- **Noise.** Take the distribution of the noise from A/A runs on every device.
- **A change without effect.** Run a change without effect about 20 times, as a pilot: the new version is a rebuild of
  the old one, not the same binary. The pilot passes when at most one of these runs fails. One failure in 20 runs is an
  observed rate of 5 %, with a 95 % Wilson interval of about 0.9 % to 23.6 %, so the pilot bounds the rate of false
  rejections only loosely. Report the observed share of failing runs with its interval.
- **Artificial slowdowns.** Run artificial slowdowns of 2, 5, 10 and 12 %, stating before the runs the share that has to
  be detected. A noiseless slowdown of 10 % lies exactly on the strict bound of the 10 % rule; the 12 % case tests that
  rule above its bound.

Both shares, of the failing runs and of the detected slowdowns, are counted on the final verdict of the procedure, after
its re-measurement ([F.5](#f5-how-results-are-judged)). Record before the runs the decision unit (the final verdict on
one device), the number of runs, the interval method and the target share of detections, and record for every final
verdict the rule that triggered it: a rule of a family or of the set can trigger before the 10 % rule.

## References

This file lists and numbers the sources that it cites on its own, so a source may have another number in another file of
this RFC. The notes on the provenance of the sources are in [benchmarking.md](benchmarking.md#references).

- **S1.** [oneDPL fixed-length implementation PR #2951](https://github.com/uxlfoundation/oneDPL/pull/2951)
- <a id="s2"></a>**S2.** NVIDIA CCCL, the fixed-size segmented reduction of CUB: [the
  benchmark](https://github.com/NVIDIA/cccl/blob/93f95c1a51762bb7814611e9ce6533cbb38c8a55/cub/benchmarks/bench/segmented_reduce/fixed_size_base.cuh);
  [the mappings (a thread, a warp or a block per
  segment)](https://github.com/NVIDIA/cccl/blob/afde9a4f81883a2efb2fe4b8b7a11a107e4d205a/cub/cub/device/dispatch/kernels/kernel_segmented_reduce.cuh);
  [the two passes for long
  segments](https://github.com/NVIDIA/cccl/blob/c74fcd9013d0cda846eb650d2afe396704dc1cf9/cub/cub/device/dispatch/dispatch_segmented_reduce.cuh).
- <a id="s3"></a>**S3.** NVIDIA. *NVBench.* Stopping criterion, noise and timeout:
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/docs/cli_help.md>; cold measurement
  with the L2 flush and the blocking kernel:
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold.cu>,
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold.cuh>; the
  order of the timers and the purpose of the blocking kernel:
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold_launch_timer_core.cuh>,
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/blocking_kernel.cuh>; the
  flush of the L2 cache, a memset of a buffer of its size:
  <https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/l2flush.cuh#L46-L74>
- <a id="s4"></a>**S4.** AMD. *primbench*, the benchmark library of rocPRIM (directory `shared/primbench` of the
  rocm-libraries repository).
  <https://github.com/ROCm/rocm-libraries/blob/4c9884839ab5f59e3b44aa8b5520df0a9ef13a0d/shared/primbench/README.md>; the
  flush of the cache, a memset of a buffer of 256 MiB by default:
  <https://github.com/ROCm/rocm-libraries/blob/4c9884839ab5f59e3b44aa8b5520df0a9ef13a0d/shared/primbench/primbench.hpp#L83-L84>,
  <https://github.com/ROCm/rocm-libraries/blob/4c9884839ab5f59e3b44aa8b5520df0a9ef13a0d/shared/primbench/primbench.hpp#L2355-L2364>

[s1]: https://github.com/uxlfoundation/oneDPL/pull/2951
[s2]: #s2
[s3]: #s3
[s4]: #s4
