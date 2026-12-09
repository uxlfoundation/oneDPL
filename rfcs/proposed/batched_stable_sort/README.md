# Batched Stable Sort

## Introduction

oneDPL's sort APIs, including the kernel templates, sort one sequence at a time. There is no API to
sort a batch of segments in a single launch.

This RFC proposes new algorithms for [Kernel Templates][kt].

A few mentioned use cases:
* LLM token sampling (component of sorts prior to top-p). Batches are simultaneous inferences going
  on at once which are selecting tokens, token probabilities are sorted with one segment per
  inference of equal size, and then the top-p probabilities are kept and chosen from.
* Top-k general purpose fallback - batched sort as a component of partial sort. By chunking a large
  sequence into segments, and sorting each, then taking the top k elements of each chunk and
  sorting those, this is an implementation of partial sort / top-k which fits any general size and
  value of k.

Sorting many individual segments separately with separate kernel launches is far slower than
launching many segments as a batch. We have seen demand for fixed segment sized sort, which can
take advantage of shared structure for a fast algorithm.

Existing solutions:
* CUB `DeviceSegmentedRadixSort`: one work-group radix sorts each segment; arbitrary segment
  offsets, key-only and key/value.
* CUB `DeviceSegmentedSort`: stable and unstable variants; buckets segments by size, using merge
  sort for small and medium segments and radix sort for large.
* SYCLomatic `dpct::segmented_sort_[keys/pairs]`: a naive implementation for correctness (serial
  sort per work-item, or a host loop of parallel sorts); not necessarily stable, and blocking.

### Requirements

Required:
* Stable sort - required for top-p and top-k for reproducibility and tie breaking
* runtime specified segment size
* Out-of-place (in-place is also supported, as a secondary priority)
* key/value pair sort and key only sort
* Important total sizes: 32K - ~256M (should support sizes below 2^30, matching `kt::gpu::radix_sort`)
* Important segment sizes: 2K - 128K (should support arbitrary segment size for correctness)

Preferred:
Temporary data preallocated and supplied

Not explicitly required (based on feedback and use case search):
* Custom comparator. It is offered by merge path sort anyway, for consistency with the rest of
  oneDPL and with the standard library (see [Sort Configuration](#sort-configuration)).

## Proposal

### API

namespace:
`oneapi::dpl::experimental::kt::gpu`

```c++
template <typename _SortConfig, typename _KernelParam,
          typename _KeysIterator1, typename _ValsIterator1,
          typename _KeysIterator2, typename _ValsIterator2>
sycl::event
batched_stable_sort_by_key(sycl::queue __q,
                           _KeysIterator1 __keys_first, _KeysIterator1 __keys_last,
                           _ValsIterator1 __vals_first,
                           _KeysIterator2 __keys_out_first, _ValsIterator2 __vals_out_first,
                           typename std::iterator_traits<_KeysIterator1>::difference_type __segment_size,
                           _KernelParam __param = {});
```

Replicates for permutations of:
* iterators and ranges
  Replace `__keys_first`, `__keys_last` with a single keys range, replace output begin iterator with
  range, same with value begin iterators.
* In-place (no out keys or ranges)
* key value pairs or just key only
  Key only sorts remove "_by_key" and any value sequence arguments.

We chose the term `batched`, because it helps indicate that we are launching a batch of fixed size
independent sorts. CUB already has segmented radix sort which allows arbitrary and varied sizes in
a single launch. If we decide to provide a similar API, we reserve `segmented` for that.

#### Sort Configuration

`_SortConfig` selects the algorithm and the sort direction, and carries any parameters specific to
the algorithm. For the radix sorts, the direction is the first template parameter, and defaults to
ascending. For merge path sort, the direction is dictated by its comparator.
`_SortConfig` has no default and must always be specified, which keeps the algorithm, and its
segment size limit and requirements, visible at each call site. Kernel templates are
meant to be a thin layer around an algorithm / kernel, so each call runs
exactly one algorithm, configured by one `kernel_param`.

```c++
// Work-group resident merge path sort; requires __segment_size <= data_per_workitem * workgroup_size
template <typename _Compare = std::less<>>
struct merge_wg_resident_tag;

// Work-group resident radix sort; requires __segment_size <= data_per_workitem * workgroup_size
template <bool __is_ascending = true, std::uint8_t __radix_bits = 8>
struct radix_wg_resident_tag;

// Modified OneSweep radix sort; any __segment_size
template <bool __is_ascending = true, std::uint8_t __radix_bits = 8>
struct radix_multi_wg_tag;
```

Each tag name pairs the sorting approach (`radix` or `merge`) with how a segment maps to
work-groups. With `_wg_resident`, each segment is sorted entirely within one work-group, without
communication between work-groups; a work-group may hold several segments, and a call may still
launch many work-groups. With `_multi_wg`, the work-groups cooperate to sort a segment, so it may
be of any size. The names describe the approach and its limits rather than a specific kernel,
which leaves room to change the implementation behind a tag.

Merge path sort is comparison based, so `merge_wg_resident_tag` accepts a comparator type
`_Compare`, which also dictates the sort direction: `std::less<>` (the default) sorts ascending, and
`std::greater<>` descending. As for `std::stable_sort`, the comparator must induce a strict weak
ordering on the input keys. NaN keys are therefore unsupported with the default comparator (and
with `std::greater<>`). The comparator must also be default constructible and device copyable, and
is default constructed in the kernel, so it cannot carry state set on the host. The radix sorts
accept no comparator, as they order keys by their bits.

Unsupported combinations of `_SortConfig` and `kernel_param` are rejected at compile time, e.g.
`radix_multi_wg_tag` currently requires 8 radix bits and 512 or 1024 work-items, and
`merge_wg_resident_tag` and `radix_wg_resident_tag` require a `workgroup_size` which is a positive
multiple of 32 and at most 1024. Unsupported
runtime arguments for specific sort configurations assert at runtime.

Dispatching between algorithms by segment size is left to the user. The documentation will include
an example wrapper (see [Dispatch](#dispatch)).

Compile time parameters:
* `_SortConfig` - the algorithm, the direction of the sort (ascending / descending, defaults to
  ascending), and its algorithm specific parameters (radix bits); for merge path sort, the
  comparator, which also dictates the direction
* `kernel_param`: `data_per_workitem`, `workgroup_size`

Runtime Parameters:
* queue - sycl queue
* data params: iterator and range parameters for in-place and out-of-place
* `__segment_size`: size of individual segments, as the difference type of the keys input iterator
  (of the keys input range for range overloads), as with `std::ranges::views::chunk`

### Semantics

* `__segment_size <= 0` is rejected with an assertion.
* For `__segment_size > 0`, `n == 0` is a no-op; otherwise, `n % __segment_size != 0` is rejected
  with an assertion.
* For `merge_wg_resident_tag` and `radix_wg_resident_tag`,
  `__segment_size > data_per_workitem * workgroup_size` is rejected with an assertion.
  `radix_multi_wg_tag` accepts any `__segment_size`.
* `merge_wg_resident_tag` and `radix_wg_resident_tag` stage a full work-group tile of keys (and
  values) in local memory, so `data_per_workitem * workgroup_size * (sizeof(key) + sizeof(value))`
  must not exceed the device's local memory (`sycl::info::device::local_mem_size`). Choosing a
  `kernel_param` which satisfies this is the user's responsibility, as for other kernel templates.
* `radix_multi_wg_tag` requires parallel forward progress between work-groups (see
  [Implementation Details](#implementation-details)).
* Input and output must not overlap. Full aliasing is served by the in-place overloads; partial
  overlap is not supported.
* The radix sorts order keys by the same total order as `kt::gpu::radix_sort`, the order of their
  order-preserving bit transform: for floating point, `-0.0` and `+0.0` compare equal (so, by
  stability, keep their input order), and NaNs are ordered by sign and payload.
* `merge_wg_resident_tag` sorts each segment as `std::stable_sort` with its comparator would.
* Key type requirements depend on the algorithm:
  * `radix_wg_resident_tag` and `radix_multi_wg_tag` support the same key types as the existing
    `kt::gpu::radix_sort[_by_key]`: C++ integral or floating-point types other than `bool`, with a
    width of up to 64 bits.
  * `merge_wg_resident_tag` keys are not limited to those types: any device copyable type which is
    sortable by the comparator may be used, i.e. which the comparator accepts and on which it
    induces a strict weak ordering. As for `std::stable_sort`, keys must also be move
    constructible and move assignable.
* Values may be of any device copyable type which is copy constructible and copy assignable, for
  every `_SortConfig`.
* Keys and values need not be default constructible: no algorithm default constructs a key or a
  value.
* `merge_wg_resident_tag` requires its comparator to induce a strict weak ordering on the input
  keys; otherwise the behavior is undefined. NaN keys are not supported with the default
  comparator `std::less<>` (or with `std::greater<>`), as it is not a strict weak ordering when NaNs
  are present.
* `std::less<>` and `std::greater<>` agree with the radix order for all keys other than NaN
  (`-0.0` and `+0.0` are equivalent under both). Since every algorithm is also stable, for such
  input the output does not depend on the `_SortConfig` of a given direction, so it can be chosen
  for performance alone.
* Data passing mechanisms (USM pointers, `oneapi::dpl::begin` / `end`, `sycl::buffer`,
  `views::all` / `views::subrange`) and the returned `sycl::event` match the existing
  `kt::gpu::radix_sort[_by_key]`.
* Failure to allocate internal global memory throws `std::bad_alloc`, as for other kernel
  templates (subject to the [temporary allocation](#open-questions) question).

### Example

Top-p sampling: sort each of `B` rows of `V` token probabilities in descending order, carrying token
ids.

```c++
namespace kt = oneapi::dpl::experimental::kt;

sycl::queue q{sycl::gpu_selector_v};
constexpr std::size_t B = 1024, V = 4096, n = B * V;
float* probs = sycl::malloc_device<float>(n, q);               // B rows of V probabilities
std::uint32_t* ids = sycl::malloc_device<std::uint32_t>(n, q); // ids[i] = i % V
float* probs_out = sycl::malloc_device<float>(n, q);
std::uint32_t* ids_out = sycl::malloc_device<std::uint32_t>(n, q);
// ... fill probs and ids ...
q.wait(); // The current API has no dependency-event parameter.

// A row fits in one tile of 8 * 512 = 4096 keys + ids (32 KB of SLM), so the work-group resident
// radix sort can be used
using config_t = kt::gpu::radix_wg_resident_tag</*__is_ascending=*/false, 8>;
using param_t = kt::kernel_param<8, 512>;
sycl::event e = kt::gpu::batched_stable_sort_by_key<config_t>(q, probs, probs + n, ids, probs_out,
                                                              ids_out, V, param_t{});
e.wait();
// each row of probs_out is sorted descending; ties keep the lower token id first
```

### Implementation Details

#### Segment Size Impact on Algorithm
The best stable sort depends on segment size. Candidates considered:

| algorithm             | scope              | notes                                             |
|-----------------------|--------------------|---------------------------------------------------|
| OneSweep per segment  | all                | current workaround; baseline                      |
| Composite OneSweep    | all                | segment id prepended to key; performance floor    |
| WG resident radix     | segment fits in wg | proposed; packs multiple segments per wg          |
| Modified OneSweep     | all                | proposed; best when segments exceed one wg        |
| Work-group merge path | segment fits in wg | proposed; packs multiple segments per wg          |
| Sub-group merge path  | segment fits in sg | deferred; capped near 1024 by SLM                 |
| Bitonic               | small (< ~1024)    | deferred; unstable unless augmented, pads to pow2 |

Composite OneSweep runs a single unmodified OneSweep over the whole sequence, with the segment id
in the high bits and the transformed key in the low bits, so it works for any supported key type.
It is simple, and was used in proof of concept work to establish a performance floor, but the extra
bits add sweep passes and data movement, so it is not proposed.

#### Plan
Implement two kernels, and optionally a third:
1) Work-group resident radix sort (`radix_wg_resident_tag`), for segments which fit into a single
   work-group.
   * All radix stages run in a single kernel, with no global histogram or lookback.
   * Each segment is owned by `ceil(__segment_size / (32 * data_per_workitem))` sub-groups, and
     multiple segments may be packed into one work-group, at sub-group granularity.
   * Per stage: sub-groups rank their keys with ballots into SLM histograms, the histograms of a
     segment are scanned to give its bin offsets, and keys are reordered through SLM.
   * Slots past the end of a segment are padded with the sort identity, which stays in the last bin.
     No value is constructed for them: their values are never loaded, moved through SLM or stored.
   * Local memory holds a full tile of keys (and values) while they are reordered,
     `data_per_workitem * workgroup_size * (sizeof(key) + sizeof(value))` bytes, whatever the
     segment size. The histograms reuse the same local memory and are never in it at the same time
     as the data. Histograms should safely fit in SLM for the relevant device targets, even in the
     scenarios when they are larger than the data itself, so they do not change whether a
     `kernel_param` fits.
   * It is the user's responsibility to choose a `kernel_param` which fits in local memory.
2) Modified OneSweep radix sort (`radix_multi_wg_tag`), which handles any segment size, but is
   best for segments which do not fit into a single work-group.
   * Global histogram and bin offset scan per (segment, radix stage).
   * Sweep tiles are aligned to segments, with one decoupled lookback chain per segment; tile 0 of
     each segment seeds from that segment's offsets.
   * The last tile of each segment is partial: pad keys in registers and mask writes at the
     segment end. As for the work-group resident radix sort, no value is constructed for padding.
   * Shares implementation with the existing `kt::gpu::radix_sort` where possible, which may
     require refactoring its kernels to be segment-aware.
3) (Optional, or secondary priority) Work-group resident merge path sort (`merge_wg_resident_tag`),
   for segments which fit into a single work-group (`workgroup_size * data_per_workitem`). Multiple
   segments may be packed into one work-group.
   * Keys are compared with `_Compare` directly.
   * Load into registers and stable sort each work-item's `data_per_workitem` keys (leaf sort).
     The last work-item of a segment may hold fewer than `data_per_workitem` keys; its unused
     slots are never compared, as no padding key is known to order last under an arbitrary
     comparator, and are excluded from the merges and the final write.
   * `ceil(log2(ceil(__segment_size / data_per_workitem)))` merge rounds (zero when the segment
     fits in one work-item): registers → SLM, barrier, each work-item binary-searches its diagonal
     (co-rank) for its merge path start, then merges `data_per_workitem` keys from SLM back into
     registers. When a round has an odd number of runs, the trailing run is carried over unchanged.
   * Measured to be faster than work-group resident radix sort for segments smaller than roughly
     1K-2K elements (see [Expectations](#expectations-from-proof-of-concept-work)).

All kernels are SYCL (not ESIMD) implementations in the `gpu` namespace. The work-group resident
merge path and radix sorts have no cross-work-group communication. Modified OneSweep relies on
decoupled lookback, so like `kt::gpu::radix_sort` it requires parallel forward progress between
work-groups, and initially carries the same device and runtime restrictions.

#### Dispatch
Each call runs one algorithm, and the best one depends on segment size. A user who needs to serve a
range of segment sizes can dispatch with a small wrapper, which the documentation will include:

```c++
namespace kt = oneapi::dpl::experimental::kt;

template <bool __is_ascending, typename _Key, typename _Val>
sycl::event
my_batched_sort_by_key(sycl::queue q, _Key* keys, _Val* vals, _Key* keys_out, _Val* vals_out,
                       std::ptrdiff_t n, std::ptrdiff_t segment_size)
{
    // Thresholds and kernel_params are illustrative; tune for the target device and types.
    // Tiles below fit 32 KB of SLM for 4-byte keys and values.
    using compare_t = std::conditional_t<__is_ascending, std::less<>, std::greater<>>;
    if (segment_size <= 256)
        return kt::gpu::batched_stable_sort_by_key<kt::gpu::merge_wg_resident_tag<compare_t>>(
            q, keys, keys + n, vals, keys_out, vals_out, segment_size, kt::kernel_param<4, 64>{});
    if (segment_size <= 4096)
        return kt::gpu::batched_stable_sort_by_key<kt::gpu::radix_wg_resident_tag<__is_ascending, 8>>(
            q, keys, keys + n, vals, keys_out, vals_out, segment_size, kt::kernel_param<8, 512>{});
    return kt::gpu::batched_stable_sort_by_key<kt::gpu::radix_multi_wg_tag<__is_ascending, 8>>(
        q, keys, keys + n, vals, keys_out, vals_out, segment_size, kt::kernel_param<4, 512>{});
}
```

Each branch has its own `kernel_param`, so the work-group resident tile and the Modified OneSweep
tile can be tuned independently.

The local memory bound depends on key and value size, so larger types reduce the largest segment
size served by the work-group resident radix and merge path sorts. For example, at 64 KB of local
memory, the tile is limited to 16K `std::uint32_t` keys, 8K `std::uint32_t` key-value pairs, or 4K
`std::uint64_t` key-value pairs.

#### Expectations from Proof of Concept Work

Expected speedup vs individual sequential `kt::gpu::radix_sort` (OneSweep) calls per segment.
64M `std::uint32_t` keys, out-of-place, key only, out-of-order queue. Merge path numbers are
measured from a proof of concept; modified OneSweep numbers are projected estimates.

| segment size | algorithm         | BMG speedup    | PVC speedup    |
|--------------|-------------------|----------------|----------------|
|     256      | wg-merge          |   ~1700x       |   ~6400x       |
|    1024      | wg-merge          |   ~340x        |   ~1200x       |
|    2048      | wg-merge          |   ~160x        |   ~550x        |
|    4096      | wg-merge          |   ~75x         |   ~225x        |
|     16K      | wg-merge          |   ~14x         |   ~38x         |
|     32K      | wg-merge          |   ~7x          |   ~15x         |
|    larger    | modified OneSweep | size dependent | size dependent |

1.5-4x looks possible for segments up to 256K on PVC. BMG is a less clear win. As segments get very
large, it is possible that a separate kernel launch per segment could be faster. Initial drafts of
modified OneSweep sort the segments at ~0.7x-1.1x the wallclock time of a single `kt::gpu::radix_sort` over
the entire sequence.

Work-group resident radix sort versus work-group resident merge path sort, measured on the prototype
implementation: the geomean over total sizes 2^8-2^28 of the best work-group resident radix time
divided by the best merge time, `float` keys and values, 8 radix bits. Below 1, radix sort is
faster.

| segment size | BMG keys | PVC keys | BMG by key | PVC by key |
|--------------|----------|----------|------------|------------|
|      32      |   3.66   |   3.09   |    3.11    |    2.76    |
|     128      |   1.71   |   1.66   |    1.54    |    1.51    |
|     256      |   1.31   |   1.35   |    1.22    |    1.25    |
|    1024      |   1.02   |   1.14   |    0.96    |    1.08    |
|    4096      |   0.78   |   0.92   |    0.77    |    0.92    |
|     16K      |   0.63   |   0.75   |     -      |     -      |

Merge path sort is faster at every total size for segments up to 256 elements. At 1024 elements the
two are close, and radix sort wins at large total sizes. From 4096 elements, radix sort wins in
most cases. 2048 element segments were not measured, and 16K segments do not fit a by key tile.

## Testing

Following the [Kernel Templates testing guidance][kt-testing]:
* Verify each segment against a per-segment `std::stable_sort` reference, comparing keys by the
  same order-preserving bit transform. Use values holding the original index to check stability.
* Segment sizes: 1, small non-power-of-two, around each algorithm's capacity (-1, ==), large
  segments, and a single segment (`__segment_size == n`).
* Each `_SortConfig`, with a representative sample of `kernel_param`s and radix bits.
* Identical output from every `_SortConfig` of the same direction for the same input without NaNs
  (`merge_wg_resident_tag` with `std::less<>` / `std::greater<>`).
* `merge_wg_resident_tag` with user comparators against a per-segment `std::stable_sort` with the
  same comparator: e.g. a comparator on part of the key (to exercise stability among equivalent
  keys), and a key type the radix sorts do not support.
* A value type (and, for `merge_wg_resident_tag`, a key type) which is a device copyable class
  that is neither default constructible nor of implicit-lifetime type (e.g. with a user-provided
  destructor which has no effect), for every `_SortConfig`, which the sorts must construct in local
  memory rather than assign.
* All supported key types, including floating point edge cases (-0.0, +0.0, infinities, and NaNs
  for the radix sorts only), and key and value types of different widths.
* Ascending and descending; key only and by key; out-of-place and in-place; iterators and ranges;
  USM and `sycl::buffer`.
* `n == 0` is a no-op; assertions fire for `__segment_size <= 0`, `n % __segment_size != 0`, and
  `__segment_size > data_per_workitem * workgroup_size` for `merge_wg_resident_tag` and
  `radix_wg_resident_tag`.
* Reuse the existing `kt::gpu::radix_sort` test setup to cover a representative sample of kernel
  parameters.

## Performance Acceptance Criteria

Batched sorting adds the segment size to the dimensions measured for other sorts (key and value
types, total size, and kernel parameters). The configurations below are the acceptance criteria for
the initial offering, and later serve as the performance regression checks.

### Benchmark Configurations

* Algorithms: `batched_stable_sort` and `batched_stable_sort_by_key`, ascending, out-of-place, USM
  device pointers, with the temporary storage allocated once and reused across iterations (not
  timed).
* Types: `float` keys, and `float` values for the by_key sort. `uint32_t`, `uint16_t`, `double` keys are
  interesting to track as well, but for the sake of not exploding the combinations, our criteria will
  focus on `float`.
* Input: uniformly distributed **random** keys and values.
* Segment sizes: 32, 64, 75, 128, 256, 333, 1K, 2051, 4K, 5125, 16K, 64K, 256K.
* Total sizes: 2^8 to 2^28 elements in steps of 4x. Total size must be an exact multiple of the
  segment size, so each total size is rounded down to a multiple of the segment size.
* The configurations are the cartesian product of the segment sizes and the total sizes, omitting
  combinations where the segment size is larger than the total size.
* Kernel configuration: for each segment size, the `_SortConfig` and `kernel_param` tuned per
  target device, chosen per total size range (up to 2^14, up to 2^18, and above 2^18 elements).
  This is the dispatch a user would write (see [Dispatch](#dispatch)).

### Acceptance Criteria

The comparison baseline is `cub::DeviceSegmentedSort::StableSortKeys` and `StableSortPairs` on a 
comparable NVIDIA GPU, run over the same configurations (equally sized segments given as offset
iterators, temporary storage allocated once and not timed).
`cub::DeviceSegmentedSort` was at least as fast as `cub::DeviceSegmentedRadixSort` at every
segment size and total size measured, so it is the more demanding baseline.

After tuning, the oneDPL geomean of time ratios across all configurations above must be no more than 2x the
`cub::DeviceSegmentedSort` time. Initial performance results show us we should be able to do significantly
better than this bar.

## Future Directions

These are left out of the initial proposal to limit scope.

* A customization point for the order-preserving bit transform, so users can sort key types which
  are not supported yet by defining how they map to an ordered unsigned integer.
* Arbitrary projections, where the sort key is the result of a user callable applied to each
  element, and the element itself is what moves. This could potentially remove the need for `_by_key` variants.
* A `merge_multi_wg_tag`, a merge path sort with multiple work-groups per segment, to allow
  a custom comparator for segments larger than one work-group can sort. This is not prioritized
  now, as a custom comparator has not been found to be needed in the gathered feedback; it can be
  added if demand appears.

## Open Questions

* How (if at all) should we allow users to size and provide their own temporary allocation to the
  algorithm? This is a concrete case of the Kernel Templates questions
  [Reporting Global and Local Memory Requirements][kt-mem-req] and
  [External Allocation of Global Memory][kt-ext-alloc].
  * CUB-style two-call: call once with null to get the size, then call again with the buffer
  * SYCL async memory pool, passing a `memory_pool`
    (see [PR #2842](https://github.com/uxlfoundation/oneDPL/pull/2842))
  * An env object holding the queue and pool, like newer CUB (possibly with defaults)
  * A separately named query function, like `batched_stable_sort[_by_key]_bytes_req`

  Feedback from a potential user has described the need to pre-plan temporary memory allocation
  budgets at compile time. This is not possible to satisfy through the SYCL async memory pool
  strategy. Also, the async malloc/free SYCL extension is [not supported by sycl graph.](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_oneapi_graph.asciidoc#122-limitations-of-native-recording)
  SYCL graph recording is important to pytorch, so I would not recommend this strategy since it
  would not be supported in a recorded graph.
  With this in mind, I suggest a separately named query function, which accepts the arguments
  required to know allocation sizes.
  Possible signature:

```c++
template <typename _SortConfig, typename _KeyT, typename _ValT, typename _KernelParam>
constexpr std::size_t
batched_stable_sort_by_key_bytes_req(std::size_t __segment_size, std::size_t __total_size, _KernelParam __param = {});
```

  The memory would then be passed as a pointer and a size in bytes, directly before the
  `kernel_param`, in additional overloads of each sort (key only variants drop the values and `_ValT`):

```c++
template <typename _SortConfig, typename _KernelParam,
          typename _KeysIterator1, typename _ValsIterator1,
          typename _KeysIterator2, typename _ValsIterator2>
sycl::event
batched_stable_sort_by_key(sycl::queue __q,
                           _KeysIterator1 __keys_first, _KeysIterator1 __keys_last,
                           _ValsIterator1 __vals_first,
                           _KeysIterator2 __keys_out_first, _ValsIterator2 __vals_out_first,
                           typename std::iterator_traits<_KeysIterator1>::difference_type __segment_size,
                           void* __temp_storage, std::size_t __temp_storage_bytes,
                           _KernelParam __param = {});
```

* Should merge path sort be part of the initial offering? Work-group resident radix sort and
  Modified OneSweep together serve every segment size. The cost of leaving merge out is giving up
  its advantage for segments below roughly 1K elements, which is up to 3-4x at 32 element segments.
  Adding it later only adds a `_SortConfig` type to the API.
    * My suggestion would be to make the initial offering radix only, and add merge path as a
      secondary priority.

* Naming of `_SortConfig`. "Policy" is avoided, to avoid confusion with execution policy elsewhere
  in oneDPL. Should these types live in a nested namespace? Other options: `_SortBrick`, `_Sorter`,
  `_SortAlgo`...

* What are the exact type support requirements?
  * `sycl::half`?
  * `sycl::ext::oneapi::bfloat16`?
  * fp8?

* Do we need to accept input `sycl::event`s to order against previous work in an out-of-order
  queue? See the Kernel Templates question
  [Asynchronous Execution and Dependency Chaining][kt-async].

[kt]: ../../experimental/kernel_templates/README.md
[kt-testing]: ../../experimental/kernel_templates/README.md#testing
[kt-mem-req]: ../../experimental/kernel_templates/README.md#reporting-global-and-local-memory-requirements
[kt-ext-alloc]: ../../experimental/kernel_templates/README.md#external-allocation-of-global-memory
[kt-async]: ../../experimental/kernel_templates/README.md#asynchronous-execution-and-dependency-chaining
