#define CATCH_CONFIG_MAIN
#define CATCH_CONFIG_ENABLE_PAIR_STRINGMAKER
#include <catch2/catch_all.hpp>
#include <flucoma/algorithms/util/PartialTracking.hpp>
#include <flucoma/data/FluidIndex.hpp>
#include <flucoma/data/FluidMemory.hpp>
#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace {

using fluid::Allocator;
using fluid::FluidDefaultAllocator;
using fluid::algorithm::PartialTracking;
using fluid::algorithm::SinePeak;

constexpr fluid::index kGreedy = 0, kHungarian = 1;

// the frequency (Hz) and magnitude (dB) of each peak in a frame
using Peaks = std::vector<std::pair<double, double>>;

// Drives PartialTracking as its clients do, with the default settings of Sines
class Tracker
{
public:
  Tracker(fluid::index method, fluid::index minTrackLength)
      : mMethod{method}, mMinTrackLength{minTrackLength}
  { mTracking.init(); }

  // tracks one more frame, and returns the peaks that are now active
  Peaks process(const Peaks& frame)
  {
    fluid::rt::vector<SinePeak> peaks(0, mAlloc);
    double                      maxAmp = -144;
    for (auto& peak : frame)
    {
      peaks.push_back({peak.first, peak.second, false});
      maxAmp = std::max(maxAmp, peak.second);
    }
    mTracking.processFrame(peaks, maxAmp, mMinTrackLength, -24, -60, mMethod,
                           15, 50, 0.5, mAlloc);

    Peaks active;
    for (auto& peak : mTracking.getActivePeaks(mAlloc))
      active.push_back({peak.freq, peak.logMag});
    return active;
  }

  void prune() { mTracking.prune(); }

private:
  fluid::index    mMethod;
  fluid::index    mMinTrackLength;
  Allocator&      mAlloc{FluidDefaultAllocator()};
  PartialTracking mTracking{mAlloc};
};

// Counts what rt containers allocate for as long as it lives. Allocator is
// declared stateless, so they don't use the one they are given but share a
// default one, which this stands in for
class AllocationCounter
{
public:
  AllocationCounter() { allocatorInUse() = Allocator{*this}; }
  ~AllocationCounter() { allocatorInUse() = Allocator{}; }

  AllocationCounter(const AllocationCounter&) = delete;
  AllocationCounter& operator=(const AllocationCounter&) = delete;

  void* allocate_node(std::size_t size, std::size_t alignment)
  {
    ++mCount;
    mBytesInUse += size;
    return mHeap.allocate_node(size, alignment);
  }

  void deallocate_node(void* node, std::size_t size,
                       std::size_t alignment) noexcept
  {
    mBytesInUse -= size;
    mHeap.deallocate_node(node, size, alignment);
  }

  std::size_t count() const { return mCount; }
  std::size_t bytesInUse() const { return mBytesInUse; }

private:
  static Allocator& allocatorInUse()
  {
    return fluid::rt::vector<char>(0, FluidDefaultAllocator())
        .get_allocator()
        .get_allocator();
  }

  foonathan::memory::heap_allocator mHeap;
  std::size_t                       mCount{0};
  std::size_t                       mBytesInUse{0};
};

} // namespace

TEST_CASE("PartialTracking reports each partial minTrackLength - 1 frames "
          "late, from its first frame to its last, and never shorter ones",
          "[PartialTracking]")
{
  // the Hungarian method needs two frames to start a track
  auto [method, minTrackLength] =
      GENERATE(table<fluid::index, fluid::index>({{kGreedy, 1},
                                                  {kGreedy, 2},
                                                  {kGreedy, 5},
                                                  {kHungarian, 2},
                                                  {kHungarian, 5}}));
  INFO("method " << method << ", minTrackLength " << minTrackLength);

  struct Partial
  {
    fluid::index first, last;
    double       freq;
    double       logMag;
  };
  const std::vector<Partial> partials{
      {0, 11, 200, -6}, {3, 7, 1000, -12}, {5, 5, 3000, -9}, {8, 9, 5000, -3}};

  // the partials of at least the given length that sound in a frame. They
  // glide, so that a peak from the wrong frame would show
  auto peaksAt = [&partials](fluid::index frame, fluid::index minLength) {
    Peaks peaks;
    for (auto& p : partials)
      if (frame >= p.first && frame <= p.last &&
          p.last - p.first + 1 >= minLength)
        peaks.push_back({p.freq + 2 * frame, p.logMag});
    return peaks;
  };

  Tracker      tracker(method, minTrackLength);
  fluid::index delay = minTrackLength - 1;
  for (fluid::index frame = 0; frame < 12 + delay; ++frame)
  {
    INFO("frame " << frame);
    CHECK(tracker.process(peaksAt(frame, 1)) ==
          peaksAt(frame - delay, minTrackLength));
    tracker.prune();
  }
}

TEST_CASE("Pruning never changes the peaks that PartialTracking reports",
          "[PartialTracking]")
{
  auto method = GENERATE(kGreedy, kHungarian);
  auto minTrackLength = GENERATE(as<fluid::index>{}, 1, 3, 15);
  INFO("method " << method << ", minTrackLength " << minTrackLength);

  Tracker     pruned(method, minTrackLength), notPruned(method, minTrackLength);
  std::size_t numReported = 0;
  for (int frame = 0; frame < 200; ++frame)
  {
    // partials that come and go, each lasting 4 to 25 frames, so that tracks
    // end before, between and after others that carry on
    Peaks peaks;
    for (int i = 0; i < 8; ++i)
      if ((frame + 5 * i) % (9 + 5 * i) < 4 + 3 * i)
        peaks.push_back({400.0 * (i + 1) + frame % 7, -6.0 - i});

    INFO("frame " << frame);
    auto expected = notPruned.process(peaks);
    CHECK(pruned.process(peaks) == expected);
    pruned.prune();
    numReported += expected.size();
  }
  CHECK(numReported > 0);
}

TEST_CASE("Pruning frees the tracks that have ended, without copying any",
          "[PartialTracking]")
{
  AllocationCounter allocations;
  Tracker           tracker(kGreedy, 1);

  // the second of three partials ends
  for (int frame = 0; frame < 10; ++frame)
    tracker.process({{200, -6}, {1000, -6}, {3000, -6}});
  tracker.process({{200, -6}, {3000, -6}});

  auto countBefore = allocations.count();
  auto bytesBefore = allocations.bytesInUse();
  tracker.prune();
  // a copy of a track would allocate memory for its peaks
  CHECK(allocations.count() == countBefore);
  CHECK(allocations.bytesInUse() < bytesBefore);

  CHECK(tracker.process({{200, -6}, {3000, -6}}) ==
        Peaks{{200, -6}, {3000, -6}});
}
