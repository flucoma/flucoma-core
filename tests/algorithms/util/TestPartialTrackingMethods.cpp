#define CATCH_CONFIG_ENABLE_PAIR_STRINGMAKER
#include <catch2/catch_all.hpp>
#include <flucoma/algorithms/util/PartialTracking.hpp>
#include <flucoma/data/FluidIndex.hpp>
#include <flucoma/data/FluidMemory.hpp>
#include <algorithm>
#include <utility>
#include <vector>

using fluid::Allocator;
using fluid::FluidDefaultAllocator;
using fluid::algorithm::PartialTracking;
using fluid::algorithm::SinePeak;

namespace {

// the frequency (Hz) and magnitude (dB) of each peak in a frame
using Peaks = std::vector<std::pair<double, double>>;

struct Partial
{
  int    first, last; // frames
  double freq;
  double logMag;
};

// the partials of at least the given length that sound in a frame, lowest
// first. They glide, so that a peak from the wrong frame would show
Peaks peaksAt(const std::vector<Partial>& partials, int frame,
              fluid::index minLength = 1)
{
  Peaks peaks;
  for (auto& p : partials)
    if (frame >= p.first && frame <= p.last &&
        p.last - p.first + 1 >= minLength)
      peaks.push_back({p.freq + 2 * frame, p.logMag});
  return peaks;
}

// Tracks partials the way FluidSines does by default, but changes the tracking
// method at the given frames. It starts with the greedy one
void checkTracking(const std::vector<Partial>& partials,
                   const std::vector<int>& changes, fluid::index minTrackLength,
                   int numFrames)
{
  Allocator&      alloc = FluidDefaultAllocator();
  PartialTracking tracking(alloc);
  tracking.init();
  int delay = static_cast<int>(minTrackLength) - 1;

  for (int frame = 0; frame < numFrames; ++frame)
  {
    auto         numChanges = std::count_if(changes.begin(), changes.end(),
                                            [frame](int c) { return c <= frame; });
    fluid::index method = numChanges % 2; // 0 is greedy, 1 is Hungarian

    fluid::rt::vector<SinePeak> peaks(0, alloc);
    for (auto& peak : peaksAt(partials, frame))
      peaks.push_back({peak.first, peak.second, false});
    tracking.processFrame(peaks, -6, minTrackLength, -24, -60, method, 15, 50,
                          0.5, alloc);

    Peaks active;
    for (auto& peak : tracking.getActivePeaks(alloc))
      active.push_back({peak.freq, peak.logMag});
    std::sort(active.begin(), active.end());

    CAPTURE(changes, minTrackLength, frame, method);
    CHECK(active == peaksAt(partials, frame - delay, minTrackLength));
    tracking.prune();
  }
}

} // namespace

TEST_CASE("PartialTracking follows partials through changes of the tracking "
          "method",
          "[PartialTracking]")
{
  auto minTrackLength = GENERATE(as<fluid::index>{}, 1, 2, 5, 15);
  auto changes = GENERATE(values<std::vector<int>>(
      {{30}, {30, 50}, {30, 50, 70}, {30, 31, 32, 33}, {1, 2, 3, 70}}));

  checkTracking({{0, 119, 200, -6}, {0, 119, 1000, -12}, {0, 119, 5000, -9}},
                changes, minTrackLength, 120);
}

TEST_CASE("Partials can start and end around a change of the tracking method",
          "[PartialTracking]")
{
  // the Hungarian method needs two frames to start a track
  auto minTrackLength = GENERATE(as<fluid::index>{}, 2, 5, 15);

  SECTION("while others carry on")
  {
    checkTracking({{0, 119, 200, -6},
                   {0, 29, 600, -6},    // ends right before the first change
                   {28, 31, 1000, -6},  // is too short, for most lengths
                   {30, 49, 1400, -6},  // only sounds between two changes
                   {40, 119, 1800, -6}, // the last to start with the Hungarian
                   {55, 119, 2200, -6}, // method, and the next to start
                   {70, 119, 2600, -6}},
                  {30, 50, 70}, minTrackLength, 140);
  }

  SECTION("when there is silence after the change")
  {
    checkTracking({{0, 29, 200, -6},
                   {0, 29, 1000, -12},
                   {80, 119, 300, -6},
                   {80, 119, 2000, -12}},
                  {30}, minTrackLength, 140);
  }
}
