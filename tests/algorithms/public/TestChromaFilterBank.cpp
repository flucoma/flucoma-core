#include <catch2/catch_all.hpp>
#include <flucoma/algorithms/public/ChromaFilterBank.hpp>
#include <flucoma/data/FluidIndex.hpp>
#include <flucoma/data/FluidMemory.hpp>
#include <flucoma/data/FluidTensor.hpp>
#include <algorithm>

using fluid::FluidDefaultAllocator;
using fluid::FluidTensor;
using fluid::Slice;
using fluid::algorithm::ChromaFilterBank;

TEST_CASE("ChromaFilterBank only touches its own frame, whatever the frequency "
          "range",
          "[ChromaFilterBank]")
{
  static constexpr fluid::index numChroma = 12, fftSize = 1024;
  static constexpr fluid::index numBins = fftSize / 2 + 1;
  static constexpr double       sampleRate = 44100;

  ChromaFilterBank chroma(numChroma, fftSize, FluidDefaultAllocator());
  chroma.init(numChroma, numBins, 440, sampleRate, FluidDefaultAllocator());

  // the lowest and highest frequency to include, and whether any bin is left.
  // Clients take any minFreq from 0, and any maxFreq from -1, which stands for
  // half the sample rate
  auto [minFreq, maxFreq, isSilent] = GENERATE(table<double, double, bool>({
      {0, -1, false},
      {100, 5000, false},
      {100, 1e9, false},
      {0, 0, true},
      {0, -0.001, true},
      {0, -0.5, true},
      {100, -0.999, true},
      {sampleRate / 2, -1, true},
      {sampleRate / 2 + 1, -1, true},
      {40000, -1, true},
      {40000, 50000, true},
  }));
  CAPTURE(minFreq, maxFreq);

  // the frame is in the middle of an array of ones
  FluidTensor<double, 1> memory(3 * numBins), result(numChroma);
  memory.fill(1);
  chroma.processFrame(memory(Slice(numBins, numBins)), result, minFreq,
                      maxFreq);

  auto isOne = [](double x) { return x == 1; };
  CHECK(std::all_of(memory.begin(), memory.begin() + numBins, isOne));
  CHECK(std::all_of(memory.begin() + 2 * numBins, memory.end(), isOne));

  auto isZero = [](double x) { return x == 0; };
  CHECK(std::all_of(result.begin(), result.end(), isZero) == isSilent);
}
