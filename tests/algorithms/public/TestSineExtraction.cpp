#include <catch2/catch_all.hpp>
#include <flucoma/algorithms/public/STFT.hpp>
#include <flucoma/algorithms/public/SineExtraction.hpp>
#include <flucoma/data/FluidIndex.hpp>
#include <flucoma/data/FluidMemory.hpp>
#include <flucoma/data/FluidTensor.hpp>
#include <cmath>
#include <complex>

using fluid::FluidDefaultAllocator;
using fluid::FluidTensor;
using fluid::algorithm::SineExtraction;
using fluid::algorithm::STFT;

TEST_CASE("SineExtraction takes each partial out of the frame it was found in",
          "[SineExtraction]")
{
  static constexpr fluid::index fftSize = 1024, numBins = fftSize / 2 + 1;
  static constexpr fluid::index numFrames = 60;

  fluid::index trackMethod = GENERATE(0, 1); // greedy, Hungarian
  fluid::index minTrackLength = GENERATE(1, 2, 5, 15);
  CAPTURE(trackMethod, minTrackLength);

  // a single partial, which is five bins higher in each frame
  STFT                                 stft(fftSize, fftSize, fftSize / 2);
  FluidTensor<double, 1>               samples(fftSize);
  FluidTensor<std::complex<double>, 2> frames(numFrames, numBins);
  for (fluid::index i = 0; i < numFrames; ++i)
  {
    double cycles = 50. + 5. * i;
    for (fluid::index j = 0; j < fftSize; ++j)
      samples(j) = std::sin(2 * M_PI * cycles * j / fftSize);
    stft.processFrame(samples, frames.row(i));
  }

  SineExtraction extraction(fftSize, FluidDefaultAllocator());
  extraction.init(fftSize, fftSize, fftSize, FluidDefaultAllocator());

  for (fluid::index i = 0; i < numFrames; ++i)
  {
    FluidTensor<std::complex<double>, 2> output(numBins, 2);
    // the defaults of FluidSines, except that partials can move by 1000 Hz
    extraction.processFrame(frames.row(i), output, 44100, -96, minTrackLength,
                            -24, -60, trackMethod, 15, 1000, 0.5, 76,
                            FluidDefaultAllocator());

    // the output is minTrackLength frames late, and starts with silence
    double total = 0, residual = 0, error = 0;
    for (fluid::index j = 0; j < numBins; ++j)
    {
      auto expected = i < minTrackLength ? 0. : frames(i - minTrackLength, j);
      total += std::norm(expected);
      residual += std::norm(output(j, 1));
      error += std::norm(output(j, 0) + output(j, 1) - expected);
    }

    CAPTURE(i);
    CHECK(error <= 1e-12 * total);
    CHECK(residual <= 1e-3 * total);
  }
}
