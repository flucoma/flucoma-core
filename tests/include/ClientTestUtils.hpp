#pragma once

#include <flucoma/clients/common/FluidContext.hpp>
#include <flucoma/clients/common/MemoryBufferAdaptor.hpp>
#include <flucoma/clients/common/ParameterSet.hpp>
#include <flucoma/clients/nrt/CommonResults.hpp>
#include <flucoma/clients/nrt/FluidSharedInstanceAdaptor.hpp>
#include <flucoma/data/FluidIndex.hpp>
#include <flucoma/data/FluidMemory.hpp>

#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace fluid {
namespace testing {

// A client of type Client, with the parameters it keeps a reference to
template <typename Client>
struct TestClient
{
  client::ParameterSet<typename Client::ParamDescType> params{
      Client::getParameterDescriptors(), FluidDefaultAllocator()};
  client::FluidContext context;
  Client               client{params, context};
};

// A client of type Client that clients given its name find, as fit() and
// predict() find the clients they're given: registered under that name, as a
// host makes it, for as long as this lives
template <typename Client>
class NamedClient
{
  using Shared = client::NRTSharedInstanceAdaptor<Client>;
  using Params = typename Shared::ParamSetType;

public:
  explicit NamedClient(const char* name)
      : mName{name}, mParams{Client::getParameterDescriptors(),
                             FluidDefaultAllocator()},
        mShared{named(mParams, name), mContext}
  {}

  Client& client()
  {
    return *Shared::lookup(rt::string(mName.c_str(), FluidDefaultAllocator()));
  }

private:
  static Params& named(Params& params, const char* name)
  {
    params.template set<0>(rt::string(name, FluidDefaultAllocator()), nullptr);
    return params;
  }

  std::string          mName;
  Params               mParams;
  client::FluidContext mContext;
  Shared               mShared;
};

// A buffer of chans channels and frames frames, holding first, first + 1...
// frame by frame
inline std::shared_ptr<client::MemoryBufferAdaptor>
buffer(index chans, index frames, float first = 0)
{
  auto result =
      std::make_shared<client::MemoryBufferAdaptor>(chans, frames, 44100.0);
  auto samples = result->allFrames(); // a row per channel
  for (index f = 0; f < frames; f++)
    for (index c = 0; c < chans; c++)
      samples(c, f) = first + static_cast<float>(f * chans + c);
  return result;
}

// The values of such a buffer, frame by frame, as a series holds them
inline std::vector<double> values(index chans, index frames, double first = 0)
{
  std::vector<double> result(asUnsigned(chans * frames));
  std::iota(result.begin(), result.end(), first);
  return result;
}

// A buffer that names one the host doesn't have
struct MissingBuffer : client::MemoryBufferAdaptor
{
  MissingBuffer() : client::MemoryBufferAdaptor(2, 3, 44100.0) {}
  bool exists() const override { return false; }
};

// Buffers that can't be queried against series of frames of frameSize values,
// with the errors they should get
inline std::vector<
    std::pair<std::shared_ptr<const client::BufferAdaptor>, std::string>>
unusableSeriesQueries(index frameSize)
{
  return {{nullptr, client::NoBuffer},
          {std::make_shared<MissingBuffer>(), client::InvalidBuffer},
          {buffer(frameSize, 0), client::EmptyBuffer},
          {buffer(frameSize - 1, 3), client::WrongPointSize},
          {buffer(frameSize + 1, 3), client::WrongPointSize}};
}

} // namespace testing
} // namespace fluid
