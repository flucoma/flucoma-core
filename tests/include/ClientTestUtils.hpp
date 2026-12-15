#pragma once

#include <flucoma/clients/common/FluidContext.hpp>
#include <flucoma/clients/common/ParameterSet.hpp>
#include <flucoma/clients/nrt/FluidSharedInstanceAdaptor.hpp>
#include <flucoma/data/FluidMemory.hpp>
#include <string>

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
      : mName{name},
        mParams{Client::getParameterDescriptors(), FluidDefaultAllocator()},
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

} // namespace testing
} // namespace fluid
