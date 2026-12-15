#include <catch2/catch_all.hpp>
#include <flucoma/algorithms/public/Normalization.hpp>
#include <flucoma/algorithms/public/RobustScaling.hpp>
#include <flucoma/algorithms/public/Standardization.hpp>
#include <flucoma/data/FluidJSON.hpp>
#include <flucoma/data/FluidTensor.hpp>
#include <string>
#include <type_traits>
#include <vector>

using json = nlohmann::json;
using fluid::algorithm::Normalization;
using fluid::algorithm::RobustScaling;
using fluid::algorithm::Standardization;

// j through text, as DataClient::write() and read() take it
static json throughText(const json& j) { return json::parse(j.dump()); }

// A scaler fitted to points of 3 values
template <typename Scaler>
static Scaler threeValueScaler()
{
  fluid::RealVector low(3), high(3);
  for (fluid::index i = 0; i < 3; i++)
  {
    low(i) = -0.5 * static_cast<double>(i);
    high(i) = 2.0 + static_cast<double>(i);
  }
  Scaler scaler;
  if constexpr (std::is_same_v<Scaler, Normalization>)
    scaler.init(0.25, 0.75, low, high);
  else if constexpr (std::is_same_v<Scaler, Standardization>)
    scaler.init(low, high);
  else
    scaler.init(10, 90, low, high, low, high);
  return scaler;
}

// The keys of a scaler's JSON that hold its vectors
template <typename Scaler>
static std::vector<std::string> vectorKeys()
{
  if constexpr (std::is_same_v<Scaler, Normalization>)
    return {"data_min", "data_max"};
  else if constexpr (std::is_same_v<Scaler, Standardization>)
    return {"mean", "std"};
  else
    return {"median", "range", "data_low", "data_high"};
}

TEMPLATE_TEST_CASE("Scaler JSON of a fitted scaler loads the same scaler",
                   "[Scalers]", Normalization, Standardization, RobustScaling)
{
  json j = throughText(json(threeValueScaler<TestType>()));
  REQUIRE(fluid::algorithm::check_json(j, TestType()));
  auto loaded = j.get<TestType>();
  CHECK(loaded.initialized());
  CHECK(loaded.dims() == 3);
  CHECK(json(loaded) == j);
}

TEMPLATE_TEST_CASE(
    "Scaler JSON of an unfitted scaler loads as an unfitted scaler",
    "[Scalers]", Normalization, Standardization, RobustScaling)
{
  // it loaded as a scaler fitted to points of no values
  json j = throughText(json(TestType()));
  REQUIRE(j["cols"] == 0);
  REQUIRE(fluid::algorithm::check_json(j, TestType()));
  auto scaler = threeValueScaler<TestType>();
  j.get_to(scaler); // from_json may be given a fitted scaler
  CHECK_FALSE(scaler.initialized());
  CHECK(scaler.dims() == 0);
}

TEMPLATE_TEST_CASE("Scaler JSON refuses vectors that aren't cols values",
                   "[Scalers]", Normalization, Standardization, RobustScaling)
{
  // from_json left a short vector, or one of values that aren't numbers, as
  // zeros
  json j = throughText(json(threeValueScaler<TestType>()));
  auto key = GENERATE(from_range(vectorKeys<TestType>()));
  auto edit = GENERATE(as<std::string>{}, "a value fewer", "a value more",
                       "a value that isn't a number", "an object", "a string",
                       "no vector");
  CAPTURE(key, edit);
  if (edit == "a value fewer")
    j[key].erase(2);
  else if (edit == "a value more")
    j[key].push_back(1.0);
  else if (edit == "a value that isn't a number")
    j[key][1] = "1";
  else if (edit == "an object")
    j[key] = json::object({{"x", 1}});
  else if (edit == "a string")
    j[key] = j[key].dump();
  else
    j.erase(key);
  CAPTURE(j.dump());
  CHECK_FALSE(fluid::algorithm::check_json(j, TestType()));
}

TEMPLATE_TEST_CASE(
    "Scaler JSON refuses cols that aren't the size of its vectors", "[Scalers]",
    Normalization, Standardization, RobustScaling)
{
  // from_json made vectors of "cols" values, whatever the file held
  json j = throughText(json(threeValueScaler<TestType>()));
  j["cols"] =
      GENERATE(json(4), json(2), json(0), json(1.5), json(-1), json("3"));
  CAPTURE(j.dump());
  CHECK_FALSE(fluid::algorithm::check_json(j, TestType()));
}
