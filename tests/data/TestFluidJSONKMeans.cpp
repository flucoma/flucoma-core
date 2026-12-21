#include <catch2/catch_all.hpp>
#include <flucoma/algorithms/public/KMeans.hpp>
#include <flucoma/algorithms/public/SKMeans.hpp>
#include <flucoma/data/FluidJSON.hpp>
#include <flucoma/data/FluidTensor.hpp>
#include <string>

using json = nlohmann::json;
using fluid::algorithm::KMeans;
using fluid::algorithm::SKMeans;

// j through text, as DataClient::write() and read() take it
static json throughText(const json& j) { return json::parse(j.dump()); }

// A model of 2 means of 3 values
template <typename Model>
static Model twoMeans()
{
  fluid::RealMatrix means(2, 3);
  for (fluid::index i = 0; i < 2; i++)
    for (fluid::index j = 0; j < 3; j++)
      means(i, j) = static_cast<double>(3 * i + j) / 8;
  Model model;
  model.setMeans(means);
  return model;
}

TEMPLATE_TEST_CASE("KMeans JSON of fitted means loads the same means",
                   "[KMeans]", KMeans, SKMeans)
{
  json j = throughText(json(twoMeans<TestType>()));
  REQUIRE(fluid::algorithm::check_json(j, TestType()));
  auto loaded = j.get<TestType>();
  CHECK(loaded.initialized());
  CHECK(loaded.size() == 2);
  CHECK(loaded.dims() == 3);
  CHECK(json(loaded) == j);
}

TEMPLATE_TEST_CASE(
    "KMeans JSON of an unfitted model loads as an unfitted model", "[KMeans]",
    KMeans, SKMeans)
{
  // an unfitted model has no means, which to_json writes as null
  auto j = GENERATE(throughText(json(TestType())),
                    json::parse(R"({"rows":0,"cols":0,"means":[]})"));
  CAPTURE(j.dump());
  REQUIRE(fluid::algorithm::check_json(j, TestType()));
  auto model = twoMeans<TestType>();
  j.get_to(model); // from_json may be given a fitted model
  CHECK_FALSE(model.initialized());
  CHECK(model.size() == 0);
  CHECK(model.dims() == 0);
}

TEMPLATE_TEST_CASE(
    "KMeans JSON refuses means that aren't rows means of cols values",
    "[KMeans]", KMeans, SKMeans)
{
  // from_json made as many means as there were, as wide as the first one,
  // and gave a short one the previous one's values
  const json fitted = throughText(json(twoMeans<TestType>()));
  auto       j = fitted;
  auto       edit =
      GENERATE(as<std::string>{}, "a mean fewer", "a mean more", "a short mean",
               "a long mean", "cols past the means",
               "a value that isn't a number", "a mean that isn't an array",
               "means that aren't an array", "rows that aren't whole",
               "cols that aren't whole", "no rows of means", "no means");
  CAPTURE(edit);
  if (edit == "a mean fewer")
    j["means"].erase(1);
  else if (edit == "a mean more")
    j["means"].push_back(j["means"][0]);
  else if (edit == "a short mean")
    j["means"][1].erase(2);
  else if (edit == "a long mean")
    j["means"][1].push_back(1.0);
  else if (edit == "cols past the means")
    j["cols"] = 4;
  else if (edit == "a value that isn't a number")
    j["means"][1][0] = "1";
  else if (edit == "a mean that isn't an array")
    j["means"][1] = json::object({{"x", 1}});
  else if (edit == "means that aren't an array")
    j["means"] = fitted["means"].dump();
  else if (edit == "rows that aren't whole")
    j["rows"] = 1.5;
  else if (edit == "cols that aren't whole")
    j["cols"] = -3;
  else if (edit == "no rows of means")
    j["rows"] = 0;
  else
    j.erase("means");
  CAPTURE(j.dump());
  CHECK_FALSE(fluid::algorithm::check_json(j, TestType()));
}

TEMPLATE_TEST_CASE("KMeans JSON refuses means of no values", "[KMeans]",
                   KMeans, SKMeans)
{
  // as a model fitted to a DataSet of points of no values would write it:
  // setMeans() asserts that its means have values, so from_json mustn't be
  // given these
  auto j = GENERATE(json::parse(R"({"rows":2,"cols":0,"means":[[],[]]})"),
                    json::parse(R"({"rows":2,"cols":0,"means":null})"),
                    json::parse(R"({"rows":2,"cols":0,"means":[]})"));
  CAPTURE(j.dump());
  CHECK_FALSE(fluid::algorithm::check_json(j, TestType()));
}
