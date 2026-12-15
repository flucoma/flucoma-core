#include <catch2/catch_all.hpp>
#include <flucoma/algorithms/public/PCA.hpp>
#include <flucoma/data/FluidJSON.hpp>
#include <flucoma/data/FluidTensor.hpp>
#include <algorithm>
#include <string>

using json = nlohmann::json;
using fluid::algorithm::PCA;

// j through text, as DataClient::write() and read() take it
static json throughText(const json& j) { return json::parse(j.dump()); }

// A PCA fitted to n points of 3 values, of min(n, 3) components
static PCA pcaOf(fluid::index n)
{
  fluid::RealMatrix points(n, 3);
  for (fluid::index i = 0; i < n; i++)
    for (fluid::index j = 0; j < 3; j++)
      points(i, j) = static_cast<double>((i + 1) * (j + 2) % 5);
  PCA pca;
  pca.init(points);
  return pca;
}

TEST_CASE("PCA JSON of a fitted PCA loads the same PCA", "[PCA]")
{
  auto n = GENERATE(fluid::index{4}, fluid::index{2});
  json j = throughText(json(pcaOf(n)));
  CAPTURE(j.dump());
  REQUIRE(fluid::algorithm::check_json(j, PCA()));
  auto loaded = j.get<PCA>();
  CHECK(loaded.initialized());
  CHECK(loaded.dims() == 3);
  CHECK(loaded.size() == std::min<fluid::index>(n, 3));
  CHECK(loaded.getNumDataPoints() == n);
  CHECK(json(loaded) == j);
}

TEST_CASE("PCA JSON without numpoints loads as earlier versions wrote it",
          "[PCA]")
{
  json j = throughText(json(pcaOf(4)));
  j.erase("numpoints");
  REQUIRE(fluid::algorithm::check_json(j, PCA()));
  CHECK(j.get<PCA>().getNumDataPoints() == 2);
}

TEST_CASE("PCA JSON of an unfitted PCA loads as an unfitted PCA", "[PCA]")
{
  // an unfitted PCA writes "bases" as null, and earlier versions wrote any
  // "numpoints"
  auto j = GENERATE(throughText(json(PCA())),
                    json::parse(R"({"rows":0,"cols":0,"bases":null,"values":[],
                                      "mean":[],"numpoints":-7})"),
                    json::parse(R"({"rows":0,"cols":0,"bases":[],"values":[],
                                      "mean":[]})"));
  CAPTURE(j.dump());
  REQUIRE(fluid::algorithm::check_json(j, PCA()));
  auto pca = pcaOf(4);
  j.get_to(pca); // from_json may be given a fitted PCA
  CHECK_FALSE(pca.initialized());
  CHECK(pca.dims() == 0);
  CHECK(pca.size() == 0);
}

TEST_CASE(
    "PCA JSON refuses bases values and means that aren't its rows and cols",
    "[PCA]")
{
  // from_json made bases, values and mean of "rows" and "cols" values
  // whatever the file held, leaving any that were short as zeros, and threw
  // for a "numpoints" that isn't a number
  const json fitted = throughText(json(pcaOf(4)));
  REQUIRE(fitted["rows"] == 3);
  REQUIRE(fitted["cols"] == 3);
  auto j = fitted;
  auto edit = GENERATE(
      as<std::string>{}, "a base fewer", "a short base", "a long base",
      "a value that isn't a number", "a singular value fewer",
      "a mean value fewer", "a mean value more", "values that aren't an array",
      "more components than values", "no components", "rows that aren't whole",
      "no rows of bases", "numpoints of 0", "numpoints that aren't whole",
      "numpoints that aren't a number");
  CAPTURE(edit);
  if (edit == "a base fewer")
    j["bases"].erase(2);
  else if (edit == "a short base")
    j["bases"][1].erase(2);
  else if (edit == "a long base")
    j["bases"][1].push_back(1.0);
  else if (edit == "a value that isn't a number")
    j["bases"][1][0] = "1";
  else if (edit == "a singular value fewer")
    j["values"].erase(2);
  else if (edit == "a mean value fewer")
    j["mean"].erase(2);
  else if (edit == "a mean value more")
    j["mean"].push_back(1.0);
  else if (edit == "values that aren't an array")
    j["values"] = fitted["values"].dump();
  else if (edit == "more components than values")
  {
    // a fourth component, given in full
    for (auto& base : j["bases"]) base.push_back(0.0);
    j["values"].push_back(0.0);
    j["cols"] = 4;
  }
  else if (edit == "no components")
  {
    for (auto& base : j["bases"]) base = json::array();
    j["values"] = json::array();
    j["cols"] = 0;
  }
  else if (edit == "rows that aren't whole")
    j["rows"] = 2.5;
  else if (edit == "no rows of bases")
    j["rows"] = 0;
  else if (edit == "numpoints of 0")
    j["numpoints"] = 0;
  else if (edit == "numpoints that aren't whole")
    j["numpoints"] = 1.5;
  else
    j["numpoints"] = "4";
  CAPTURE(j.dump());
  CHECK_FALSE(fluid::algorithm::check_json(j, PCA()));
}
