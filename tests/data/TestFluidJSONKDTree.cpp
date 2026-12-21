#include <catch2/catch_all.hpp>
#include <flucoma/algorithms/public/KDTree.hpp>
#include <flucoma/algorithms/public/UMAP.hpp>
#include <flucoma/clients/nrt/KNNClassifierClient.hpp>
#include <flucoma/clients/nrt/KNNRegressorClient.hpp>
#include <flucoma/data/FluidDataSet.hpp>
#include <flucoma/data/FluidJSON.hpp>
#include <flucoma/data/FluidTensor.hpp>
#include <cstddef>
#include <string>
#include <vector>

using json = nlohmann::json;
using fluid::FluidTensor;
using fluid::algorithm::KDTree;
using fluid::algorithm::UMAP;
using fluid::client::knnclassifier::KNNClassifierData;
using fluid::client::knnregressor::KNNRegressorData;
using DataSet = fluid::FluidDataSet<std::string, double, 1>;
using LabelSet = fluid::FluidDataSet<std::string, std::string, 1>;

// Points a, b and c of 2 values: {0, 1}, {2, 3} and {4, 5}
static DataSet threePoints()
{
  DataSet                        points(2);
  FluidTensor<double, 1>         point(2);
  const std::vector<std::string> ids{"a", "b", "c"};
  for (std::size_t i = 0; i < ids.size(); i++)
  {
    point(0) = 2.0 * static_cast<double>(i);
    point(1) = 2.0 * static_cast<double>(i) + 1;
    points.add(ids[i], point);
  }
  return points;
}

// j through text, as DataClient::write() and read() take it
static json throughText(const json& j) { return json::parse(j.dump()); }

TEST_CASE("KDTree JSON of a fitted tree loads the same tree", "[KDTree]")
{
  json j = throughText(json(KDTree(threePoints())));
  REQUIRE(fluid::algorithm::check_json(j, KDTree()));
  auto loaded = j.get<KDTree>();
  CHECK(loaded.initialized());
  CHECK(loaded.size() == 3);
  CHECK(loaded.dims() == 2);
  CHECK(json(loaded) == j);
}

TEST_CASE(
    "KDTree JSON of an unfitted or cleared tree loads as an unfitted tree",
    "[KDTree]")
{
  // KDTree() and clear() leave a tree of no points, whose "tree" and "data"
  // are written as null
  KDTree cleared(threePoints());
  cleared.clear();
  auto j = throughText(GENERATE_COPY(json(KDTree()), json(cleared)));
  CAPTURE(j.dump());
  REQUIRE(fluid::algorithm::check_json(j, KDTree()));
  auto loaded = j.get<KDTree>();
  CHECK_FALSE(loaded.initialized());
  CHECK(loaded.size() == 0);
  CHECK(loaded.dims() == 0);
}

TEST_CASE(
    "KDTree JSON of no points given as empty arrays loads as an unfitted tree",
    "[KDTree]")
{
  // from_json read it as a tree whose root is past the end of its data
  auto j = json::parse(R"({"rows":0,"cols":0,"tree":[],"data":[],"ids":[]})");
  REQUIRE(fluid::algorithm::check_json(j, KDTree()));
  auto loaded = j.get<KDTree>();
  CHECK_FALSE(loaded.initialized());
  CHECK(loaded.size() == 0);
}

TEST_CASE("KDTree JSON of no points refuses points in it", "[KDTree]")
{
  auto j = GENERATE(
      json::parse(
          R"({"rows":0,"cols":2,"tree":[[-1,-1]],"data":[[1,2]],"ids":["a"]})"),
      json::parse(R"({"rows":0,"cols":2,"tree":null,"data":[[1,2]],"ids":[]})"),
      json::parse(R"({"rows":0,"cols":0,"tree":null,"data":null,"ids":["a"]})"),
      json::parse(R"({"rows":0,"cols":0,"tree":null,"data":null})"));
  CAPTURE(j.dump());
  CHECK_FALSE(fluid::algorithm::check_json(j, KDTree()));
}

TEST_CASE("KDTree JSON refuses rows and cols that aren't whole numbers",
          "[KDTree]")
{
  json j = throughText(json(KDTree(threePoints())));
  auto key = GENERATE(as<std::string>{}, "rows", "cols");
  auto value = GENERATE(json(-1), json(0.5), json(1e300), json("3"));
  j[key] = value;
  CAPTURE(j.dump());
  CHECK_FALSE(fluid::algorithm::check_json(j, KDTree()));
}

TEST_CASE("KDTree JSON refuses points ids and trees that don't make the tree "
          "it describes",
          "[KDTree]")
{
  // from_json read short or missing points with the previous one's values
  // or past the end of the data, and followed children wherever they led
  const json fitted = throughText(json(KDTree(threePoints())));
  REQUIRE(fitted["tree"] == json::parse("[[1,2],[-1,-1],[-1,-1]]")); // b; a, c
  auto j = fitted;
  auto edit = GENERATE(as<std::string>{}, "a point fewer", "a short point",
                       "a long point", "a value that isn't a number",
                       "a point that isn't an array", "cols past the points",
                       "no cols", "a repeated id", "a child before its parent",
                       "a child past the last point", "a child of two parents",
                       "a point without a parent", "a child that isn't whole",
                       "a point of one child", "a tree that isn't an array");
  CAPTURE(edit);
  if (edit == "a point fewer")
    j["data"].erase(2);
  else if (edit == "a short point")
    j["data"][0] = json::array({2.0});
  else if (edit == "a long point")
    j["data"][0] = json::array({2.0, 3.0, 4.0});
  else if (edit == "a value that isn't a number")
    j["data"][0][0] = "2";
  else if (edit == "a point that isn't an array")
    j["data"][0] = json::object({{"x", 2}});
  else if (edit == "cols past the points")
    j["cols"] = 3;
  else if (edit == "no cols")
  {
    j["cols"] = 0;
    for (auto& point : j["data"]) point = json::array();
  }
  else if (edit == "a repeated id")
    j["ids"][2] = j["ids"][1];
  else if (edit == "a child before its parent")
    j["tree"][1][0] = 0;
  else if (edit == "a child past the last point")
    j["tree"][0][1] = 3;
  else if (edit == "a child of two parents")
    j["tree"][0] = json::array({1, 1});
  else if (edit == "a point without a parent")
    j["tree"][0][1] = -1;
  else if (edit == "a child that isn't whole")
    j["tree"][0][1] = 1.5;
  else if (edit == "a point of one child")
    j["tree"][1] = json::array({-1});
  else
    j["tree"] = fitted["tree"].dump();
  CAPTURE(j.dump());
  CHECK_FALSE(fluid::algorithm::check_json(j, KDTree()));
}

TEST_CASE("KDTree JSON may hold null for NaN values", "[KDTree]")
{
  // as nlohmann::json writes NaN and infinities
  auto j = throughText(json(KDTree(threePoints())));
  j["data"][1][0] = nullptr;
  REQUIRE(fluid::algorithm::check_json(j, KDTree()));
  CHECK(j.get<KDTree>().size() == 3);
}

// The JSON of a tree of n points of 1 value, each but the last with a single
// child, the next: n levels deep
static json chainTree(fluid::index n)
{
  json j{{"rows", n}, {"cols", 1}};
  for (fluid::index i = 0; i < n; i++)
  {
    j["data"].push_back(json::array({static_cast<double>(i)}));
    j["ids"].push_back(std::to_string(i));
    j["tree"].push_back(json::array({-1, i + 1 < n ? i + 1 : -1}));
  }
  return j;
}

TEST_CASE("KDTree JSON may describe a tree of at most 64 levels", "[KDTree]")
{
  // unflatten(), flatten() and kNearest() recurse through them: a tree
  // written by hand could be deep enough to overflow the stack
  auto deepest = chainTree(64);
  REQUIRE(fluid::algorithm::check_json(deepest, KDTree()));
  auto loaded = deepest.get<KDTree>();
  CHECK(loaded.size() == 64);
  CHECK(json(loaded) == deepest);
  CHECK_FALSE(fluid::algorithm::check_json(chainTree(65), KDTree()));
}

// a, b and c labelled x, y and z
static LabelSet threeLabels()
{
  LabelSet                       labels(1);
  FluidTensor<std::string, 1>    label(1);
  const std::vector<std::string> ids{"a", "b", "c"}, names{"x", "y", "z"};
  for (std::size_t i = 0; i < ids.size(); i++)
  {
    label(0) = names[i];
    labels.add(ids[i], label);
  }
  return labels;
}

// a, b and c mapped to 10, 20 and 30
static DataSet threeTargets()
{
  DataSet                        targets(1);
  FluidTensor<double, 1>         target(1);
  const std::vector<std::string> ids{"a", "b", "c"};
  for (std::size_t i = 0; i < ids.size(); i++)
  {
    target(0) = 10.0 * static_cast<double>(i + 1);
    targets.add(ids[i], target);
  }
  return targets;
}

// A fitted classifier's JSON: points a, b and c labelled x, y and z
static json classifierJSON()
{
  KNNClassifierData data;
  data.tree = KDTree(threePoints());
  data.labels = threeLabels();
  return throughText(json(data));
}

// A fitted regressor's JSON: points a, b and c mapped to 10, 20 and 30
static json regressorJSON()
{
  KNNRegressorData data;
  data.tree = KDTree(threePoints());
  data.target = threeTargets();
  return throughText(json(data));
}

TEST_CASE("KNN JSON of a fitted model loads the same model", "[KNN]")
{
  json c = classifierJSON();
  REQUIRE(check_json(c, KNNClassifierData()));
  auto classifier = c.get<KNNClassifierData>();
  CHECK(classifier.initialized());
  CHECK(classifier.size() == 3);
  CHECK(json(classifier) == c);

  json r = regressorJSON();
  REQUIRE(check_json(r, KNNRegressorData()));
  auto regressor = r.get<KNNRegressorData>();
  CHECK(regressor.initialized());
  CHECK(regressor.size() == 3);
  CHECK(json(regressor) == r);
}

TEST_CASE("KNN JSON of an unfitted or cleared model loads as an unfitted model",
          "[KNN]")
{
  // as write() saves them: their trees have no points, and write "tree" and
  // "data" as null, which the KDTree check refused
  KNNClassifierData classifier;
  KNNRegressorData  regressor;
  auto              cleared = GENERATE(false, true);
  if (cleared)
  {
    classifier.tree = KDTree(threePoints());
    classifier.labels = threeLabels();
    classifier.clear();
    regressor.tree = KDTree(threePoints());
    regressor.target = threeTargets();
    regressor.clear();
  }
  CAPTURE(cleared);

  json c = throughText(json(classifier));
  REQUIRE(check_json(c, KNNClassifierData()));
  auto loadedClassifier = c.get<KNNClassifierData>();
  CHECK_FALSE(loadedClassifier.initialized());
  CHECK(loadedClassifier.size() == 0);

  json r = throughText(json(regressor));
  REQUIRE(check_json(r, KNNRegressorData()));
  auto loadedRegressor = r.get<KNNRegressorData>();
  CHECK_FALSE(loadedRegressor.initialized());
  CHECK(loadedRegressor.size() == 0);
}

TEST_CASE("KNNClassifier JSON of no points, as in issue 179, loads as an "
          "unfitted classifier",
          "[KNN]")
{
  // a tree of no points, given with labels of no data: reading it crashed in
  // KDTree::unflatten()
  auto j = json::parse(R"({"labels": {"cols": 1},
                           "tree": {"cols": 0, "data": null, "ids": [],
                                    "rows": 0, "tree": null}})");
  REQUIRE(check_json(j, KNNClassifierData()));
  auto classifier = j.get<KNNClassifierData>();
  CHECK_FALSE(classifier.initialized());
  CHECK(classifier.size() == 0);
}

TEST_CASE("KNN JSON refuses trees and labels or targets of different ids",
          "[KNN]")
{
  // predicting looks up the label or target of each neighbour the tree
  // finds by its id: for one that has none it dereferenced null, or read the
  // target before the first
  auto c = classifierJSON();
  auto r = regressorJSON();
  auto edit = GENERATE(as<std::string>{}, "renamed", "dropped", "added",
                       "short", "not a string");
  CAPTURE(edit);
  if (edit == "renamed") // a tree id with no label or target
  {
    c["tree"]["ids"][0] = "q";
    r["tree"]["ids"][0] = "q";
  }
  else if (edit == "dropped") // likewise
  {
    c["labels"]["data"].erase("c");
    r["target"]["data"].erase("c");
  }
  else if (edit == "added") // a label or target with no point
  {
    c["labels"]["data"]["d"] = json::array({"w"});
    r["target"]["data"]["d"] = json::array({40});
  }
  else if (edit == "short") // the last point's id is read as ""
  {
    c["tree"]["ids"].erase(2);
    r["tree"]["ids"].erase(2);
  }
  else // all ids are read as ""
  {
    c["tree"]["ids"][0] = 5;
    r["tree"]["ids"][0] = 5;
  }
  CHECK_FALSE(check_json(c, KNNClassifierData()));
  CHECK_FALSE(check_json(r, KNNRegressorData()));
}

// A UMAP of 3 points into 2 dimensions, with a and b as given: its tree holds
// the points it was fitted to, whose ids are their rows in the embedding
static UMAP threePointUMAP(double a, double b)
{
  DataSet                points(2);
  FluidTensor<double, 1> point(2);
  fluid::RealMatrix      embedding(3, 2);
  for (fluid::index i = 0; i < 3; i++)
  {
    point(0) = static_cast<double>(i);
    point(1) = static_cast<double>(i * i);
    points.add(std::to_string(i), point);
    embedding(i, 0) = 0.5 * static_cast<double>(i);
    embedding(i, 1) = -0.25 * static_cast<double>(i);
  }
  UMAP umap;
  umap.init(embedding, KDTree(points), 2, a, b);
  return umap;
}

// A tree of the given ids, for points {0, 0}, {1, 1}, {2, 4}...
static KDTree treeOf(const std::vector<std::string>& ids)
{
  DataSet                points(2);
  FluidTensor<double, 1> point(2);
  for (std::size_t i = 0; i < ids.size(); i++)
  {
    point(0) = static_cast<double>(i);
    point(1) = static_cast<double>(i * i);
    points.add(ids[i], point);
  }
  return KDTree(points);
}

TEST_CASE("UMAP JSON of a fitted UMAP loads a UMAP of the same points",
          "[UMAP]")
{
  json j = throughText(json(threePointUMAP(1.5, 0.75)));
  REQUIRE(fluid::algorithm::check_json(j, UMAP()));
  auto loaded = j.get<UMAP>();
  CHECK(loaded.initialized());
  CHECK(loaded.size() == 3);
  CHECK(loaded.dims() == 2);
  CHECK(loaded.inputDims() == 2);
  CHECK(loaded.getK() == 2);
  CHECK(json(loaded.getTree()) == j["tree"]);
}

TEST_CASE("UMAP JSON of an unfitted or cleared UMAP loads as an unfitted UMAP",
          "[UMAP]")
{
  // it writes "embedding" as null, which the check refused
  UMAP cleared = threePointUMAP(1.5, 0.75);
  cleared.clear();
  auto j = throughText(GENERATE_COPY(json(UMAP()), json(cleared)));
  CAPTURE(j.dump());
  REQUIRE(fluid::algorithm::check_json(j, UMAP()));
  auto umap = threePointUMAP(1.5, 0.75);
  j.get_to(umap); // from_json may be given a fitted UMAP
  CHECK_FALSE(umap.initialized());
  CHECK(umap.size() == 0);
  CHECK(umap.inputDims() == 0);
}

TEST_CASE("UMAP JSON refuses embeddings trees and neighbours that don't match",
          "[UMAP]")
{
  // its transforms read the k nearest of the tree's points, and read their
  // ids with stoi() to find their rows in the embedding: from_json threw for
  // a missing tree
  const json fitted = throughText(json(threePointUMAP(1.5, 0.75)));
  REQUIRE(fitted["rows"] == 3);
  REQUIRE(fitted["k"] == 2);
  auto j = fitted;
  auto renameId = [&j](const std::string& from, const std::string& to) {
    for (auto& id : j["tree"]["ids"])
      if (id == from) id = to;
  };
  auto edit = GENERATE(as<std::string>{}, "no tree", "a tree that isn't one",
                       "a tree of a point fewer", "ids that aren't rows",
                       "an id past the last row", "an id with a leading zero",
                       "a row fewer", "a short row", "no dimensions", "k of 0",
                       "k past the points", "k that isn't whole",
                       "no rows of embedding", "a that isn't a number");
  CAPTURE(edit);
  if (edit == "no tree")
    j.erase("tree");
  else if (edit == "a tree that isn't one")
    j["tree"]["tree"][0][1] = 7;
  else if (edit == "a tree of a point fewer")
    j["tree"] = json(treeOf({"0", "1"}));
  else if (edit == "ids that aren't rows")
    j["tree"] = json(treeOf({"a", "b", "c"}));
  else if (edit == "an id past the last row")
    renameId("2", "3");
  else if (edit == "an id with a leading zero")
    renameId("2", "02");
  else if (edit == "a row fewer")
    j["embedding"].erase(2);
  else if (edit == "a short row")
    j["embedding"][1].erase(1);
  else if (edit == "no dimensions")
  {
    for (auto& row : j["embedding"]) row = json::array();
    j["cols"] = 0;
  }
  else if (edit == "k of 0")
    j["k"] = 0;
  else if (edit == "k past the points")
    j["k"] = 4;
  else if (edit == "k that isn't whole")
    j["k"] = 1.5;
  else if (edit == "no rows of embedding")
    j["rows"] = 0;
  else
    j["a"] = "1.5";
  CAPTURE(j.dump());
  CHECK_FALSE(fluid::algorithm::check_json(j, UMAP()));
}
