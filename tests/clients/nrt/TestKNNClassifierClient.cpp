#include <catch2/catch_all.hpp>
#include <flucoma/clients/nrt/KNNClassifierClient.hpp>
#include <flucoma/data/FluidJSON.hpp>
#include <ClientTestUtils.hpp>
#include <cstddef>
#include <string>
#include <vector>

using fluid::FluidTensor;
using fluid::algorithm::KDTree;
using fluid::client::knnclassifier::KNNClassifierClient;
using fluid::client::knnclassifier::KNNClassifierData;
using namespace fluid::testing;

using DataSet = fluid::FluidDataSet<std::string, double, 1>;
using LabelSet = fluid::FluidDataSet<std::string, std::string, 1>;

static const std::vector<std::string> ids{"a", "b", "c"};

// Points a, b and c of 2 values: {0, 1}, {2, 3} and {4, 5}
static DataSet threePoints()
{
  DataSet                points(2);
  FluidTensor<double, 1> point(2);
  for (std::size_t i = 0; i < ids.size(); i++)
  {
    point(0) = 2.0 * static_cast<double>(i);
    point(1) = 2.0 * static_cast<double>(i) + 1;
    points.add(ids[i], point);
  }
  return points;
}

// a, b and c labelled x, y and z
static LabelSet threeLabels()
{
  LabelSet                       labels(1);
  FluidTensor<std::string, 1>    label(1);
  const std::vector<std::string> names{"x", "y", "z"};
  for (std::size_t i = 0; i < ids.size(); i++)
  {
    label(0) = names[i];
    labels.add(ids[i], label);
  }
  return labels;
}

// A fitted classifier's JSON: points a, b and c labelled x, y and z
static nlohmann::json classifierJSON()
{
  KNNClassifierData data;
  data.tree = KDTree(threePoints());
  data.labels = threeLabels();
  return nlohmann::json::parse(nlohmann::json(data).dump());
}

TEST_CASE("KNNClassifierClient maps labels to indices after loading a model",
          "[KNNClassifierClient]")
{
  // the real-time query outputs the index encodeIndex() gives the label it
  // predicts, which was -1 for every label after read() or load()
  TestClient<KNNClassifierClient> t;
  REQUIRE(t.client.load(classifierJSON().dump()).ok());
  CHECK(t.client.encodeIndex("x") == 0);
  CHECK(t.client.encodeIndex("y") == 1);
  CHECK(t.client.encodeIndex("z") == 2);
}

TEST_CASE("KNNClassifierClient maps only the labels of its model to indices",
          "[KNNClassifierClient]")
{
  TestClient<KNNClassifierClient> t;
  REQUIRE(t.client.load(classifierJSON().dump()).ok());

  // another model: a, b and c labelled w, x and w
  auto other = classifierJSON();
  other["labels"]["data"]["a"] = nlohmann::json::array({"w"});
  other["labels"]["data"]["b"] = nlohmann::json::array({"x"});
  other["labels"]["data"]["c"] = nlohmann::json::array({"w"});
  REQUIRE(t.client.load(other.dump()).ok());
  CHECK(t.client.encodeIndex("w") == 0);
  CHECK(t.client.encodeIndex("x") == 1);
  CHECK(t.client.encodeIndex("y") == -1);
  CHECK(t.client.encodeIndex("z") == -1);

  // and none once cleared
  REQUIRE(t.client.clear().ok());
  CHECK(t.client.encodeIndex("w") == -1);
  CHECK(t.client.encodeIndex("x") == -1);
}

TEST_CASE("KNNClassifierClient maps labels to indices as a new client does "
          "when fitted again",
          "[KNNClassifierClient]")
{
  // the labels of each model fitted before were kept, shifting the indices
  NamedClient<fluid::client::dataset::DataSetClient> points("knnRefitPoints");
  points.client().setDataSet(threePoints());
  NamedClient<fluid::client::labelset::LabelSetClient> first("knnRefitFirst");
  first.client().setLabelSet(threeLabels()); // x, y and z

  // a, b and c labelled z, w and z
  LabelSet                       relabelled(1);
  const std::vector<std::string> names{"z", "w", "z"};
  for (std::size_t i = 0; i < ids.size(); i++)
    relabelled.add(ids[i], FluidTensor<std::string, 1>{names[i]});
  NamedClient<fluid::client::labelset::LabelSetClient> second("knnRefitSecond");
  second.client().setLabelSet(relabelled);

  const fluid::client::InputDataSetClientRef pointsRef("knnRefitPoints");
  TestClient<KNNClassifierClient>            refitted;
  REQUIRE(refitted.client
              .fit(pointsRef,
                   fluid::client::InputLabelSetClientRef("knnRefitFirst"))
              .ok());
  REQUIRE(refitted.client
              .fit(pointsRef,
                   fluid::client::InputLabelSetClientRef("knnRefitSecond"))
              .ok());
  TestClient<KNNClassifierClient> fresh;
  REQUIRE(fresh.client
              .fit(pointsRef,
                   fluid::client::InputLabelSetClientRef("knnRefitSecond"))
              .ok());

  for (std::string label : {"w", "x", "y", "z"})
  {
    CAPTURE(label);
    CHECK(refitted.client.encodeIndex(label) ==
          fresh.client.encodeIndex(label));
  }
  CHECK(fresh.client.encodeIndex("z") == 0);
  CHECK(fresh.client.encodeIndex("w") == 1);
}
