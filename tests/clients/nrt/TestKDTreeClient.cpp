#include <catch2/catch_all.hpp>
#include <flucoma/clients/nrt/KDTreeClient.hpp>
#include <flucoma/clients/nrt/KNNClassifierClient.hpp>
#include <flucoma/clients/nrt/KNNRegressorClient.hpp>
#include <ClientTestUtils.hpp>
#include <cstddef>
#include <string>
#include <vector>

using fluid::FluidTensor;
using fluid::client::kdtree::KDTreeClient;
using fluid::client::knnclassifier::KNNClassifierClient;
using fluid::client::knnregressor::KNNRegressorClient;
using namespace fluid::testing;

using DataSet = fluid::FluidDataSet<std::string, double, 1>;
using LabelSet = fluid::FluidDataSet<std::string, std::string, 1>;

static const std::vector<std::string> ids{"a", "b", "c"};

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

// a, b and c mapped to 10, 20 and 30
static DataSet threeTargets()
{
  DataSet                targets(1);
  FluidTensor<double, 1> target(1);
  for (std::size_t i = 0; i < ids.size(); i++)
  {
    target(0) = 10.0 * static_cast<double>(i + 1);
    targets.add(ids[i], target);
  }
  return targets;
}

TEST_CASE("KDTree and KNN clients refuse to fit points of no values",
          "[KDTreeClient][KNNClassifierClient][KNNRegressorClient]")
{
  // as a DataSet read from JSON can hold them: a KDTree splits points by
  // their values, so it held none of these, though it counted them, found no
  // neighbours, and wrote a file of empty ids and children pointing back to
  // its first node
  NamedClient<fluid::client::dataset::DataSetClient> points(
      "knnNoValuesPoints");
  points.client().setDataSet(DataSet(FluidTensor<std::string, 1>{"a", "b", "c"},
                                     FluidTensor<double, 2>(3, 0)));
  REQUIRE(points.client().size().value() == 3);
  NamedClient<fluid::client::labelset::LabelSetClient> labelSet(
      "knnNoValuesLabels");
  labelSet.client().setLabelSet(threeLabels());
  NamedClient<fluid::client::dataset::DataSetClient> targetSet(
      "knnNoValuesTargets");
  targetSet.client().setDataSet(threeTargets());
  const fluid::client::InputDataSetClientRef pointsRef("knnNoValuesPoints");

  TestClient<KDTreeClient> tree;
  auto                     fittedTree = tree.client.fit(pointsRef);
  CHECK_FALSE(fittedTree.ok());
  CHECK(fittedTree.message() == fluid::client::SmallDim);
  CHECK_FALSE(tree.client.initialized());

  TestClient<KNNClassifierClient> classifier;
  auto                            fittedClassifier = classifier.client.fit(
      pointsRef, fluid::client::InputLabelSetClientRef("knnNoValuesLabels"));
  CHECK_FALSE(fittedClassifier.ok());
  CHECK(fittedClassifier.message() == fluid::client::SmallDim);
  CHECK_FALSE(classifier.client.initialized());

  TestClient<KNNRegressorClient> regressor;
  auto                           fittedRegressor = regressor.client.fit(
      pointsRef, fluid::client::InputDataSetClientRef("knnNoValuesTargets"));
  CHECK_FALSE(fittedRegressor.ok());
  CHECK(fittedRegressor.message() == fluid::client::SmallDim);
  CHECK_FALSE(regressor.client.initialized());
}
