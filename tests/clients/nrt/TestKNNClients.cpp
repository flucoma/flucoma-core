#include <catch2/catch_all.hpp>
#include <flucoma/clients/nrt/KNNClassifierClient.hpp>
#include <flucoma/clients/nrt/KNNRegressorClient.hpp>
#include <ClientTestUtils.hpp>
#include <cstddef>
#include <string>
#include <vector>

using fluid::FluidTensor;
using fluid::client::knnclassifier::KNNClassifierClient;
using fluid::client::knnregressor::KNNRegressorClient;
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

TEST_CASE("KNN clients fit points whose labels or targets have the same ids in "
          "any order",
          "[KNNClassifierClient][KNNRegressorClient]")
{
  NamedClient<fluid::client::dataset::DataSetClient> points("knnFitPoints");
  points.client().setDataSet(threePoints());

  // added in the order c, b, a
  LabelSet                       labels(1);
  DataSet                        targets(1);
  const std::vector<std::string> names{"x", "y", "z"};
  for (std::size_t i = ids.size(); i-- > 0;)
  {
    labels.add(ids[i], FluidTensor<std::string, 1>{names[i]});
    targets.add(ids[i],
                FluidTensor<double, 1>{10.0 * static_cast<double>(i + 1)});
  }
  NamedClient<fluid::client::labelset::LabelSetClient> labelSet("knnFitLabels");
  labelSet.client().setLabelSet(labels);
  NamedClient<fluid::client::dataset::DataSetClient> targetSet("knnFitTargets");
  targetSet.client().setDataSet(targets);

  TestClient<KNNClassifierClient> classifier;
  auto                            fittedClassifier = classifier.client.fit(
      fluid::client::InputDataSetClientRef("knnFitPoints"),
      fluid::client::InputLabelSetClientRef("knnFitLabels"));
  INFO(fittedClassifier.message());
  CHECK(fittedClassifier.ok());
  CHECK(classifier.client.size().value() == 3);

  TestClient<KNNRegressorClient> regressor;
  auto                           fittedRegressor = regressor.client.fit(
      fluid::client::InputDataSetClientRef("knnFitPoints"),
      fluid::client::InputDataSetClientRef("knnFitTargets"));
  INFO(fittedRegressor.message());
  CHECK(fittedRegressor.ok());
  CHECK(regressor.client.size().value() == 3);
}

TEST_CASE("KNN clients refuse to fit points without labels or targets",
          "[KNNClassifierClient][KNNRegressorClient]")
{
  // predicting would look up the label or target of each neighbour the tree
  // finds
  NamedClient<fluid::client::dataset::DataSetClient> points("knnMissingPoints");
  points.client().setDataSet(threePoints());

  // a and b labelled or mapped, and d instead of c
  LabelSet                       labels(1);
  DataSet                        targets(1);
  const std::vector<std::string> otherIds{"a", "b", "d"};
  for (auto& id : otherIds)
  {
    labels.add(id, FluidTensor<std::string, 1>{std::string("w")});
    targets.add(id, FluidTensor<double, 1>{1.0});
  }
  NamedClient<fluid::client::labelset::LabelSetClient> labelSet(
      "knnMissingLabels");
  labelSet.client().setLabelSet(labels);
  NamedClient<fluid::client::dataset::DataSetClient> targetSet(
      "knnMissingTargets");
  targetSet.client().setDataSet(targets);

  const std::string missing =
      "Can't train because these IDs are missing from the output data: c";

  TestClient<KNNClassifierClient> classifier;
  auto                            fittedClassifier = classifier.client.fit(
      fluid::client::InputDataSetClientRef("knnMissingPoints"),
      fluid::client::InputLabelSetClientRef("knnMissingLabels"));
  CHECK_FALSE(fittedClassifier.ok());
  CHECK(fittedClassifier.message() == missing);
  CHECK_FALSE(classifier.client.initialized());

  TestClient<KNNRegressorClient> regressor;
  auto                           fittedRegressor = regressor.client.fit(
      fluid::client::InputDataSetClientRef("knnMissingPoints"),
      fluid::client::InputDataSetClientRef("knnMissingTargets"));
  CHECK_FALSE(fittedRegressor.ok());
  CHECK(fittedRegressor.message() == missing);
  CHECK_FALSE(regressor.client.initialized());
}
