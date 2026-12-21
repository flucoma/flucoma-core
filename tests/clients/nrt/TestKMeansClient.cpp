#include <catch2/catch_all.hpp>
#include <flucoma/clients/nrt/KMeansClient.hpp>
#include <flucoma/clients/nrt/SKMeansClient.hpp>
#include <ClientTestUtils.hpp>
#include <string>

using fluid::FluidTensor;
using fluid::client::DataSetClientRef;
using fluid::client::InputDataSetClientRef;
using fluid::client::LabelSetClientRef;
using fluid::client::kmeans::KMeansClient;
using fluid::client::skmeans::SKMeansClient;
using namespace fluid::testing;

using DataSet = fluid::FluidDataSet<std::string, double, 1>;

// numClusters, second of the parameters of both clients
constexpr std::size_t numClusters = 1;

// What differs between the two clients: the ref they take a DataSet to fit
// by, and the name of their fit-and-transform
struct KMeansTraits
{
  using Client = KMeansClient;
  using SourceRef = InputDataSetClientRef;
  static fluid::client::Result fitAndTransform(Client& c, SourceRef src,
                                               DataSetClientRef dst)
  {
    return c.fitTransform(src, dst);
  }
};

struct SKMeansTraits
{
  using Client = SKMeansClient;
  using SourceRef = DataSetClientRef;
  static fluid::client::Result fitAndTransform(Client& c, SourceRef src,
                                               DataSetClientRef dst)
  {
    return c.fitEncode(src, dst);
  }
};

TEMPLATE_TEST_CASE("KMeans clients refuse to fit points of no values",
                   "[KMeansClient][SKMeansClient]", KMeansTraits, SKMeansTraits)
{
  // as a DataSet read from JSON can hold them: a model holds means of its
  // points' values, so it held none of these, and wrote means of no values,
  // which setMeans() asserts against and check_json() refuses
  NamedClient<fluid::client::dataset::DataSetClient> points(
      "kmeansNoValuesPoints");
  points.client().setDataSet(DataSet(FluidTensor<std::string, 1>{"a", "b", "c"},
                                     FluidTensor<double, 2>(3, 0)));
  REQUIRE(points.client().size().value() == 3);
  NamedClient<fluid::client::labelset::LabelSetClient> labels(
      "kmeansNoValuesLabels");
  NamedClient<fluid::client::dataset::DataSetClient> dest("kmeansNoValuesDest");
  const typename TestType::SourceRef pointsRef("kmeansNoValuesPoints");

  TestClient<typename TestType::Client> model;
  // as many clusters as points, so that setMeans() takes them as its means
  model.params.template set<numClusters>(fluid::index{3}, nullptr);

  auto method = GENERATE(as<std::string>{}, "fit", "fitPredict", "fitTransform",
                         "setMeans");
  CAPTURE(method);
  fluid::client::Result result;
  if (method == "fit")
    result = model.client.fit(pointsRef);
  else if (method == "fitPredict")
    result = model.client.fitPredict(pointsRef,
                                     LabelSetClientRef("kmeansNoValuesLabels"));
  else if (method == "fitTransform")
    result = TestType::fitAndTransform(model.client, pointsRef,
                                       DataSetClientRef("kmeansNoValuesDest"));
  else
    result = model.client.setMeans(pointsRef);
  CHECK_FALSE(result.ok());
  CHECK(result.message() == fluid::client::SmallDim);
  CHECK_FALSE(model.client.initialized());
}
