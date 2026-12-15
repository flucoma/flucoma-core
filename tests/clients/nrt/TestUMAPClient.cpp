#include <catch2/catch_all.hpp>
#include <flucoma/clients/nrt/UMAPClient.hpp>
#include <flucoma/data/FluidDataSet.hpp>
#include <flucoma/data/FluidTensor.hpp>
#include <ClientTestUtils.hpp>
#include <string>

using fluid::FluidTensor;
using fluid::client::DataSetClientRef;
using fluid::client::InputDataSetClientRef;
using fluid::client::dataset::DataSetClient;
using fluid::client::umap::UMAPClient;
using namespace fluid::testing;

using DataSet = fluid::FluidDataSet<std::string, double, 1>;

// n points of 2 values, p0, p1...: {0, 1}, {1, 2}, {4, 5}...
static DataSet pointsOf(fluid::index n)
{
  DataSet                result(2);
  FluidTensor<double, 1> point(2);
  for (fluid::index i = 0; i < n; i++)
  {
    point(0) = static_cast<double>(i * i);
    point(1) = static_cast<double>(i * i + 1);
    result.add("p" + std::to_string(i), point);
  }
  return result;
}

TEST_CASE("UMAPClient fit and fitTransform refuse as many neighbours as points",
          "[UMAPClient]")
{
  // each point's neighbours are found among the others: fit() allowed as
  // many as there are points, then read past the neighbours it found
  NamedClient<DataSetClient> points("umapNeighboursPoints");
  NamedClient<DataSetClient> embedding("umapNeighboursEmbedding");
  points.client().setDataSet(pointsOf(10));
  const InputDataSetClientRef pointsRef("umapNeighboursPoints");
  const DataSetClientRef      embeddingRef("umapNeighboursEmbedding");
  const std::string           tooMany =
      "Number of Neighbours is greater or equal to the size of the dataset";

  TestClient<UMAPClient> u;
  u.params.template set<2>(fluid::index(10), nullptr); // numNeighbours
  auto fitted = u.client.fit(pointsRef);
  CHECK_FALSE(fitted.ok());
  CHECK(fitted.message() == tooMany);
  CHECK_FALSE(u.client.initialized());
  auto fitTransformed = u.client.fitTransform(pointsRef, embeddingRef);
  CHECK_FALSE(fitTransformed.ok());
  CHECK(fitTransformed.message() == tooMany);
  CHECK_FALSE(u.client.initialized());

  u.params.template set<2>(fluid::index(9), nullptr);
  auto refitted = u.client.fit(pointsRef);
  INFO(refitted.message());
  CHECK(refitted.ok());
  CHECK(u.client.size().value() == 10);
}

TEST_CASE("UMAPClient fit and fitTransform refuse points of no values",
          "[UMAPClient]")
{
  // as a DataSet read from JSON can hold them: UMAP finds each point's
  // neighbours with a KDTree, which held none of these, so it read past the
  // neighbours it found
  NamedClient<DataSetClient>  points("umapNoValuesPoints");
  NamedClient<DataSetClient>  embedding("umapNoValuesEmbedding");
  FluidTensor<std::string, 1> ids(10);
  for (fluid::index i = 0; i < 10; i++) ids(i) = "p" + std::to_string(i);
  points.client().setDataSet(DataSet(ids, FluidTensor<double, 2>(10, 0)));
  REQUIRE(points.client().size().value() == 10);
  const InputDataSetClientRef pointsRef("umapNoValuesPoints");

  TestClient<UMAPClient> u;
  u.params.template set<2>(fluid::index(3), nullptr); // numNeighbours
  auto fitted = u.client.fit(pointsRef);
  CHECK_FALSE(fitted.ok());
  CHECK(fitted.message() == fluid::client::SmallDim);
  CHECK_FALSE(u.client.initialized());
  auto fitTransformed = u.client.fitTransform(
      pointsRef, DataSetClientRef("umapNoValuesEmbedding"));
  CHECK_FALSE(fitTransformed.ok());
  CHECK(fitTransformed.message() == fluid::client::SmallDim);
  CHECK_FALSE(u.client.initialized());
}
