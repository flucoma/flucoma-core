#include <catch2/catch_all.hpp>
#include <flucoma/clients/nrt/UMAPClient.hpp>
#include <ClientTestUtils.hpp>

#include <string>

using fluid::client::DataSetClientRef;
using fluid::client::InputDataSetClientRef;
using fluid::client::dataset::DataSetClient;
using fluid::client::umap::UMAPClient;
using namespace fluid::testing;

// Adds n points of 2 values, p0, p1...: {0, 1}, {1, 2}, {4, 5}...
static void addPoints(DataSetClient& points, fluid::index n)
{
    for (fluid::index i = 0; i < n; i++)
        points.addPoint("p" + std::to_string(i),
                        buffer(1, 2, static_cast<float>(i * i)));
}

TEST_CASE("UMAPClient fit and fitTransform refuse as many neighbours as points","[UMAPClient]")
{
    // each point's neighbours are found among the others: fit() allowed as
    // many as there are points, then read past the neighbours it found
    NamedClient<DataSetClient> points("umapNeighboursPoints");
    NamedClient<DataSetClient> embedding("umapNeighboursEmbedding");
    addPoints(points.client(), 10);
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

TEST_CASE("UMAPClient fit and fitTransform refuse points of no values","[UMAPClient]")
{
    // UMAP finds each point's neighbours with a KDTree, which held none of
    // these, so it read past the neighbours it found
    NamedClient<DataSetClient> points("umapNoValuesPoints");
    NamedClient<DataSetClient> embedding("umapNoValuesEmbedding");
    std::string json = R"({"cols": 0, "data": {)";
    for (int i = 0; i < 10; i++)
        json += (i > 0 ? ", \"p" : "\"p") + std::to_string(i) + "\": []";
    json += "}}";
    REQUIRE(points.client().load(json).ok());
    REQUIRE(points.client().size().value() == 10);
    const InputDataSetClientRef pointsRef("umapNoValuesPoints");

    TestClient<UMAPClient> u;
    u.params.template set<2>(fluid::index(3), nullptr); // numNeighbours
    auto fitted = u.client.fit(pointsRef);
    CHECK_FALSE(fitted.ok());
    CHECK(fitted.message() == fluid::client::SmallDim);
    CHECK_FALSE(u.client.initialized());
    auto fitTransformed =
        u.client.fitTransform(pointsRef, DataSetClientRef("umapNoValuesEmbedding"));
    CHECK_FALSE(fitTransformed.ok());
    CHECK(fitTransformed.message() == fluid::client::SmallDim);
    CHECK_FALSE(u.client.initialized());
}
