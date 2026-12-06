#include <catch2/catch_all.hpp>
#include <flucoma/clients/nrt/PCAClient.hpp>
#include <ClientTestUtils.hpp>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

using fluid::FluidTensor;
using fluid::client::DataSetClientRef;
using fluid::client::InputDataSetClientRef;
using fluid::client::LargeDim;
using fluid::client::MemoryBufferAdaptor;
using fluid::client::WrongPointSize;
using fluid::client::dataset::DataSetClient;
using fluid::client::pca::PCAClient;
using namespace fluid::testing;
using Catch::Matchers::WithinAbs;

using DataSet = fluid::FluidDataSet<std::string, double, 1>;
using Points = std::vector<std::vector<double>>;

// 2 points of 3 values: a PCA fitted to them has 2 components
static const Points twoPoints{{1, 2, 4}, {3, 1, 0}};

// 5 points of 3 values, not in a plane: a PCA fitted to them has 3 components
static const Points fivePoints{
    {1, 2, 4}, {3, 1, 0}, {0, 5, 2}, {2, 2, 2}, {4, 0, 3}};

// The points, named p0, p1...
static DataSet dataSet(const Points& points)
{
    DataSet result(static_cast<fluid::index>(points[0].size()));
    for (std::size_t i = 0; i < points.size(); i++)
    {
        FluidTensor<double, 1> point(static_cast<fluid::index>(points[i].size()));
        std::copy(points[i].begin(), points[i].end(), point.begin());
        result.add("p" + std::to_string(i), point);
    }
    return result;
}

// A buffer of 1 channel holding point's values
static std::shared_ptr<MemoryBufferAdaptor>
pointBuffer(const std::vector<double>& point)
{
    auto result = std::make_shared<MemoryBufferAdaptor>(
        1, static_cast<fluid::index>(point.size()), 44100.0);
    auto samples = result->allFrames(); // a row per channel
    for (std::size_t i = 0; i < point.size(); i++)
        samples(0, static_cast<fluid::index>(i)) = static_cast<float>(point[i]);
    return result;
}

TEST_CASE("PCAClient refuses more dimensions than it has components","[PCAClient]")
{
    // fitted to 2 points of 3 values, it has 2 components: transform() and
    // transformPoint() allowed 3 dimensions, as many as values, and output
    // zeros
    NamedClient<DataSetClient> fitted("pcaComponentsFitted");
    NamedClient<DataSetClient> others("pcaComponentsOthers");
    NamedClient<DataSetClient> projected("pcaComponentsProjected");
    fitted.client().setDataSet(dataSet(twoPoints));
    others.client().setDataSet(dataSet(fivePoints));

    TestClient<PCAClient> p;
    REQUIRE(p.client.fit(InputDataSetClientRef("pcaComponentsFitted")).ok());
    CHECK(p.client.dims().value() == 3);
    CHECK(p.client.size().value() == 2);

    p.params.template set<1>(fluid::index(3), nullptr); // numDimensions
    auto transformed =
        p.client.transform(InputDataSetClientRef("pcaComponentsOthers"),
                           DataSetClientRef("pcaComponentsProjected"));
    CHECK_FALSE(transformed.ok());
    CHECK(transformed.message() == LargeDim);

    auto out = std::make_shared<MemoryBufferAdaptor>(1, 1, 44100.0);
    auto transformedPoint =
        p.client.transformPoint(pointBuffer(fivePoints[0]), out);
    CHECK_FALSE(transformedPoint.ok());
    CHECK(transformedPoint.message() == LargeDim);
}

TEST_CASE("PCAClient inverse-transforms what it transforms","[PCAClient]")
{
    // fitted to fewer points than values, it has fewer components than values:
    // the inverse transforms multiplied as many values as the points have by
    // the components, which Eigen asserts against
    auto fittedTo = GENERATE(5, 2);
    auto whiten = GENERATE(0, 1);
    CAPTURE(fittedTo, whiten);
    const Points&      points = fittedTo == 5 ? fivePoints : twoPoints;
    const fluid::index components = fittedTo == 5 ? 3 : 2;

    NamedClient<DataSetClient> fitted("pcaInverseFitted");
    NamedClient<DataSetClient> projected("pcaInverseProjected");
    NamedClient<DataSetClient> back("pcaInverseBack");
    fitted.client().setDataSet(dataSet(points));

    TestClient<PCAClient> p;
    p.params.template set<1>(fluid::index(components), nullptr); // numDimensions
    p.params.template set<2>(fluid::index(whiten), nullptr);
    REQUIRE(p.client.fit(InputDataSetClientRef("pcaInverseFitted")).ok());
    REQUIRE(p.client.size().value() == components);

    SECTION("DataSets")
    {
        REQUIRE(p.client
                    .transform(InputDataSetClientRef("pcaInverseFitted"),
                               DataSetClientRef("pcaInverseProjected"))
                    .ok());
        auto inverse =
            p.client.inverseTransform(InputDataSetClientRef("pcaInverseProjected"),
                                      DataSetClientRef("pcaInverseBack"));
        INFO(inverse.message());
        REQUIRE(inverse.ok());
        DataSet result = back.client().getDataSet();
        REQUIRE(result.size() == fittedTo);
        REQUIRE(result.pointSize() == 3);
        for (std::size_t i = 0; i < points.size(); i++)
            for (std::size_t j = 0; j < 3; j++)
                CHECK_THAT(result.getData()(static_cast<fluid::index>(i),
                                            static_cast<fluid::index>(j)),
                           WithinAbs(points[i][j], 1e-9));
    }
    SECTION("points")
    {
        for (auto& point : points)
        {
            auto projectedPoint = std::make_shared<MemoryBufferAdaptor>(1, 1, 44100.0);
            auto backPoint = std::make_shared<MemoryBufferAdaptor>(1, 1, 44100.0);
            REQUIRE(p.client.transformPoint(pointBuffer(point), projectedPoint).ok());
            auto inverse = p.client.inverseTransformPoint(projectedPoint, backPoint);
            INFO(inverse.message());
            REQUIRE(inverse.ok());
            REQUIRE(backPoint->numFrames() == 3);
            for (fluid::index j = 0; j < 3; j++) // samples are floats
                CHECK_THAT(backPoint->allFrames()(0, j),
                           WithinAbs(point[static_cast<std::size_t>(j)], 1e-5));
        }
    }
}

TEST_CASE("PCAClient refuses to inverse-transform points of more values than it has components","[PCAClient]")
{
    // it read a value for each component, and copied the points into a matrix
    // of as many columns as the points it was fitted to have values, which
    // asserted in debug builds for wider points
    auto fittedTo = GENERATE(2, 5);
    CAPTURE(fittedTo);
    const Points&      points = fittedTo == 5 ? fivePoints : twoPoints;
    const fluid::index components = fittedTo == 5 ? 3 : 2;
    // 2 points of a value more than it has components
    const Points wide(2, std::vector<double>(
                             static_cast<std::size_t>(components + 1), 1.0));

    NamedClient<DataSetClient> fitted("pcaWideFitted");
    NamedClient<DataSetClient> widePoints("pcaWidePoints");
    NamedClient<DataSetClient> back("pcaWideBack");
    fitted.client().setDataSet(dataSet(points));
    widePoints.client().setDataSet(dataSet(wide));

    TestClient<PCAClient> p;
    REQUIRE(p.client.fit(InputDataSetClientRef("pcaWideFitted")).ok());
    REQUIRE(p.client.size().value() == components);
    auto inverse = p.client.inverseTransform(InputDataSetClientRef("pcaWidePoints"),
                                             DataSetClientRef("pcaWideBack"));
    CHECK_FALSE(inverse.ok());
    CHECK(inverse.message() == WrongPointSize);
}

TEST_CASE("PCAClient inverse-transforms points of fewer values than it has components as if padded with zeros","[PCAClient]")
{
    auto fittedTo = GENERATE(2, 5);
    CAPTURE(fittedTo);
    const Points& points = fittedTo == 5 ? fivePoints : twoPoints;
    // points of a value fewer than it has components, and the same with a 0
    const Points narrow =
        fittedTo == 5 ? Points{{1, -2}, {0.5, 3}} : Points{{1}, {-2}};
    const Points padded = fittedTo == 5 ? Points{{1, -2, 0}, {0.5, 3, 0}}
                                        : Points{{1, 0}, {-2, 0}};

    NamedClient<DataSetClient> fitted("pcaNarrowFitted");
    NamedClient<DataSetClient> narrowPoints("pcaNarrowPoints");
    NamedClient<DataSetClient> paddedPoints("pcaNarrowPadded");
    NamedClient<DataSetClient> narrowBack("pcaNarrowBack");
    NamedClient<DataSetClient> paddedBack("pcaNarrowPaddedBack");
    fitted.client().setDataSet(dataSet(points));
    narrowPoints.client().setDataSet(dataSet(narrow));
    paddedPoints.client().setDataSet(dataSet(padded));

    TestClient<PCAClient> p;
    REQUIRE(p.client.fit(InputDataSetClientRef("pcaNarrowFitted")).ok());
    auto inverse = p.client.inverseTransform(InputDataSetClientRef("pcaNarrowPoints"),
                                             DataSetClientRef("pcaNarrowBack"));
    INFO(inverse.message());
    REQUIRE(inverse.ok());
    REQUIRE(p.client
                .inverseTransform(InputDataSetClientRef("pcaNarrowPadded"),
                                  DataSetClientRef("pcaNarrowPaddedBack"))
                .ok());
    DataSet fromNarrow = narrowBack.client().getDataSet();
    DataSet fromPadded = paddedBack.client().getDataSet();
    REQUIRE(fromNarrow.size() == 2);
    REQUIRE(fromNarrow.pointSize() == 3);
    REQUIRE(fromPadded.pointSize() == 3);
    for (fluid::index i = 0; i < 2; i++)
        for (fluid::index j = 0; j < 3; j++)
            CHECK_THAT(fromNarrow.getData()(i, j),
                       WithinAbs(fromPadded.getData()(i, j), 1e-12));
}
