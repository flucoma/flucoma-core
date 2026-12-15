#include <catch2/catch_all.hpp>
#include <flucoma/algorithms/public/PCA.hpp>
#include <flucoma/data/FluidIndex.hpp>
#include <flucoma/data/FluidTensor.hpp>
#include <cstddef>
#include <cstring>
#include <new>
#include <vector>

using Catch::Matchers::WithinAbs;
using fluid::asSigned;
using fluid::RealMatrix;
using fluid::RealVector;
using fluid::algorithm::PCA;
using Points = std::vector<std::vector<double>>;

// 2 points of 3 values: a PCA fitted to them has 2 components
static const Points twoPoints{{1, 2, 4}, {3, 1, 0}};

// 5 points of 3 values, not in a plane: a PCA fitted to them has 3 components
static const Points fivePoints{
    {1, 2, 4}, {3, 1, 0}, {0, 5, 2}, {2, 2, 2}, {4, 0, 3}};

// The points, a row each, padded with zeros to cols values
static RealMatrix matrixOf(const Points& points, fluid::index cols)
{
  RealMatrix result(asSigned(points.size()), cols);
  for (std::size_t i = 0; i < points.size(); i++)
    for (std::size_t j = 0; j < points[i].size(); j++)
      result(asSigned(i), asSigned(j)) = points[i][j];
  return result;
}

TEST_CASE("PCA inverse-transforms what it transforms, padded with zeros to as "
          "many values as it was fitted to",
          "[PCA]")
{
  // fitted to fewer points than values, it has fewer components than values:
  // the inverse transforms multiplied as many values as PCAClient pads the
  // points to, as many as it was fitted to, by its components, which Eigen
  // asserts against
  auto fittedTo = GENERATE(5, 2);
  auto whiten = GENERATE(false, true);
  CAPTURE(fittedTo, whiten);
  const Points& points = fittedTo == 5 ? fivePoints : twoPoints;
  RealMatrix    input = matrixOf(points, 3);
  PCA           pca;
  pca.init(input);
  REQUIRE(pca.dims() == 3);
  REQUIRE(pca.size() == (fittedTo == 5 ? 3 : 2));
  const fluid::index n = input.rows();
  const fluid::index k = pca.size();

  SECTION("matrices")
  {
    RealMatrix projected(n, k), padded(n, 3), back(n, 3);
    pca.process(input, projected, k, whiten);
    for (fluid::index i = 0; i < n; i++)
      for (fluid::index j = 0; j < k; j++) padded(i, j) = projected(i, j);
    pca.inverseProcess(padded, back, whiten);
    for (fluid::index i = 0; i < n; i++)
      for (fluid::index j = 0; j < 3; j++)
        CHECK_THAT(back(i, j), WithinAbs(input(i, j), 1e-9));
  }
  SECTION("frames")
  {
    for (fluid::index i = 0; i < n; i++)
    {
      RealVector point(3), projected(k), padded(3), back(3);
      point <<= input.row(i); // processFrame() takes the mean from it in place
      pca.processFrame(point, projected, k, whiten);
      for (fluid::index j = 0; j < k; j++) padded(j) = projected(j);
      pca.inverseProcessFrame(padded, back, whiten);
      for (fluid::index j = 0; j < 3; j++)
        CHECK_THAT(back(j), WithinAbs(input(i, j), 1e-9));
    }
  }
}

TEST_CASE("PCA inverse-transforms points of fewer values than it has "
          "components as if padded with zeros",
          "[PCA]")
{
  // the inverse transforms multiplied as many values as the points have by
  // all its components, which Eigen asserts against
  auto fittedTo = GENERATE(5, 2);
  auto whiten = GENERATE(false, true);
  CAPTURE(fittedTo, whiten);
  RealMatrix input = matrixOf(fittedTo == 5 ? fivePoints : twoPoints, 3);
  PCA        pca;
  pca.init(input);
  // 2 points of a value fewer than it has components
  const Points narrowPoints =
      fittedTo == 5 ? Points{{1, -2}, {0.5, 3}} : Points{{1}, {-2}};
  RealMatrix narrow = matrixOf(narrowPoints, pca.size() - 1);
  RealMatrix padded = matrixOf(narrowPoints, 3);

  SECTION("matrices")
  {
    RealMatrix fromNarrow(2, 3), fromPadded(2, 3);
    pca.inverseProcess(narrow, fromNarrow, whiten);
    pca.inverseProcess(padded, fromPadded, whiten);
    for (fluid::index i = 0; i < 2; i++)
      for (fluid::index j = 0; j < 3; j++)
        CHECK_THAT(fromNarrow(i, j), WithinAbs(fromPadded(i, j), 1e-12));
  }
  SECTION("frames")
  {
    for (fluid::index i = 0; i < 2; i++)
    {
      RealVector fromNarrow(3), fromPadded(3);
      pca.inverseProcessFrame(narrow.row(i), fromNarrow, whiten);
      pca.inverseProcessFrame(padded.row(i), fromPadded, whiten);
      for (fluid::index j = 0; j < 3; j++)
        CHECK_THAT(fromNarrow(j), WithinAbs(fromPadded(j), 1e-12));
    }
  }
}

TEST_CASE("An unfitted PCA has no data points", "[PCA]")
{
  // a client's PCA is default-initialized, which left its number of points
  // as whatever its memory held, as here, and to_json() writes it as its
  // "numpoints"
  alignas(PCA) unsigned char memory[sizeof(PCA)];
  std::memset(memory, 0x5a, sizeof(memory));
  auto         pca = new (memory) PCA;
  fluid::index numPoints = pca->getNumDataPoints();
  pca->~PCA();
  CHECK(numPoints == 0);
}
