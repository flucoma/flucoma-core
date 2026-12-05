
#define APPROVALS_CATCH2_V3 
#include <ApprovalTests.hpp>
#include <flucoma/data/FluidTensor.hpp> 
#include <flucoma/data/FluidMeta.hpp> 
#include <flucoma/data/FluidDataSet.hpp> 
#include <flucoma/data/FluidJSON.hpp>
#include <catch2/catch_all.hpp> 

#include <array>
#include <vector>
#include <algorithm> 
#include <string> 
#include <random>

using DataSet = fluid::FluidDataSet<std::string, int, 1>; 
using fluid::FluidTensor; 
using fluid::FluidTensorView; 
using fluid::Slice; 

//use a subdir for approval test results 
auto directoryDisposer =
    ApprovalTests::Approvals::useApprovalsSubdirectory("approval_tests");

TEST_CASE("FluidDataSet can be default constructed","[FluidDataSet]")
{
    DataSet d; 
    CHECK(d.initialized() == false); 
    CHECK(d.size() == 0); 
    CHECK(d.dims() == 0); 
    CHECK(d.getIds().size() == 0); 
    CHECK(d.getData().size() == 0); 
}

TEST_CASE("FluidDataSet can be constructed from data","[FluidDataSet]")
{
    FluidTensor<int, 2> points{{0,1,2,3,4},{5,6,7,8,9}}; 
    FluidTensor<std::string,1> labels{"zero","one"}; 

    SECTION("Non-converting")
    {
        DataSet d(labels, points); 
        CHECK(d.initialized() == true); 
        CHECK(d.size() == 2); 
        CHECK(d.dims() == 5); 
        CHECK(d.getIds().size() == 2); 
        CHECK(d.getData().size() == 10);
    } 

    SECTION("Converting")
    {
        FluidTensor<double, 2> float_points(points); 
        
        DataSet d(FluidTensorView<std::string,1>{labels}, 
                  FluidTensorView<const double, 2>{float_points}); 
        CHECK(d.initialized() == true); 
        CHECK(d.size() == 2); 
        CHECK(d.dims() == 5); 
        CHECK(d.getIds().size() == 2); 
        CHECK(d.getData().size() == 10);
        REQUIRE_THAT(d.getData(),Catch::Matchers::RangeEquals(points)); 
    } 

}

TEST_CASE("FluidDataSet can have points added","[FluidDataSet]")
{
    FluidTensor<int, 2> points{{0,1,2,3,4},{5,6,7,8,9}}; 
    FluidTensor<std::string,1> labels{"zero","one"}; 
    DataSet d(5); 

    CHECK(d.add(labels(0),points.row(0)) == true); 

    CHECK(d.size() == 1);
    CHECK(d.initialized() == true); 
    CHECK(d.dims() == 5); 
    REQUIRE_THAT(d.getData(),Catch::Matchers::RangeEquals(points.row(0))); 
    REQUIRE_THAT(d.getIds(),Catch::Matchers::RangeEquals(labels(Slice(0,1))));   

    CHECK(d.add(labels.row(1),points.row(1)) == true); 

    CHECK(d.size() == 2);
    CHECK(d.initialized() == true); 
    CHECK(d.dims() == 5); 
    REQUIRE_THAT(d.getData(),Catch::Matchers::RangeEquals(points)); 

    REQUIRE_THAT(d.getIds(),Catch::Matchers::RangeEquals(labels));   
}

TEST_CASE("FluidDataSet can have points retreived","[FluidDataSet]")
{
    FluidTensor<int, 2> points{{0,1,2,3,4},{5,6,7,8,9}}; 
    FluidTensor<std::string,1> labels{"zero","one"}; 
    DataSet d(5); 

    d.add(labels(0),points.row(0)); 
    d.add(labels(1),points.row(1)); 
    FluidTensor<int, 1> output{-1,-1,-1,-1,-1}; 

    CHECK(d.get(labels(0),output) == true); 
    REQUIRE_THAT(output,Catch::Matchers::RangeEquals(points.row(0))); 

    CHECK(d.get(labels(1),output) == true); 
    REQUIRE_THAT(output,Catch::Matchers::RangeEquals(points.row(1))); 

    CHECK(d.get("two",output) == false); 
    //output should be unchanged
    REQUIRE_THAT(output,Catch::Matchers::RangeEquals(points.row(1))); 
}

TEST_CASE("FluidDataSet can have points updated","[FluidDataSet]")
{
    FluidTensor<int, 2> points{{0,1,2,3,4},{5,6,7,8,9}}; 
    FluidTensor<std::string,1> labels{"zero","one"}; 
    DataSet d(5); 

    d.add(labels(0),points.row(0)); 
    CHECK(d.update(labels(0),points.row(1)) == true); 
    
    CHECK(d.update(labels(1),points.row(1)) == false); 

    FluidTensor<int, 1> output{-1,-1,-1,-1,-1}; 
    d.get(labels(0),output); 
    
    REQUIRE_THAT(output,Catch::Matchers::RangeEquals(points.row(1))); 
}

TEST_CASE("FluidDataSet can have points removed","[FluidDataSet]")
{
    FluidTensor<int, 2> points{{0,1,2,3,4},{5,6,7,8,9}}; 
    FluidTensor<std::string,1> labels{"zero","one"}; 
    DataSet d(5); 
    FluidTensor<int, 1> output{-1,-1,-1,-1,-1}; 

    d.add(labels(0),points.row(0)); 
    CHECK(d.remove(labels(0)) == true); 
    CHECK(d.remove(labels(0)) == false); 
    CHECK(d.initialized() == false); 
    CHECK(d.size() == 0); 
    CHECK(d.dims() == 5); //harrumph
    CHECK(d.getIds().size() == 0); 
    CHECK(d.getData().size() == 0); 
    CHECK(d.update(labels(0),points.row(0)) == false); 
    CHECK(d.get(labels(0),output) == false); 

    CHECK(d.add(labels(0),points.row(0)) == true); 
    CHECK(d.add(labels(1),points.row(1)) == true); 
    CHECK(d.remove(labels(0)) == true); 
    CHECK(d.size() == 1); 
    CHECK(d.dims() == 5); //harrumph
    CHECK(d.getIds().size() == 1); 
    CHECK(d.getData().size() == 5); 
    CHECK(d.update(labels(0),points.row(0)) == false); 
    CHECK(d.get(labels(0),output) == false);
}

TEST_CASE("FluidDataSet survives a round trip through JSON","[FluidDataSet]")
{
    FluidTensor<int, 2> points{{0,1,2,3,4},{5,6,7,8,9}};
    FluidTensor<std::string,1> labels{"zero","one"};
    DataSet src(labels, points);
    nlohmann::json j = src;

    // as DataClient::read() and load() do
    REQUIRE(fluid::check_json(j, src));
    auto dst = j.get<DataSet>();
    CHECK(dst.size() == 2);
    CHECK(dst.dims() == 5);

    FluidTensor<int, 1> output(5);
    CHECK(dst.get(labels(0),output) == true);
    REQUIRE_THAT(output,Catch::Matchers::RangeEquals(points.row(0)));
    CHECK(dst.get(labels(1),output) == true);
    REQUIRE_THAT(output,Catch::Matchers::RangeEquals(points.row(1)));
}

TEST_CASE("FluidDataSet survives a round trip through JSON when empty","[FluidDataSet]")
{
    DataSet src(5);
    nlohmann::json j = src;

    // as DataClient::read() and load() do
    REQUIRE(fluid::check_json(j, src));
    auto dst = j.get<DataSet>();
    CHECK(dst.size() == 0);
    CHECK(dst.dims() == 5);
}

TEST_CASE("FluidDataSet loads JSON without \"data\" as empty","[FluidDataSet]")
{
    // as to_json wrote a DataSet with no points before it always wrote "data"
    nlohmann::json j{{"cols", 3}};

    // as DataClient::read() and load() do
    REQUIRE(fluid::check_json(j, DataSet()));
    auto d = j.get<DataSet>();
    CHECK(d.size() == 0);
    CHECK(d.dims() == 3);
}

TEST_CASE("FluidDataSet refuses JSON without numeric \"cols\" or with \"data\" that isn't an object","[FluidDataSet]")
{
    using json = nlohmann::json;
    auto j = GENERATE(json{{"data", json::object()}},
                      json{{"cols", "3"}, {"data", json::object()}},
                      json{{"cols", 3}, {"data", json::array()}},
                      json{{"cols", 3}, {"data", nullptr}},
                      json::array(), json(3));
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::check_json(j, DataSet()));
}

TEST_CASE("FluidDataSet loads JSON with a point given as an object without throwing","[FluidDataSet]")
{
    // a point is an array of values, or for one value the value itself: one
    // given as an object is malformed, which mustn't throw, whatever the width
    auto cols = GENERATE(0, 1, 2);
    CAPTURE(cols);
    const std::vector<int> sevens(static_cast<std::size_t>(cols), 7);
    nlohmann::json j{{"cols", cols}};
    j["data"]["a"] = sevens;
    j["data"]["b"] = {{"k", 1}};

    REQUIRE(fluid::check_json(j, DataSet()));
    DataSet d;
    REQUIRE_NOTHROW(j.get_to(d));
    FluidTensor<int, 1> a(cols);
    CHECK(d.get("a", a));
    CHECK_THAT(a, Catch::Matchers::RangeEquals(sevens));
}

TEST_CASE("FluidDataSet prints consistent summaries for approval","[FluidDataSet]")
{
    using namespace ApprovalTests; 

    SECTION("small")
    {
        FluidTensor<int, 2> points{{0,1,2,3,4},{5,6,7,8,9}}; 
        FluidTensor<std::string,1> labels{"zero","one"}; 

        DataSet d(labels, points); 

        Approvals::verify(d.print());
    }

    SECTION("bigger"){
        FluidTensor<int, 2> points(100,100); 
        std::iota(points.begin(), points.end(),0); 
        FluidTensor<std::string,1> labels(100); 
        std::transform(labels.begin(),labels.end(),labels.begin(), 
        [n=0](std::string s)mutable {
            return std::to_string(n); 
        }); 

        DataSet d(labels, points); 

        Approvals::verify(d.print()); 
    }
}

TEST_CASE("checkIDs works as expected")
{
  using fluid::index;
  FluidTensor<index, 1> d(100);
  std::iota(d.begin(), d.end(), 0);
  using DS = fluid::FluidDataSet<index, index, 1>;

  DS src(d, FluidTensorView<index, 2>(d).transpose());

  SECTION("No False Postives")
  {
    DS   tgt(src);
    auto missing = src.checkIDs(tgt);
    CHECK(missing.size() == 0);
  }

  SECTION("Order insensitive")
  {
    std::vector<index> idx(100);
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), std::mt19937(std::random_device()()));
    FluidTensor<index, 1> shuffled(100);
    // shuffled <<= idx;
    std::copy(idx.begin(), idx.end(), shuffled.begin());
    DS   tgt(shuffled, FluidTensorView<index, 2>(shuffled).transpose());
    auto missing = src.checkIDs(tgt);
    CHECK(missing.size() == 0);
    SECTION("Finds random deletions")
    {
      auto chop = shuffled(Slice(0, 50));
      auto remain = shuffled(Slice(50, 50));

      DS tgt_snip(remain, FluidTensorView<index, 2>(remain).transpose());

      auto missing = src.checkIDs(tgt_snip);

      std::vector<index> expected(50);
      std::copy(chop.begin(), chop.end(), expected.begin());
      std::sort(expected.begin(), expected.end());
      std::sort(missing.begin(), missing.end());
      CHECK_THAT(missing, Catch::Matchers::Equals(expected));
    }
  }
}