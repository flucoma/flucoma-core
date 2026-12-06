
#define APPROVALS_CATCH2_V3 
#include <ApprovalTests.hpp>
#include <flucoma/data/FluidTensor.hpp> 
#include <flucoma/data/FluidMeta.hpp> 
#include <flucoma/data/FluidDataSet.hpp> 
#include <flucoma/data/FluidJSON.hpp>
#include <catch2/catch_all.hpp> 

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include <algorithm> 
#include <string> 
#include <random>

using DataSet = fluid::FluidDataSet<std::string, int, 1>; 
using LabelSet = fluid::FluidDataSet<std::string, std::string, 1>;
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

TEST_CASE("FluidDataSet reads NaN and infinities back as NaN","[FluidDataSet]")
{
    // nlohmann::json writes them as null: from_json read a point holding one
    // as the previous point's values (here a's)
    using Doubles = fluid::FluidDataSet<std::string, double, 1>;
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf = std::numeric_limits<double>::infinity();
    Doubles src(3);
    FluidTensor<double, 1> a{1, 2, 3}, b{nan, inf, -inf}, c{4, nan, 6};
    src.add("a", a);
    src.add("b", b);
    src.add("c", c);

    // through text, as DataClient's write() and read() go
    auto j = nlohmann::json::parse(nlohmann::json(src).dump());
    REQUIRE(fluid::check_json(j, Doubles()));
    auto dst = j.get<Doubles>();

    FluidTensor<double, 1> point(3);
    REQUIRE(dst.get("a", point));
    CHECK_THAT(point, Catch::Matchers::RangeEquals(a));
    REQUIRE(dst.get("b", point));
    CHECK(std::isnan(point(0)));
    CHECK(std::isnan(point(1)));
    CHECK(std::isnan(point(2)));
    REQUIRE(dst.get("c", point));
    CHECK(point(0) == 4);
    CHECK(std::isnan(point(1)));
    CHECK(point(2) == 6);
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

TEST_CASE("FluidDataSet refuses JSON without points whose \"cols\" isn't a whole number from 0 to 16777216","[FluidDataSet]")
{
    using json = nlohmann::json;
    // negative, fractional, past 2^24, past what an index holds: as signed,
    // unsigned and floating-point JSON numbers
    auto cols = GENERATE(json(-1), json(-0.5), json(3.5), json((1 << 24) + 1),
                         json::parse("16777217"), json(1e300),
                         json(std::numeric_limits<std::uint64_t>::max()));
    auto withData = GENERATE(false, true);
    json j{{"cols", cols}};
    if (withData) j["data"] = json::object();
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::check_json(j, DataSet()));
}

TEST_CASE("FluidDataSet loads JSON without points whose \"cols\" is a whole number from 0 to 16777216","[FluidDataSet]")
{
    using json = nlohmann::json;
    auto cols = GENERATE(json(0), json(3.0), json::parse("16777216"));
    auto withData = GENERATE(false, true);
    json j{{"cols", cols}};
    if (withData) j["data"] = json::object();
    CAPTURE(j.dump());

    // as DataClient::read() and load() do
    REQUIRE(fluid::check_json(j, DataSet()));
    auto d = j.get<DataSet>();
    CHECK(d.size() == 0);
    CHECK(d.dims() == cols.get<fluid::index>());
}

TEST_CASE("FluidDataSet JSON with points may be wider than 16777216","[FluidDataSet]")
{
    // as a set made from a buffer of more than 2^24 frames is written: its
    // points hold the values "cols" says, so the file itself holds them. With
    // the largest "cols" of a set without points lowered to 2, a set of
    // 3-value points passes, and sets of width 3 without points still don't.
    using json = nlohmann::json;
    auto withPoints = json::parse(R"({"cols":3,"data":{"a":[1,2,3]}})");
    CHECK(fluid::impl::checkDataJSON(withPoints, 2));
    CHECK_FALSE(fluid::impl::checkDataJSON(json::parse(R"({"cols":3,"data":{}})"), 2));
    CHECK_FALSE(fluid::impl::checkDataJSON(json::parse(R"({"cols":3})"), 2));
    CHECK(fluid::impl::checkDataJSON(json::parse(R"({"cols":2,"data":{}})"), 2));

    // its "cols" is still a whole number an index holds
    auto cols = GENERATE(json(-1), json(3.5), json(1e300),
                         json(std::numeric_limits<std::uint64_t>::max()));
    withPoints["cols"] = cols;
    CAPTURE(withPoints.dump());
    CHECK_FALSE(fluid::impl::checkDataJSON(withPoints, 2));
}

TEST_CASE("LabelSets refuse JSON whose \"cols\" isn't 1 (or 0 with no labels)","[FluidDataSet]")
{
    // LabelSetClient reads and writes a single label per id
    using json = nlohmann::json;
    auto j = GENERATE(json::parse(R"({"cols":2,"data":{"a":["x","y"]}})"),
                      json::parse(R"({"cols":0,"data":{"a":[]}})"),
                      json::parse(R"({"cols":3})"));
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::check_json(j, LabelSet()));
}

TEST_CASE("LabelSets load JSON whose \"cols\" is 1 (or 0 with no labels)","[FluidDataSet]")
{
    using json = nlohmann::json;
    auto j = GENERATE(json::parse(R"({"cols":1,"data":{"a":["x"]}})"),
                      json::parse(R"({"cols":1})"),
                      json::parse(R"({"cols":0,"data":{}})"), // as an unused
                      json::parse(R"({"cols":0})"));          // LabelSetClient writes
    CAPTURE(j.dump());

    // as DataClient::read() and load() do
    REQUIRE(fluid::check_json(j, LabelSet()));
    auto d = j.get<LabelSet>();
    CHECK(d.size() == (j.contains("data") ? fluid::asSigned(j["data"].size()) : 0));
}

TEST_CASE("FluidDataSet refuses JSON with a point that isn't \"cols\" values","[FluidDataSet]")
{
    // a point is an array of "cols" numbers, as to_json writes it: from_json
    // read any other short, or not at all, leaving it the previous point's
    // values (here a's)
    using json = nlohmann::json;
    auto point = GENERATE(as<std::string>{}, "[1]", "[]", "[1,2,3]",
                          R"(["a","b"])", R"([1,"b"])", "null", "true",
                          R"({"k":1})", "5", "[[1,2]]");
    json j{{"cols", 2}};
    j["data"]["a"] = {1, 2};
    j["data"]["b"] = json::parse(point);
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::check_json(j, DataSet()));
}

TEST_CASE("FluidDataSet takes null for NaN in points of floating-point values only","[FluidDataSet]")
{
    // as nlohmann::json writes NaN in an array; a bare null, which from_json
    // reads as no value, isn't a point
    using Doubles = fluid::FluidDataSet<std::string, double, 1>;
    using json = nlohmann::json;
    auto j = json::parse(R"({"cols":2,"data":{"a":[1,null]}})");
    CHECK(fluid::check_json(j, Doubles()));
    CHECK_FALSE(fluid::check_json(j, DataSet())); // of ints
    CHECK(fluid::check_json(json::parse(R"({"cols":1,"data":{"a":[null]}})"),
                            Doubles()));
    CHECK_FALSE(fluid::check_json(json::parse(R"({"cols":1,"data":{"a":null}})"),
                                  Doubles()));
}

TEST_CASE("LabelSets refuse JSON with a label that isn't a string","[FluidDataSet]")
{
    using json = nlohmann::json;
    auto label = GENERATE(as<std::string>{}, "[5]", "5", "[]", R"(["x","y"])",
                          "null", R"({"k":"x"})");
    json j{{"cols", 1}};
    j["data"]["a"] = {"x"};
    j["data"]["b"] = json::parse(label);
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::check_json(j, LabelSet()));
}

TEST_CASE("FluidDataSet loads JSON with points of \"cols\" values (or for one value the value itself)","[FluidDataSet]")
{
    using json = nlohmann::json;

    // as DataClient::read() and load() do
    SECTION("numbers")
    {
        auto j = json::parse(R"({"cols":1,"data":{"a":5,"b":[6]}})");
        REQUIRE(fluid::check_json(j, DataSet()));
        auto d = j.get<DataSet>();
        FluidTensor<int, 1> point(1);
        CHECK(d.get("a", point));
        CHECK(point(0) == 5);
        CHECK(d.get("b", point));
        CHECK(point(0) == 6);
    }

    SECTION("labels")
    {
        auto j = json::parse(R"({"cols":1,"data":{"a":"x","b":["y"]}})");
        REQUIRE(fluid::check_json(j, LabelSet()));
        auto d = j.get<LabelSet>();
        FluidTensor<std::string, 1> label(1);
        CHECK(d.get("a", label));
        CHECK(label(0) == "x");
        CHECK(d.get("b", label));
        CHECK(label(0) == "y");
    }

    SECTION("no values")
    {
        auto j = json::parse(R"({"cols":0,"data":{"a":[],"b":[]}})");
        REQUIRE(fluid::check_json(j, DataSet()));
        auto d = j.get<DataSet>();
        CHECK(d.size() == 2);
    }
}

TEST_CASE("FluidDataSet refuses JSON with a point given as an object (and from_json doesn't throw on it)","[FluidDataSet]")
{
    // check_json refuses such a file, but from_json, called directly, mustn't
    // throw on it, whatever the width
    auto cols = GENERATE(0, 1, 2);
    CAPTURE(cols);
    const std::vector<int> sevens(static_cast<std::size_t>(cols), 7);
    nlohmann::json j{{"cols", cols}};
    j["data"]["a"] = sevens;
    j["data"]["b"] = {{"k", 1}};

    CHECK_FALSE(fluid::check_json(j, DataSet()));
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