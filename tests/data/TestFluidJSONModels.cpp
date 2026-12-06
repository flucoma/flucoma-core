#include <catch2/catch_all.hpp>
#include <flucoma/algorithms/public/KDTree.hpp>
#include <flucoma/algorithms/public/LabelSetEncoder.hpp>
#include <flucoma/data/FluidDataSet.hpp>
#include <flucoma/data/FluidJSON.hpp>
#include <flucoma/data/FluidTensor.hpp>

#include <cstddef>
#include <cstring>
#include <new>
#include <string>
#include <type_traits>
#include <vector>

using json = nlohmann::json;
using fluid::FluidTensor;
using fluid::algorithm::KDTree;
using fluid::client::mlpclassifier::MLPClassifierData;

// Points a, b and c of 2 values: {0, 1}, {2, 3} and {4, 5}
static DataSet threePoints()
{
    DataSet points(2);
    FluidTensor<double, 1> point(2);
    const std::vector<std::string> ids{"a", "b", "c"};
    for (std::size_t i = 0; i < ids.size(); i++)
    {
        point(0) = 2.0 * static_cast<double>(i);
        point(1) = 2.0 * static_cast<double>(i) + 1;
        points.add(ids[i], point);
    }
    return points;
}

// j through text, as DataClient::write() and read() take it
static json throughText(const json& j) { return json::parse(j.dump()); }

TEST_CASE("KDTree JSON of a fitted tree loads the same tree","[KDTree]")
{
    json j = throughText(json(KDTree(threePoints())));
    REQUIRE(fluid::algorithm::check_json(j, KDTree()));
    auto loaded = j.get<KDTree>();
    CHECK(loaded.initialized());
    CHECK(loaded.size() == 3);
    CHECK(loaded.dims() == 2);
    CHECK(json(loaded) == j);
}

TEST_CASE("KDTree JSON of an unfitted or cleared tree loads as an unfitted tree","[KDTree]")
{
    // KDTree() and clear() leave a tree of no points, whose "tree" and "data"
    // are written as null
    KDTree cleared(threePoints());
    cleared.clear();
    auto j = throughText(GENERATE_COPY(json(KDTree()), json(cleared)));
    CAPTURE(j.dump());
    REQUIRE(fluid::algorithm::check_json(j, KDTree()));
    auto loaded = j.get<KDTree>();
    CHECK_FALSE(loaded.initialized());
    CHECK(loaded.size() == 0);
    CHECK(loaded.dims() == 0);
}

TEST_CASE("KDTree JSON of no points given as empty arrays loads as an unfitted tree","[KDTree]")
{
    // from_json read it as a tree whose root is past the end of its data
    auto j = json::parse(R"({"rows":0,"cols":0,"tree":[],"data":[],"ids":[]})");
    REQUIRE(fluid::algorithm::check_json(j, KDTree()));
    auto loaded = j.get<KDTree>();
    CHECK_FALSE(loaded.initialized());
    CHECK(loaded.size() == 0);
}

TEST_CASE("KDTree JSON of no points refuses points in it","[KDTree]")
{
    auto j = GENERATE(
        json::parse(R"({"rows":0,"cols":2,"tree":[[-1,-1]],"data":[[1,2]],"ids":["a"]})"),
        json::parse(R"({"rows":0,"cols":2,"tree":null,"data":[[1,2]],"ids":[]})"),
        json::parse(R"({"rows":0,"cols":0,"tree":null,"data":null,"ids":["a"]})"),
        json::parse(R"({"rows":0,"cols":0,"tree":null,"data":null})"));
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::algorithm::check_json(j, KDTree()));
}

TEST_CASE("KDTree JSON refuses rows and cols that aren't whole numbers","[KDTree]")
{
    json j = throughText(json(KDTree(threePoints())));
    auto key = GENERATE(as<std::string>{}, "rows", "cols");
    auto value = GENERATE(json(-1), json(0.5), json(1e300), json("3"));
    j[key] = value;
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::algorithm::check_json(j, KDTree()));
}

TEST_CASE("KDTree JSON refuses points ids and trees that don't make the tree it describes","[KDTree]")
{
    // from_json read short or missing points with the previous one's values
    // or past the end of the data, and followed children wherever they led
    const json fitted = throughText(json(KDTree(threePoints())));
    REQUIRE(fitted["tree"] == json::parse("[[1,2],[-1,-1],[-1,-1]]")); // b; a, c
    auto j = fitted;
    auto edit = GENERATE(as<std::string>{}, "a point fewer", "a short point",
                         "a long point", "a value that isn't a number",
                         "a point that isn't an array", "cols past the points",
                         "no cols", "a repeated id", "a child before its parent",
                         "a child past the last point", "a child of two parents",
                         "a point without a parent", "a child that isn't whole",
                         "a point of one child", "a tree that isn't an array");
    CAPTURE(edit);
    if (edit == "a point fewer") j["data"].erase(2);
    else if (edit == "a short point") j["data"][0] = json::array({2.0});
    else if (edit == "a long point") j["data"][0] = json::array({2.0, 3.0, 4.0});
    else if (edit == "a value that isn't a number") j["data"][0][0] = "2";
    else if (edit == "a point that isn't an array") j["data"][0] = json::object({{"x", 2}});
    else if (edit == "cols past the points") j["cols"] = 3;
    else if (edit == "no cols")
    {
        j["cols"] = 0;
        for (auto& point : j["data"]) point = json::array();
    }
    else if (edit == "a repeated id") j["ids"][2] = j["ids"][1];
    else if (edit == "a child before its parent") j["tree"][1][0] = 0;
    else if (edit == "a child past the last point") j["tree"][0][1] = 3;
    else if (edit == "a child of two parents") j["tree"][0] = json::array({1, 1});
    else if (edit == "a point without a parent") j["tree"][0][1] = -1;
    else if (edit == "a child that isn't whole") j["tree"][0][1] = 1.5;
    else if (edit == "a point of one child") j["tree"][1] = json::array({-1});
    else j["tree"] = fitted["tree"].dump();
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::algorithm::check_json(j, KDTree()));
}

TEST_CASE("KDTree JSON may hold null for NaN values","[KDTree]")
{
    // as nlohmann::json writes NaN and infinities
    auto j = throughText(json(KDTree(threePoints())));
    j["data"][1][0] = nullptr;
    REQUIRE(fluid::algorithm::check_json(j, KDTree()));
    CHECK(j.get<KDTree>().size() == 3);
}

// The JSON of a tree of n points of 1 value, each but the last with a single
// child, the next: n levels deep
static json chainTree(fluid::index n)
{
    json j{{"rows", n}, {"cols", 1}};
    for (fluid::index i = 0; i < n; i++)
    {
        j["data"].push_back(json::array({static_cast<double>(i)}));
        j["ids"].push_back(std::to_string(i));
        j["tree"].push_back(json::array({-1, i + 1 < n ? i + 1 : -1}));
    }
    return j;
}

TEST_CASE("KDTree JSON may describe a tree of at most 64 levels","[KDTree]")
{
    // unflatten(), flatten() and kNearest() recurse through them: a tree
    // written by hand could be deep enough to overflow the stack
    auto deepest = chainTree(64);
    REQUIRE(fluid::algorithm::check_json(deepest, KDTree()));
    auto loaded = deepest.get<KDTree>();
    CHECK(loaded.size() == 64);
    CHECK(json(loaded) == deepest);
    CHECK_FALSE(fluid::algorithm::check_json(chainTree(65), KDTree()));
}

// An encoder of the given labels
static LabelSetEncoder encoderOf(const std::vector<std::string>& labels)
{
    FluidTensor<std::string, 1> tensor(fluid::asSigned(labels.size()));
    for (std::size_t i = 0; i < labels.size(); i++) tensor(fluid::asSigned(i)) = labels[i];
    LabelSetEncoder encoder;
    encoder.init(tensor);
    return encoder;
}

TEST_CASE("LabelSetEncoder JSON of labels loads the same labels","[LabelSetEncoder]")
{
    // its check refused any JSON
    json j = throughText(json(encoderOf({"x", "y", "z"})));
    REQUIRE(fluid::algorithm::check_json(j, LabelSetEncoder()));
    auto loaded = j.get<LabelSetEncoder>();
    CHECK(loaded.initialized());
    CHECK(loaded.numLabels() == 3);
    CHECK(loaded.encodeIndex("y") == 1);
    CHECK(json(loaded) == j);
}

TEST_CASE("LabelSetEncoder JSON of no labels loads as an unfitted encoder","[LabelSetEncoder]")
{
    json j = throughText(json(LabelSetEncoder()));
    REQUIRE(fluid::algorithm::check_json(j, LabelSetEncoder()));
    auto encoder = encoderOf({"x", "y", "z"});
    j.get_to(encoder); // from_json may be given a fitted encoder
    CHECK_FALSE(encoder.initialized());
    CHECK(encoder.numLabels() == 0);
    CHECK(encoder.encodeIndex("x") == -1);
}

TEST_CASE("LabelSetEncoder JSON refuses labels that aren't rows different strings","[LabelSetEncoder]")
{
    const json fitted = throughText(json(encoderOf({"x", "y", "z"})));
    auto j = fitted;
    auto edit = GENERATE(as<std::string>{}, "a label fewer", "a label more",
                         "a repeated label", "a label that isn't a string",
                         "labels that aren't an array", "rows that aren't whole",
                         "no rows of labels", "no labels");
    CAPTURE(edit);
    if (edit == "a label fewer") j["labels"].erase(2);
    else if (edit == "a label more") j["labels"].push_back("w");
    else if (edit == "a repeated label") j["labels"][2] = "x";
    else if (edit == "a label that isn't a string") j["labels"][2] = 3;
    else if (edit == "labels that aren't an array") j["labels"] = fitted["labels"].dump();
    else if (edit == "rows that aren't whole") j["rows"] = 2.5;
    else if (edit == "no rows of labels") j["rows"] = 0;
    else j.erase("labels");
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::algorithm::check_json(j, LabelSetEncoder()));
}

