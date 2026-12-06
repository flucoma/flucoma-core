#include <catch2/catch_all.hpp>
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

