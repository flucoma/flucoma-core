#include <catch2/catch_all.hpp>
#include <flucoma/algorithms/public/KDTree.hpp>
#include <flucoma/algorithms/public/KMeans.hpp>
#include <flucoma/algorithms/public/LabelSetEncoder.hpp>
#include <flucoma/algorithms/public/MLP.hpp>
#include <flucoma/algorithms/public/Normalization.hpp>
#include <flucoma/algorithms/public/PCA.hpp>
#include <flucoma/algorithms/public/RobustScaling.hpp>
#include <flucoma/algorithms/public/SKMeans.hpp>
#include <flucoma/algorithms/public/Standardization.hpp>
#include <flucoma/algorithms/public/UMAP.hpp>
#include <flucoma/clients/nrt/MLPClassifierClient.hpp>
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
using fluid::algorithm::KMeans;
using fluid::algorithm::LabelSetEncoder;
using fluid::algorithm::MLP;
using fluid::algorithm::Normalization;
using fluid::algorithm::PCA;
using fluid::algorithm::RobustScaling;
using fluid::algorithm::SKMeans;
using fluid::algorithm::Standardization;
using fluid::algorithm::UMAP;
using DataSet = fluid::FluidDataSet<std::string, double, 1>;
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

// A model of 2 means of 3 values
template <typename Model>
static Model twoMeans()
{
    fluid::RealMatrix means(2, 3);
    for (fluid::index i = 0; i < 2; i++)
        for (fluid::index j = 0; j < 3; j++)
            means(i, j) = static_cast<double>(3 * i + j) / 8;
    Model model;
    model.setMeans(means);
    return model;
}

TEMPLATE_TEST_CASE("KMeans JSON of fitted means loads the same means","[KMeans]",
                   KMeans, SKMeans)
{
    json j = throughText(json(twoMeans<TestType>()));
    REQUIRE(fluid::algorithm::check_json(j, TestType()));
    auto loaded = j.get<TestType>();
    CHECK(loaded.initialized());
    CHECK(loaded.size() == 2);
    CHECK(loaded.dims() == 3);
    CHECK(json(loaded) == j);
}

TEMPLATE_TEST_CASE("KMeans JSON of an unfitted model loads as an unfitted model",
                   "[KMeans]", KMeans, SKMeans)
{
    // an unfitted model has no means, which to_json writes as null
    auto j = GENERATE(throughText(json(TestType())),
                      json::parse(R"({"rows":0,"cols":0,"means":[]})"));
    CAPTURE(j.dump());
    REQUIRE(fluid::algorithm::check_json(j, TestType()));
    auto model = twoMeans<TestType>();
    j.get_to(model); // from_json may be given a fitted model
    CHECK_FALSE(model.initialized());
    CHECK(model.size() == 0);
    CHECK(model.dims() == 0);
}

TEMPLATE_TEST_CASE("KMeans JSON refuses means that aren't rows means of cols values",
                   "[KMeans]", KMeans, SKMeans)
{
    // from_json made as many means as there were, as wide as the first one,
    // and gave a short one the previous one's values
    const json fitted = throughText(json(twoMeans<TestType>()));
    auto j = fitted;
    auto edit = GENERATE(as<std::string>{}, "a mean fewer", "a mean more",
                         "a short mean", "a long mean", "cols past the means",
                         "a value that isn't a number", "a mean that isn't an array",
                         "means that aren't an array", "rows that aren't whole",
                         "cols that aren't whole", "no rows of means", "no means");
    CAPTURE(edit);
    if (edit == "a mean fewer") j["means"].erase(1);
    else if (edit == "a mean more") j["means"].push_back(j["means"][0]);
    else if (edit == "a short mean") j["means"][1].erase(2);
    else if (edit == "a long mean") j["means"][1].push_back(1.0);
    else if (edit == "cols past the means") j["cols"] = 4;
    else if (edit == "a value that isn't a number") j["means"][1][0] = "1";
    else if (edit == "a mean that isn't an array") j["means"][1] = json::object({{"x", 1}});
    else if (edit == "means that aren't an array") j["means"] = fitted["means"].dump();
    else if (edit == "rows that aren't whole") j["rows"] = 1.5;
    else if (edit == "cols that aren't whole") j["cols"] = -3;
    else if (edit == "no rows of means") j["rows"] = 0;
    else j.erase("means");
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::algorithm::check_json(j, TestType()));
}

TEMPLATE_TEST_CASE("KMeans JSON may hold means of no values","[KMeans]",
                   KMeans, SKMeans)
{
    // as a model fitted to a DataSet of points of no values writes it
    fluid::RealMatrix means(2, 0);
    TestType model;
    model.setMeans(means);
    json j = throughText(json(model));
    REQUIRE(j["means"] == json::parse("[[],[]]"));
    REQUIRE(fluid::algorithm::check_json(j, TestType()));
    auto loaded = j.get<TestType>();
    CHECK(loaded.initialized());
    CHECK(loaded.size() == 2);
    CHECK(loaded.dims() == 0);
}

// A scaler fitted to points of 3 values
template <typename Scaler>
static Scaler threeValueScaler()
{
    fluid::RealVector low(3), high(3);
    for (fluid::index i = 0; i < 3; i++)
    {
        low(i) = -0.5 * static_cast<double>(i);
        high(i) = 2.0 + static_cast<double>(i);
    }
    Scaler scaler;
    if constexpr (std::is_same_v<Scaler, Normalization>)
        scaler.init(0.25, 0.75, low, high);
    else if constexpr (std::is_same_v<Scaler, Standardization>)
        scaler.init(low, high);
    else
        scaler.init(10, 90, low, high, low, high);
    return scaler;
}

// The keys of a scaler's JSON that hold its vectors
template <typename Scaler>
static std::vector<std::string> vectorKeys()
{
    if constexpr (std::is_same_v<Scaler, Normalization>)
        return {"data_min", "data_max"};
    else if constexpr (std::is_same_v<Scaler, Standardization>)
        return {"mean", "std"};
    else
        return {"median", "range", "data_low", "data_high"};
}

TEMPLATE_TEST_CASE("Scaler JSON of a fitted scaler loads the same scaler","[Scalers]",
                   Normalization, Standardization, RobustScaling)
{
    json j = throughText(json(threeValueScaler<TestType>()));
    REQUIRE(fluid::algorithm::check_json(j, TestType()));
    auto loaded = j.get<TestType>();
    CHECK(loaded.initialized());
    CHECK(loaded.dims() == 3);
    CHECK(json(loaded) == j);
}

TEMPLATE_TEST_CASE("Scaler JSON of an unfitted scaler loads as an unfitted scaler",
                   "[Scalers]", Normalization, Standardization, RobustScaling)
{
    // it loaded as a scaler fitted to points of no values
    json j = throughText(json(TestType()));
    REQUIRE(j["cols"] == 0);
    REQUIRE(fluid::algorithm::check_json(j, TestType()));
    auto scaler = threeValueScaler<TestType>();
    j.get_to(scaler); // from_json may be given a fitted scaler
    CHECK_FALSE(scaler.initialized());
    CHECK(scaler.dims() == 0);
}

TEMPLATE_TEST_CASE("Scaler JSON refuses vectors that aren't cols values","[Scalers]",
                   Normalization, Standardization, RobustScaling)
{
    // from_json left a short vector, or one of values that aren't numbers, as
    // zeros
    json j = throughText(json(threeValueScaler<TestType>()));
    auto key = GENERATE(from_range(vectorKeys<TestType>()));
    auto edit = GENERATE(as<std::string>{}, "a value fewer", "a value more",
                         "a value that isn't a number", "an object",
                         "a string", "no vector");
    CAPTURE(key, edit);
    if (edit == "a value fewer") j[key].erase(2);
    else if (edit == "a value more") j[key].push_back(1.0);
    else if (edit == "a value that isn't a number") j[key][1] = "1";
    else if (edit == "an object") j[key] = json::object({{"x", 1}});
    else if (edit == "a string") j[key] = j[key].dump();
    else j.erase(key);
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::algorithm::check_json(j, TestType()));
}

TEMPLATE_TEST_CASE("Scaler JSON refuses cols that aren't the size of its vectors",
                   "[Scalers]", Normalization, Standardization, RobustScaling)
{
    // from_json made vectors of "cols" values, whatever the file held
    json j = throughText(json(threeValueScaler<TestType>()));
    j["cols"] = GENERATE(json(4), json(2), json(0), json(1.5), json(-1), json("3"));
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::algorithm::check_json(j, TestType()));
}

// A PCA fitted to n points of 3 values, of min(n, 3) components
static PCA pcaOf(fluid::index n)
{
    fluid::RealMatrix points(n, 3);
    for (fluid::index i = 0; i < n; i++)
        for (fluid::index j = 0; j < 3; j++)
            points(i, j) = static_cast<double>((i + 1) * (j + 2) % 5);
    PCA pca;
    pca.init(points);
    return pca;
}

TEST_CASE("PCA JSON of a fitted PCA loads the same PCA","[PCA]")
{
    auto n = GENERATE(fluid::index{4}, fluid::index{2});
    json j = throughText(json(pcaOf(n)));
    CAPTURE(j.dump());
    REQUIRE(fluid::algorithm::check_json(j, PCA()));
    auto loaded = j.get<PCA>();
    CHECK(loaded.initialized());
    CHECK(loaded.dims() == 3);
    CHECK(loaded.size() == std::min<fluid::index>(n, 3));
    CHECK(loaded.getNumDataPoints() == n);
    CHECK(json(loaded) == j);
}

TEST_CASE("PCA JSON without numpoints loads as earlier versions wrote it","[PCA]")
{
    json j = throughText(json(pcaOf(4)));
    j.erase("numpoints");
    REQUIRE(fluid::algorithm::check_json(j, PCA()));
    CHECK(j.get<PCA>().getNumDataPoints() == 2);
}

TEST_CASE("PCA JSON of an unfitted PCA loads as an unfitted PCA","[PCA]")
{
    // an unfitted PCA writes "bases" as null, and earlier versions wrote any
    // "numpoints"
    auto j = GENERATE(throughText(json(PCA())),
                      json::parse(R"({"rows":0,"cols":0,"bases":null,"values":[],
                                      "mean":[],"numpoints":-7})"),
                      json::parse(R"({"rows":0,"cols":0,"bases":[],"values":[],
                                      "mean":[]})"));
    CAPTURE(j.dump());
    REQUIRE(fluid::algorithm::check_json(j, PCA()));
    auto pca = pcaOf(4);
    j.get_to(pca); // from_json may be given a fitted PCA
    CHECK_FALSE(pca.initialized());
    CHECK(pca.dims() == 0);
    CHECK(pca.size() == 0);
}

TEST_CASE("PCA JSON of an unfitted PCA writes numpoints as 0","[PCA]")
{
    // a client's PCA is default-initialized, which left its number of points
    // as whatever its memory held, as here
    alignas(PCA) unsigned char memory[sizeof(PCA)];
    std::memset(memory, 0x5a, sizeof(memory));
    auto pca = new (memory) PCA;
    json j = *pca;
    pca->~PCA();
    CHECK(j["numpoints"] == 0);
}

TEST_CASE("PCA JSON refuses bases values and means that aren't its rows and cols","[PCA]")
{
    // from_json made bases, values and mean of "rows" and "cols" values
    // whatever the file held, leaving any that were short as zeros, and threw
    // for a "numpoints" that isn't a number
    const json fitted = throughText(json(pcaOf(4)));
    REQUIRE(fitted["rows"] == 3);
    REQUIRE(fitted["cols"] == 3);
    auto j = fitted;
    auto edit = GENERATE(as<std::string>{}, "a base fewer", "a short base",
                         "a long base", "a value that isn't a number",
                         "a singular value fewer", "a mean value fewer",
                         "a mean value more", "values that aren't an array",
                         "more components than values", "no components",
                         "rows that aren't whole", "no rows of bases",
                         "numpoints of 0", "numpoints that aren't whole",
                         "numpoints that aren't a number");
    CAPTURE(edit);
    if (edit == "a base fewer") j["bases"].erase(2);
    else if (edit == "a short base") j["bases"][1].erase(2);
    else if (edit == "a long base") j["bases"][1].push_back(1.0);
    else if (edit == "a value that isn't a number") j["bases"][1][0] = "1";
    else if (edit == "a singular value fewer") j["values"].erase(2);
    else if (edit == "a mean value fewer") j["mean"].erase(2);
    else if (edit == "a mean value more") j["mean"].push_back(1.0);
    else if (edit == "values that aren't an array") j["values"] = fitted["values"].dump();
    else if (edit == "more components than values")
    {
        // a fourth component, given in full
        for (auto& base : j["bases"]) base.push_back(0.0);
        j["values"].push_back(0.0);
        j["cols"] = 4;
    }
    else if (edit == "no components")
    {
        for (auto& base : j["bases"]) base = json::array();
        j["values"] = json::array();
        j["cols"] = 0;
    }
    else if (edit == "rows that aren't whole") j["rows"] = 2.5;
    else if (edit == "no rows of bases") j["rows"] = 0;
    else if (edit == "numpoints of 0") j["numpoints"] = 0;
    else if (edit == "numpoints that aren't whole") j["numpoints"] = 1.5;
    else j["numpoints"] = "4";
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::algorithm::check_json(j, PCA()));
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

// An MLP of 2 inputs, a hidden layer of 4 and the given outputs, as fitted
static MLP twoLayerMLP(fluid::index outputs = 3)
{
    FluidTensor<fluid::index, 1> hidden(1);
    hidden(0) = 4;
    MLP mlp;
    mlp.init(2, outputs, hidden, 2, 1, 42);
    mlp.setTrained(true);
    return mlp;
}

TEST_CASE("MLP JSON of a fitted MLP loads the same MLP","[MLP]")
{
    json j = throughText(json(twoLayerMLP()));
    REQUIRE(fluid::algorithm::check_json(j, MLP()));
    auto loaded = j.get<MLP>();
    CHECK(loaded.initialized());
    CHECK(loaded.trained());
    CHECK(loaded.size() == 2);
    CHECK(loaded.dims() == 2);
    CHECK(json(loaded) == j);
}

TEST_CASE("MLP JSON of an unfitted MLP loads as an unfitted MLP","[MLP]")
{
    // an unfitted MLP has no layers, and writes null
    auto j = GENERATE(throughText(json(MLP())), json::parse(R"({"layers":[]})"),
                      json::object());
    CAPTURE(j.dump());
    REQUIRE(fluid::algorithm::check_json(j, MLP()));
    auto mlp = twoLayerMLP();
    j.get_to(mlp); // from_json may be given a fitted MLP
    CHECK_FALSE(mlp.initialized());
    CHECK_FALSE(mlp.trained());
    CHECK(mlp.size() == 0);
}

TEST_CASE("MLP JSON refuses layers that don't make the network it describes","[MLP]")
{
    // from_json made layers of whatever weights and biases there were, which
    // the network then multiplied as if they were the sizes it was made of,
    // and an activation past the last called an empty function
    const json fitted = throughText(json(twoLayerMLP()));
    REQUIRE(fitted["layers"][0]["rows"] == 2);
    REQUIRE(fitted["layers"][0]["cols"] == 4);
    REQUIRE(fitted["layers"][1]["rows"] == 4);
    auto j = fitted;
    auto& layer = j["layers"][0];
    auto edit = GENERATE(as<std::string>{}, "inputs that aren't the previous outputs",
                         "a row of weights fewer", "a short row of weights",
                         "a long row of weights", "a bias fewer",
                         "a weight that isn't a number", "an activation past the last",
                         "an activation that isn't whole", "a negative activation",
                         "no outputs", "rows that aren't whole", "no biases",
                         "a layer that isn't an object", "layers that aren't an array");
    CAPTURE(edit);
    if (edit == "inputs that aren't the previous outputs")
    {
        // a fifth input, given in full
        j["layers"][1]["weights"].push_back(j["layers"][1]["weights"][0]);
        j["layers"][1]["rows"] = 5;
    }
    else if (edit == "a row of weights fewer") layer["weights"].erase(1);
    else if (edit == "a short row of weights") layer["weights"][1].erase(0);
    else if (edit == "a long row of weights") layer["weights"][1].push_back(0.0);
    else if (edit == "a bias fewer") layer["biases"].erase(0);
    else if (edit == "a weight that isn't a number") layer["weights"][0][0] = "1";
    else if (edit == "an activation past the last") j["layers"][1]["activation"] = 4;
    else if (edit == "an activation that isn't whole") layer["activation"] = 1.5;
    else if (edit == "a negative activation") layer["activation"] = -1;
    else if (edit == "no outputs")
    {
        auto& last = j["layers"][1];
        for (auto& row : last["weights"]) row = json::array();
        last["biases"] = json::array();
        last["cols"] = 0;
    }
    else if (edit == "rows that aren't whole") layer["rows"] = 2.5;
    else if (edit == "no biases") layer.erase("biases");
    else if (edit == "a layer that isn't an object") j["layers"][1] = 3;
    else j["layers"] = fitted["layers"].dump();
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::algorithm::check_json(j, MLP()));
}

// A classifier of the labels x, y and z, of a network of as many outputs
static MLPClassifierData threeLabelClassifier()
{
    MLPClassifierData classifier;
    classifier.mlp = twoLayerMLP(3);
    classifier.encoder = encoderOf({"x", "y", "z"});
    return classifier;
}

TEST_CASE("MLPClassifier JSON of a fitted classifier loads the same classifier","[MLP]")
{
    json j = throughText(json(threeLabelClassifier()));
    REQUIRE(fluid::client::mlpclassifier::check_json(j, MLPClassifierData()));
    auto loaded = j.get<MLPClassifierData>();
    CHECK(loaded.initialized());
    CHECK(loaded.mlp.trained());
    CHECK(loaded.encoder.numLabels() == 3);
    CHECK(json(loaded) == j);
}

TEST_CASE("MLPClassifier JSON of an unfitted or cleared classifier loads as an unfitted classifier","[MLP]")
{
    // an unfitted classifier writes "mlp" as null, which its check refused,
    // and clear() leaves a classifier of no labels with its network's layers,
    // which loaded as a fitted classifier, whose predictions read past its
    // labels
    MLPClassifierData cleared = threeLabelClassifier();
    cleared.clear();
    auto j = throughText(GENERATE_COPY(json(MLPClassifierData()), json(cleared)));
    CAPTURE(j.dump());
    REQUIRE(fluid::client::mlpclassifier::check_json(j, MLPClassifierData()));
    auto classifier = threeLabelClassifier();
    j.get_to(classifier); // from_json may be given a fitted classifier
    CHECK_FALSE(classifier.initialized());
    CHECK_FALSE(classifier.mlp.trained());
    CHECK(classifier.encoder.numLabels() == 0);
}

TEST_CASE("MLPClassifier JSON refuses networks whose outputs aren't its labels","[MLP]")
{
    // decodeOneHot() reads a label for each output
    const json fitted = throughText(json(threeLabelClassifier()));
    auto j = fitted;
    auto edit = GENERATE(as<std::string>{}, "a label fewer", "an output more",
                         "labels without rows", "a repeated label",
                         "an MLP that isn't one", "labels that aren't an object");
    CAPTURE(edit);
    if (edit == "a label fewer")
    {
        j["labels"]["labels"].erase(2);
        j["labels"]["rows"] = 2;
    }
    else if (edit == "an output more") j["mlp"] = json(twoLayerMLP(4));
    else if (edit == "labels without rows") j["labels"].erase("rows");
    else if (edit == "a repeated label") j["labels"]["labels"][2] = "x";
    else if (edit == "an MLP that isn't one") j["mlp"]["layers"][0]["activation"] = 9;
    else j["labels"] = fitted["labels"]["labels"];
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::client::mlpclassifier::check_json(j, MLPClassifierData()));
}

// A UMAP of 3 points into 2 dimensions, with a and b as given: its tree holds
// the points it was fitted to, whose ids are their rows in the embedding
static UMAP threePointUMAP(double a, double b)
{
    DataSet points(2);
    FluidTensor<double, 1> point(2);
    fluid::RealMatrix embedding(3, 2);
    for (fluid::index i = 0; i < 3; i++)
    {
        point(0) = static_cast<double>(i);
        point(1) = static_cast<double>(i * i);
        points.add(std::to_string(i), point);
        embedding(i, 0) = 0.5 * static_cast<double>(i);
        embedding(i, 1) = -0.25 * static_cast<double>(i);
    }
    UMAP umap;
    umap.init(embedding, KDTree(points), 2, a, b);
    return umap;
}

// A tree of the given ids, for points {0, 0}, {1, 1}, {2, 4}...
static KDTree treeOf(const std::vector<std::string>& ids)
{
    DataSet points(2);
    FluidTensor<double, 1> point(2);
    for (std::size_t i = 0; i < ids.size(); i++)
    {
        point(0) = static_cast<double>(i);
        point(1) = static_cast<double>(i * i);
        points.add(ids[i], point);
    }
    return KDTree(points);
}

TEST_CASE("UMAP JSON of an unfitted or cleared UMAP loads as an unfitted UMAP","[UMAP]")
{
    // it writes "embedding" as null, which the check refused
    UMAP cleared = threePointUMAP(1.5, 0.75);
    cleared.clear();
    auto j = throughText(GENERATE_COPY(json(UMAP()), json(cleared)));
    CAPTURE(j.dump());
    REQUIRE(fluid::algorithm::check_json(j, UMAP()));
    auto umap = threePointUMAP(1.5, 0.75);
    j.get_to(umap); // from_json may be given a fitted UMAP
    CHECK_FALSE(umap.initialized());
    CHECK(umap.size() == 0);
    CHECK(umap.inputDims() == 0);
}

TEST_CASE("UMAP JSON refuses embeddings trees and neighbours that don't match","[UMAP]")
{
    // its transforms read the k nearest of the tree's points, and read their
    // ids with stoi() to find their rows in the embedding: from_json threw for
    // a missing tree
    const json fitted = throughText(json(threePointUMAP(1.5, 0.75)));
    REQUIRE(fitted["rows"] == 3);
    REQUIRE(fitted["k"] == 2);
    auto j = fitted;
    auto renameId = [&j](const std::string& from, const std::string& to) {
        for (auto& id : j["tree"]["ids"])
            if (id == from) id = to;
    };
    auto edit = GENERATE(as<std::string>{}, "no tree", "a tree that isn't one",
                         "a tree of a point fewer", "ids that aren't rows",
                         "an id past the last row", "an id with a leading zero",
                         "a row fewer", "a short row", "no dimensions", "k of 0",
                         "k past the points", "k that isn't whole",
                         "no rows of embedding", "a that isn't a number");
    CAPTURE(edit);
    if (edit == "no tree") j.erase("tree");
    else if (edit == "a tree that isn't one") j["tree"]["tree"][0][1] = 7;
    else if (edit == "a tree of a point fewer") j["tree"] = json(treeOf({"0", "1"}));
    else if (edit == "ids that aren't rows") j["tree"] = json(treeOf({"a", "b", "c"}));
    else if (edit == "an id past the last row") renameId("2", "3");
    else if (edit == "an id with a leading zero") renameId("2", "02");
    else if (edit == "a row fewer") j["embedding"].erase(2);
    else if (edit == "a short row") j["embedding"][1].erase(1);
    else if (edit == "no dimensions")
    {
        for (auto& row : j["embedding"]) row = json::array();
        j["cols"] = 0;
    }
    else if (edit == "k of 0") j["k"] = 0;
    else if (edit == "k past the points") j["k"] = 4;
    else if (edit == "k that isn't whole") j["k"] = 1.5;
    else if (edit == "no rows of embedding") j["rows"] = 0;
    else j["a"] = "1.5";
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::algorithm::check_json(j, UMAP()));
}

TEST_CASE("UMAP JSON keeps a and b","[UMAP]")
{
    // they were read as whole numbers: 1.5 and 0.75 came back as 1 and 0
    json j = throughText(json(threePointUMAP(1.5, 0.75)));
    REQUIRE(fluid::algorithm::check_json(j, UMAP()));
    auto loaded = j.get<UMAP>();
    CHECK(loaded.getA() == 1.5);
    CHECK(loaded.getB() == 0.75);
    CHECK(json(loaded) == j);
}
