#pragma once

#include "FluidDataSet.hpp"
#include "FluidIndex.hpp"
#include "FluidTensor.hpp"
#include "TensorTypes.hpp"
#include "../algorithms/public/KDTree.hpp"
#include "../algorithms/public/KMeans.hpp"
#include "../algorithms/public/LabelSetEncoder.hpp"
#include "../algorithms/public/MLP.hpp"
#include "../algorithms/public/Normalization.hpp"
#include "../algorithms/public/PCA.hpp"
#include "../algorithms/public/RobustScaling.hpp"
#include "../algorithms/public/SKMeans.hpp"
#include "../algorithms/public/Standardization.hpp"
#include "../algorithms/public/UMAP.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace fluid {

enum class JSONTypes {
  STRING,
  NUMBER,
  OBJECT,
  ARRAY,
  BOOLEAN
};

inline bool check_json(const nlohmann::json &j,
  const std::vector<std::string> &keys, const std::vector<JSONTypes> &types) {
    if(keys.size()!=types.size()) return false;
    for (index i = 0; i < asSigned(keys.size()); i++) {
      const std::string &key = keys[asUnsigned(i)];
      if (!j.contains(key))
        return false;
      const nlohmann::json &value = j.at(key);
      switch(types[asUnsigned(i)]){
        case JSONTypes::STRING:if(!value.is_string()) return false; break;
        case JSONTypes::NUMBER:if(!value.is_number()) return false; break;
        case JSONTypes::OBJECT:if(!value.is_object()) return false; break;
        case JSONTypes::ARRAY:if(!value.is_array()) return false; break;
        case JSONTypes::BOOLEAN:if(!value.is_boolean()) return false; break;
      }
      if(value.is_null()) return false;
  }
  return true;
}

// FluidTensor

namespace impl {

// Whether x is a value of a point of Ts: a number, or for strings a string.
// For floating-point Ts it may also be null, as nlohmann::json writes NaN and
// infinities.
template <typename T>
bool isValueJSON(const nlohmann::json& x)
{ return x.is_number() || (std::is_floating_point<T>::value && x.is_null()); }

template <>
inline bool isValueJSON<std::string>(const nlohmann::json& x)
{ return x.is_string(); }

// The value x holds, as isValueJSON<T>() allows it: null as NaN (so an
// infinity comes back as NaN too)
template <typename T>
T valueFromJSON(const nlohmann::json& x)
{
  if constexpr (std::is_floating_point<T>::value)
  {
    if (x.is_null()) return std::numeric_limits<T>::quiet_NaN();
  }
  return x.get<T>();
}

template <typename T, typename Validator>
void from_json(const nlohmann::json& j, FluidTensor<T, 1>& t,
               Validator&& validate)
{
  using namespace nlohmann;
  // a point is an array of values, or for one value the value itself: leave t
  // as it is for anything else, such as an object, whose iterators can't be
  // offset as below
  if (j.is_object() || (t.size() > 1 && !j.is_array()) ||
      (j.size() < asUnsigned(t.size())))
    return;
  for (auto&& el : j)
    if (!validate(el)) return;
  std::transform(j.begin(), j.begin() + t.size(), t.begin(),
                 [](const json& x) { return valueFromJSON<T>(x); });
}
} // namespace impl

template <typename T>
void from_json(const nlohmann::json& j, FluidTensor<T, 1>& t)
{ impl::from_json(j, t, impl::isValueJSON<T>); }

inline void from_json(const nlohmann::json& j, FluidTensor<std::string, 1>& t)
{ impl::from_json(j, t, impl::isValueJSON<std::string>); }

template <typename T>
void to_json(nlohmann::json& j, const FluidTensorView<T, 1>& t)
{ j = std::vector<T>(t.begin(), t.end()); }

template <typename T>
void to_json(nlohmann::json& j, const FluidTensorView<const T, 1>& t)
{ j = std::vector<T>(t.begin(), t.end()); }

template <typename T>
void from_json(const nlohmann::json& j, FluidTensor<T, 2>& t)
{
  if (j.size() > 0)
  {
    auto result = FluidTensor<T, 2>(asSigned(j.size()), asSigned(j[0].size()));
    FluidTensor<T, 1> tmp(asSigned(j[0].size()));
    for (size_t i = 0; i < j.size(); i++)
    {
      j.at(i).get_to(tmp);
      result.row(asSigned(i)) <<= tmp;
    }
    t = result;
  }
}

template <typename T>
void to_json(nlohmann::json& j, const FluidTensorView<T, 2>& t)
{
  for (index i = 0; i < t.rows(); i++) { j.push_back(t.row(i)); }
}

namespace impl {

// The largest "cols" a DataSet without points may have
// in JSON: far more values than any point or frame has in practice, yet few
// enough that the buffers and vectors of that many which some clients make,
// even for an empty set (see DataSetClient::getPoint()), are no trouble. With
// points it may be wider, as each of their points or frames must
// then hold that many values (see isPointJSON()): the file itself holds them.
constexpr index maxCols = index{1} << 24;

// The largest whole number an index holds
constexpr index maxIndex = std::numeric_limits<index>::max();

// Whether c is a whole number from 0 to max. It is read by its JSON type, as a
// number past what an index holds can't be read as one.
inline bool isIndexJSON(const nlohmann::json& c, index max = maxIndex)
{
  if (c.is_number_unsigned()) return c.get<std::uint64_t>() <= asUnsigned(max);
  if (c.is_number_integer())
  {
    auto value = c.get<std::int64_t>();
    return value >= 0 && value <= max;
  }
  if (c.is_number_float())
  {
    // an index holds less than 2^63, though maxIndex as a double rounds up to
    // it
    auto value = c.get<double>();
    return value >= 0 && value < 0x1p63 && value <= static_cast<double>(max) &&
           std::trunc(value) == value;
  }
  return false;
}

// The JSON of a DataSet: "cols", a whole number, and "data", an
// object of its points. "data" may be missing: to_json left it out
// when there were none, before it always wrote it. Without any, "cols" may be
// at most maxColsWithoutData.
inline bool checkDataJSON(const nlohmann::json& j,
                          index                 maxColsWithoutData = maxCols)
{
  if (!j.contains("cols")) return false;
  if (!j.contains("data")) return isIndexJSON(j.at("cols"), maxColsWithoutData);
  const nlohmann::json& data = j.at("data");
  return data.is_object() &&
         isIndexJSON(j.at("cols"),
                     data.empty() ? maxColsWithoutData : maxIndex);
}

// Whether p is a point of cols Ts: an array of cols values, as to_json writes
// it, or for one value the value itself, which from_json reads too (but not
// null, which it reads as no value). from_json reads any other short, or not
// at all, leaving it the previous point's values.
template <typename T>
bool isPointJSON(const nlohmann::json& p, index cols)
{
  if (cols == 1 && !p.is_null() && isValueJSON<T>(p)) return true;
  return p.is_array() && p.size() == asUnsigned(cols) &&
         std::all_of(p.begin(), p.end(), isValueJSON<T>);
}

// Whether every value of the object j is a point of cols Ts
template <typename T>
bool arePointsJSON(const nlohmann::json& j, index cols)
{
  return std::all_of(j.begin(), j.end(), [cols](const nlohmann::json& p) {
    return isPointJSON<T>(p, cols);
  });
}

// Whether x is null or an empty array, as a model's matrix of no rows is
// written, or may be given
inline bool isEmptyJSON(const nlohmann::json& x)
{ return x.is_null() || (x.is_array() && x.empty()); }

// Whether m is a matrix of rows points of cols Ts, as isPointJSON() allows
// them: an array of them, as to_json writes it, or for no points null, as
// to_json writes that, or an empty array
template <typename T>
bool isMatrixJSON(const nlohmann::json& m, index rows, index cols)
{
  if (rows == 0) return isEmptyJSON(m);
  return m.is_array() && m.size() == asUnsigned(rows) &&
         arePointsJSON<T>(m, cols);
}

// Whether a holds only strings, as isPointJSON<std::string>() allows them,
// and all different ones
inline bool areUniqueJSON(const nlohmann::json& a)
{
  std::vector<const std::string*> strings;
  for (auto& s : a)
  {
    auto str = s.get_ptr<const std::string*>();
    if (str == nullptr) return false;
    strings.push_back(str);
  }
  std::sort(strings.begin(), strings.end(),
            [](auto x, auto y) { return *x < *y; });
  return std::adjacent_find(strings.begin(), strings.end(), [](auto x, auto y) {
           return *x == *y;
         }) == strings.end();
}

} // namespace impl

// FluidDataSet
template <typename T>
void to_json(nlohmann::json& j, const FluidDataSet<std::string, T, 1>& ds)
{
  auto ids = ds.getIds();
  auto data = ds.getData();
  j["cols"] = ds.pointSize();
  j["data"] = nlohmann::json::object(); // even with no points, for earlier
                                        // versions' check_json, which needs it
  for (index r = 0; r < ds.size(); r++) { j["data"][ids[r]] = data.row(r); }
}

// A DataSet's points must each be "cols" values, as impl::isPointJSON() allows
template <typename T>
bool check_json(const nlohmann::json& j, const FluidDataSet<std::string, T, 1>&)
{
  return impl::checkDataJSON(j) &&
         (!j.contains("data") ||
          impl::arePointsJSON<T>(j.at("data"), j.at("cols").get<index>()));
}

// A LabelSet holds a label per id, as LabelSetClient reads and writes them:
// its "cols" is 1, or 0 when it has no labels, as an unused LabelSetClient
// writes it (its addLabel() then makes it 1)
inline bool check_json(const nlohmann::json&                            j,
                       const FluidDataSet<std::string, std::string, 1>& labels)
{
  if (!check_json<std::string>(j, labels)) return false;
  index cols = j.at("cols").get<index>();
  bool  noLabels = !j.contains("data") || j.at("data").empty();
  return cols == 1 || (cols == 0 && noLabels);
}

template <typename T>
void from_json(const nlohmann::json& j, FluidDataSet<std::string, T, 1>& ds)
{
  index pointSize = j.at("cols").get<index>();
  ds.resize(pointSize);
  // no points: allocate nothing to read them into
  if (!j.contains("data") || j.at("data").empty()) return;
  auto              rows = j.at("data");
  FluidTensor<T, 1> tmp(pointSize);
  for (auto r = rows.begin(); r != rows.end(); ++r)
  {
    r.value().get_to(tmp);
    ds.add(r.key(), tmp);
  }
}

namespace algorithm {
// KDTree
inline void to_json(nlohmann::json& j, const KDTree& tree)
{
  KDTree::FlatData treeData = tree.toFlat();
  j["tree"] = FluidTensorView<index, 2>(treeData.tree);
  j["rows"] = treeData.data.rows();
  j["cols"] = treeData.data.cols();
  j["data"] = FluidTensorView<double, 2>(treeData.data);
  j["ids"] = FluidTensorView<std::string, 1>(treeData.ids);
}

// The most levels the "tree" of a KDTree's JSON may have, as unflatten(),
// flatten() and kNearest() recurse through them: KDTree() halves its points
// at each level, making at most 63 for any number of them an index holds
constexpr index maxKDTreeDepth = 64;

// Whether t is the "tree" of a KDTree of rows points, as toFlat() writes it:
// for each point in turn, the points of its left and right children, or -1
// for none. Each child comes after its parent, as toFlat() numbers them so,
// and every point but the first has exactly one parent, so that unflatten()
// reaches each point once, from the first. A tree of no points is null or an
// empty array, as impl::isEmptyJSON() allows it.
inline bool isKDTreeJSON(const nlohmann::json& t, index rows)
{
  if (rows == 0) return fluid::impl::isEmptyJSON(t);
  if (!t.is_array() || t.size() != asUnsigned(rows)) return false;
  std::vector<index> depth(asUnsigned(rows), 0); // 0 until a parent is seen
  depth[0] = 1;
  for (index i = 0; i < rows; i++)
  {
    const nlohmann::json& children = t[asUnsigned(i)];
    // every point before i, which could be its parent, has been seen
    if (depth[asUnsigned(i)] == 0 || !children.is_array() ||
        children.size() != 2)
      return false;
    for (const nlohmann::json& child : children)
    {
      if (child.is_number() && child == -1) continue;
      if (!fluid::impl::isIndexJSON(child, rows - 1)) return false;
      auto c = asUnsigned(child.get<index>());
      if (c <= asUnsigned(i) || depth[c] != 0 ||
          depth[asUnsigned(i)] == maxKDTreeDepth)
        return false;
      depth[c] = depth[asUnsigned(i)] + 1;
    }
  }
  return true;
}

// A tree's JSON, as to_json writes it: "rows" points of "cols" values in
// "data", their "ids", which must be unique strings (from_json leaves those
// it lacks empty), and its "tree" of them, as isKDTreeJSON() allows it. A tree
// of no points, as KDTree() and clear() leave it, writes "tree" and "data" as
// null: it loads as an unfitted tree, as every client refuses to fit a tree
// to an empty DataSet.
inline bool check_json(const nlohmann::json& j, const KDTree&)
{
  using fluid::impl::areUniqueJSON, fluid::impl::isEmptyJSON,
      fluid::impl::isIndexJSON, fluid::impl::isMatrixJSON,
      fluid::impl::isPointJSON;
  if (!j.contains("rows") || !j.contains("cols") || !j.contains("data") ||
      !j.contains("tree") || !j.contains("ids") || !isIndexJSON(j.at("rows")) ||
      !isIndexJSON(j.at("cols")))
    return false;
  index rows = j.at("rows").get<index>();
  index cols = j.at("cols").get<index>();
  if (rows == 0)
    return isEmptyJSON(j.at("data")) && isEmptyJSON(j.at("tree")) &&
           isEmptyJSON(j.at("ids"));
  // kNearest() compares points by one of their values at each level
  return cols >= 1 && isMatrixJSON<double>(j.at("data"), rows, cols) &&
         j.at("ids").is_array() &&
         isPointJSON<std::string>(j.at("ids"), rows) &&
         areUniqueJSON(j.at("ids")) && isKDTreeJSON(j.at("tree"), rows);
}

inline void from_json(const nlohmann::json& j, KDTree& tree)
{
  index rows = j.at("rows").get<index>();
  if (rows == 0) // an unfitted tree, see check_json()
  {
    tree.clear();
    return;
  }
  index            cols = j.at("cols").get<index>();
  KDTree::FlatData treeData(rows, cols);
  j.at("tree").get_to(treeData.tree);
  j.at("data").get_to(treeData.data);
  j.at("ids").get_to(treeData.ids);
  tree.fromFlat(treeData);
}

// Whether the JSON of a tree and that of a DataSet, as their check_json()
// accepts them, hold the same ids, as a KNN model's tree and labels or targets
// must: predicting looks up those of each neighbour the tree finds
inline bool treeHasIdsOf(const nlohmann::json& tree,
                         const nlohmann::json& dataSet)
{
  std::vector<std::string> treeIds, setIds;
  for (auto& id : tree.at("ids")) treeIds.push_back(id.get<std::string>());
  std::sort(treeIds.begin(), treeIds.end());
  if (dataSet.contains("data"))
    for (auto& item : dataSet.at("data").items()) setIds.push_back(item.key());
  return treeIds == setIds; // in order: nlohmann::json keeps keys sorted
}

// KMeans
inline void to_json(nlohmann::json& j, const KMeans& kmeans)
{
  RealMatrix means(kmeans.getK(), kmeans.dims());
  kmeans.getMeans(means);
  j["means"] = RealMatrixView(means);
  j["rows"] = means.rows();
  j["cols"] = means.cols();
}

// The JSON of a KMeans or SKMeans, as to_json writes it: "rows" means of
// "cols" values in "means". Their values may be none, as those of a model
// fitted to points of no values are. An unfitted model, which has no means,
// writes "means" as null: it loads as an unfitted model.
inline bool checkMeansJSON(const nlohmann::json& j)
{
  using fluid::impl::isIndexJSON, fluid::impl::isMatrixJSON;
  if (!j.contains("rows") || !j.contains("cols") || !j.contains("means") ||
      !isIndexJSON(j.at("rows")) || !isIndexJSON(j.at("cols")))
    return false;
  return isMatrixJSON<double>(j.at("means"), j.at("rows").get<index>(),
                              j.at("cols").get<index>());
}

inline bool check_json(const nlohmann::json& j, const KMeans&)
{ return checkMeansJSON(j); }

inline void from_json(const nlohmann::json& j, KMeans& kmeans)
{
  index rows = j.at("rows").get<index>();
  if (rows == 0) // an unfitted model, see checkMeansJSON()
  {
    kmeans = KMeans();
    return;
  }
  index      cols = j.at("cols").get<index>();
  RealMatrix means(rows, cols);
  j.at("means").get_to(means);
  kmeans.setMeans(means);
}

// SKMeans
inline void to_json(nlohmann::json& j, const SKMeans& skmeans)
{
  RealMatrix means(skmeans.getK(), skmeans.dims());
  skmeans.getMeans(means);
  j["means"] = RealMatrixView(means);
  j["rows"] = means.rows();
  j["cols"] = means.cols();
}

inline bool check_json(const nlohmann::json& j, const SKMeans&)
{ return checkMeansJSON(j); }

inline void from_json(const nlohmann::json& j, SKMeans& skmeans)
{
  index rows = j.at("rows").get<index>();
  if (rows == 0) // an unfitted model, see checkMeansJSON()
  {
    skmeans = SKMeans();
    return;
  }
  index      cols = j.at("cols").get<index>();
  RealMatrix means(rows, cols);
  j.at("means").get_to(means);
  skmeans.setMeans(means);
}


// The JSON of a scaler, as to_json writes it: "cols", a whole number, and in
// each of the given keys a vector of "cols" values, and in each of the other
// given keys a number. An unfitted scaler has no values, and writes "cols" as
// 0: it loads as an unfitted scaler.
inline bool checkScalerJSON(const nlohmann::json&              j,
                            std::initializer_list<const char*> vectors,
                            std::initializer_list<const char*> numbers)
{
  using fluid::impl::isIndexJSON, fluid::impl::isPointJSON;
  if (!j.contains("cols") || !isIndexJSON(j.at("cols"))) return false;
  index cols = j.at("cols").get<index>();
  return std::all_of(vectors.begin(), vectors.end(),
                     [&j, cols](const char* key) {
                       return j.contains(key) &&
                              isPointJSON<double>(j.at(key), cols);
                     }) &&
         std::all_of(numbers.begin(), numbers.end(), [&j](const char* key) {
           return j.contains(key) && j.at(key).is_number();
         });
}

// Normalize
inline void to_json(nlohmann::json& j, const Normalization& normalization)
{
  RealVector dataMin(normalization.dims());
  RealVector dataMax(normalization.dims());
  normalization.getDataMin(dataMin);
  normalization.getDataMax(dataMax);
  j["data_min"] = RealVectorView(dataMin);
  j["data_max"] = RealVectorView(dataMax);
  j["min"] = normalization.getMin();
  j["max"] = normalization.getMax();
  j["cols"] = normalization.dims();
}

inline bool check_json(const nlohmann::json& j, const Normalization&)
{ return checkScalerJSON(j, {"data_min", "data_max"}, {"min", "max"}); }

inline void from_json(const nlohmann::json& j, Normalization& normalization)
{
  index cols = j.at("cols").get<index>();
  if (cols == 0) // an unfitted scaler, see checkScalerJSON()
  {
    normalization = Normalization();
    return;
  }
  RealVector dataMin(cols);
  RealVector dataMax(cols);
  j.at("data_min").get_to(dataMin);
  j.at("data_max").get_to(dataMax);
  double min = j.at("min").get<double>();
  double max = j.at("max").get<double>();
  normalization.init(min, max, dataMin, dataMax);
}

// RobustScale
inline void to_json(nlohmann::json& j, const RobustScaling& robustScaling)
{
  RealVector median(robustScaling.dims());
  RealVector range(robustScaling.dims());
  RealVector dataLow(robustScaling.dims());
  RealVector dataHigh(robustScaling.dims());
  robustScaling.getMedian(median);
  robustScaling.getRange(range);
  robustScaling.getDataLow(dataLow);
  robustScaling.getDataHigh(dataHigh);
  j["data_low"] = RealVectorView(dataLow);
  j["data_high"] = RealVectorView(dataHigh);
  j["median"] = RealVectorView(median);
  j["range"] = RealVectorView(range);
  j["low"] = robustScaling.getLow();
  j["high"] = robustScaling.getHigh();
  j["cols"] = robustScaling.dims();
}

inline bool check_json(const nlohmann::json& j, const RobustScaling&)
{
  return checkScalerJSON(j, {"median", "range", "data_low", "data_high"},
                         {"low", "high"});
}

inline void from_json(const nlohmann::json& j, RobustScaling& robustScaling)
{
  index cols = j.at("cols").get<index>();
  if (cols == 0) // an unfitted scaler, see checkScalerJSON()
  {
    robustScaling = RobustScaling();
    return;
  }
  RealVector median(cols);
  RealVector range(cols);
  RealVector dataLow(cols);
  RealVector dataHigh(cols);
  j.at("median").get_to(median);
  j.at("range").get_to(range);
  j.at("data_low").get_to(dataLow);
  j.at("data_high").get_to(dataHigh);
  double low = j.at("low").get<double>();
  double high = j.at("high").get<double>();
  robustScaling.init(low, high, dataLow, dataHigh, median, range);
}

// Standardize
inline void to_json(nlohmann::json& j, const Standardization& standardization)
{
  RealVector mean(standardization.dims());
  RealVector std(standardization.dims());
  standardization.getMean(mean);
  standardization.getStd(std);
  j["mean"] = RealVectorView(mean);
  j["std"] = RealVectorView(std);
  j["cols"] = standardization.dims();
}

inline bool check_json(const nlohmann::json& j, const Standardization&)
{ return checkScalerJSON(j, {"mean", "std"}, {}); }

inline void from_json(const nlohmann::json& j, Standardization& standardization)
{
  index cols = j.at("cols").get<index>();
  if (cols == 0) // an unfitted scaler, see checkScalerJSON()
  {
    standardization = Standardization();
    return;
  }
  RealVector mean(cols);
  RealVector std(cols);
  j.at("mean").get_to(mean);
  j.at("std").get_to(std);
  standardization.init(mean, std);
}

// PCA
inline void to_json(nlohmann::json& j, const PCA& pca)
{
  index      rows = pca.dims();
  index      cols = pca.size();
  RealMatrix bases(rows, cols);
  RealVector values(cols);
  RealVector mean(rows);
  index      numPoints = pca.getNumDataPoints();
  pca.getBases(bases);
  pca.getValues(values);
  pca.getMean(mean);
  j["bases"] = RealMatrixView(bases);
  j["values"] = RealVectorView(values);
  j["mean"] = RealVectorView(mean);
  j["numpoints"] = numPoints;
  j["rows"] = rows;
  j["cols"] = cols;
}

// A PCA's JSON, as to_json writes it: "bases", "rows" vectors of "cols"
// values, for the "rows" values of the points it was fitted to and its "cols"
// components, of which there are at most as many as values, their singular
// "values", and the points' "mean". "numpoints", the number of points, is
// missing from files that earlier versions wrote. An unfitted PCA writes
// "rows" as 0 and "bases" as null: it loads as an unfitted PCA, whatever its
// "numpoints", which earlier versions left uninitialized.
inline bool check_json(const nlohmann::json& j, const PCA&)
{
  using fluid::impl::isEmptyJSON, fluid::impl::isIndexJSON,
      fluid::impl::isMatrixJSON, fluid::impl::isPointJSON;
  if (!j.contains("rows") || !j.contains("cols") || !j.contains("bases") ||
      !j.contains("values") || !j.contains("mean") ||
      !isIndexJSON(j.at("rows")) || !isIndexJSON(j.at("cols")))
    return false;
  index rows = j.at("rows").get<index>();
  index cols = j.at("cols").get<index>();
  if (rows == 0)
    return isEmptyJSON(j.at("bases")) && isEmptyJSON(j.at("values")) &&
           isEmptyJSON(j.at("mean"));
  if (j.contains("numpoints") &&
      (!isIndexJSON(j.at("numpoints")) || j.at("numpoints").get<index>() < 1))
    return false;
  return cols >= 1 && cols <= rows &&
         isMatrixJSON<double>(j.at("bases"), rows, cols) &&
         isPointJSON<double>(j.at("values"), cols) &&
         isPointJSON<double>(j.at("mean"), rows);
}

inline void from_json(const nlohmann::json& j, PCA& pca)
{

  index rows = j.at("rows").get<index>();
  if (rows == 0) // an unfitted PCA, see check_json()
  {
    pca = PCA();
    return;
  }
  index cols = j.at("cols").get<index>();
  index numPoints = 2; // default for backwards compatibility

  RealMatrix bases(rows, cols);
  RealVector mean(rows);
  RealVector values(cols);
  j.at("mean").get_to(mean);
  j.at("values").get_to(values);
  j.at("bases").get_to(bases);
  if (j.contains("numpoints")) { j.at("numpoints").get_to(numPoints); }
  pca.init(bases, values, mean, numPoints);
}


// LabelSetEncoder
inline void to_json(nlohmann::json& j, const LabelSetEncoder& lse)
{
  FluidTensor<std::string, 1> labels(lse.numLabels());
  lse.getLabels(labels);
  j["labels"] = FluidTensorView<std::string, 1>(labels);
  j["rows"] = labels.size();
}

// An encoder's JSON, as to_json writes it: "rows" different strings in
// "labels". An encoder of no labels, as an unfitted one is, loads as an
// unfitted encoder.
inline bool check_json(const nlohmann::json& j, const LabelSetEncoder&)
{
  using fluid::impl::areUniqueJSON, fluid::impl::isEmptyJSON,
      fluid::impl::isIndexJSON;
  if (!j.contains("rows") || !j.contains("labels") ||
      !isIndexJSON(j.at("rows")))
    return false;
  index                 rows = j.at("rows").get<index>();
  const nlohmann::json& labels = j.at("labels");
  if (rows == 0) return isEmptyJSON(labels);
  return labels.is_array() && labels.size() == asUnsigned(rows) &&
         areUniqueJSON(labels);
}

inline void from_json(const nlohmann::json& j, LabelSetEncoder& lse)
{
  index rows = j.at("rows").get<index>();
  if (rows == 0) // an unfitted encoder, see check_json()
  {
    lse.clear();
    return;
  }
  FluidTensor<std::string, 1> labels(rows);
  j.at("labels").get_to(labels);
  lse.init(labels);
}

// MLP
inline void to_json(nlohmann::json& j, const MLP& mlp)
{
  using namespace std;
  for (index i = 0; i < mlp.size(); i++)
  {
    nlohmann::json layer;
    index          rows = mlp.inputSize(i);
    index          cols = mlp.outputSize(i + 1);
    RealMatrix     W(rows, cols);
    RealVector     b(cols);
    index          a;
    mlp.getParameters(i, W, b, a);
    layer["weights"] = RealMatrixView(W);
    layer["biases"] = RealVectorView(b);
    layer["activation"] = a;
    layer["rows"] = rows;
    layer["cols"] = cols;
    j["layers"].push_back(layer);
  }
}

// Whether j is the JSON of an MLP without layers: null, as an unfitted one
// writes it, or an object of no "layers" or of empty ones
inline bool isUnfittedMLPJSON(const nlohmann::json& j)
{
  return j.is_null() ||
         (j.is_object() &&
          (!j.contains("layers") || fluid::impl::isEmptyJSON(j.at("layers"))));
}

// An MLP's JSON, as to_json writes it: its "layers", each of "rows" inputs and
// "cols" outputs, which are the next one's inputs, with its "weights", "rows"
// vectors of "cols" values, its "biases", "cols" values, and its "activation",
// a whole number for one of NNActivations::Activation. An unfitted MLP has no
// layers, and writes null: it loads as an unfitted MLP.
inline bool check_json(const nlohmann::json& j, const MLP&)
{
  using fluid::impl::isIndexJSON, fluid::impl::isMatrixJSON,
      fluid::impl::isPointJSON;
  constexpr index lastActivation =
      static_cast<index>(NNActivations::Activation::kTanh);
  if (isUnfittedMLPJSON(j)) return true;
  if (!j.is_object() || !j.at("layers").is_array()) return false;
  index inputs = 0; // of the next layer, from the second
  for (const nlohmann::json& layer : j.at("layers"))
  {
    if (!layer.is_object() || !layer.contains("rows") ||
        !layer.contains("cols") || !layer.contains("weights") ||
        !layer.contains("biases") || !layer.contains("activation") ||
        !isIndexJSON(layer.at("rows")) || !isIndexJSON(layer.at("cols")) ||
        !isIndexJSON(layer.at("activation"), lastActivation))
      return false;
    index rows = layer.at("rows").get<index>();
    index cols = layer.at("cols").get<index>();
    if (rows < 1 || cols < 1 || (inputs > 0 && rows != inputs) ||
        !isMatrixJSON<double>(layer.at("weights"), rows, cols) ||
        !isPointJSON<double>(layer.at("biases"), cols))
      return false;
    inputs = cols;
  }
  return true;
}

// The number of outputs of the MLP whose JSON j is, as check_json() allows it:
// 0 for an unfitted MLP
inline index outputsOfMLPJSON(const nlohmann::json& j)
{
  if (isUnfittedMLPJSON(j)) return 0;
  return j.at("layers").back().at("cols").get<index>();
}

inline void from_json(const nlohmann::json& j, MLP& mlp)
{
  using namespace std;
  if (isUnfittedMLPJSON(j)) // see check_json()
  {
    mlp = MLP();
    return;
  }
  const nlohmann::json& layers = j.at("layers");
  index                 nLayers = asSigned(layers.size());
  index                 inputSize = layers.at(0).at("rows").get<index>();
  index outputSize = layers.at(asUnsigned(nLayers - 1)).at("cols").get<index>();
  index activation = layers.at(0).at("activation").get<index>();
  index finalActivation =
      layers.at(asUnsigned(nLayers - 1)).at("activation").get<index>();
  FluidTensor<index, 1> hiddenSizes(nLayers - 1);
  for (index i = 0; i < nLayers - 1; i++)
    hiddenSizes(i) = layers.at(asUnsigned(i)).at("cols").get<index>();
  mlp.init(inputSize, outputSize, hiddenSizes, activation, finalActivation,
           -1); // FIXME why do we this line?
  for (index i = 0; i < nLayers; i++)
  {
    const nlohmann::json& l = layers.at(asUnsigned(i));
    index                 rows = l.at("rows").get<index>();
    index                 cols = l.at("cols").get<index>();
    RealMatrix            W(rows, cols);
    l.at("weights").get_to(W);
    RealVector b(cols);
    l.at("biases").get_to(b);
    index a = l.at("activation").get<index>();
    mlp.setParameters(i, W, b, a);
  }
  mlp.setTrained(true);
}

// UMAP
inline void to_json(nlohmann::json& j, const UMAP& umap)
{
  RealMatrix embedding(umap.size(), umap.dims());
  umap.getEmbedding(embedding);
  j["embedding"] = RealMatrixView(embedding);
  j["rows"] = embedding.rows();
  j["cols"] = embedding.cols();
  j["tree"] = umap.getTree();
  j["a"] = umap.getA();
  j["b"] = umap.getB();
  j["k"] = umap.getK();
}

// Whether each of the ids of a tree, as its check allows them, is that of a
// row of n, from "0" to n - 1, written as std::to_string() writes it
inline bool areRowIdsJSON(const nlohmann::json& ids, index n)
{
  const std::string last = std::to_string(n - 1);
  return std::all_of(ids.begin(), ids.end(), [&last](const nlohmann::json& id) {
    if (!id.is_string()) return false;
    const std::string& s = id.get_ref<const std::string&>();
    return !s.empty() && (s.size() == 1 || s[0] != '0') &&
           std::all_of(s.begin(), s.end(),
                       [](char c) { return c >= '0' && c <= '9'; }) &&
           (s.size() < last.size() || (s.size() == last.size() && s <= last));
  });
}

// A UMAP's JSON, as to_json writes it: the "embedding" of "rows" points in
// "cols" dimensions, the "tree" of the points it was fitted to, whose ids are
// their rows in the embedding, as its transforms read them with stoi() to find
// those, the "k" neighbours they find in it, at least 1 and at most "rows", and
// "a" and "b". An unfitted UMAP, as clear() leaves one too, writes "rows" as 0,
// "embedding" as null and a tree of no points: it loads as an unfitted UMAP.
inline bool check_json(const nlohmann::json& j, const UMAP&)
{
  using fluid::impl::isEmptyJSON, fluid::impl::isIndexJSON,
      fluid::impl::isMatrixJSON;
  if (!j.contains("rows") || !j.contains("cols") || !j.contains("embedding") ||
      !j.contains("tree") || !j.contains("a") || !j.contains("b") ||
      !j.contains("k") || !isIndexJSON(j.at("rows")) ||
      !isIndexJSON(j.at("cols")) || !isIndexJSON(j.at("k")) ||
      !j.at("a").is_number() || !j.at("b").is_number())
    return false;
  const nlohmann::json& tree = j.at("tree");
  index                 rows = j.at("rows").get<index>();
  if (!check_json(tree, KDTree()) || tree.at("rows").get<index>() != rows)
    return false;
  if (rows == 0) return isEmptyJSON(j.at("embedding"));
  index cols = j.at("cols").get<index>();
  index k = j.at("k").get<index>();
  return cols >= 1 && k >= 1 && k <= rows &&
         isMatrixJSON<double>(j.at("embedding"), rows, cols) &&
         areRowIdsJSON(tree.at("ids"), rows);
}

inline void from_json(const nlohmann::json& j, UMAP& umap)
{
  index rows = j.at("rows").get<index>();
  if (rows == 0) // an unfitted UMAP, see check_json()
  {
    umap = UMAP();
    return;
  }
  index      cols = j.at("cols").get<index>();
  RealMatrix embedding(rows, cols);
  j.at("embedding").get_to(embedding);
  KDTree tree = j.at("tree").get<algorithm::KDTree>();
  double a = j.at("a").get<double>();
  double b = j.at("b").get<double>();
  index  k = j.at("k").get<index>();
  umap.init(embedding, tree, k, a, b);
}

} // namespace algorithm

class JSONFile
{
public:
  using json = nlohmann::json;
  using string = std::string;
  using fstream = std::fstream;

  JSONFile(string fileName, string rw) : mFileName(fileName), mRW(rw)
  {
    assert(rw == "r" || rw == "w");
    if (fileName.empty())
    {
      mError = "Filename not specified";
      return;
    }
    if (mRW == "r") { openRead(); }
    else if (mRW == "w") { openWrite(); }
    else
    {
      mError = "Invalid read/write specifier";
    }
  }

  void openRead()
  {
    mFile.open(mFileName, fstream::in);
    if (mFile.fail()) mError = "File not found";
  }

  void openWrite()
  {
    mFile.open(mFileName, fstream::out);
    if (mFile.fail()) mError = "Could not open file for writing";
  }

  string error() { return mError; }

  bool ok() { return mError.empty(); }

  bool write(json data)
  {
    if (ok())
    {
      mFile << data.dump(2) << std::endl;
      return mFile.good();
    }
    return false;
  }

  json read()
  {
    json result;
    if (ok())
    {
      result = json::parse(mFile, nullptr, false);
      if (result.is_discarded()) mError = "Error parsing JSON";
    }
    return result;
  }

private:
  fstream mFile;
  json    mData;
  string  mFileName;
  string  mRW;
  string  mError;
};

} // namespace fluid
