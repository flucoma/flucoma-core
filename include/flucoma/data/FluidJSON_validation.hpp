#pragma once

// The checks DataClient::read() and load() make of JSON before they read it
// into a DataSet, LabelSet or model with the from_json of FluidJSON.hpp

#include "FluidDataSet.hpp"
#include "FluidIndex.hpp"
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
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace fluid {

enum class JSONTypes { STRING, NUMBER, OBJECT, ARRAY, BOOLEAN };

inline bool check_json(const nlohmann::json&           j,
                       const std::vector<std::string>& keys,
                       const std::vector<JSONTypes>&   types)
{
  if (keys.size() != types.size()) return false;
  for (index i = 0; i < asSigned(keys.size()); i++)
  {
    const std::string& key = keys[asUnsigned(i)];
    if (!j.contains(key)) return false;
    const nlohmann::json& value = j.at(key);
    switch (types[asUnsigned(i)])
    {
    case JSONTypes::STRING:
      if (!value.is_string()) return false;
      break;
    case JSONTypes::NUMBER:
      if (!value.is_number()) return false;
      break;
    case JSONTypes::OBJECT:
      if (!value.is_object()) return false;
      break;
    case JSONTypes::ARRAY:
      if (!value.is_array()) return false;
      break;
    case JSONTypes::BOOLEAN:
      if (!value.is_boolean()) return false;
      break;
    }
    if (value.is_null()) return false;
  }
  return true;
}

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

namespace algorithm {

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

inline bool check_json(const nlohmann::json& j, const KMeans&)
{
  return fluid::check_json(
      j, {"rows", "cols", "means"},
      {JSONTypes::NUMBER, JSONTypes::NUMBER, JSONTypes::ARRAY});
}

inline bool check_json(const nlohmann::json& j, const SKMeans&)
{
  return fluid::check_json(
      j, {"rows", "cols", "means"},
      {JSONTypes::NUMBER, JSONTypes::NUMBER, JSONTypes::ARRAY});
}

inline bool check_json(const nlohmann::json& j, const Normalization&)
{
  return fluid::check_json(j, {"cols", "data_min", "data_max", "min", "max"},
                           {JSONTypes::NUMBER, JSONTypes::ARRAY,
                            JSONTypes::ARRAY, JSONTypes::NUMBER,
                            JSONTypes::NUMBER});
}

inline bool check_json(const nlohmann::json& j, const RobustScaling&)
{
  return fluid::check_json(
      j, {"cols", "median", "range", "data_low", "data_high", "low", "high"},
      {JSONTypes::NUMBER, JSONTypes::ARRAY, JSONTypes::ARRAY, JSONTypes::ARRAY,
       JSONTypes::ARRAY, JSONTypes::NUMBER, JSONTypes::NUMBER});
}

inline bool check_json(const nlohmann::json& j, const Standardization&)
{
  return fluid::check_json(
      j, {"cols", "mean", "std"},
      {JSONTypes::NUMBER, JSONTypes::ARRAY, JSONTypes::ARRAY});
}

inline bool check_json(const nlohmann::json& j, const PCA&)
{
  return fluid::check_json(j, {"rows", "cols", "bases", "values", "mean"},
                           {JSONTypes::NUMBER, JSONTypes::NUMBER,
                            JSONTypes::ARRAY, JSONTypes::ARRAY,
                            JSONTypes::ARRAY});
}

inline bool check_json(const nlohmann::json& j, const LabelSetEncoder&)
{
  return fluid::check_json(j, {"rows", "labels", "bases", "mean"},
                           {JSONTypes::NUMBER, JSONTypes::ARRAY});
}

inline bool check_json(const nlohmann::json& j, const MLP&)
{ return fluid::check_json(j, {"layers"}, {JSONTypes::ARRAY}); }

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

} // namespace algorithm
} // namespace fluid
