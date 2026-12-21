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

inline bool check_json(const nlohmann::json& j, const KDTree&)
{
  return fluid::check_json(j, {"rows", "cols", "data", "tree", "ids"},
                           {JSONTypes::NUMBER, JSONTypes::NUMBER,
                            JSONTypes::ARRAY, JSONTypes::ARRAY,
                            JSONTypes::ARRAY});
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

inline bool check_json(const nlohmann::json& j, const UMAP&)
{
  return fluid::check_json(j, {"rows", "cols", "embedding", "a", "b", "k"},
                           {JSONTypes::NUMBER, JSONTypes::NUMBER,
                            JSONTypes::ARRAY, JSONTypes::NUMBER,
                            JSONTypes::NUMBER, JSONTypes::NUMBER});
}

} // namespace algorithm
} // namespace fluid
