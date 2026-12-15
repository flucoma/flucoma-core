/*
Part of the Fluid Corpus Manipulation Project (http://www.flucoma.org/)
Copyright University of Huddersfield.
Licensed under the BSD-3 License.
See license.md file in the project root for full license information.
This project has received funding from the European Research Council (ERC)
under the European Union’s Horizon 2020 research and innovation programme
(grant agreement No 725899).
*/

#pragma once

#include "../util/AlgorithmUtils.hpp"
#include "../util/FluidEigenMappings.hpp"
#include "../../data/TensorTypes.hpp"
#include <Eigen/Core>
#include <Eigen/SVD>
#include <algorithm>
#include <cassert>
#include <cmath>

namespace fluid {
namespace algorithm {

class PCA
{
public:
  using MatrixXd = Eigen::MatrixXd;
  using VectorXd = Eigen::VectorXd;
  using ArrayXd = Eigen::ArrayXd;

  void init(RealMatrixView in)
  {
    using namespace Eigen;
    using namespace _impl;
    MatrixXd input = asEigen<Matrix>(in);
    mNumDataPoints = input.rows();
    mMean = input.colwise().mean();
    MatrixXd         X = (input.rowwise() - mMean.transpose());
    BDCSVD<MatrixXd> svd(X.matrix(), ComputeThinV | ComputeThinU);
    mBases = svd.matrixV();
    mValues = svd.singularValues();
    mExplainedVariance = mValues.array().square() / (mNumDataPoints - 1);
    mInitialized = true;
  }

  void init(RealMatrixView bases, RealVectorView values, RealVectorView mean,
            index numDataPoints = 2)
  {
    mBases = _impl::asEigen<Eigen::Matrix>(bases);
    mValues = _impl::asEigen<Eigen::Matrix>(values);
    mMean = _impl::asEigen<Eigen::Matrix>(mean);
    mNumDataPoints = numDataPoints;
    mExplainedVariance = mValues.array().square() / (mNumDataPoints - 1);
    mInitialized = true;
  }

  void processFrame(const RealVectorView in, RealVectorView out, index k,
                    bool whiten = false) const
  {
    using namespace Eigen;
    using namespace _impl;
    if (k > mBases.cols()) return;
    FluidEigenMap<Matrix> input = asEigen<Matrix>(in);
    input = input - mMean;
    FluidEigenMap<Matrix> result = asEigen<Matrix>(out);
    // this avoids Eigen making a temporary (sorry):
    result.transpose().noalias() =
        input.transpose() * mBases.block(0, 0, mBases.rows(), k);

    if (whiten)
    {
      auto norm = mExplainedVariance.segment(0, k).max(epsilon).rsqrt();
      result.array() *= norm;
    }
  }

  // Reads one of in's values for each component, from the first, and counts
  // components it has no value for as 0. Fitted to fewer points than values,
  // a PCA has fewer components than values
  void inverseProcessFrame(RealVectorView in, RealVectorView out, bool whiten = false) const
  {
    using namespace Eigen;
    using namespace _impl;
    
    index k = std::min(in.size(), size());
    if(!whiten)
    {
      asEigen<Matrix>(out) =
          mMean + (asEigen<Matrix>(in).topRows(k).transpose() *
                   mBases.leftCols(k).transpose())
                      .transpose();
    }
    else
    {
      asEigen<Matrix>(out) = mMean +  (asEigen<Matrix>(in).topRows(k).transpose() *
            (mExplainedVariance.head(k).sqrt().matrix().asDiagonal() * mBases.leftCols(k).transpose())).transpose();
    }    
  }

  double process(const RealMatrixView in, RealMatrixView out, index k,
                 bool whiten = false) const
  {
    using namespace Eigen;
    using namespace _impl;

    if (k > mBases.cols()) return 0;
    MatrixXd input = asEigen<Matrix>(in);
    MatrixXd result = (input.rowwise() - mMean.transpose()) *
                      mBases.block(0, 0, mBases.rows(), k);
    if (whiten)
    {
      ArrayXd norm = mExplainedVariance.segment(0, k).max(epsilon).rsqrt();
      result = result.array().rowwise() * norm.transpose().max(epsilon);
    }
    double variance = 0;

    double total = mExplainedVariance.sum();
    for (index i = 0; i < k; i++) variance += mExplainedVariance[i];
    out <<= _impl::asFluid(result);

    return variance / total;
  }

  // Reads one of in's columns for each component, as inverseProcessFrame()
  // reads values
  void inverseProcess(RealMatrixView in, RealMatrixView out, bool whiten = false) const
  {
    using namespace Eigen;

    if (in.cols() > dims()) return;
    if (out.cols() < in.cols()) return;

    index k = std::min(in.cols(), size());
    if (!whiten)
      _impl::asEigen<Matrix>(out) =
          (_impl::asEigen<Matrix>(in).leftCols(k) *
           mBases.leftCols(k).transpose())
              .rowwise() +
          mMean.transpose();

    else
    {
      _impl::asEigen<Matrix>(out) =
          (_impl::asEigen<Matrix>(in).leftCols(k) *
           (mExplainedVariance.head(k).sqrt().matrix().asDiagonal() *
            mBases.leftCols(k).transpose()))
              .rowwise() +
          mMean.transpose();
    }
  }

  bool  initialized() const { return mInitialized; }

  void  getBases(RealMatrixView out) const { out <<= _impl::asFluid(mBases); }
  void  getValues(RealVectorView out) const { out <<= _impl::asFluid(mValues); }
  void  getMean(RealVectorView out) const { out <<= _impl::asFluid(mMean); }
  index getNumDataPoints() const { return mNumDataPoints; }

  index dims() const { return mBases.rows(); }
  index size() const { return mBases.cols(); }
  void  clear()
  {
    mBases.setZero();
    mMean.setZero();
    mInitialized = false;
  }

  MatrixXd mBases;
  VectorXd mValues;
  ArrayXd  mExplainedVariance;
  VectorXd mMean;
  index    mNumDataPoints{0};
  bool     mInitialized{false};
};
}// namespace algorithm
}// namespace fluid
