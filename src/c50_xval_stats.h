/* Derived from C5.0 Release 2.07 GPL Edition, copyright 2010 Rulequest
   Research Pty Ltd. */
/* Modifications Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#ifndef C50_XVAL_STATS_H
#define C50_XVAL_STATS_H

#include <cmath>

namespace c50::core {

/* Assign the remainder cases to the last folds, in input order. Callers
   supply positive case and fold counts and a zero-based fold index. */
inline int cross_validation_fold_size(int cases, int folds, int fold)
{
    return cases / folds + (fold >= folds - cases % folds);
}

/* Keep the summary arithmetic in float through the variance calculation. */
inline float cross_validation_standard_error(float sum, float sum_squared,
                                             int count)
{
    const float mean = sum / count;
    return std::sqrt(static_cast<double>(
        ((sum_squared - count * mean * mean) / (count - 1)) / count));
}

}  // namespace c50::core

#endif
