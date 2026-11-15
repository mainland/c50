/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#ifndef C50_LIMITS_H
#define C50_LIMITS_H

namespace c50::core {

/* The most split-evaluation workers that a context accepts. It also sizes the
   workspace table of the split scheduler. The public header and the guides
   state the value, so update them when it changes. Not part of the installed
   headers. */
inline constexpr unsigned max_split_workers = 8;

/* The most boosting trials that training and the model loader accept. The
   public header and the guides state the value, so update them when it
   changes. */
inline constexpr unsigned max_trials = 1000;

/* The number of sampling seeds, which are 0 through seed_count - 1. The public
   header and the guides state the largest seed, so update them when it
   changes. The model loader rejects a larger seed. The estimator draws its
   seed from this range, so the number of seeds decides which rows a given
   random_state samples. The command line reduces a seed by masking, which
   needs a power of two. */
inline constexpr unsigned seed_count = 4096;
inline constexpr unsigned max_seed = seed_count - 1;

/* The bounds of the minimum case count, the confidence factor, and the sample
   fraction, which the library checks and the command line checks again in
   percent. The guides state them, so update those when they change. */
inline constexpr double min_minimum_cases = 1;
inline constexpr double max_minimum_cases = 1000000;
inline constexpr double max_confidence_factor = 1;
inline constexpr double max_sample_fraction = 0.999;

}  // namespace c50::core

#endif
