/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#ifndef C50_C50_HPP
#define C50_C50_HPP

#include <stdexcept>
#include <string>

namespace c50 {
namespace detail {
struct context_state;
}

/** Failure categories reported by the native library. */
enum class error_code {
    invalid_argument, /**< Invalid option or input descriptor. */
    io_error,         /**< Stream failure or missing required costs. */
    parse_error,      /**< Invalid schema, cases, costs, or model text. */
    unsupported,      /**< Unsupported schema or operation. */
    internal_error    /**< Operation-state or internal invariant failure. */
};

/** An input or operation failure with a diagnostic and category. */
class exception : public std::runtime_error {
public:
    /** Construct a diagnostic with the supplied category.
     * @param code Failure category.
     * @param message Human-readable diagnostic. */
    exception(error_code code, const std::string &message);
    /** @return The failure category. */
    error_code code() const noexcept;
private:
    error_code code_;
};
}
#endif
