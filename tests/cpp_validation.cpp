/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */
#include <c50/c50.hpp>
#include "c50_limits.h"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

static void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}
template<class F> static void rejects(c50::error_code code, F operation,
                                      const std::string &label = {})
{
    const std::string where = label.empty() ? "" : " (" + label + ")";
    try { operation(); }
    catch (const c50::exception &error) {
        require(error.code() == code, (error.what() + where).c_str());
        require(*error.what(), ("missing diagnostic" + where).c_str());
        return;
    }
    throw std::runtime_error("invalid input accepted" + where);
}
template<class F> static void bounds(F operation)
{
    try { operation(); }
    catch (const std::out_of_range &) { return; }
    throw std::runtime_error("invalid index accepted");
}
static const std::string names = "low, high.\nsignal: continuous.\ngroup: alpha, beta.\n";
static const std::string header = "id=\"See5/C5.0 2.07 GPL Edition 2026-09-19\"\n";
static const std::string tree = header +
    "entries=\"1\"\n"
    "type=\"2\" class=\"low\" att=\"signal\" forks=\"3\" cut=\"1\" freq=\"1,1\"\n"
    "type=\"0\" class=\"low\" freq=\"1,1\"\n"
    "type=\"0\" class=\"low\" freq=\"1,0\"\n"
    "type=\"0\" class=\"high\" freq=\"0,1\"\n";
static const auto invalid = c50::error_code::invalid_argument;
static const auto parse = c50::error_code::parse_error;

static void model_validation()
{
    c50::context context;
    const auto kind = c50::model_kind::tree;
    auto model = c50::model::load(context, kind, names, tree);
    auto result = model.predict(context, "0.5, alpha, ?\n2, beta, ?\n?, alpha, ?\nN/A, beta, ?\n");
    require(result.size() == 4 && result.class_count() == 2 &&
            result.class_name(0) == "low" && result.class_name(1) == "high", "metadata");
    for (std::size_t row = 0; row < 4; ++row) {
        require(result.class_index(row) == (row == 1 ? 1u : 0u), "class prediction");
        require(result.confidence(row) == (row == 3 ? 0.5 : 1), "confidence");
    }
    require(result.score(0, 0) == 1 && result.score(0, 1) == 0 &&
            result.score(1, 0) == 0 && result.score(1, 1) == 1 &&
            result.score(2, 0) == 1 && result.score(2, 1) == 1, "scores");
    bounds([&] { result.class_name(2); });
    bounds([&] { result.class_index(4); });
    bounds([&] { result.confidence(4); });
    bounds([&] { result.score(4, 0); });
    bounds([&] { result.score(0, 2); });
    result = model.predict(context, std::string_view{});
    require(result.size() == 0 && result.class_count() == 2, "empty text batch");
    rejects(parse, [&] { model.predict(context, "0.5"); });
    rejects(parse, [&] { model.predict(context, "0.5, gamma, ?\n"); });
    const std::string nul(1, '\0');
    rejects(invalid, [&] { model.predict(context, nul); });
    rejects(invalid, [&] { c50::model::load(context, kind, names + nul, tree); });
    rejects(invalid, [&] { c50::model::load(context, kind, names, tree + nul); });
    rejects(invalid, [&] { c50::model::load(context, kind, names, tree, nul); });
    rejects(invalid, [&] { c50::model::load(context, static_cast<c50::model_kind>(10), names, tree); });
    rejects(invalid, [&] { c50::model::load(context, kind, "", tree); });
    rejects(invalid, [&] { c50::model::load(context, kind, names, ""); });
    for (const auto &bad : {header, header + "entries=\"0\"\n",
                            tree.substr(0, tree.rfind("type=\"0\""))})
        rejects(parse, [&] { c50::model::load(context, kind, names, bad); });
    const std::string rules = header + "entries=\"1\"\nrules=\"1\" default=\"low\"\n"
        "conds=\"0\" cover=\"1\" ok=\"1\" lift=\"1\" class=\"low\"\n";
    auto rule_model = c50::model::load(context, c50::model_kind::rules, names, rules);
    require(rule_model.kind() == c50::model_kind::rules, "rules kind");
    const std::string bad_rules = header + "entries=\"1\"\nrules=\"1\" default=\"low\"\n"
        "conds=\"1\" cover=\"1\" ok=\"1\" lift=\"1\" class=\"low\"\ntype=\"2\" att=\"signal\"";
    rejects(parse, [&] { c50::model::load(context, c50::model_kind::rules, names, bad_rules); });
    const std::string cost_tree = header + "costs=\"1\"\nentries=\"1\"\n"
        "type=\"0\" class=\"low\" freq=\"6,4\"\n";
    rejects(invalid, [&] { c50::model::load(context, kind, names, cost_tree); });
    auto cost_model = c50::model::load(context, kind, names, cost_tree, "low, high: 5\n");
    c50::context other;
    for (int iteration = 0; iteration < 8; ++iteration) {
        require(cost_model.predict(context, "1, alpha, ?\n").class_index(0) == 1, "cost prediction");
        require(model.predict(other, "0.5, alpha, ?\n").class_index(0) == 0, "independent context");
        require(model.predict(context, "0.5, alpha, ?\n").class_index(0) == 0, "cost isolation");
    }
}

static void continuous_text_values()
{
    c50::context context;
    auto model = c50::model::load(context, c50::model_kind::tree, names, tree);
    for (const std::string value : {"nan", "inf", "-inf", "1e9999"}) {
        rejects(parse, [&] { model.predict(context, value + ", alpha, ?\n"); });
        require(model.predict(context, "2, alpha, ?\n").class_index(0) == 1,
                "prediction after rejecting nonfinite text");
    }
    auto result = model.predict(context,
        "3.4028234663852886e38, alpha, ?\n"
        "-3.4028234663852886e38, alpha, ?\n"
        "1e-40, alpha, ?\n"
        "0, alpha, ?\n-0, alpha, ?\n");
    require(result.size() == 5, "finite text row count");
    for (std::size_t row = 0; row < result.size(); ++row) {
        const std::size_t expected = row == 0 ? 1 : 0;
        require(result.class_index(row) == expected && result.confidence(row) == 1 &&
                result.score(row, expected) == 1 && result.score(row, 1 - expected) == 0,
                "finite text prediction");
    }
}

static void training_validation()
{
    c50::context context;
    const auto kind = c50::model_kind::tree;
    double values[] = {0, 0, 1, 1, 2, 0, 3, 1, 4, 0, 5, 1};
    std::size_t classes[] = {0, 0, 0, 1, 1, 1};
    c50::dense_dataset dataset(values, 6, 2, classes);
    auto model = c50::model::train(context, kind, names, dataset);
    c50::options options;
    for (unsigned trials : {0u, 1001u}) {
        options.trials = trials;
        rejects(invalid, [&] { c50::model::train(context, kind, names, dataset, options); });
    }
    for (double c50::options::*member : {&c50::options::minimum_cases,
         &c50::options::confidence_factor, &c50::options::sample_fraction}) {
        for (double value : {-1.0, 1000001.0, std::numeric_limits<double>::quiet_NaN()}) {
            options = {};
            options.*member = value;
            rejects(invalid, [&] { c50::model::train(context, kind, names, dataset, options); });
        }
    }
    // Each bound trains, and the next value beyond it does not.
    struct bound { double c50::options::*member; double low, high; };
    for (const bound &limit : {
             bound{&c50::options::minimum_cases, c50::core::min_minimum_cases,
                   c50::core::max_minimum_cases},
             bound{&c50::options::confidence_factor, 0, c50::core::max_confidence_factor},
             bound{&c50::options::sample_fraction, 0, c50::core::max_sample_fraction}}) {
        for (double value : {limit.low, limit.high}) {
            options = {};
            options.*limit.member = value;
            c50::model::train(context, kind, names, dataset, options);
        }
        for (double value : {std::nextafter(limit.low, -1e300),
                             std::nextafter(limit.high, 1e300)}) {
            options = {};
            options.*limit.member = value;
            rejects(invalid, [&] { c50::model::train(context, kind, names, dataset, options); });
        }
    }
    // The diagnostics name the bounds in plain decimal text.
    for (const auto &[member, text] : {
             std::pair<double c50::options::*, const char *>{
                 &c50::options::minimum_cases,
                 "options.minimum_cases must be between 1 and 1000000"},
             {&c50::options::confidence_factor,
              "options.confidence_factor must be between 0 and 1"},
             {&c50::options::sample_fraction,
              "options.sample_fraction must be between 0 and 0.999"}}) {
        options = {};
        options.*member = -1;
        try { c50::model::train(context, kind, names, dataset, options); }
        catch (const c50::exception &error) {
            require(std::string(error.what()).find(text) != std::string::npos, error.what());
            continue;
        }
        throw std::runtime_error("invalid option accepted");
    }
    options = {};
    options.trials = 1000;
    options.random_seed = 4095;
    c50::model::train(context, kind, names, dataset, options);
    options = {};
    options.random_seed = 4096;
    rejects(invalid, [&] { c50::model::train(context, kind, names, dataset, options); });
    options = {};
    options.ties = static_cast<c50::tie_order>(2);
    rejects(invalid, [&] { c50::model::train(context, kind, names, dataset, options); });
    auto bad = dataset;
    bad.row_stride = 1;
    rejects(invalid, [&] { c50::model::train(context, kind, names, bad); });
    bad = dataset; bad.class_indices = nullptr;
    rejects(invalid, [&] { c50::model::train(context, kind, names, bad); });
    bad = dataset; bad.values = nullptr;
    rejects(invalid, [&] { model.predict(context, bad); });
    bad = dataset; bad.row_count = std::numeric_limits<std::size_t>::max();
    rejects(invalid, [&] { model.predict(context, bad); });
    bad = dataset; bad.row_stride = std::numeric_limits<std::size_t>::max();
    rejects(invalid, [&] { model.predict(context, bad); });
    bad = dataset; bad.feature_count = 1;
    rejects(invalid, [&] { model.predict(context, bad); });
    values[1] = 2;
    rejects(invalid, [&] { model.predict(context, dataset); });
    values[1] = 0; values[0] = std::numeric_limits<double>::infinity();
    rejects(invalid, [&] { model.predict(context, dataset); });
    values[0] = 0; classes[0] = 2;
    rejects(invalid, [&] { c50::model::train(context, kind, names, dataset); });
    classes[0] = 0;
    rejects(c50::error_code::unsupported, [&] {
        c50::model::train(context, kind, "low, high.\nsignal: continuous.\ngroup: discrete 2.\n", dataset);
    });
    bad = dataset; bad.row_count = 0; bad.values = nullptr;
    auto empty = model.predict(context, bad);
    require(empty.size() == 0 && empty.class_count() == 2, "empty dense batch");
    rejects(invalid, [&] { c50::model::train(context, kind, names, bad); });
}

static void dense_support_checks()
{
    struct unsupported_schema { const char *kind, *names, *data; std::size_t width; };
    const unsupported_schema schemas[] = {
        {"implicit", "a, b.\nx: continuous.\nd := x * 2.\n", "0,a\n1,b\n", 2},
        {"ignored", "a, b.\nx: continuous.\ny: ignore.\n", "0,1,a\n1,2,b\n", 2},
        {"label", "a, b.\nx: continuous.\nid: label.\n", "0,p,a\n1,q,b\n", 2},
        {"date", "a, b.\nx: continuous.\nd: date.\n", "0,2020/01/01,a\n1,2020/01/02,b\n", 2},
        {"time", "a, b.\nx: continuous.\nt: time.\n", "0,10:00:00,a\n1,10:00:01,b\n", 2},
        {"timestamp", "a, b.\nx: continuous.\nt: timestamp.\n",
         "0,2020/01/01 10:00:00,a\n1,2020/01/01 10:00:01,b\n", 2},
        {"discrete", "a, b.\nx: continuous.\ng: discrete 2.\n", "0,u,a\n1,v,b\n", 2},
        {"class", "cls.\nx: continuous.\ncls: a, b.\n", "0,a\n1,b\n", 1},
    };
    c50::context context;
    const double values[] = {0, 0, 0, 0, 0, 0, 0, 0};
    const std::size_t classes[] = {0, 1};
    const auto unsupported = c50::error_code::unsupported;
    // Every dense operation checks the schema before the dataset, so the
    // rows, the width, and the buffers must not decide the result. The
    // widths include zero, which leaves no element addressable, and the
    // null-buffer variants include a dataset that has no storage at all.
    const auto exercise = [&](c50::model &model, const std::string &names_data,
                              const std::string &label, std::size_t width,
                              c50::error_code expected) {
        for (std::size_t rows : {0u, 2u}) {
            for (bool null_buffers : {false, true}) {
                const std::string where = label + " at width " +
                    std::to_string(width) + ", " + std::to_string(rows) +
                    " rows" + (null_buffers ? ", null buffers" : "");
                const c50::dense_dataset cases(
                    null_buffers ? nullptr : values, rows, width);
                const c50::dense_dataset training(
                    null_buffers ? nullptr : values, rows, width,
                    null_buffers ? nullptr : classes);
                auto predictor = model.prepare_predictor();
                rejects(expected, [&] { model.predict(context, cases); },
                        where + ", predict");
                rejects(expected, [&] { model.attribute_usage(context, cases); },
                        where + ", attribute usage");
                rejects(expected, [&] { predictor.predict(cases); },
                        where + ", predictor");
                rejects(expected, [&] {
                    c50::model::train(context, c50::model_kind::tree,
                                      names_data, training);
                }, where + ", train");
            }
        }
    };
    for (const auto &schema : schemas) {
        auto model = c50::model::train(context, c50::model_kind::tree, schema.names, schema.data);
        for (std::size_t width : {std::size_t{0}, schema.width, schema.width + 1})
            exercise(model, schema.names, schema.kind, width, unsupported);
    }
    const char dense_schema[] = "a, b.\nx: continuous.\ny: continuous.\n";
    auto model = c50::model::train(context, c50::model_kind::tree, dense_schema, "0,1,a\n1,2,b\n");
    // A supported schema still rejects a mismatched width, zero included.
    // Zero rows with training are rejected for their own reason.
    for (std::size_t width : {0u, 1u, 3u}) {
        const std::string label = "supported at width " + std::to_string(width);
        const c50::dense_dataset cases(values, 2, width);
        const c50::dense_dataset training(values, 2, width, classes);
        auto predictor = model.prepare_predictor();
        rejects(invalid, [&] { model.predict(context, cases); }, label);
        rejects(invalid, [&] { model.attribute_usage(context, cases); }, label);
        rejects(invalid, [&] { predictor.predict(cases); }, label);
        rejects(invalid, [&] {
            c50::model::train(context, c50::model_kind::tree, dense_schema, training);
        }, label);
        const c50::dense_dataset none(nullptr, 2, width);
        rejects(invalid, [&] { model.predict(context, none); }, label + ", null buffer");
    }
}

static void boosted_missing_values()
{
    const std::string schema = "a, b, c, d.\nx: continuous.\ny: continuous.\nz: continuous.\n";
    const std::string data = "?, ?, -1.5, a\n?, ?, ?, b\n?, 0.5, -3, c\n?, 4, ?, d\n"
                             "0, 0.5, ?, a\n-4, -3, ?, b\n-3, -1.5, 2.5, c\n-1.5, ?, -3, d\n";
    c50::context context;
    c50::options options;
    options.trials = 3;
    options.minimum_cases = 1;
    auto model = c50::model::train(context, c50::model_kind::rules, schema, data, options);
    auto result = model.predict(context, data);
    require(result.size() == 8 && result.class_count() == 4, "boosted missing shape");
    for (std::size_t row = 0; row < result.size(); ++row) {
        require(std::isfinite(result.confidence(row)), "boosted missing confidence");
        for (std::size_t index = 0; index < result.class_count(); ++index)
            require(std::isfinite(result.score(row, index)), "boosted missing score");
    }
}
int main()
{
    try { model_validation(); continuous_text_values(); training_validation(); dense_support_checks(); boosted_missing_values(); }
    catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
