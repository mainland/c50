/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#include <c50/c50.hpp>

#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
void require(bool value, const char *message)
{
    if (!value) throw std::runtime_error(message);
}

bool contains(const std::string &text, const char *part)
{
    return text.find(part) != std::string::npos;
}

// The class is an attribute whose values name the classes.
void class_from_attribute()
{
    const std::string names = "k.\nx: continuous.\nk: lo, mid, hi.\n";
    const std::string data =
        "1, lo\n2, lo\n3, lo\n4, mid\n5, mid\n6, mid\n7, hi\n8, hi\n9, hi\n";
    const std::vector<std::string> expected{"lo", "mid", "hi"};

    c50::context context;
    auto model = c50::model::train(context, c50::model_kind::tree, names, data);
    require(model.inspect(context).class_names == expected,
            "class names come from the class attribute");
    require(contains(model.serialized_data(), "class=\"mid\""),
            "the saved tree names a class of the attribute");

    // Another operation in the same workspace rebuilds the schema, so the
    // class names must not refer to the first one.
    const std::string other_names = "k.\nx: continuous.\nk: a, b.\n";
    auto other = c50::model::train(context, c50::model_kind::tree, other_names,
                                   "1, a\n2, a\n3, b\n4, b\n");
    require(other.inspect(context).class_names ==
                std::vector<std::string>({"a", "b"}),
            "a second schema in one workspace");

    auto loaded = c50::model::load(context, c50::model_kind::tree, names,
                                   model.serialized_data());
    auto predictions = loaded.predict(context, "1, ?\n5, ?\n9, ?\n");
    require(predictions.class_count() == 3, "class count");
    for (std::size_t index = 0; index < 3; ++index)
        require(predictions.class_name(index) == expected[index], "class name");
    require(predictions.class_index(0) == 0 && predictions.class_index(1) == 1 &&
            predictions.class_index(2) == 2, "predicted classes");
}

// A "discrete N" attribute cannot be the class, because its values would
// change while the data are read and the class names would change with them.
void dynamic_class_rejected()
{
    c50::context context;
    bool rejected = false;
    try {
        c50::model::train(context, c50::model_kind::tree,
                          "k.\nx: continuous.\nk: discrete 3.\n",
                          "1, a\n2, b\n3, a\n4, b\n");
    } catch (const c50::exception &error) {
        rejected = contains(error.what(), "list of discrete values");
    }
    require(rejected, "a discrete N class attribute is rejected");
}

// A "discrete N" attribute gains values while the data are read, and the model
// records them.
void dynamic_values()
{
    const std::string names = "no, yes.\ncolor: discrete 4.\n";
    const std::string data =
        "red, no\nred, no\nblue, yes\nblue, yes\ngreen, no\ngreen, no\n";
    c50::context context;
    auto model = c50::model::train(context, c50::model_kind::tree, names, data);
    const auto &text = model.serialized_data();
    require(contains(text, "att=\"color\" elts=\"red\",\"blue\",\"green\"\n"),
            "the model records the values read");

    auto loaded = c50::model::load(context, c50::model_kind::tree, names, text);
    auto predictions = loaded.predict(context, "red, ?\nblue, ?\npurple, ?\n");
    require(predictions.size() == 3, "a value not seen in training is accepted");
    require(predictions.class_name(predictions.class_index(1)) == "yes",
            "a learned value predicts its class");
}

// More values than a "discrete N" attribute allows are reported with the
// limit.
void dynamic_values_overflow()
{
    c50::context context;
    bool rejected = false;
    try {
        c50::model::train(context, c50::model_kind::tree,
                          "no, yes.\ncolor: discrete 2.\n",
                          "red, no\nblue, yes\ngreen, no\n");
    } catch (const c50::exception &error) {
        rejected = contains(error.what(), "too many values") &&
                   contains(error.what(), "max 2");
    }
    require(rejected, "too many values report the limit");
}

// A "discrete N" attribute takes N values. The data reader and the model
// loader fill the same dictionary and report the limit each in its own way.
void dynamic_value_capacity()
{
    const std::string names = "no, yes.\nx: discrete 2.\n";
    const std::string data = "red, no\nblue, yes\n";
    c50::context context;
    for (const auto kind : {c50::model_kind::tree, c50::model_kind::rules}) {
        std::string repeated;
        for (int copy = 0; copy < 16; ++copy) repeated += data;
        const auto model = c50::model::train(context, kind, names, repeated);
        const std::string text = model.serialized_data();
        const std::string elts = "elts=\"red\",\"blue\"";
        require(contains(text, elts.c_str()), "the dictionary is at capacity");

        const std::string cases = "red, ?\nblue, ?\ngreen, ?\n";
        const auto loaded = c50::model::load(context, kind, names, text);
        const auto direct = model.predict(context, cases);
        const auto reread = loaded.predict(context, cases);
        for (std::size_t row = 0; row < 3; ++row)
            require(direct.class_index(row) == reread.class_index(row),
                    "a full dictionary predicts alike after loading");

        bool rejected = false;
        try {
            c50::model::train(context, kind, names, data + "green, no\n");
        } catch (const c50::exception &error) {
            rejected = error.code() == c50::error_code::parse_error &&
                       contains(error.what(), "too many values") &&
                       contains(error.what(), "max 2");
        }
        require(rejected, "training one past capacity reports the limit");

        std::string extra = text;
        extra.replace(extra.find(elts), elts.size(), elts + ",\"green\"");
        rejected = false;
        try {
            c50::model::load(context, kind, names, extra);
        } catch (const c50::exception &error) {
            rejected = error.code() == c50::error_code::parse_error &&
                       contains(error.what(), "too many dynamic attribute values");
        }
        require(rejected, "loading one past capacity reports the limit");

        std::string missing;
        for (int copy = 0; copy < 4; ++copy) missing += "?, no\n?, yes\n?, no\n";
        std::string empty =
            c50::model::train(context, kind, names, missing).serialized_data();
        empty.insert(empty.find("entries"), "att=\"x\" elts=\"\"\n");
        const auto bare = c50::model::load(context, kind, names, empty);
        require(bare.predict(context, "red, ?\n").size() == 1,
                "an empty dictionary loads");
    }
}

// Segments of a continuous class attribute name the classes.
void thresholded_class()
{
    c50::context context;
    auto model = c50::model::load(
        context, c50::model_kind::tree,
        "y: 1, 2.5.\ny: continuous.\nx: continuous.\n",
        "entries=\"1\"\ntype=\"0\" class=\"y <= 1\" freq=\"1,0,0\"\n");
    require(model.inspect(context).class_names ==
                std::vector<std::string>({"y <= 1", "1 < y <= 2.5", "y > 2.5"}),
            "threshold class names");
}
void close_thresholds()
{
    const std::string names =
        "y: 1, 1.00000012, 1.00000024.\n"
        "x: red, green, blue, yellow.\ny: continuous.\n";
    const std::string data =
        "red, 0\ngreen, 1.00000012\nblue, 1.00000024\nyellow, 2\n";
    const std::string cases = "red, ?\ngreen, ?\nblue, ?\nyellow, ?\n";
    c50::context context;
    for (auto kind : {c50::model_kind::tree, c50::model_kind::rules}) {
        const auto trained = c50::model::train(context, kind, names, data + data + data);
        const auto loaded = c50::model::load(context, kind, names, trained.serialized_data());
        for (const auto *model : {&trained, &loaded}) {
            const auto inspection = model->inspect(context);
            const auto predictions = model->predict(context, cases);
            require(inspection.class_names.size() == 4, "four threshold classes");
            require(inspection.class_names[1] != inspection.class_names[2],
                    "distinct names for the middle intervals");
            for (std::size_t row = 0; row < 4; ++row) {
                require(predictions.class_index(row) == row, "predicted interval");
                require(predictions.class_name(row) == inspection.class_names[row],
                        "prediction and inspection class names agree");
            }
            if (kind == c50::model_kind::tree) {
                for (const auto &node : inspection.trees.at(0).nodes) {
                    if (node.kind == c50::node_kind::leaf && node.case_weight > 0)
                        require(node.class_weights.at(node.predicted_class) ==
                                    node.case_weight, "pure leaf names its interval");
                }
            }
        }
    }

    const std::string header = "id=\"See5/C5.0 2.07 GPL Edition\"\nentries=\"1\"\n";
    const auto tree = c50::model_kind::tree;
    const auto rules = c50::model_kind::rules;

    const auto legacy_tree = c50::model::load(
        context, tree, names, header + "type=\"0\" class=\"y > 1\" freq=\"0,0,0,4\"\n");
    require(legacy_tree.inspect(context).trees.at(0).nodes.at(0).predicted_class == 3,
            "unique legacy leaf alias");
    require(legacy_tree.predict(context, cases).class_index(0) == 3,
            "legacy tree predicts the aliased interval");
    const auto legacy_cost_tree = c50::model::load(
        context, tree, names,
        "id=\"See5/C5.0 2.07 GPL Edition\"\ncosts=\"1\"\nentries=\"1\"\n"
        "type=\"0\" class=\"y > 1\" freq=\"0,0,0,4\"\n",
        "y > 1, y <= 1: 2\n");
    require(legacy_cost_tree.predict(context, cases).class_index(0) == 3,
            "legacy costs refer to the aliased interval");

    const std::string long_target(988, 'y');
    const std::string long_names = long_target +
        ": 1, 1.00000012, 1.00000024.\n"
        "x: red, green, blue, yellow.\n" + long_target + ": continuous.\n";
    const auto long_tree = c50::model::train(context, tree, long_names, data + data + data);
    const auto labels = long_tree.inspect(context).class_names;
    require(labels.at(2).size() >= 1000, "higher precision lengthens the label");
    const auto cost_tree = c50::model::train(
        context, tree, long_names, data + data + data, {},
        labels.at(2) + ", " + labels.at(1) + ": 2\n");
    require(cost_tree.inspect(context).class_names == labels,
            "costs accept the full higher-precision labels");

    const auto legacy_rules = c50::model::load(
        context, rules, names, header +
        "rules=\"1\" default=\"y > 1\"\n"
        "conds=\"1\" cover=\"4\" ok=\"4\" lift=\"1\" class=\"y <= 1\"\n"
        "type=\"1\" att=\"x\" val=\"red\"\n");
    const auto inspection = legacy_rules.inspect(context);
    require(inspection.rulesets.at(0).default_class == 3 &&
            inspection.rulesets.at(0).rules.at(0).predicted_class == 0,
            "unique legacy default and consequent aliases");
    const auto predictions = legacy_rules.predict(context, cases);
    require(predictions.class_index(0) == 0 && predictions.class_index(1) == 3,
            "legacy rule and fallback predict the aliased intervals");

    for (const auto &[kind, records] :
         std::vector<std::pair<c50::model_kind, std::string>>{
             {tree, "type=\"0\" class=\"1 < y <= 1\" freq=\"0,1,0,0\"\n"},
             {rules, "rules=\"0\" default=\"1 < y <= 1\"\n"},
             {rules, "rules=\"1\" default=\"y <= 1\"\n"
                     "conds=\"0\" cover=\"4\" ok=\"4\" lift=\"1\" class=\"1 < y <= 1\"\n"}}) {
        bool rejected = false;
        try {
            c50::model::load(context, kind, names, header + records);
        } catch (const c50::exception &error) {
            rejected = error.code() == c50::error_code::parse_error &&
                       contains(error.what(), "ambiguous legacy class name");
        }
        require(rejected, "ambiguous legacy reference is rejected");
    }

    // A costs entry that names an ambiguous legacy class is refused with the
    // model loader's message, as the predicted and as the actual class.
    for (const auto &costs : {"1 < y <= 1, y <= 1: 2\n",
                              "y <= 1, 1 < y <= 1: 2\n"}) {
        bool rejected = false;
        try {
            c50::model::load(
                context, tree, names,
                "id=\"See5/C5.0 2.07 GPL Edition\"\ncosts=\"1\"\nentries=\"1\"\n"
                "type=\"0\" class=\"y > 1\" freq=\"0,0,0,4\"\n", costs);
        } catch (const c50::exception &error) {
            rejected = error.code() == c50::error_code::parse_error &&
                       contains(error.what(), "line 1 of `costs'") &&
                       contains(error.what(), "ambiguous legacy class name") &&
                       contains(error.what(), "1 < y <= 1");
        }
        require(rejected, "ambiguous legacy cost class is reported as such");
    }
}
void dense_training_rejects_ambiguous_names()
{
    const double features[] = {0, 1, 0, 1, 0, 1, 0, 1};
    const std::size_t classes[] = {0, 1, 0, 1, 0, 1, 0, 1};
    const c50::dense_dataset dense(features, 8, 1, classes);
    constexpr auto tree = c50::model_kind::tree;
    constexpr auto rules = c50::model_kind::rules;

    c50::context context;
    for (const auto kind : {tree, rules}) {
        const auto ordinary = c50::model::train(
            context, kind, "a, b.\nx: red, blue.\n", dense);
        const auto predictions = ordinary.predict(context, dense);
        for (std::size_t row = 0; row < dense.row_count; ++row)
            require(predictions.class_index(row) == classes[row],
                    "ordinary dense training predicts both classes");
        const auto continuous =
            c50::model::train(context, kind, "a, b.\nx: continuous.\n", dense);
        require(continuous.predict(context, dense).class_index(1) == 1,
                "continuous dense training");
    }

    struct ambiguous_schema {
        const char *names;
        const char *record_pair;
        const char *diagnostic;
    };
    for (const auto &schema : {
             ambiguous_schema{"a, a.\nx: continuous.\n", "0,a\n1,a\n",
                              "unique class names"},
             ambiguous_schema{"a, b.\nx: red, red.\n", "red,a\nred,b\n",
                              "unique category names"},
             ambiguous_schema{"a, b.\nx: red, N/A.\n", "red,a\nN/A,b\n",
                              "reserves N/A"}}) {
        for (const auto kind : {tree, rules}) {
            bool rejected = false;
            try {
                c50::model::train(context, kind, schema.names, dense);
            } catch (const c50::exception &error) {
                rejected = error.code() == c50::error_code::parse_error &&
                           contains(error.what(), schema.diagnostic) &&
                           !contains(error.what(), "rules");
            }
            require(rejected, "ambiguous dense schema is rejected");

            const std::string pair = schema.record_pair;
            const auto legacy = c50::model::train(context, kind, schema.names,
                                                  pair + pair + pair + pair);
            const auto loaded = c50::model::load(context, kind, schema.names,
                                                 legacy.serialized_data());
            const auto result = loaded.predict(context, pair);
            require(result.size() == 2, "legacy text trains, reloads, and predicts");
        }
    }
}

// Four categories with alternating classes make a subset test, which stores
// its members by name.
void dense_subset_controls()
{
    std::vector<double> features;
    std::vector<std::size_t> classes;
    for (int copy = 0; copy < 16; ++copy)
        for (std::size_t level = 0; level < 4; ++level) {
            features.push_back(static_cast<double>(level));
            classes.push_back(level % 2);
        }
    const c50::dense_dataset dense(features.data(), features.size(), 1,
                                   classes.data());
    c50::context context;
    for (const auto kind : {c50::model_kind::tree, c50::model_kind::rules})
        for (const bool subsets : {false, true}) {
            c50::options settings;
            settings.subset_splits = subsets;
            const std::string names = "no, yes.\nx: a, b, c, d.\n";
            const auto model =
                c50::model::train(context, kind, names, dense, settings);
            const auto loaded = c50::model::load(context, kind, names,
                                                 model.serialized_data());
            auto predictor = model.prepare_predictor();
            const auto direct = model.predict(context, dense);
            const auto reloaded = loaded.predict(context, dense);
            const auto prepared = predictor.predict(dense);
            for (std::size_t row = 0; row < dense.row_count; ++row) {
                require(direct.class_index(row) == classes[row],
                        "four-level control predicts every row");
                require(reloaded.class_index(row) == classes[row],
                        "four-level control survives a reload");
                require(prepared.class_index(row) == classes[row],
                        "four-level control survives preparation");
            }
            const auto inspection = model.inspect(context);
            require(inspection.class_names ==
                        std::vector<std::string>({"no", "yes"}),
                    "four-level control inspects its classes");
        }
}
}  // namespace

int main()
{
    try {
        class_from_attribute();
        dynamic_class_rejected();
        dynamic_values();
        dynamic_values_overflow();
        dynamic_value_capacity();
        thresholded_class();
        close_thresholds();
        dense_training_rejects_ambiguous_names();
        dense_subset_controls();
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
