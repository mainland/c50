/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#include <c50/c50.hpp>

#include <cstdio>
#include <stdexcept>
#include <string>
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
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
