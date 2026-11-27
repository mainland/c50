/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */
#include <c50/c50.hpp>
#include <iostream>
#include <stdexcept>
#include <string>

static const std::string names = "no, yes.\nx: continuous.\n";
static const std::string header = "id=\"See5/C5.0 2.07 GPL Edition\"\nentries=\"1\"\n";
static const std::string leaf = "type=\"0\" class=\"no\" freq=\"2,0\"\n";

template<class F> static void rejects(F operation)
{
    try { operation(); }
    catch (const c50::exception &error) {
        if (error.code() != c50::error_code::parse_error ||
            std::string(error.what()).empty()) throw;
        return;
    }
    throw std::runtime_error("malformed input accepted");
}

static void structure(c50::context &context)
{
    const auto kind = c50::model_kind::tree;
    for (const auto &bad : {
        "type=\"2\" class=\"no\" att=\"x\" forks=\"1\" cut=\"0\" freq=\"1,1\"\n",
        "type=\"0\" freq=\"1,1\"\n",
        "class=\"no\" freq=\"1,1\"\n",
        "type=\"999999999999999999999\" class=\"no\"\n",
        "type=\"9\" class=\"no\"\n",
        "type=\"0junk\" class=\"no\"\n",
        "type=\"0\" type=\"0\" class=\"no\"\n",
        "type=\"0\" class=\"no\" freq=\"1\"\n",
        "type=\"0\" class=\"no\" freq=\"1,1,1\"\n",
        "type=\"0\" class=\"no\" freq=\"nan,1\"\n",
        "type=\"0\" class=\"no\" freq=\"-1,1\"\n",
        "type=\"0\" class=\"no\" freq=\"0,0\"\n",
        "type=\"0\" class=\"no\" freq=\"1e-30,0\"\n",
        "type=\"0\" class=\"no\" freq=\"1e100,1\"\n",
        "type=\"2\" class=\"no\" att=\"x\" forks=\"-1\" cut=\"0\"\n",
        "type=\"2\" class=\"no\" att=\"x\" forks=\"3\" cut=\"inf\"\n",
        "type=\"2\" class=\"no\" att=\"x\" forks=\"3\" cut=\"1e100\"\n",
        "type=\"3\" class=\"no\" att=\"x\" forks=\"2\" elts=\"a\"\n"})
        rejects([&] { c50::model::load(context, kind, names, header + bad); });
    for (const auto &prefix : {"att=\"x\" elts=\"a\",\"b\"\n",
                               "elts=\"a\",\"b\"\n", "entries=\"-1\"\n",
                               "entries=\"1001\"\n", "entries=\"one\"\n"})
        rejects([&] { c50::model::load(context, kind, names, prefix + header + leaf); });
    // The loader accepts the most trials and the largest seed that training
    // does, and nothing beyond them.
    const std::string id = header.substr(0, header.find('\n') + 1);
    const auto seeded = [&](const std::string &seed) {
        return id + "sample=\"0.5\" init=\"" + seed + "\"\nentries=\"1\"\n" + leaf;
    };
    const auto boosted = [&](int trials) {
        std::string model = id + "entries=\"" + std::to_string(trials) + "\"\n";
        for (int trial = 0; trial < trials; ++trial) model += leaf;
        return model;
    };
    c50::model::load(context, kind, names, seeded("4095"));
    rejects([&] { c50::model::load(context, kind, names, seeded("4096")); });
    c50::model::load(context, kind, names, boosted(1000));
    rejects([&] { c50::model::load(context, kind, names, boosted(1001)); });
    const std::string dynamic_names = "no, yes.\nx: discrete 2.\n";
    rejects([&] { c50::model::load(context, kind, dynamic_names,
        "att=\"x\" elts=\"a\",\"b\",\"c\"\n" + header + leaf); });
    const std::string discrete_names = "no, yes.\nx: a, b.\n";
    for (const auto &subsets : {"elts=\"a\"", "elts=\"a\" elts=\"unknown\"",
                               "elts=\"a\" elts=\"b\" elts=\"a\""})
        rejects([&] { c50::model::load(context, kind, discrete_names,
            header + "type=\"3\" class=\"no\" att=\"x\" forks=\"2\" freq=\"2,0\" " + subsets + "\n"); });
    const auto rules = c50::model_kind::rules;
    for (const auto &bad : {"rules=\"-1\" default=\"no\"\n", "rules=\"1\"\n",
        "rules=\"1\" default=\"no\"\nconds=\"-1\"\n",
        "rules=\"1\" default=\"no\"\nconds=\"0\" cover=\"1\" ok=\"1\" class=\"no\"\n",
        "rules=\"1\" default=\"no\"\nconds=\"0\" cover=\"1\" ok=\"2\" lift=\"1\" class=\"no\"\n",
        "rules=\"1\" default=\"no\"\nconds=\"0\" cover=\"1\" ok=\"1\" lift=\"0\" class=\"no\"\n"})
        rejects([&] { c50::model::load(context, rules, names, header + bad); });
    rejects([&] { c50::model::load(context, rules, names,
        "entries=\"1\"\nrules=\"1\" default=\"yes\"\n"
        "conds=\"100000000\" cover=\"0\" ok=\"0\" lift=\"1\" class=\"no\"\n"); });
    rejects([&] { c50::model::load(context, rules, names,
        "entries=\"1\"\nrules=\"100000000\" default=\"yes\"\n"); });
    std::string growing_rule = header + "rules=\"1\" default=\"no\"\n"
        "conds=\"101\" cover=\"1\" ok=\"1\" lift=\"1\" class=\"no\"\n";
    for (int condition = 0; condition < 101; ++condition)
        growing_rule += "type=\"2\" att=\"x\" cut=\"" +
                        std::to_string(condition) + "\" result=\">\"\n";
    c50::model::load(context, rules, names, growing_rule);
    std::string growing_rules = header + "rules=\"101\" default=\"no\"\n";
    for (int rule_index = 0; rule_index < 101; ++rule_index)
        growing_rules +=
            "conds=\"0\" cover=\"1\" ok=\"1\" lift=\"1\" class=\"no\"\n";
    c50::model::load(context, rules, names, growing_rules);
    rejects([&] { c50::model::load(context, rules, names,
        growing_rules + "trailing"); });
    const std::string rule = header + "rules=\"1\" default=\"no\"\n"
        "conds=\"1\" cover=\"1\" ok=\"1\" lift=\"1\" class=\"no\"\n";
    for (const auto &condition : {"type=\"0\" att=\"x\"\n",
        "type=\"2\" att=\"x\" cut=\"0\" result=\"bad\"\n",
        "type=\"2\" val=\"N/A\" att=\"x\"\n",
        "type=\"2\" att=\"x\" val=\"bad\"\n",
        "type=\"3\" att=\"x\" elts=\"a\"\n"})
        rejects([&] { c50::model::load(context, rules, names, rule + condition); });
    const std::string duplicate_condition =
        "type=\"2\" att=\"x\" cut=\"0\" result=\">\"\n";
    rejects([&] { c50::model::load(context, rules, names,
        header + "rules=\"1\" default=\"no\"\n"
        "conds=\"2\" cover=\"1\" ok=\"1\" lift=\"1\" class=\"no\"\n" +
        duplicate_condition + duplicate_condition); });

    // Zero-case child nodes are valid legacy output and use their parent.
    auto empty_child = c50::model::load(context, kind, names, header +
        "type=\"2\" class=\"no\" att=\"x\" forks=\"3\" cut=\"1\" freq=\"2,0\"\n" +
        "type=\"0\" class=\"no\"\n" + leaf + "type=\"0\" class=\"no\"\n");
    if (empty_child.predict(context, "5, ?\n").class_index(0) != 0)
        throw std::runtime_error("empty child prediction changed");

    rejects([&] { c50::model::load(context, kind, names, header +
        "type=\"2\" class=\"no\" att=\"x\" cut=\"1\" forks=\"3\" freq=\"2,0\"\n" +
        "type=\"0\" class=\"no\"\n" +
        "type=\"2\" class=\"no\" att=\"x\" cut=\"0\" forks=\"3\"\n" +
        "type=\"0\" class=\"no\"\n" + "type=\"0\" class=\"no\"\n" +
        "type=\"0\" class=\"no\"\n" + leaf); });

    const auto zero_vote = c50::model::load(context, rules, names, header +
        "rules=\"1\" default=\"yes\"\n"
        "conds=\"0\" cover=\"10000\" ok=\"0\" lift=\"1\" class=\"no\"\n");
    const auto default_prediction = zero_vote.predict(context, "0, ?\n");
    if (default_prediction.class_index(0) != 1 ||
        default_prediction.confidence(0) != 0.5)
        throw std::runtime_error("zero-vote rules did not use the default class");

    std::string deep_tree = header;
    for (int depth = 0; depth < 1024; ++depth) {
        deep_tree += "type=\"2\" class=\"no\" att=\"x\" forks=\"3\" "
                     "cut=\"0\" freq=\"1,1\"\n";
        deep_tree += leaf;
    }
    deep_tree += leaf;
    for (int depth = 0; depth < 1024; ++depth) deep_tree += leaf;
    rejects([&] { c50::model::load(context, kind, names, deep_tree); });

    // Distinct attributes prevent the rule index from combining thresholds.
    constexpr int condition_count = 1100;
    std::string wide_names = "no, yes.\n";
    std::string cases;
    std::string deep_rule = header + "rules=\"1\" default=\"yes\"\n"
        "conds=\"" + std::to_string(condition_count) +
        "\" cover=\"1\" ok=\"1\" lift=\"1\" class=\"no\"\n";
    for (int attribute = 0; attribute < condition_count; ++attribute) {
        const std::string name = "x" + std::to_string(attribute);
        wide_names += name + ": continuous.\n";
        cases += "1, ";
        deep_rule += "type=\"2\" att=\"" + name +
                     "\" cut=\"0\" result=\">\"\n";
    }
    cases += "?\n";
    auto deep_rules = c50::model::load(context, rules, wide_names, deep_rule);
    const auto matched = deep_rules.predict(context, cases);
    cases.replace(0, 1, "0");
    const auto unmatched = deep_rules.predict(context, cases);
    if (matched.class_index(0) != 0 ||
        matched.confidence(0) < 0.6669 || matched.confidence(0) > 0.6671 ||
        unmatched.class_index(0) != 1 || unmatched.confidence(0) != 0.5)
        throw std::runtime_error("deep rule matching changed predictions");
}

// A condition's outcome must be one that its type has. Release 2.07 accepts
// the rejected texts, and its matcher never fires a rule that holds one. The
// inspection of such a rule named a value that does not exist.
static void condition_outcomes(c50::context &context)
{
    const auto rules = c50::model_kind::rules;
    const std::string multi_names =
        "yes, no.\ne: a, b.\nd: discrete 5.\no: [ordered] lo, mid, hi, top.\n"
        "x: continuous.\n";
    const std::string class_names =
        "target.\ntarget: yes, no.\nx: continuous.\n";
    const std::string one = header + "rules=\"1\" default=\"yes\"\n"
        "conds=\"1\" cover=\"10\" ok=\"9\" lift=\"1.5\" class=\"no\"\n";
    const std::string two = header + "rules=\"2\" default=\"yes\"\n"
        "conds=\"2\" cover=\"10\" ok=\"9\" lift=\"1.5\" class=\"no\"\n"
        "type=\"3\" att=\"e\" elts=\"a\" result=\">\"\n"
        "type=\"2\" att=\"x\" cut=\"100\" result=\"<\"\n"
        "conds=\"1\" cover=\"10\" ok=\"9\" lift=\"1.5\" class=\"no\"\n"
        "type=\"3\" att=\"e\" elts=\"a\"\n";
    for (const auto &bad : {
        "type=\"1\" att=\"d\" val=\"N/A\" result=\">\"\n",
        "type=\"1\" att=\"d\" val=\"N/A\" result=\"<\"\n",
        "type=\"1\" att=\"e\" val=\"N/A\" result=\">\"\n",
        "type=\"1\" att=\"o\" val=\"top\" result=\">\"\n",
        "type=\"1\" result=\">\" att=\"o\" val=\"top\"\n",
        "type=\"3\" att=\"e\" elts=\"a\" result=\">\"\n",
        "type=\"3\" att=\"e\" elts=\"a\" result=\"<\"\n",
        "type=\"3\" att=\"e\" elts=\"a\" val=\"b\"\n",
        "type=\"2\" att=\"x\" val=\"N/A\" result=\">\"\n",
        "type=\"2\" att=\"x\" val=\"N/A\" cut=\"1\"\n",
        "type=\"2\" att=\"x\" val=\"N/A\" cut=\"1\" result=\"<\"\n",
        "type=\"2\" att=\"x\" cut=\"1\"\n",
        "type=\"2\" att=\"x\" result=\">\"\n",
        "type=\"2\" att=\"e\" cut=\"1\" result=\">\"\n"})
        rejects([&] { c50::model::load(context, rules, multi_names, one + bad); });
    rejects([&] { c50::model::load(context, rules, class_names, one +
        "type=\"1\" att=\"target\" val=\"yes\" result=\">\"\n"); });
    rejects([&] { c50::model::load(context, rules, multi_names, two); });

    // The same conditions without the outcome that their types lack load,
    // and inspection names each one.
    for (const auto &good : {
        "type=\"1\" att=\"d\" val=\"N/A\"\n",
        "type=\"1\" att=\"e\" val=\"b\"\n",
        "type=\"3\" att=\"e\" elts=\"a\"\n",
        "type=\"2\" att=\"x\" val=\"N/A\"\n",
        "type=\"2\" att=\"x\" cut=\"1\" result=\">\"\n",
        "type=\"2\" result=\"<\" att=\"x\" cut=\"1\"\n"}) {
        const auto model = c50::model::load(context, rules, multi_names, one + good);
        const auto inspection = model.inspect(context);
        if (inspection.rulesets.size() != 1)
            throw std::runtime_error("well-formed condition did not inspect");
    }
}

// The writer prints a cut as a float, so the text of -FLT_MAX, which is a
// little below that value as a double, must load. A number that rounds to
// infinity as a float must not.
static void float_limit_cuts(c50::context &context)
{
    const auto tree = c50::model_kind::tree;
    const auto rules = c50::model_kind::rules;
    const std::string lowest = "-3.4028235e+38";
    const std::string highest = "3.4028235e+38";

    // Training writes the cut that the lower neighbour of the split gives.
    std::string cases;
    for (int row = 0; row < 5; ++row)
        cases += "-3.4028235e+38, no\n0, yes\n";
    for (const auto kind : {tree, rules}) {
        const auto trained = c50::model::train(context, kind, names, cases);
        if (trained.serialized_data().find(lowest) == std::string::npos)
            throw std::runtime_error("the model has no cut at -FLT_MAX");
        const auto loaded = c50::model::load(context, kind, names,
                                             trained.serialized_data());
        const std::string probes = "-3.4028235e+38, ?\n0, ?\n";
        const auto expected = trained.predict(context, probes);
        const auto actual = loaded.predict(context, probes);
        if (actual.class_index(0) != 0 || actual.class_index(1) != 1 ||
            expected.class_index(0) != 0 || expected.class_index(1) != 1)
            throw std::runtime_error("a cut at -FLT_MAX changed predictions");
    }

    // Text that Release 2.07 wrote for such a cut, in both formats.
    const auto written = c50::model::load(context, tree, names, header +
        "type=\"2\" class=\"no\" att=\"x\" forks=\"3\" cut=\"" + lowest +
        "\" freq=\"5,5\"\n" + "type=\"0\" class=\"no\" freq=\"0,0\"\n" +
        "type=\"0\" class=\"no\" freq=\"5,0\"\n" +
        "type=\"0\" class=\"yes\" freq=\"0,5\"\n");
    const auto written_predictions =
        written.predict(context, "-3.4028235e+38, ?\n1, ?\n");
    if (written_predictions.class_index(0) != 0 ||
        written_predictions.class_index(1) != 1)
        throw std::runtime_error("a written cut changed predictions");
    for (const auto &cut : {lowest, highest}) {
        c50::model::load(context, rules, names, header +
            "rules=\"1\" default=\"no\"\n"
            "conds=\"1\" cover=\"3.4028235e+38\" ok=\"1\" lift=\"1\" "
            "class=\"no\"\ntype=\"2\" att=\"x\" cut=\"" + cut +
            "\" result=\">\"\n");
    }

    // The next float would be infinity, so these round to it.
    for (const auto &cut : {"3.4028236e+38", "-3.4028236e+38", "1e39"})
        rejects([&] { c50::model::load(context, rules, names, header +
            "rules=\"1\" default=\"no\"\n"
            "conds=\"1\" cover=\"1\" ok=\"1\" lift=\"1\" class=\"no\"\n"
            "type=\"2\" att=\"x\" cut=\"" + std::string(cut) +
            "\" result=\">\"\n"); });
    rejects([&] { c50::model::load(context, rules, names, header +
        "rules=\"1\" default=\"no\"\n"
        "conds=\"0\" cover=\"3.4028236e+38\" ok=\"1\" lift=\"1\" "
        "class=\"no\"\n"); });
}

static void crlf_model_records(c50::context &context)
{
    const std::string crlf_header =
        "id=\"See5/C5.0 2.07 GPL Edition\"\r\nentries=\"1\"\r\n";
    const auto tree = c50::model::load(context, c50::model_kind::tree, names,
        crlf_header + "type=\"0\" class=\"no\" freq=\"2,0\"\r\n");
    if (tree.predict(context, "0, ?\n").class_index(0) != 0)
        throw std::runtime_error("CRLF tree prediction differs");

    const std::string dynamic_names = "no, yes.\nx: discrete 2.\n";
    const auto rules = c50::model::load(context, c50::model_kind::rules, dynamic_names,
        "id=\"See5/C5.0 2.07 GPL Edition\"\r\n"
        "att=\"x\" elts=\"red\",\"blue\r\ngreen\"\r\n"
        "entries=\"1\"\r\n"
        "rules=\"1\" default=\"no\"\r\n"
        "conds=\"1\" cover=\"2\" ok=\"2\" lift=\"1\" class=\"yes\"\r\n"
        "type=\"1\" att=\"x\" val=\"blue\r\ngreen\"\r\n");
    const auto inspection = rules.inspect(context);
    const auto &condition = inspection.rulesets.at(0).rules.at(0).conditions.at(0);
    if (condition.values.size() != 1 || condition.values.at(0) != "blue\r\ngreen")
        throw std::runtime_error("CRLF in a quoted property changed");
    if (rules.predict(context, "red, ?\n").class_index(0) != 0)
        throw std::runtime_error("CRLF ruleset default differs");

    for (auto kind : {c50::model_kind::tree, c50::model_kind::rules}) {
        const auto model = c50::model::train(context, kind, names,
            "0, no\r\n0, no\r\n1, yes\r\n1, yes\r\n");
        if (model.serialized_data().find('\r') != std::string::npos)
            throw std::runtime_error("trained model records must end in LF");
    }
}

int main()
{
    try {
        c50::context context;
        crlf_model_records(context);
        const auto kind = c50::model_kind::tree;
        auto model = c50::model::load(context, kind, names, header + leaf);
        rejects([&] { c50::model::load(context, kind, names,
            header + leaf + "trailing"); });
        c50::model::load(context, kind, names, header + leaf + " \t\n");
        rejects([&] { c50::model::load(context, kind,
            "no, yes.\n" + std::string(2000, 'x') + ": continuous.\n", header + leaf); });
        rejects([&] { model.predict(context, std::string(2000, '1') + ", ?\n"); });
        rejects([&] { c50::model::load(context, kind, names,
            header + "type=\"0\" class=\"" + std::string(30000, 'x') + "\" freq=\"2,0\"\n"); });
        for (const auto &bad : {
            "type=\"0\" class=no freq=\"2,0\"\n",
            "type=\"0\" class=\"no\"junk freq=\"2,0\"\n",
            "type=\"0\" class=\"no\",\"yes\" freq=\"2,0\"\n",
            "type=\"0\" class=\"no\\",
            "type=\"0\" class=\"no\n"})
            rejects([&] { c50::model::load(context, kind, names, header + bad); });
        auto short_id = c50::model::load(context, kind, names,
                                         "id=\"x\"\nentries=\"1\"\n" + leaf);
        if (short_id.predict(context, "0, ?\n").class_index(0) != 0) return 1;
        const std::string timestamp_names = "no, yes.\nx: timestamp.\n";
        const auto timestamp_model = c50::model::load(context, kind,
            timestamp_names, "id=\"See5/C5.0 2.07 GPL Edition 2026-10-06\"\n"
            "entries=\"1\"\n" + leaf);
        rejects([&] { timestamp_model.predict(context,
            "9999/12/31 00:00:00, ?\n"); });
        if (timestamp_model.predict(context, "2026/10/06 12:34:56, ?\n")
                .class_index(0) != 0)
            throw std::runtime_error("ordinary timestamp prediction changed");
        const auto future_base = c50::model::load(context, kind, timestamp_names,
            "id=\"See5/C5.0 2.07 GPL Edition 9999-01-01\"\n"
            "entries=\"1\"\n" + leaf);
        rejects([&] { future_base.predict(context, "0000/03/01 00:00:00, ?\n"); });
        rejects([&] { c50::model::load(context, kind, timestamp_names,
            "id=\"999999-1-1\"\nentries=\"1\"\n" + leaf); });
        // INT_MAX - 3 is the largest capacity whose offsets stay in range.
        c50::model::load(context, kind,
            "no, yes.\nx: discrete 2147483644.\n", header + leaf);
        for (const auto &capacity : {"-1", "1", "2147483645", "2147483647",
                                     "999999999999999999999", "2junk"})
            rejects([&] { c50::model::load(context, kind,
                std::string("no, yes.\nx: discrete ") + capacity + ".\n", header + leaf); });
        const std::string target(995, 'x');
        rejects([&] { c50::model::load(context, kind,
            target + ": 1, 2.\n" + target + ": continuous.\n", header + leaf); });
        c50::model::load(context, kind,
            "|" + std::string(9997, 'x') + "\n" + names, header + leaf);
        const auto long_line_model = c50::model::load(context, kind,
            "|" + std::string(20000, 'x') + "\n" + names, header + leaf);
        const auto long_line_predictions = long_line_model.predict(context,
            "0, ?\n" + std::string(20000, ' ') + "1, ?\n");
        if (long_line_predictions.size() != 2 ||
            long_line_predictions.class_index(0) != 0 ||
            long_line_predictions.class_index(1) != 0)
            throw std::runtime_error("long input lines changed predictions");
        for (const auto &threshold : {"nan", "inf", "-inf"})
            rejects([&] { c50::model::load(context, kind,
                "y: 1, " + std::string(threshold) + ".\ny: continuous.\nx: continuous.\n",
                header + leaf); });
        for (const auto &value : {"?", "N/A"})
            rejects([&] { c50::model::load(context, kind,
                "no, yes.\nx: continuous.\nderived := " + std::string(value) + ".\n",
                header + leaf); });
        const auto nested_expression = [](int depth) {
            std::string expression = "x";
            for (int level = 1; level < depth; ++level)
                expression = "1 + (" + expression + ")";
            return expression;
        };
        const auto boundary_model = c50::model::load(context, kind,
            "no, yes.\nx: continuous.\nderived := " + nested_expression(100) + ".\n",
            header + leaf);
        if (boundary_model.predict(context, "1, ?\n").class_index(0) != 0)
            throw std::runtime_error("expression depth boundary changed prediction");
        rejects([&] { c50::model::load(context, kind,
            "no, yes.\nx: continuous.\nderived := " + nested_expression(101) + ".\n",
            header + leaf); });
        // Each level leaves several operands pending, so the operand stack
        // grows beyond the nesting depth.
        const auto operand_expression = [](int depth) {
            std::string expression = "x";
            for (int level = 0; level < depth; ++level)
                expression = "1 + 1 * 1 ^ (" + expression + ")";
            return expression;
        };
        for (const int depth : {34, 99}) {
            const auto operand_model = c50::model::load(context, kind,
                "no, yes.\nx: continuous.\nderived := " +
                    operand_expression(depth) + ".\n",
                header + leaf);
            if (operand_model.predict(context, "1, ?\n").class_index(0) != 0)
                throw std::runtime_error("pending operands changed prediction");
        }
        rejects([&] { c50::model::load(context, kind,
            "no, yes.\nx: continuous.\nderived := " +
                operand_expression(100) + ".\n",
            header + leaf); });
        const std::string boundary_expression =
            "color = \"" + std::string(38, 'a') + "\"";
        if (boundary_expression.size() != 48) return 1;
        c50::model::load(context, kind,
            "no, yes.\nx: continuous.\ncolor: red, blue, green.\nderived := " +
                boundary_expression + ".\n",
            header + leaf);
        c50::model::train(context, kind,
            "no, yes.\nx: continuous.\ncolor: red, blue, green.\n"
            "derived := x / 2e22.\n",
            "0, red, no\n1, blue, no\n2, green, yes\n3, red, yes\n");
        c50::model::train(context, kind,
            "no, yes.\nx: continuous.\nderived := x / (8 ^ 8 ^ 8).\n",
            "1, no\n2, yes\n3, no\n4, yes\n");
        rejects([&] { c50::model::load(context, kind,
            "no, yes.\nx: continuous.\nderived := 1e1000.\n", header + leaf); });
        c50::model::load(context, kind,
            "no, yes.\nx: discrete 472721496.\n", header + leaf);
        // Release 2.07 accepts schemas of any class count, so 4,097 classes
        // must train.
        std::string many_classes_names;
        for (int class_index = 0; class_index < 4097; ++class_index)
            many_classes_names +=
                (class_index ? ",c" : "c") + std::to_string(class_index);
        many_classes_names += ".\nx: continuous.\n";
        const auto many_classes_model = c50::model::train(context, kind,
            many_classes_names,
            "0, c0\n1, c0\n2, c0\n3, c4096\n4, c4096\n5, c4096\n");
        const auto many_classes_predictions =
            many_classes_model.predict(context, "0, ?\n5, ?\n");
        if (many_classes_predictions.size() != 2 ||
            many_classes_predictions.class_index(0) != 0 ||
            many_classes_predictions.class_index(1) != 4096)
            throw std::runtime_error("many classes changed predictions");
        const std::string growing_names = "no, yes.\nx: discrete 101.\n";
        std::string growing_header = "att=\"x\" elts=";
        std::string growing_data;
        for (int value = 0; value < 101; ++value) {
            if (value) growing_header += ',';
            growing_header += "\"v" + std::to_string(value) + "\"";
            growing_data +=
                "v" + std::to_string(value) + (value < 51 ? ", no\n" : ", yes\n");
        }
        c50::model::load(context, kind, growing_names,
                         growing_header + "\n" + header + leaf);
        c50::model::train(context, kind, growing_names, growing_data);
        structure(context);
        condition_outcomes(context);
        float_limit_cuts(context);
        if (model.predict(context, "0, ?\n").class_index(0) != 0) return 1;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
