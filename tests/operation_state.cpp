/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */
/* A context's history must not change what it trains or how it names its
   inputs.  Each case runs the same operation on a reused context and on a
   fresh one and requires the same result. */
#include <c50/c50.hpp>
#include "model_text.hpp"
#include <stdlib.h>
#include <time.h>
#include <iostream>
#include <limits>
#include <vector>
#include <stdexcept>
#include <string>

#ifndef _WIN32
#define C50_FIXED_CLOCK 1
#endif

#ifdef C50_FIXED_CLOCK
/* The library reads the clock through time().  Defining it here fixes the
   clock for the whole program, because the library is linked statically.
   Zero selects the real clock. */
static time_t fixed_clock = 0;
extern "C" time_t time(time_t *result)
#if defined(__GLIBC__)
    noexcept
#endif
{
    time_t now = fixed_clock;
    if (!now) {
        struct timespec real;
        clock_gettime(CLOCK_REALTIME, &real);
        now = real.tv_sec;
    }
    if (result) *result = now;
    return now;
}
#endif

static void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

static const std::string stamp_names =
    "c.\nt: timestamp.\nc: early, late.\n";
static const std::string id_prefix = "id=\"See5/C5.0 2.07 GPL Edition ";

/* Twenty daily timestamps from 2025-03-01 whose class changes on the 11th. */
static std::string stamp_data()
{
    std::string data;
    for (int day = 1; day <= 20; ++day) {
        data += "2025/03/" + std::string(day < 10 ? "0" : "") +
                std::to_string(day) + " 12:00:00, " +
                (day <= 10 ? "early" : "late") + "\n";
    }
    return data;
}

/* Count the training cases that a classifier, parsed in a fresh context,
   predicts wrongly. */
static int stamp_errors(const c50::model &model)
{
    const std::string data = stamp_data();
    c50::context fresh;
    auto reloaded = c50::model::load(fresh, c50::model_kind::tree, stamp_names,
                                     model.serialized_data());
    auto result = reloaded.predict(fresh, data);
    int errors = 0;
    for (std::size_t row = 0; row < result.size(); ++row)
        errors += result.class_index(row) != (row < 10 ? 0u : 1u);
    return errors;
}

static c50::model train_stamps(c50::context &context)
{
    return c50::model::train(context, c50::model_kind::tree, stamp_names,
                             stamp_data());
}

/* A model whose id names another year. */
static std::string with_year(std::string text, const char *year)
{
    const auto at = text.find(id_prefix);
    require(at != std::string::npos, "model id");
    text.replace(at + id_prefix.size(), 4, year);
    return text;
}

/* A prepared predictor parses its model once and then runs one operation per
   batch, so each batch must keep the timestamp base of the model. */
static void prepared_predictor_keeps_base()
{
    c50::context fresh;
    const auto model = train_stamps(fresh);
    const std::string data = stamp_data();

    auto expected = model.predict(fresh, data);
    auto predictor = model.prepare_predictor();
    for (int batch = 0; batch < 2; ++batch) {
        auto result = predictor.predict(data);
        require(result.size() == expected.size(), "predictor rows");
        for (std::size_t row = 0; row < result.size(); ++row)
            require(result.class_index(row) == expected.class_index(row) &&
                    result.class_index(row) == (row < 10 ? 0u : 1u),
                    "predictor timestamp class");
    }
}

static void stale_timestamp_base()
{
    c50::context fresh;
    const auto expected = train_stamps(fresh);
    require(stamp_errors(expected) == 0, "fresh context errors");

    c50::context reused;
    auto old = c50::model::load(reused, c50::model_kind::tree, stamp_names,
                                with_year(expected.serialized_data(), "2010"));
    (void) old;
    const auto trained = train_stamps(reused);
    require(without_stamp(trained.serialized_data()) ==
                without_stamp(expected.serialized_data()),
            "training after a load differs from a fresh context");
    require(stamp_errors(trained) == 0, "errors after a load of another year");
}

static const std::string cost_names = "low, high.\nsignal: continuous.\n";
static const std::string plain_tree = id_prefix + "2026-09-19\"\n"
    "entries=\"1\"\n"
    "type=\"0\" class=\"low\" freq=\"6,4\"\n";
static const std::string cost_tree = id_prefix + "2026-09-19\"\n"
    "costs=\"1\"\nentries=\"1\"\n"
    "type=\"0\" class=\"low\" freq=\"6,4\"\n";

/* Costs are retained only when the model reads them, so a caller cannot
   conclude that a model without costs is cost sensitive. */
static void unused_costs()
{
    c50::context context;
    const auto kind = c50::model_kind::tree;
    for (const char *costs : {"low, high: 5\n", "not a costs file\n"}) {
        auto plain = c50::model::load(context, kind, cost_names, plain_tree,
                                      costs);
        require(plain.costs_data().empty(), "costs kept for a plain model");
    }
    auto costly = c50::model::load(context, kind, cost_names, cost_tree,
                                   "low, high: 5\n");
    require(costly.costs_data() == "low, high: 5\n", "costs of a cost model");
    /* Costs text that sets no cost other than the default of 1 defines no
       matrix. It is as good as none, and must fail at load, not on every
       later use. The text holds nothing, only comments, only entries of
       cost 1, or only entries between a class and itself. */
    for (const char *costs : {"", "\n", "  \n\n", "\t \n", "| a comment\n",
                              "low, high: 1\n", "low, low: 5\n"}) {
        try {
            c50::model::load(context, kind, cost_names, cost_tree, costs);
        } catch (const c50::exception &error) {
            require(error.code() == c50::error_code::invalid_argument,
                    "missing costs must be an invalid argument");
            continue;
        }
        throw std::runtime_error("missing or blank costs accepted");
    }
    /* A comment beside a real entry still defines a matrix and keeps
       working. */
    auto commented_entry = c50::model::load(context, kind, cost_names,
                                            cost_tree,
                                            "| a comment\nlow, high: 5\n");
    commented_entry.predict(context, "1, ?\n");
    commented_entry.inspect(context);
    commented_entry.prepare_predictor();
}

/* The diagnostic of a failed operation, without the command-line program's
   decoration. */
template<class F> static std::string diagnostic(F operation)
{
    try {
        operation();
    } catch (const c50::exception &error) {
        const std::string text = error.what();
        require(!text.empty() && text.front() != '*' && text.front() != ' ' &&
                text.back() != '\n', "decorated diagnostic");
        return text;
    }
    throw std::runtime_error("invalid input accepted");
}

static bool cites(const std::string &text, const char *input)
{
    return text.find(std::string("`") + input + "'") != std::string::npos;
}

/* Costs read for one training must not reach the next training on the same
   context, and a training without costs must not hide the costs of the next
   one.  Two classes train with case reweighting, three do not. */
static void costs_follow_each_training()
{
    struct problem {
        const char *label;
        std::string names;
        std::string data;
        std::string costs;
    };
    std::string two_data, three_data;
    for (int i = 0; i < 24; ++i) {
        two_data += std::to_string(i) + (i < 9 ? ", low\n" : ", high\n");
        three_data += std::to_string(i) +
                      (i < 8 ? ", a\n" : i < 16 ? ", b\n" : ", c\n");
    }
    const problem problems[] = {
        {"two classes", "low, high.\nsignal: continuous.\n", two_data,
         "low, high: 4\n"},
        {"three classes", "a, b, c.\nsignal: continuous.\n", three_data,
         "a, b: 3\nc, a: 5\n"},
    };
    for (const auto &item : problems)
        for (auto kind : {c50::model_kind::tree, c50::model_kind::rules}) {
            c50::context fresh;
            const auto plain = c50::model::train(fresh, kind, item.names,
                                                 item.data);
            const auto costly = c50::model::train(fresh, kind, item.names,
                                                  item.data, {}, item.costs);
            require(plain.costs_data().empty() && costly.costs_data() == item.costs,
                    item.label);

            c50::context reused;
            const auto first = c50::model::train(reused, kind, item.names,
                                                 item.data, {}, item.costs);
            const auto second = c50::model::train(reused, kind, item.names,
                                                  item.data);
            const auto third = c50::model::train(reused, kind, item.names,
                                                 item.data, {}, item.costs);
            require(second.costs_data().empty() &&
                        without_stamp(second.serialized_data()) ==
                            without_stamp(plain.serialized_data()),
                    "training without costs after training with costs");
            require(first.costs_data() == item.costs &&
                        third.costs_data() == item.costs &&
                        without_stamp(third.serialized_data()) ==
                            without_stamp(costly.serialized_data()) &&
                        without_stamp(first.serialized_data()) ==
                            without_stamp(costly.serialized_data()),
                    "training with costs after training without costs");
        }
}

/* The tables that subset splits and rules need exist only for a training that
   asks for them.  A context that trains with them and then without, in either
   order, must give the models of fresh contexts, and so must a context whose
   split workers share the attributes of a large training. */
static void split_tables_follow_each_training()
{
    const std::string names =
        "no, yes.\nsize: continuous.\ncolor: a, b, c, d, e, f.\n"
        "shape: round, flat, tall.\n";
    std::string data;
    for (int row = 0; row < 240; ++row)
        data += std::to_string((row * 7) % 53) + ", " +
                std::string(1, static_cast<char>('a' + row % 6)) + ", " +
                (row % 3 == 0 ? "round" : row % 3 == 1 ? "flat" : "tall") +
                ((row % 6) % 4 == 1 || (row * 7) % 53 > 40 ? ", yes\n" : ", no\n");

    c50::options plain;
    c50::options subsets;
    subsets.subset_splits = true;
    c50::options winnowed = subsets;
    winnowed.winnow = true;
    const c50::options settings[] = {plain, subsets, winnowed};
    for (auto kind : {c50::model_kind::tree, c50::model_kind::rules}) {
        std::vector<std::string> expected;
        for (const auto &setting : settings) {
            c50::context fresh;
            expected.push_back(without_stamp(
                c50::model::train(fresh, kind, names, data, setting)
                    .serialized_data()));
        }
        require(expected[0] != expected[1],
                "subset splits must change the model for this data");
        const int orders[][3] = {{0, 1, 2}, {2, 1, 0}, {1, 0, 1}, {1, 2, 0}};
        for (const auto &order : orders) {
            c50::context reused;
            for (int index : order) {
                const auto model =
                    c50::model::train(reused, kind, names, data, settings[index]);
                require(without_stamp(model.serialized_data()) == expected[index],
                        "training after a training with other split options");
            }
        }
    }

    /* Enough cases that the queue of attributes goes to several workers. */
    const std::string large_names =
        "no, yes.\nx: continuous.\ny: continuous.\ncolor: a, b, c, d, e.\n";
    std::string large;
    for (unsigned row = 0; row < 10100; ++row)
        large += std::to_string(row % 97) + ", " +
                 std::to_string((row * 7) % 101) + ", " +
                 std::string(1, static_cast<char>('a' + row % 5)) + ", " +
                 (((row % 97) + (row % 5)) % 3 ? "no\n" : "yes\n");
    for (auto kind : {c50::model_kind::tree, c50::model_kind::rules}) {
        c50::context serial;
        const auto reference = without_stamp(
            c50::model::train(serial, kind, large_names, large, subsets)
                .serialized_data());
        c50::context workers;
        workers.split_workers(4);
        for (int pass = 0; pass < 2; ++pass)
            require(without_stamp(c50::model::train(workers, kind, large_names,
                                                    large, subsets)
                                      .serialized_data()) == reference,
                    "split workers must reproduce the serial model");
    }
}

/* The class index that model predicts for each case of data. */
static std::vector<unsigned> predicted_classes(c50::context &context,
                                               const c50::model &model,
                                               const std::string &data)
{
    std::vector<unsigned> classes;
    const auto result = model.predict(context, data);
    for (std::size_t row = 0; row < result.size(); ++row)
        classes.push_back(result.class_index(row));
    return classes;
}

/* The classifiers of one training must not reach the next on the same context.
   A tree, a ruleset, boosted ensembles of both, and winnowed ones train in
   turn, and models load and predict between the trainings, each of which
   must give what a fresh context gives. */
static void classifiers_follow_each_training()
{
    const std::string names =
        "no, yes.\nsize: continuous.\ncolor: a, b, c, d, e, f.\n"
        "shape: round, flat, tall.\n";
    /* Every eleventh case has the other class, so that no tree fits and
       boosting has errors to weight. */
    std::string data;
    for (int row = 0; row < 240; ++row)
        data += std::to_string((row * 7) % 53) + ", " +
                std::string(1, static_cast<char>('a' + row % 6)) + ", " +
                (row % 3 == 0 ? "round" : row % 3 == 1 ? "flat" : "tall") +
                (((row % 6) % 4 == 1 || (row * 7) % 53 > 40) != (row % 11 == 0)
                     ? ", yes\n" : ", no\n");

    c50::options plain;
    c50::options boosted;
    boosted.trials = 4;
    c50::options winnowed;
    winnowed.winnow = true;
    c50::options both = boosted;
    both.winnow = true;
    const c50::options settings[] = {plain, boosted, winnowed, both};

    struct reference
    {
        std::string text;
        std::vector<unsigned> classes;
    };

    for (auto kind : {c50::model_kind::tree, c50::model_kind::rules}) {
        std::vector<reference> expected;
        for (const auto &setting : settings) {
            c50::context fresh;
            const auto model = c50::model::train(fresh, kind, names, data, setting);
            expected.push_back({without_stamp(model.serialized_data()),
                                predicted_classes(fresh, model, data)});
        }
        require(expected[0].text != expected[1].text,
                "boosting must change the model for this data");
        const int orders[][5] = {{0, 1, 2, 3, 0}, {3, 2, 1, 0, 3}, {1, 3, 1, 0, 2}};
        for (const auto &order : orders) {
            c50::context reused;
            for (int index : order) {
                const auto model =
                    c50::model::train(reused, kind, names, data, settings[index]);
                require(without_stamp(model.serialized_data()) == expected[index].text,
                        "training after a training with other classifiers");
                require(predicted_classes(reused, model, data) == expected[index].classes,
                        "predictions after a training with other classifiers");

                /* Loading a model on the context that just trained leaves
                   the classifier of the next training untouched. */
                const auto loaded = c50::model::load(reused, kind, names,
                                                     model.serialized_data());
                require(predicted_classes(reused, loaded, data) == expected[index].classes,
                        "loading a model after a training");
            }
        }
    }
}

/* The data that rule construction and selection hold lives for one training.
   A noisy problem grows enough candidate rules to outgrow the first capacity
   of the rule arrays. Rulesets that train with boosting, costs, subsets, and
   winnowing, in several orders on one context, must give the models and
   predictions of fresh contexts. */
static void rule_selection_follows_each_training()
{
    const std::string names =
        "a, b, c.\nx: continuous.\ny: continuous.\n"
        "color: red, green, blue, cyan, pink, gray, gold.\n"
        "shape: round, flat, tall, long.\n";
    std::string data;
    unsigned state = 12345;
    const char *const colors[] = {"red", "green", "blue", "cyan", "pink",
                                  "gray", "gold"};
    const char *const shapes[] = {"round", "flat", "tall", "long"};
    for (int row = 0; row < 500; ++row) {
        state = state * 1103515245u + 12345u;
        const unsigned bits = state >> 8;
        const int x = bits % 97;
        const int y = (bits >> 7) % 89;
        const int color = (bits >> 14) % 7;
        const int shape = (bits >> 17) % 4;
        const unsigned noise = (bits >> 20) % 5;
        const unsigned label = (x / 25 + color + (y > 40) + noise) % 3;
        data += std::to_string(x) + ", " + std::to_string(y) + ", " +
                colors[color] + ", " + shapes[shape] + ", " +
                std::string(1, static_cast<char>('a' + label)) + "\n";
    }
    const std::string costs = "a, b: 3\nc, a: 5\n";

    c50::options plain;
    c50::options boosted;
    boosted.trials = 3;
    c50::options subsets;
    subsets.subset_splits = true;
    c50::options winnowed;
    winnowed.winnow = true;
    winnowed.trials = 2;
    const c50::options settings[] = {plain, boosted, subsets, winnowed};

    struct reference
    {
        std::string text;
        std::vector<unsigned> classes;
    };
    for (const std::string_view cost_text : {std::string_view(), std::string_view(costs)}) {
        std::vector<reference> expected;
        for (const auto &setting : settings) {
            c50::context fresh;
            const auto model = c50::model::train(
                fresh, c50::model_kind::rules, names, data, setting, cost_text);
            expected.push_back({without_stamp(model.serialized_data()),
                                predicted_classes(fresh, model, data)});
        }
        const int orders[][5] = {{0, 1, 2, 3, 0}, {3, 2, 1, 0, 3}, {1, 1, 2, 0, 3}};
        for (const auto &order : orders) {
            c50::context reused;
            for (int index : order) {
                const auto model = c50::model::train(
                    reused, c50::model_kind::rules, names, data,
                    settings[index], cost_text);
                require(without_stamp(model.serialized_data()) == expected[index].text,
                        "rules after a training with other settings");
                require(predicted_classes(reused, model, data) == expected[index].classes,
                        "predictions after a training with other settings");
            }
        }
    }
}

/* What a model predicts for data: for each case, the class, the confidence,
   and the score of every class. */
static std::vector<double> prediction_values(const c50::predictions &result)
{
    std::vector<double> values;
    for (std::size_t row = 0; row < result.size(); ++row) {
        values.push_back(static_cast<double>(result.class_index(row)));
        values.push_back(result.confidence(row));
        for (std::size_t index = 0; index < result.class_count(); ++index)
            values.push_back(result.score(row, index));
    }
    return values;
}

/* The scores, votes, and active rules of one prediction must not reach the
   next on the same context, whatever model that is.  Problems of two and
   four classes, each with a tree, a ruleset, and boosted ensembles of both,
   train, load, and predict in turn on one context, through the model, a
   loaded copy, and a prepared predictor, and each must give what a fresh
   context gives. */
static void prediction_state_follows_each_model()
{
    struct problem {
        std::string names;
        std::string data;
        int classes;
    };
    std::string two, four;
    for (int row = 0; row < 200; ++row) {
        const int size = (row * 7) % 53;
        const int color = row % 6;
        two += std::to_string(size) + ", " + std::string(1, 'a' + color) +
               (((color % 4 == 1 || size > 40) != (row % 11 == 0)) ? ", yes\n"
                                                                    : ", no\n");
        const int label = (size / 14 + (row % 13 == 0 ? 1 : 0)) % 4;
        four += std::to_string(size) + ", " + std::string(1, 'a' + color) +
                ", " + std::string(1, 'w' + label) + "\n";
    }
    const problem problems[] = {
        {"no, yes.\nsize: continuous.\ncolor: a, b, c, d, e, f.\n", two, 2},
        {"w, x, y, z.\nsize: continuous.\ncolor: a, b, c, d, e, f.\n", four, 4},
    };
    c50::options plain;
    c50::options boosted;
    boosted.trials = 4;
    const c50::options settings[] = {plain, boosted};

    struct item {
        const problem *shape;
        c50::model_kind kind;
        const c50::options *setting;
        std::vector<double> expected;
        c50::model model;
    };
    std::vector<item> items;
    for (const auto &shape : problems)
        for (auto kind : {c50::model_kind::tree, c50::model_kind::rules})
            for (const auto &setting : settings) {
                c50::context fresh;
                auto model = c50::model::train(fresh, kind, shape.names,
                                               shape.data, setting);
                auto expected = prediction_values(model.predict(fresh, shape.data));
                require(expected.size() ==
                            200 * (2 + static_cast<std::size_t>(shape.classes)),
                        "prediction size");
                items.push_back({&shape, kind, &setting, std::move(expected),
                                 std::move(model)});
            }

    const std::size_t count = items.size();
    for (std::size_t start = 0; start < count; ++start) {
        c50::context reused;
        /* Visit every model, beginning at start and stepping by a stride
           that is coprime to the count, so that neighbors differ. */
        for (std::size_t step = 0; step < count; ++step) {
            const auto &entry = items[(start + 3 * step) % count];
            const auto &shape = *entry.shape;

            const auto direct = entry.model.predict(reused, shape.data);
            require(prediction_values(direct) == entry.expected,
                    "prediction after a prediction with another model");

            const auto trained = c50::model::train(reused, entry.kind,
                                                   shape.names, shape.data,
                                                   *entry.setting);
            require(prediction_values(trained.predict(reused, shape.data)) ==
                        entry.expected,
                    "prediction after a training");

            const auto loaded = c50::model::load(reused, entry.kind,
                                                 shape.names,
                                                 entry.model.serialized_data());
            require(prediction_values(loaded.predict(reused, shape.data)) ==
                        entry.expected,
                    "prediction of a loaded model");

            auto predictor = entry.model.prepare_predictor();
            for (int batch = 0; batch < 2; ++batch)
                require(prediction_values(predictor.predict(shape.data)) ==
                            entry.expected,
                        "prediction of a prepared predictor");
        }
    }
}

/* A diagnostic names the input being read, whatever the context did before. */
static void diagnostics_name_their_input()
{
    const auto kind = c50::model_kind::tree;
    const std::string cases = "1, low\nzzz, high\n";
    c50::context context;
    require(cites(diagnostic([&] {
        c50::model::load(context, kind, "low, high.\nsignal: bogus.\n",
                         plain_tree);
    }), "names"), "names");
    require(cites(diagnostic([&] {
        c50::model::train(context, kind, cost_names, cases);
    }), "training data"), "training data on a fresh context");
    auto model = c50::model::load(context, kind, cost_names, plain_tree);
    model.predict(context, "1, ?\n");
    require(cites(diagnostic([&] {
        c50::model::train(context, kind, cost_names, cases);
    }), "training data"), "training data after a prediction");
    require(cites(diagnostic([&] {
        model.predict(context, "zzz, ?\n");
    }), "cases"), "cases");
    require(cites(diagnostic([&] {
        c50::model::train(context, kind, cost_names, "1, low\n2, high\n", {},
                          "low, junk: 5\n");
    }), "costs"), "costs");
    require(diagnostic([&] {
        c50::model::load(context, kind, cost_names, cost_tree);
    }).find("requires costs") != std::string::npos, "missing costs");
}

/* A dense value beyond the range of the native float is out of range, not
   non-finite. */
static void dense_range_message()
{
    const std::vector<double> huge{1e39, 2};
    const std::vector<double> infinite{std::numeric_limits<double>::infinity(), 2};
    const std::vector<std::size_t> classes{0, 1};
    c50::context context;
    const auto train = [&](const std::vector<double> &values) {
        return diagnostic([&] {
            c50::model::train(context, c50::model_kind::tree, cost_names,
                              c50::dense_dataset(values.data(), 2, 1,
                                                 classes.data()));
        });
    };
    require(train(huge).find("out of range") != std::string::npos,
            "out-of-range dense value");
    require(train(infinite).find("not finite") != std::string::npos,
            "infinite dense value");
}

#ifdef C50_FIXED_CLOCK
/* Release 2.07 takes the base year from the UTC calendar and the model's id
   from the local one, so a model trained within hours of New Year outside
   UTC predicts with cuts a year off.  Both now come from one reading of
   the clock, converted once to local time. */
static void clock_near_new_year(const char *zone, time_t instant,
                                const char *year, const char *date)
{
    setenv("TZ", zone, 1);
    tzset();
    fixed_clock = instant;
    c50::context context;
    const auto trained = train_stamps(context);
    fixed_clock = 0;
    require(trained.serialized_data().find(
                id_prefix + year + date) != std::string::npos,
            "model id date");
    require(stamp_errors(trained) == 0, "errors near New Year");
}
#endif

/* Run every case, so that one failure does not hide the others. */
template<class F> static int run(const char *name, F test)
{
    try {
        test();
    } catch (const std::exception &error) {
        std::cerr << name << ": " << error.what() << '\n';
        return 1;
    }
    return 0;
}

int main()
{
    int failures = 0;
    failures += run("stale timestamp base", stale_timestamp_base);
    failures += run("prepared predictor", prepared_predictor_keeps_base);
    failures += run("unused costs", unused_costs);
    failures += run("costs per training", costs_follow_each_training);
    failures += run("split tables per training", split_tables_follow_each_training);
    failures += run("classifiers per training", classifiers_follow_each_training);
    failures += run("rule selection per training", rule_selection_follows_each_training);
    failures += run("prediction state per model", prediction_state_follows_each_model);
    failures += run("diagnostics", diagnostics_name_their_input);
    failures += run("dense range", dense_range_message);
#ifdef C50_FIXED_CLOCK
    /* 2026-12-31 20:00 UTC is 2027-01-01 in Sydney. */
    failures += run("Sydney New Year", [] {
        clock_near_new_year("Australia/Sydney", 1798747200, "2027", "-01-01");
    });
    /* 2027-01-01 00:01 UTC is still 2026-12-31 in Los Angeles. */
    failures += run("Los Angeles New Year", [] {
        clock_near_new_year("America/Los_Angeles", 1798761660, "2026", "-12-31");
    });
    failures += run("UTC New Year", [] {
        clock_near_new_year("UTC", 1798761660, "2027", "-01-01");
    });
#endif
    return failures ? 1 : 0;
}
