/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <limits>
#include <locale>
#include <memory>
#include <new>

#include <c50/c50.hpp>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>
#include <utility>

#include "c50_api_internal.h"
#include "c50_limits.h"
#include "defns.i"
#include "extern.i"

namespace c50::core {

using c50_model = c50::detail::model_data;
using c50_predictions = c50::detail::prediction_data;
using c50_model_kind = c50::model_kind;
using c50_options = c50::options;
using c50_dense_dataset = c50::dense_dataset;
using owned_model = std::unique_ptr<c50_model>;
using owned_predictions = std::unique_ptr<c50_predictions>;

}  // namespace c50::core

struct c50::detail::model_data
{
    model_kind kind = model_kind::tree;
    std::string names_data;
    std::string model_data;
    std::string costs_data;
    /* The most tree levels that every parse of model_data accepts. Text that
       the library wrote has no limit, which is the default here. model::load
       records the limit of its caller. Copies carry it. */
    std::optional<std::size_t> max_tree_depth;
};

struct c50::detail::predictor_data
{
    model_data model;
    std::unique_ptr<c50_context> workspace;

    explicit predictor_data(const model_data &source) : model(source) {}
    ~predictor_data() { reset(); }

    void reset()
    {
        if (workspace) Cleanup(workspace.get());
        workspace.reset();
    }
};

struct c50::detail::prediction_data
{
    std::vector<std::string> class_names;
    std::vector<size_t> class_indices;
    std::vector<double> confidences;
    std::vector<double> scores;
};

namespace c50::core {

/* The state records pass an operation's inputs and results through
 * c50_run_operation. Copying one would copy views of caller storage and the
 * result under construction, so they are not copyable. */
struct c50_model_load_state
{
    c50_model_load_state() = default;
    c50_model_load_state(const c50_model_load_state &) = delete;
    c50_model_load_state &operator=(const c50_model_load_state &) = delete;

    c50_model_kind kind = c50_model_kind::tree;
    const char *names_data = nullptr;
    size_t names_size = 0;
    const char *model_data = nullptr;
    size_t model_size = 0;
    const char *costs_data = nullptr;
    size_t costs_size = 0;
    std::optional<std::size_t> max_tree_depth;
    owned_model model;
};

struct c50_train_state
{
    c50_train_state() = default;
    c50_train_state(const c50_train_state &) = delete;
    c50_train_state &operator=(const c50_train_state &) = delete;

    c50_model_kind kind = c50_model_kind::tree;
    c50_options options;
    const char *names_data = nullptr;
    size_t names_size = 0;
    const char *training_data = nullptr;
    size_t training_size = 0;
    const c50_dense_dataset *dense_dataset = nullptr;
    const char *costs_data = nullptr;
    size_t costs_size = 0;
    owned_model model;
};

struct c50_predict_state
{
    c50_predict_state() = default;
    c50_predict_state(const c50_predict_state &) = delete;
    c50_predict_state &operator=(const c50_predict_state &) = delete;

    const c50_model *model = nullptr;
    const char *cases_data = nullptr;
    size_t cases_size = 0;
    const c50_dense_dataset *dense_dataset = nullptr;
    owned_predictions predictions;
    /* When set, count attribute usage instead of storing predictions. */
    std::vector<std::size_t> *attribute_usage = nullptr;
};

struct c50_inspect_state
{
    c50_inspect_state() = default;
    c50_inspect_state(const c50_inspect_state &) = delete;
    c50_inspect_state &operator=(const c50_inspect_state &) = delete;

    const c50_model *model = nullptr;
    c50::model_inspection result;
};

static void RequireInputEnd(c50_context *Context, c50_input *Input)
{
    int c;
    do
    {
        c = c50_input_getc(Input);
    } while ( c != EOF && isspace(static_cast<unsigned char>(c)) );

    if ( c != EOF )
    {
        c50_record_error(Context, c50::error_code::parse_error,
                         "unexpected trailing model data");
        C50Exit(Context, 1);
    }
}

/* Parse the model and report whether it read costs.  Costs supplied for a
   model that does not declare them are neither read nor validated. */
static bool ParseModel(c50_context *Context, const c50_model *model)
{
    c50_input names_input, model_input, costs_input, *costs = NULL;

    Context->io.output = NULL;
    Context->io.file_stem = "memory";
    Context->options.rules = model->kind == c50::model_kind::rules;
    Context->max_serialized_tree_depth = model->max_tree_depth;
    Context->options.trials = 1;
    Context->trees.max_tree = -1;
    Context->options.sample_fraction = 0;

    c50_input_init_memory(&names_input, model->names_data.data(),
                          model->names_data.size());
    Context->io.file_name = "names";
    GetNames(Context, &names_input);

    c50_input_init_memory(&model_input, model->model_data.data(),
                          model->model_data.size());
    Context->io.file_name = "model";
    if ( model->costs_data.size() )
    {
        c50_input_init_memory(&costs_input, model->costs_data.data(),
                              model->costs_data.size());
        costs = &costs_input;
    }
    ReadHeaderMemory(Context, &model_input, costs);
    if ( Context->options.trials < 1 )
    {
        c50_record_error(Context, c50::error_code::parse_error,
                         "model contains no classifier entries");
        C50Exit(Context, 1);
    }

    Context->trees.max_tree = Context->options.trials - 1;
    if ( Context->options.rules )
    {
        Context->rules.sets = c50_make_vector<c50_ruleset_owner>(
            Context, Context->options.trials + 1);
        ForEach(Context->trees.trial, 0, Context->options.trials - 1)
        {
            c50_ruleset_slot Read;
            InRulesAt(Context, &model_input, Read.get());
            Context->rules.sets[Context->trees.trial] = Read.take();
        }
    }
    else
    {
        Context->trees.pruned = c50_make_vector<c50_tree_owner>(
            Context, Context->options.trials + 1);
        ForEach(Context->trees.trial, 0, Context->options.trials - 1)
        {
            c50_tree_slot Read;
            InTreeAt(Context, &model_input, Read.get());
            Context->trees.pruned[Context->trees.trial] = Read.take();
            if (Context->trees.pruned[Context->trees.trial]->Cases < Epsilon)
            {
                c50_record_error(Context, c50::error_code::parse_error,
                                 "tree root has insufficient class frequencies");
                C50Exit(Context, 1);
            }
        }
    }
    RequireInputEnd(Context, &model_input);
    return Context->costs.has_costs();
}

static void InspectModel(c50_context *Context, void *user_data)
{
    auto *state = static_cast<c50_inspect_state *>(user_data);
    ParseModel(Context, state->model);
    state->result = c50_build_inspection(Context);
}

static void LoadModel(c50_context *Context, void *user_data)
{
    c50_model_load_state *state =
        static_cast<c50_model_load_state *>(user_data);

    state->model = std::make_unique<c50_model>();
    state->model->kind = state->kind;
    state->model->max_tree_depth = state->max_tree_depth;
    state->model->names_data.assign(state->names_data, state->names_size);
    state->model->model_data.assign(state->model_data, state->model_size);
    if (state->costs_size)
        state->model->costs_data.assign(state->costs_data, state->costs_size);

    if ( ! ParseModel(Context, state->model.get()) )
        state->model->costs_data.clear();
}

static void CleanupModelLoad(c50_context *Context, void *user_data)
{
    (void) user_data;
    Cleanup(Context);
    Context->io.output = NULL;
}

/* The shortest text of a bound, which is the same in every locale. */
static std::string BoundText(double bound)
{
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text.precision(std::numeric_limits<double>::digits10);
    text << bound;
    return text.str();
}

static std::string ValidateOptions(const c50_options *options)
{
    if ( options->trials < 1 || options->trials > c50::core::max_trials )
    {
        return "options.trials must be between 1 and " +
               std::to_string(c50::core::max_trials);
    }
    if ( ! isfinite(options->minimum_cases) ||
         options->minimum_cases < c50::core::min_minimum_cases ||
         options->minimum_cases > c50::core::max_minimum_cases )
    {
        return "options.minimum_cases must be between " +
               BoundText(c50::core::min_minimum_cases) + " and " +
               BoundText(c50::core::max_minimum_cases);
    }
    if ( ! isfinite(options->confidence_factor) ||
         options->confidence_factor < 0 ||
         options->confidence_factor > c50::core::max_confidence_factor )
    {
        return "options.confidence_factor must be between 0 and " +
               BoundText(c50::core::max_confidence_factor);
    }
    if ( ! isfinite(options->sample_fraction) ||
         options->sample_fraction < 0 ||
         options->sample_fraction > c50::core::max_sample_fraction )
    {
        return "options.sample_fraction must be between 0 and " +
               BoundText(c50::core::max_sample_fraction);
    }
    if ( options->random_seed > c50::core::max_seed )
    {
        return "options.random_seed must be between 0 and " +
               std::to_string(c50::core::max_seed);
    }
    if ( options->ties != c50::tie_order::reference &&
         options->ties != c50::tie_order::stable )
    {
        return "options.ties must be reference or stable";
    }
    return std::string();
}

/* The dataset checks.  They run after every schema check, so that an
   unsupported schema raises unsupported whatever the dataset holds.  A buffer
   is required only when the operation can address one of its elements, which
   needs a nonzero row count and a nonzero feature count. */
static const char *ValidateDenseDataset(const c50_dense_dataset *dataset,
                                        int training)
{
    const bool addressable = dataset->row_count && dataset->feature_count;

    if ( dataset->row_count > INT_MAX )
    {
        return "dense dataset has too many rows";
    }
    if ( dataset->feature_count > INT_MAX )
    {
        return "dense dataset has too many features";
    }
    if ( training && ! dataset->row_count )
    {
        return "dense training dataset contains no rows";
    }
    if ( addressable && ! dataset->values )
    {
        return "dense dataset values are NULL";
    }
    if ( addressable && dataset->row_stride < dataset->feature_count )
    {
        return "dense dataset row_stride is smaller than feature_count";
    }
    if ( addressable &&
         dataset->row_count > SIZE_MAX / dataset->row_stride )
    {
        return "dense dataset dimensions overflow size_t";
    }
    if ( training && ! dataset->class_indices )
    {
        return "dense training class_indices are NULL";
    }
    return NULL;
}

static void DenseError(c50_context *Context, c50::error_code status,
                       const char *message)
{
    c50_record_error(Context, status, message);
    C50Exit(Context, 1);
}

static void ValidateDenseNames(c50_context *Context)
{
    const auto &Schema = Context->schema;
    std::unordered_set<std::string_view> Names;
    for (ClassNo Class = 1; Class <= Schema.max_class; ++Class)
    {
        if (!Names.insert(Schema.class_name(Class)).second)
            DenseError(Context, c50::error_code::parse_error,
                       "dense training requires unique class names");
    }

    for (Attribute Att = 1; Att <= Schema.max_attribute; ++Att)
    {
        if (!Discrete(Att)) continue;
        Names.clear();
        // Slot 1 is reserved for N/A. Explicit category names start at 2.
        for (DiscrValue Value = 2; Value <= Schema.max_attribute_value[Att]; ++Value)
        {
            const std::string_view Name = Schema.value_name(Att, Value);
            if (Name == "N/A")
                DenseError(Context, c50::error_code::parse_error,
                           "dense training reserves N/A for not-applicable values");
            if (!Names.insert(Name).second)
                DenseError(Context, c50::error_code::parse_error,
                           "dense training requires unique category names per attribute");
        }
    }
}

static void ValidateDenseSchema(c50_context *Context,
                                const c50_dense_dataset *dataset,
                                Boolean Train)
{
    Attribute Att;

    /* Every schema check comes first, so that an unsupported schema raises
       unsupported whatever the rows, width, stride, or buffers of the
       caller's dataset. */
    if ( Context->schema.class_attribute )
    {
        DenseError(Context, c50::error_code::unsupported,
                   "dense data does not support a class attribute");
    }
    ForEach(Att, 1, Context->schema.max_attribute)
    {
        if ( Context->schema.attribute_definitions[Att].defined() )
        {
            DenseError(Context, c50::error_code::unsupported,
                       "dense data does not support implicit attributes");
        }
        if ( Exclude(Att) )
        {
            DenseError(Context, c50::error_code::unsupported,
                       "dense data does not support ignored or label attributes");
        }
        if ( DateVal(Att) || TimeVal(Att) || TStampVal(Att) )
        {
            DenseError(Context, c50::error_code::unsupported,
                       "dense data does not support date or time attributes");
        }
        if ( StatBit(Att, DISCRETE) )
        {
            DenseError(Context, c50::error_code::unsupported,
                       "dense categorical features require explicit values");
        }
    }

    if ( Train )
        ValidateDenseNames(Context);

    if ( const char *message = ValidateDenseDataset(dataset, Train) )
    {
        DenseError(Context, c50::error_code::invalid_argument, message);
    }
    if ( dataset->feature_count !=
         (size_t) Context->schema.max_attribute )
    {
        DenseError(Context, c50::error_code::invalid_argument,
                   "dense feature count does not match names data");
    }
}

static void LoadDenseData(c50_context *Context,
                          const c50_dense_dataset *dataset, Boolean Train)
{
    size_t row;
    Attribute Att;
    TrainSample Sample{0, 0};
    Boolean SelectTrain;
    DataRec DVec;

    ValidateDenseSchema(Context, dataset, Train);
    Context->cases.max_case = -1;
    Context->max_label = 0;
    Context->cases.records = c50_make_vector<DataRec>(
        Context, dataset->row_count ? dataset->row_count : 1);

    if ( Train && Context->options.sample_fraction )
    {
        Context->sample_from = (CaseNo) dataset->row_count;
        Sample = StartTrainSample(Context);
    }

    for ( row = 0; row < dataset->row_count; row++ )
    {
        DVec = NewCase(Context);
        Weight(DVec) = 1;

        ForEach(Att, 1, Context->schema.max_attribute)
        {
            /* The mask may hide uninitialized storage. */
            if ( dataset->not_applicable &&
                 dataset->not_applicable[row * dataset->feature_count +
                                         Att - 1] )
            {
                DVal(DVec, Att) = NA;
                Context->cases.some_not_applicable[Att] = true;
                continue;
            }

            const double value =
                dataset->values[row * dataset->row_stride + Att - 1];

            if ( isnan(value) )
            {
                DVal(DVec, Att) = UNKNOWN;
                Context->cases.some_missing[Att] = true;
            }
            else if ( Discrete(Att) )
            {
                const size_t value_count =
                    (size_t) Context->schema.max_attribute_value[Att] - 1;
                size_t value_index;

                if ( ! isfinite(value) || value < 0 || floor(value) != value ||
                     value >= (double) value_count )
                {
                    DenseError(Context, c50::error_code::invalid_argument,
                               "dense categorical value is outside its schema");
                }
                value_index = (size_t) value;
                DVal(DVec, Att) = (DiscrValue) value_index + 2;
            }
            else
            {
                const ContValue converted = (ContValue) value;

                if ( ! isfinite(value) )
                {
                    DenseError(Context, c50::error_code::invalid_argument,
                               "dense continuous value is not finite");
                }
                if ( ! isfinite(converted) )
                {
                    DenseError(Context, c50::error_code::invalid_argument,
                               "dense continuous value is out of range");
                }
                CVal(DVec, Att) = converted;
            }
        }

        if ( Train )
        {
            if ( dataset->class_indices[row] >=
                 (size_t) Context->schema.max_class )
            {
                DenseError(Context, c50::error_code::invalid_argument,
                           "dense class index is outside the class schema");
            }
            Class(DVec) = (ClassNo) dataset->class_indices[row] + 1;
        }
        else
        {
            Class(DVec) = 0;
        }

        if ( Train && Context->options.sample_fraction )
        {
            SelectTrain = DrawTrainSample(Context, Sample);
            if ( ! SelectTrain )
            {
                FreeLastCase(Context, DVec);
                continue;
            }
        }

        Context->cases.records[++Context->cases.max_case] = DVec;
    }
}

/* TrainModel follows main() in c50.c of C5.0 Release 2.07 GPL Edition,
   Copyright 2010 Rulequest Research Pty Ltd., which is distributed under the
   GNU General Public License, version 3 or later. This version takes its
   input from memory instead of files. Modified 2026 by Geoffrey Mainland. */
static void TrainModel(c50_context *Context, void *user_data)
{
    c50_train_state *state = static_cast<c50_train_state *>(user_data);
    c50_input names_input, training_input, costs_input;
    unsigned char *serialized;
    size_t serialized_size;

    Context->io.output = NULL;
    Context->io.file_stem = "memory";
    Context->io.attribute_exclusions = 0;
    Context->io.random_initial_seed = (int) state->options.random_seed;
    Context->schema.max_discrete_value = 3;
    Context->cases.max_case = -1;
    Context->trees.max_tree = -1;
    /* Winnowing runs before ConstructClassifiers sets the trial, and must
       not see values left by a previous training on this context. */
    Context->trees.trial = 0;
    Context->average_case_weight = 0;
    Context->attributes_winnowed = false;
    Context->costs.unit_weights = true;
    Context->costs.weighted = false;
    Context->options.verbosity = 0;
    Context->options.trials = (int) state->options.trials;
    Context->options.folds = 10;
    Context->options.utility_bands = 0;
    Context->options.subset_splits = state->options.subset_splits;
    Context->options.boosting = state->options.trials > 1;
    Context->options.probabilistic_thresholds =
        state->options.probabilistic_thresholds;
    Context->options.rules = state->kind == c50::model_kind::rules;
    Context->options.cross_validation = false;
    Context->options.ignore_costs = state->options.ignore_costs;
    Context->options.winnow = state->options.winnow;
    Context->options.global_pruning = state->options.global_pruning;
    Context->options.stable_ties =
        state->options.ties == c50::tie_order::stable;
    Context->options.minimum_cases = (float) state->options.minimum_cases;
    Context->options.leaf_ratio = 0;
    Context->options.confidence_factor =
        (float) state->options.confidence_factor;
    Context->options.sample_fraction =
        (float) state->options.sample_fraction;
    Context->splits.sample_fraction = 1;
    Context->last_model_extension = NULL;

    c50_output_init_memory(&Context->classifier_output);
    Context->classifier_output_active = true;

    c50_input_init_memory(&names_input, state->names_data, state->names_size);
    Context->io.file_name = "names";
    GetNames(Context, &names_input);

    Context->cases.some_missing = c50_make_vector<unsigned char>(
        Context, Context->schema.max_attribute + 1);
    Context->cases.some_not_applicable = c50_make_vector<unsigned char>(
        Context, Context->schema.max_attribute + 1);

    if ( state->dense_dataset )
    {
        LoadDenseData(Context, state->dense_dataset, true);
    }
    else
    {
        Context->io.file_name = "training data";
        c50_input_init_memory(&training_input, state->training_data,
                              state->training_size);
        GetDataInput(Context, &training_input, true, false);
    }
    if ( Context->cases.max_case < 0 )
    {
        c50_record_error(Context, c50::error_code::parse_error,
                         "training data contains no cases");
        C50Exit(Context, 1);
    }

    if ( ! Context->options.ignore_costs && state->costs_size )
    {
        c50_input_init_memory(&costs_input, state->costs_data,
                              state->costs_size);
        Context->io.file_name = "costs";
        GetMCostsInput(Context, &costs_input);
    }

    InitialiseTreeData(Context);
    if ( Context->options.rules )
    {
        Context->rules.sets = c50_make_vector<c50_ruleset_owner>(
            Context, Context->options.trials + 1);
    }
    if ( Context->options.winnow )
    {
        NotifyStage(Context, WINNOWATTS);
        Progress(Context, -Context->schema.max_attribute);
        WinnowAtts(Context);
    }
    ConstructClassifiers(Context);

    state->model = std::make_unique<c50_model>();
    serialized = c50_output_take_memory(&Context->classifier_output,
                                        &serialized_size);
    Context->classifier_output_active = false;
    std::unique_ptr<unsigned char, decltype(&free)> buffer(serialized, &free);
    if (!buffer) throw std::bad_alloc();

    state->model->kind = state->kind;
    state->model->names_data.assign(state->names_data, state->names_size);
    state->model->model_data.assign(reinterpret_cast<char *>(buffer.get()),
                                    serialized_size);
    if (Context->costs.has_costs() && state->costs_size)
        state->model->costs_data.assign(state->costs_data, state->costs_size);

}

static void CleanupTraining(c50_context *Context, void *user_data)
{
    (void) user_data;

    Cleanup(Context);
    c50_clear_prediction_state(Context);
    Context->io.output = NULL;
}

static void PredictParsedModel(c50_context *Context, void *user_data)
{
    c50_predict_state *state = static_cast<c50_predict_state *>(user_data);
    c50_input cases_input;
    c50_predictions *predictions;
    CaseNo row;
    ClassNo class_number, predicted;

    Context->io.error_count = 0;
    Context->line_buffer.clear();
    Context->line_buffer_position = 0;

    /* Sampling is a training-time setting recorded for reproducibility.  It
       must not discard cases supplied to the prediction API. */
    Context->options.sample_fraction = 0;

    Context->cases.some_missing = c50_make_vector<unsigned char>(
        Context, Context->schema.max_attribute + 1);
    Context->cases.some_not_applicable = c50_make_vector<unsigned char>(
        Context, Context->schema.max_attribute + 1);
    if ( Context->options.rules ) Context->most_specific_rules = c50_make_vector<CRule>(Context, static_cast<size_t>(Context->schema.max_class) + 1);
    Context->default_class =
        ( Context->options.rules ? Context->rules.sets[0]->SDefault : Context->trees.pruned[0]->Leaf );
    Context->class_sum = c50_make_vector<float>(Context, static_cast<size_t>(Context->schema.max_class) + 1);
    Context->votes = c50_make_vector<float>(Context, static_cast<size_t>(Context->schema.max_class) + 1);
    Context->trial_predictions = c50_make_vector<ClassNo>(Context, static_cast<size_t>(Context->options.trials));

    if ( state->dense_dataset )
    {
        LoadDenseData(Context, state->dense_dataset, false);
    }
    else
    {
        Context->io.file_name = "cases";
        c50_input_init_memory(&cases_input, state->cases_data,
                              state->cases_size);
        GetDataInput(Context, &cases_input, false, true);
    }

    if ( state->attribute_usage )
    {
        /* Count usage as Evaluate does for the "Attribute usage" report.
           Classification marks each attribute it tests, and Cleanup releases
           the marks. */
        std::vector<CaseNo> usage(Context->schema.max_attribute + 1);
        Context->splits.tested_attributes = c50_make_vector<unsigned char>(
            Context, static_cast<size_t>(Context->schema.max_attribute) + 1);
        ForEach(row, 0, Context->cases.max_case)
        {
            memset(Context->splits.tested_attributes.data(), 0,
                   Context->schema.max_attribute + 1);
            Classify(Context, Context->cases.records[row]);
            RecordAttUsage(Context, Context->cases.records[row], usage.data());
        }
        state->attribute_usage->assign(usage.begin() + 1, usage.end());
        return;
    }

    state->predictions = std::make_unique<c50_predictions>();
    predictions = state->predictions.get();
    ForEach(class_number, 1, Context->schema.max_class)
        predictions->class_names.emplace_back(Context->schema.class_name(class_number));

    const size_t row_count = Context->cases.max_case + 1;
    const size_t class_count = predictions->class_names.size();
    const size_t score_count = c50_flat_table_size<double>(
        Context, row_count, class_count);
    predictions->class_indices.resize(row_count);
    predictions->confidences.resize(row_count);
    predictions->scores.resize(score_count);

    ForEach(row, 0, Context->cases.max_case)
    {
        predicted = Classify(Context, Context->cases.records[row]);
        predictions->class_indices[row] = predicted - 1;
        predictions->confidences[row] = Context->confidence;
        ForEach(class_number, 1, Context->schema.max_class)
        {
            predictions->scores[
                row * class_count + class_number - 1] =
                Context->class_sum[class_number];
        }
    }
}

static void PredictModel(c50_context *Context, void *user_data)
{
    auto *state = static_cast<c50_predict_state *>(user_data);
    ParseModel(Context, state->model);
    PredictParsedModel(Context, state);
}

static void CleanupPredictionBatch(c50_context *Context, void *)
{
    FreeData(Context);
    c50_release_vector(Context->cases.some_missing);
    c50_release_vector(Context->cases.some_not_applicable);
    c50_clear_prediction_state(Context);
}

static void PreparePredictor(c50_context *Context, void *user_data)
{
    ParseModel(Context, static_cast<c50_model *>(user_data));
}

static void EnsurePredictor(c50::detail::predictor_data &data)
{
    if (!data.workspace) {
        data.workspace = c50_make_context();
        c50_run_operation(data.workspace.get(), PreparePredictor, nullptr, &data.model);
    }
}

static owned_predictions RunPredictor(c50::detail::predictor_data &data,
                                      c50_predict_state &state)
{
    try {
        EnsurePredictor(data);
        c50_run_operation(data.workspace.get(), PredictParsedModel,
                          CleanupPredictionBatch, &state);
    } catch (...) {
        // Discard all mutable parser state after failure. The next call
        // reparses.
        data.reset();
        throw;
    }
    return std::move(state.predictions);
}

static void CleanupPrediction(c50_context *Context, void *user_data)
{
    (void) user_data;
    Cleanup(Context);
    c50_clear_prediction_state(Context);
    Context->io.output = NULL;
}

}  // namespace c50::core

namespace c50 {
namespace {
void validate_text(std::string_view text)
{
    if (text.find('\0') != std::string_view::npos)
        throw exception(error_code::invalid_argument, "text input contains a NUL byte");
}

void validate_model_inputs(model_kind kind, std::string_view names,
                           std::string_view costs)
{
    if (kind != model_kind::tree && kind != model_kind::rules)
        throw exception(error_code::invalid_argument, "invalid model kind");
    if (names.empty())
        throw exception(error_code::invalid_argument, "names input is required");
    validate_text(names);
    validate_text(costs);
}

void validate_options(const options &settings)
{
    const std::string error = ValidateOptions(&settings);
    if (!error.empty())
        throw exception(error_code::invalid_argument, error);
}

/* Normalize the stride. The dataset checks run inside the operation, after
   the schema checks. */
dense_dataset validate_dense(dense_dataset dataset)
{
    if (!dataset.row_stride) dataset.row_stride = dataset.feature_count;
    return dataset;
}
}

dense_dataset::dense_dataset(const double *data, std::size_t rows,
                             std::size_t features, const std::size_t *classes,
                             std::size_t stride, const unsigned char *mask)
    : values(data), row_count(rows), feature_count(features),
      class_indices(classes), row_stride(stride), not_applicable(mask) {}

model::model(std::unique_ptr<detail::model_data> data) : data_(std::move(data)) {}
model::~model() = default;
model::model(model &&) noexcept = default;
model &model::operator=(model &&) noexcept = default;
model_inspection model::inspect(context &workspace) const
{
    c50_inspect_state state{};
    state.model = data_.get();
    c50_run_operation(workspace.state_.get(), InspectModel, CleanupModelLoad, &state);
    return std::move(state.result);
}

predictor model::prepare_predictor() const
{
    auto data = std::make_unique<detail::predictor_data>(*data_);
    EnsurePredictor(*data);
    return predictor(std::move(data));
}

predictor::predictor(std::unique_ptr<detail::predictor_data> data) : data_(std::move(data)) {}
predictor::~predictor() = default;
predictor::predictor(predictor &&) noexcept = default;
predictor &predictor::operator=(predictor &&) noexcept = default;

predictions predictor::predict(std::string_view cases)
{
    validate_text(cases);
    c50_predict_state state{};
    state.cases_data = cases.data();
    state.cases_size = cases.size();
    return predictions(RunPredictor(*data_, state));
}

predictions predictor::predict(const dense_dataset &cases)
{
    auto dataset = validate_dense(cases);
    c50_predict_state state{};
    state.dense_dataset = &dataset;
    return predictions(RunPredictor(*data_, state));
}

std::optional<std::size_t>
detail::model_access::max_tree_depth(const model &source)
{
    return source.data_->max_tree_depth;
}

model_kind model::kind() const noexcept { return data_->kind; }
const std::string &model::names_data() const noexcept { return data_->names_data; }
const std::string &model::serialized_data() const noexcept { return data_->model_data; }
const std::string &model::costs_data() const noexcept { return data_->costs_data; }

model model::train(context &workspace, model_kind kind, std::string_view names,
                   std::string_view training, const options &settings,
                   std::string_view costs)
{
    validate_model_inputs(kind, names, costs);
    validate_options(settings);
    validate_text(training);
    if (training.empty())
        throw exception(error_code::invalid_argument, "training input is required");
    c50_train_state state{};
    state.kind = kind;
    state.options = settings;
    state.names_data = names.data();
    state.names_size = names.size();
    state.training_data = training.data();
    state.training_size = training.size();
    state.costs_data = costs.data();
    state.costs_size = costs.size();
    c50_run_operation(workspace.state_.get(), TrainModel, CleanupTraining, &state);
    return model(std::move(state.model));
}

model model::train(context &workspace, model_kind kind, std::string_view names,
                   const dense_dataset &training, const options &settings,
                   std::string_view costs)
{
    validate_model_inputs(kind, names, costs);
    validate_options(settings);
    auto dataset = validate_dense(training);
    c50_train_state state{};
    state.kind = kind;
    state.options = settings;
    state.names_data = names.data();
    state.names_size = names.size();
    state.dense_dataset = &dataset;
    state.costs_data = costs.data();
    state.costs_size = costs.size();
    c50_run_operation(workspace.state_.get(), TrainModel, CleanupTraining, &state);
    return model(std::move(state.model));
}

model model::load(context &workspace, model_kind kind, std::string_view names,
                  std::string_view serialized, std::string_view costs,
                  const load_options &settings)
{
    validate_model_inputs(kind, names, costs);
    if (settings.max_tree_depth && *settings.max_tree_depth == 0)
        throw exception(error_code::invalid_argument,
                        "max_tree_depth must be positive or unset");
    validate_text(serialized);
    if (serialized.empty())
        throw exception(error_code::invalid_argument, "serialized model is required");
    c50_model_load_state state{};
    state.kind = kind;
    state.names_data = names.data();
    state.names_size = names.size();
    state.model_data = serialized.data();
    state.model_size = serialized.size();
    state.costs_data = costs.data();
    state.costs_size = costs.size();
    state.max_tree_depth = settings.max_tree_depth;
    c50_run_operation(workspace.state_.get(), LoadModel, CleanupModelLoad, &state);
    return model(std::move(state.model));
}

predictions model::predict(context &workspace, std::string_view cases) const
{
    validate_text(cases);
    c50_predict_state state{};
    state.model = data_.get();
    state.cases_data = cases.data();
    state.cases_size = cases.size();
    c50_run_operation(workspace.state_.get(), PredictModel, CleanupPrediction, &state);
    return predictions(std::move(state.predictions));
}

predictions model::predict(context &workspace, const dense_dataset &cases) const
{
    auto dataset = validate_dense(cases);
    c50_predict_state state{};
    state.model = data_.get();
    state.dense_dataset = &dataset;
    c50_run_operation(workspace.state_.get(), PredictModel, CleanupPrediction, &state);
    return predictions(std::move(state.predictions));
}

std::vector<std::size_t> model::attribute_usage(context &workspace,
                                                std::string_view cases) const
{
    validate_text(cases);
    std::vector<std::size_t> usage;
    c50_predict_state state{};
    state.model = data_.get();
    state.cases_data = cases.data();
    state.cases_size = cases.size();
    state.attribute_usage = &usage;
    c50_run_operation(workspace.state_.get(), PredictModel, CleanupPrediction, &state);
    return usage;
}

std::vector<std::size_t> model::attribute_usage(context &workspace,
                                                const dense_dataset &cases) const
{
    auto dataset = validate_dense(cases);
    std::vector<std::size_t> usage;
    c50_predict_state state{};
    state.model = data_.get();
    state.dense_dataset = &dataset;
    state.attribute_usage = &usage;
    c50_run_operation(workspace.state_.get(), PredictModel, CleanupPrediction, &state);
    return usage;
}

predictions::predictions(std::unique_ptr<detail::prediction_data> data)
    : data_(std::move(data)) {}
predictions::~predictions() = default;
predictions::predictions(predictions &&) noexcept = default;
predictions &predictions::operator=(predictions &&) noexcept = default;
std::size_t predictions::size() const noexcept { return data_->class_indices.size(); }
std::size_t predictions::class_count() const noexcept { return data_->class_names.size(); }
const std::string &predictions::class_name(std::size_t index) const
{ return data_->class_names.at(index); }
std::size_t predictions::class_index(std::size_t row) const
{ return data_->class_indices.at(row); }
double predictions::confidence(std::size_t row) const
{ return data_->confidences.at(row); }
double predictions::score(std::size_t row, std::size_t index) const
{
    if (row >= size() || index >= class_count())
        throw std::out_of_range("prediction score index out of range");
    return data_->scores[row * class_count() + index];
}
} // namespace c50
