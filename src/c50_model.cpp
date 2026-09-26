/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <memory>
#include <new>

#include <c50/c50.hpp>
#include <vector>
#include <utility>

#include "c50_api_internal.h"
#include "defns.i"
#include "extern.i"

using c50_model = c50::detail::model_data;
using c50_predictions = c50::detail::prediction_data;
using c50_model_kind = c50::model_kind;
using owned_model = std::unique_ptr<c50_model>;
using owned_predictions = std::unique_ptr<c50_predictions>;

std::size_t c50_prediction_score_count(std::size_t rows, std::size_t columns)
{
    if (rows && columns > std::vector<double>().max_size() / rows)
        throw std::bad_alloc();
    return rows * columns;
}

struct c50::detail::model_data
{
    model_kind kind;
    std::string names_data;
    std::string model_data;
    std::string costs_data;
};

struct c50::detail::prediction_data
{
    std::vector<std::string> class_names;
    std::vector<size_t> class_indices;
    std::vector<double> confidences;
    std::vector<double> scores;
};

typedef struct c50_model_load_state
{
    c50_model_kind kind;
    const char *names_data;
    size_t names_size;
    const char *model_data;
    size_t model_size;
    const char *costs_data;
    size_t costs_size;
    owned_model model;
} c50_model_load_state;

typedef struct c50_predict_state
{
    const c50_model *model;
    const char *cases_data;
    size_t cases_size;
    owned_predictions predictions;
} c50_predict_state;

/* Parse the model and report whether it read costs.  Costs supplied for a
   model that does not declare them are neither read nor validated. */
static bool ParseModel(c50_context *Context, const c50_model *model)
{
    c50_input names_input, model_input, costs_input, *costs = NULL;

    Context->io.output = NULL;
    Context->io.file_stem = "memory";
    Context->options.rules = model->kind == c50::model_kind::rules;
    Context->options.trials = 1;
    Context->trees.max_tree = -1;
    Context->options.sample_fraction = 0;

    c50_input_init_memory(&names_input, model->names_data.data(),
                          model->names_data.size());
    snprintf(Context->io.file_name, sizeof(Context->io.file_name), "%s", "names");
    GetNames(Context, &names_input);

    c50_input_init_memory(&model_input, model->model_data.data(),
                          model->model_data.size());
    snprintf(Context->io.file_name, sizeof(Context->io.file_name), "%s", "model");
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
        Context->rules.sets = AllocZero(Context->options.trials + 1, CRuleSet);
        ForEach(Context->trees.trial, 0, Context->options.trials - 1)
        {
            InRulesAt(Context, &model_input, &Context->rules.sets[Context->trees.trial]);
        }
    }
    else
    {
        Context->trees.pruned = AllocZero(Context->options.trials + 1, Tree);
        ForEach(Context->trees.trial, 0, Context->options.trials - 1)
        {
            InTreeAt(Context, &model_input, &Context->trees.pruned[Context->trees.trial]);
        }
    }
    return Context->costs.matrix != NULL;
}

static void LoadModel(c50_context *Context, void *user_data)
{
    c50_model_load_state *state =
        static_cast<c50_model_load_state *>(user_data);

    state->model = std::make_unique<c50_model>();
    state->model->kind = state->kind;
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

static void PredictModel(c50_context *Context, void *user_data)
{
    c50_predict_state *state = static_cast<c50_predict_state *>(user_data);
    c50_input cases_input;
    c50_predictions *predictions;
    CaseNo row;
    ClassNo class_number, predicted;

    ParseModel(Context, state->model);

    /* Sampling is a training-time setting recorded for reproducibility.  It
       must not discard cases supplied to the prediction API. */
    Context->options.sample_fraction = 0;

    Context->cases.some_missing = AllocZero(Context->schema.max_attribute + 1, Boolean);
    Context->cases.some_not_applicable = AllocZero(Context->schema.max_attribute + 1, Boolean);
    if ( Context->options.rules ) Context->most_specific_rules = Alloc(Context->schema.max_class + 1, CRule);
    Context->default_class =
        ( Context->options.rules ? Context->rules.sets[0]->SDefault : Context->trees.pruned[0]->Leaf );
    Context->class_sum = AllocZero(Context->schema.max_class + 1, float);
    Context->votes = AllocZero(Context->schema.max_class + 1, float);
    Context->trial_predictions = AllocZero(Context->options.trials, ClassNo);


    snprintf(Context->io.file_name, sizeof(Context->io.file_name), "%s", "cases");
    c50_input_init_memory(&cases_input, state->cases_data,
                          state->cases_size);
    GetDataInput(Context, &cases_input, false, true);


    state->predictions = std::make_unique<c50_predictions>();
    predictions = state->predictions.get();
    ForEach(class_number, 1, Context->schema.max_class)
        predictions->class_names.emplace_back(Context->schema.class_names[class_number]);

    const size_t row_count = Context->cases.max_case + 1;
    const size_t class_count = predictions->class_names.size();
    const size_t score_count = c50_prediction_score_count(row_count, class_count);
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

static void CleanupPrediction(c50_context *Context, void *user_data)
{
    (void) user_data;
    Cleanup(Context);
    c50_clear_prediction_state(Context);
    Context->io.output = NULL;
}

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

}

model::model(std::unique_ptr<detail::model_data> data) : data_(std::move(data)) {}
model::~model() = default;
model::model(model &&) noexcept = default;
model &model::operator=(model &&) noexcept = default;
model_kind model::kind() const noexcept { return data_->kind; }
const std::string &model::names_data() const noexcept { return data_->names_data; }
const std::string &model::serialized_data() const noexcept { return data_->model_data; }
const std::string &model::costs_data() const noexcept { return data_->costs_data; }

model model::load(context &workspace, model_kind kind, std::string_view names,
                  std::string_view serialized, std::string_view costs)
{
    validate_model_inputs(kind, names, costs);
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
