/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#include <exception>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/native_enum.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <c50/c50.hpp>

#include "c50_limits.h"

namespace py = pybind11;

namespace
{

const char train_doc[] = R"doc(
Train a C5.0 classifier from text held in memory.

The names, training, and optional costs strings use the corresponding C5.0
file formats. The returned model owns its serialized representation and is
independent of the native context used during training.

Args:
    names: Contents of a C5.0 names file.
    training_data: Contents of a C5.0 data file.
    kind: Whether to build a tree or a ruleset.
    options: Training options. The call reads a copy, so later changes to
        the object do not affect it.
    costs: Contents of a C5.0 costs file, or an empty string.
    split_workers: Number of native split-evaluation workers, from 1
        through 8.

Returns:
    The trained model.

Raises:
    ValueError: If an option, the schema, the data, or the costs are
        invalid.
    C50Error: If the schema uses a feature that the library does not
        support.
    MemoryError: If memory is exhausted.
)doc";

const char load_doc[] = R"doc(
Load and validate a serialized C5.0 classifier.

The returned model owns copies of the names, serialized classifier, and
optional costs strings.

Args:
    names: Contents of the C5.0 names file that the classifier was trained
        with.
    serialized_data: Contents of a ``.tree`` or ``.rules`` file.
    kind: Whether ``serialized_data`` holds a tree or a ruleset.
    costs: Contents of the C5.0 costs file, which a classifier trained with
        costs requires. Otherwise it is ignored and the model retains none.
        Text that sets no cost other than the default of 1, such as empty
        text, only comments, only entries of cost 1, or only entries that name
        one class twice, counts as missing and raises ``ValueError`` for a
        cost model.

Returns:
    The loaded model.

Raises:
    ValueError: If the names, the classifier, or the costs are invalid, or a
        required costs file is missing.
    C50Error: If the schema uses a feature that the library does not
        support.
    MemoryError: If memory is exhausted.
)doc";

const char predict_details_doc[] = R"doc(
Predict cases and return labels, confidences, and per-class scores.

Each case row uses C5.0 data-file syntax and includes a final class field,
which may be ``?`` when unknown.

Args:
    cases: Case rows in C5.0 data-file syntax.

Returns:
    The labels, confidences, and per-class scores of the rows.

Raises:
    ValueError: If a case row is malformed.
    MemoryError: If memory is exhausted.
)doc";

const char predict_doc[] = R"doc(
Predict the class label for each case row.

Each case row uses C5.0 data-file syntax and includes a final class field,
which may be ``?`` when unknown.

Args:
    cases: Case rows in C5.0 data-file syntax.

Returns:
    One class label per row.

Raises:
    ValueError: If a case row is malformed.
    MemoryError: If memory is exhausted.
)doc";

const char predict_scores_doc[] = R"doc(
Return C5.0's per-class scores for each case row.

The scores are C5.0's native class scores, not normalized probabilities: a
ruleset's scores, for example, sum to less than one. Columns follow
``class_names`` order. Each case row uses C5.0 data-file syntax and includes
a final class field, which may be ``?`` when unknown.

Args:
    cases: Case rows in C5.0 data-file syntax.

Returns:
    One list of class scores per row.

Raises:
    ValueError: If a case row is malformed.
    MemoryError: If memory is exhausted.
)doc";

std::vector<std::string> prediction_class_names(
    const c50::predictions &predictions)
{
    std::vector<std::string> names;

    names.reserve(predictions.class_count());
    for ( std::size_t class_index = 0;
          class_index < predictions.class_count(); class_index++ )
    {
        names.emplace_back(predictions.class_name(class_index));
    }
    return names;
}

std::vector<std::size_t> prediction_class_indices(
    const c50::predictions &predictions)
{
    std::vector<std::size_t> indices;

    indices.reserve(predictions.size());
    for ( std::size_t row = 0; row < predictions.size(); row++ )
    {
        indices.push_back(predictions.class_index(row));
    }
    return indices;
}

std::vector<std::string> prediction_labels(
    const c50::predictions &predictions)
{
    std::vector<std::string> labels;

    labels.reserve(predictions.size());
    for ( std::size_t row = 0; row < predictions.size(); row++ )
    {
        labels.emplace_back(
            predictions.class_name(predictions.class_index(row)));
    }
    return labels;
}

std::vector<double> prediction_confidences(
    const c50::predictions &predictions)
{
    std::vector<double> confidences;

    confidences.reserve(predictions.size());
    for ( std::size_t row = 0; row < predictions.size(); row++ )
    {
        confidences.push_back(predictions.confidence(row));
    }
    return confidences;
}

std::vector<std::vector<double>> prediction_scores(
    const c50::predictions &predictions)
{
    std::vector<std::vector<double>> scores(
        predictions.size(),
        std::vector<double>(predictions.class_count()));

    for ( std::size_t row = 0; row < predictions.size(); row++ )
    {
        for ( std::size_t class_index = 0;
              class_index < predictions.class_count(); class_index++ )
        {
            scores[row][class_index] =
                predictions.score(row, class_index);
        }
    }
    return scores;
}

class python_model
{
public:
    explicit python_model(c50::model model) : model_(std::move(model)) {}

    python_model(const python_model &) = delete;
    python_model &operator=(const python_model &) = delete;
    python_model(python_model &&) noexcept = default;
    python_model &operator=(python_model &&) noexcept = default;

    static python_model train(const std::string &names,
                              const std::string &training_data,
                              c50::model_kind kind,
                              c50::options options,
                              const std::string &costs,
                              unsigned int split_workers)
    {
        // The options are a copy. A reference would point into the Python
        // Options object, which another thread can change while the GIL is
        // released.
        c50::context context;
        context.split_workers(split_workers);
        py::gil_scoped_release release;
        return python_model(c50::model::train(
            context, kind, names, training_data, options, costs));
    }

    static python_model load(const std::string &names,
                             const std::string &serialized_data,
                             c50::model_kind kind,
                             const std::string &costs)
    {
        c50::context context;
        py::gil_scoped_release release;
        return python_model(c50::model::load(
            context, kind, names, serialized_data, costs));
    }

    c50::model_kind kind() const noexcept { return model_.kind(); }
    std::string names_data() const { return model_.names_data(); }
    std::string serialized_data() const { return model_.serialized_data(); }
    std::string costs_data() const { return model_.costs_data(); }

    c50::predictions predict_details(const std::string &cases) const
    {
        c50::context context;
        py::gil_scoped_release release;
        return model_.predict(context, cases);
    }

    std::vector<std::string> predict(const std::string &cases) const
    {
        return prediction_labels(predict_details(cases));
    }

    std::vector<std::vector<double>> predict_scores(
        const std::string &cases) const
    {
        return prediction_scores(predict_details(cases));
    }

    std::vector<std::string> classes() const
    {
        c50::predictions predictions = predict_details("");
        return prediction_class_names(predict_details(""));
    }

private:
    c50::model model_;
};

void translate_c50_exception(std::exception_ptr pointer)
{
    if ( ! pointer ) return;
    try
    {
        std::rethrow_exception(pointer);
    }
    catch ( const c50::exception &exception )
    {
        PyObject *type = nullptr;
        switch ( exception.code() )
        {
            case c50::error_code::invalid_argument:
            case c50::error_code::parse_error:
                type = PyExc_ValueError;
                break;
            case c50::error_code::io_error:
                type = PyExc_OSError;
                break;
            default:
                throw;
        }
        if ( type )
        {
            PyErr_SetString(type, exception.what());
        }
    }
}

// Define a Boolean option as a property. The setter accepts only True, False,
// and a NumPy boolean. Without no-convert mode, pybind11 reads None, numbers,
// and one-element arrays as Booleans.
void def_bool_option(py::class_<c50::options> &type, const char *name,
                     bool c50::options::*member, const char *doc)
{
    type.def_property(
        name,
        py::cpp_function(
            [member](const c50::options &options) {
                return options.*member;
            },
            py::is_method(type)),
        py::cpp_function(
            [member](c50::options &options, bool value) {
                options.*member = value;
            },
            py::is_method(type), py::arg("value").noconvert()),
        doc);
}

// pybind11 objects have no pickle support unless a class defines it. Without a
// __reduce__, protocols 0 and 1 reach copyreg._reduce_ex, which allocates the
// bare pybind11 base type, and the uncaught C++ exception aborts the process.
// Give every class that the module defines and that does not define its own
// __reduce__ one that fails with TypeError, and give every enumeration one
// that pickles the member by type and member name through the public package
// at every protocol, like a Model, so that the pickle does not name this
// module or depend on the integer values. An enumeration is an enum.IntEnum,
// whose own __reduce_ex__ takes precedence over __reduce__ when pickle and
// copy look for either, so the enumerations get both.
//
// An enum.IntEnum prints as its integer from Python 3.11 on and as its
// qualified name before. Give every enumeration the qualified name at every
// version, which is also what the earlier pybind11 enumerations printed. The
// formatted text must not depend on the version either. The format function of
// enum.IntEnum formats the integer from Python 3.11 on, so give every
// enumeration a format function that formats the string form.
void bind_pickle_support(py::module_ &module)
{
    const py::object reject_pickle = py::cpp_function(
        [](const py::object &self) -> py::tuple {
            const std::string name =
                py::cast<std::string>(py::type::of(self).attr("__name__"));
            throw py::type_error("cannot pickle '" + name + "' objects");
        },
        py::name("__reduce__"), py::is_method(py::none()),
        py::doc("Raise TypeError: this type does not support pickling."));
    const py::object reduce_enum = py::cpp_function(
        [](const py::object &self) {
            const py::module_ package = py::module_::import("c50");
            return py::make_tuple(
                package.attr("_restore_enum"),
                py::make_tuple(py::type::of(self).attr("__name__"),
                               self.attr("name")));
        },
        py::name("__reduce__"), py::is_method(py::none()),
        py::doc("Return the pickle state: the type name and the member "
                "name."));
    const py::object reduce_enum_ex = py::cpp_function(
        [reduce_enum](const py::object &self, const py::object &) {
            return reduce_enum(self);
        },
        py::name("__reduce_ex__"), py::is_method(py::none()),
        py::doc("Return the pickle state at any protocol."));
    const py::object enum_format = py::cpp_function(
        [](const py::object &self, const py::object &specification) {
            return py::str(self).attr("__format__")(specification);
        },
        py::name("__format__"), py::is_method(py::none()),
        py::doc("Format the type name and the member name."));
    const py::object enum_to_string = py::cpp_function(
        [](const py::object &self) {
            return py::str(py::type::of(self).attr("__name__"))
                + py::str(".") + py::str(self.attr("name"));
        },
        py::name("__str__"), py::is_method(py::none()),
        py::doc("Return the type name and the member name."));

    const std::string module_name = module.attr("__name__").cast<std::string>();
    for ( const auto item : py::dict(module.attr("__dict__")) )
    {
        if ( !PyType_Check(item.second.ptr()) )
        {
            continue;
        }
        const py::object type = py::reinterpret_borrow<py::object>(item.second);
        if ( type.attr("__module__").cast<std::string>() != module_name
             || PyType_IsSubtype(reinterpret_cast<PyTypeObject *>(type.ptr()),
                                 reinterpret_cast<PyTypeObject *>(
                                     PyExc_BaseException)) )
        {
            continue;
        }
        if ( py::hasattr(type, "__members__") )
        {
            type.attr("__reduce__") = reduce_enum;
            type.attr("__reduce_ex__") = reduce_enum_ex;
            type.attr("__str__") = enum_to_string;
            type.attr("__format__") = enum_format;
        }
        else if ( !py::dict(type.attr("__dict__")).contains("__reduce__") )
        {
            type.attr("__reduce__") = reject_pickle;
        }
    }
}

} // namespace

PYBIND11_MODULE(_c50, module)
{
    module.doc() = R"doc(
Python bindings for the C5.0 GPL classifier core.

Native operations use independent C++ facade contexts and release the Python
GIL while training, loading, or predicting.
)doc";
    module.attr("_MAX_SPLIT_WORKERS") = max_split_workers;
    module.attr("_MAX_TRIALS") = max_trials;
    module.attr("_SEED_COUNT") = seed_count;
    py::register_exception<c50::exception>(module, "C50Error",
                                           PyExc_RuntimeError);
    module.attr("C50Error").attr("__doc__") =
        "Base exception for native C5.0 failures not mapped to a built-in "
        "Python exception.";
    py::register_exception_translator(&translate_c50_exception);

    py::native_enum<c50::model_kind>(
        module, "ModelKind", "enum.IntEnum",
        "Serialized classifier representations supported by C5.0.")
        .value("TREE", c50::model_kind::tree,
               "A decision tree or boosted tree ensemble.")
        .value("RULES", c50::model_kind::rules,
               "A ruleset or boosted ruleset ensemble.")
        .finalize();

    py::class_<c50::options> options_type(
        module, "Options",
        "Mutable classifier-construction options. Values are validated when "
        "training begins.");
    options_type
        .def(py::init<>(), "Construct deterministic single-tree defaults.")
        .def_readwrite(
            "trials", &c50::options::trials,
            "Number of classifiers to construct, from 1 through 1000.");
    def_bool_option(
        options_type, "subset_splits", &c50::options::subset_splits,
        "Whether discrete attributes may use subset splits.");
    def_bool_option(
        options_type, "winnow", &c50::options::winnow,
        "Whether to winnow attributes before training.");
    def_bool_option(
        options_type, "global_pruning", &c50::options::global_pruning,
        "Whether to perform global tree pruning.");
    def_bool_option(
        options_type, "probabilistic_thresholds",
        &c50::options::probabilistic_thresholds,
        "Whether to use probabilistic continuous-value thresholds.");
    def_bool_option(
        options_type, "ignore_costs", &c50::options::ignore_costs,
        "Whether training ignores supplied misclassification costs.");
    options_type
        .def_readwrite(
            "minimum_cases", &c50::options::minimum_cases,
            "Minimum cases represented by two branches, from 1 through "
            "1000000.")
        .def_readwrite(
            "confidence_factor", &c50::options::confidence_factor,
            "Pruning confidence factor expressed as a fraction in [0, 1].")
        .def_readwrite(
            "sample_fraction", &c50::options::sample_fraction,
            "Training sample fraction in [0, 0.999], or zero for no "
            "sampling.")
        .def_readwrite(
            "random_seed", &c50::options::random_seed,
            "Sampling seed in the range 0 through 4095.");

    py::class_<c50::predictions>(
        module, "Predictions",
        "Owned results for one prediction batch.")
        .def("__len__", &c50::predictions::size,
             "Return the number of predicted rows.")
        .def_property_readonly(
            "class_names", &prediction_class_names,
            "Class names in score-column order.")
        .def_property_readonly(
            "class_indices", &prediction_class_indices,
            "Zero-based predicted class index for each row.")
        .def_property_readonly(
            "labels", &prediction_labels,
            "Predicted class label for each row.")
        .def_property_readonly(
            "confidences", &prediction_confidences,
            "C5.0 confidence in the predicted class for each row.")
        .def_property_readonly(
            "scores", &prediction_scores,
            "Per-class scores as rows in class_names order.");

    py::class_<python_model>(
        module, "Model",
        "Immutable, pickleable C5.0 classifier with move-only native "
        "ownership.")
        .def_static("train", &python_model::train,
                    train_doc,
                    py::arg("names"), py::arg("training_data"),
                    py::arg("kind") = c50::model_kind::tree,
                    py::arg("options") = c50::options(),
                    py::arg("costs") = "",
                    py::arg("split_workers") = 1)
        .def_static("load", &python_model::load,
                    load_doc,
                    py::arg("names"), py::arg("serialized_data"),
                    py::arg("kind") = c50::model_kind::tree,
                    py::arg("costs") = "")
        .def_property_readonly(
            "kind", &python_model::kind,
            "Serialized classifier representation.")
        .def_property_readonly(
            "names_data", &python_model::names_data,
            "Retained C5.0 names-file contents.")
        .def_property_readonly("serialized_data",
                               &python_model::serialized_data,
                               "Serialized tree or rules-file contents.")
        .def_property_readonly(
            "costs_data", &python_model::costs_data,
            "Retained costs-file contents, or an empty string.")
        .def_property_readonly(
            "class_names", &python_model::classes,
            "Class names in score-column order.")
        .def("predict_details", &python_model::predict_details,
             predict_details_doc, py::arg("cases"))
        .def("predict", &python_model::predict,
             predict_doc, py::arg("cases"))
        .def("predict_scores", &python_model::predict_scores,
             predict_scores_doc, py::arg("cases"))
        .def("__reduce__",
             [](const python_model &model) {
                 // Rebuild through a public Python function, so that a pickle
                 // names neither this module nor the pybind11 enum protocol.
                 const char *kind =
                     model.kind() == c50::model_kind::rules ? "rules" : "tree";
                 const py::module_ package = py::module_::import("c50");
                 return py::make_tuple(
                     package.attr("_restore_model"),
                     py::make_tuple(package.attr("_MODEL_PICKLE_VERSION"), kind,
                                    model.names_data(),
                                    model.serialized_data(),
                                    model.costs_data()));
             },
             "Return the pickle state: the serialized model text and a format "
             "version.");

    module.def("train", &python_model::train,
               train_doc,
               py::arg("names"), py::arg("training_data"),
               py::arg("kind") = c50::model_kind::tree,
               py::arg("options") = c50::options(),
               py::arg("costs") = "",
               py::arg("split_workers") = 1);
    module.def("load", &python_model::load,
               load_doc,
               py::arg("names"), py::arg("serialized_data"),
               py::arg("kind") = c50::model_kind::tree,
               py::arg("costs") = "");

    bind_pickle_support(module);
}
