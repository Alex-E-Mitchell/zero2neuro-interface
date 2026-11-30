"""Manually maintained architecture relationships, separate from parser metadata.

Inspected E:/zero2neuro/src/{parser,network_builder}.py at commit
55638d7eab68e8dc1a173af15f567ba607a383d2, and the local
keras3_tools/src/cnn_tools.py (create_cnn_network/create_cnn_stack).

Names here are config option names without '--', not always argparse destinations:
input_shape/output_shape alias input_shape0/output_shape0 in the inspected parser.
This is a deliberately small registry for newly built networks, not a complete
catalog of training, tokenizer, plugin, or model-loading options.

Required shapes are interface policy: require explicit sizes rather than silently
use parser defaults [10]. Activations have defaults and hidden layers may be empty.
CNN rules follow upstream release v0.11.4 and keras3_tools v0.2.1.
See docs/CNN_CONFIGURATION.md for source revisions, interface policies, and gaps.
"""
from sys import float_info
from input_preprocessing import PREPROCESSING_FIELDS, validate_preprocessing

# Zero2Neuro dropout rates are optional. TensorFlow training requires 0 <= rate < 1.
DROPOUT_RULES = {
    "minimum": dict.fromkeys(("dropout", "dropout_input", "spatial_dropout"), 0.0),
    "exclusive_maximum": dict.fromkeys(("dropout", "dropout_input", "spatial_dropout"), 1.0),
}

# String identifiers from the pinned Keras 3.10 activation registry, plus
# keras3_tools' elup1 translation. Threshold requires extra arguments.
# GLU halves the last dimension, breaking shape assumptions in the builders.
ACTIVATION_CHOICES = (
    ("celu", "CELU"),
    ("elu", "ELU"),
    ("elup1", "ELU+1"),
    ("exponential", "Exponential"),
    ("gelu", "GELU"),
    ("hard_shrink", "Hard Shrink"),
    ("hard_sigmoid", "Hard Sigmoid"),
    ("hard_silu", "Hard SiLU"),
    ("hard_swish", "Hard Swish"),
    ("hard_tanh", "Hard Tanh"),
    ("leaky_relu", "Leaky ReLU"),
    ("linear", "Linear"),
    ("log_sigmoid", "Log Sigmoid"),
    ("log_softmax", "Log Softmax"),
    ("mish", "Mish"),
    ("relu", "ReLU"),
    ("relu6", "ReLU6"),
    ("selu", "SELU"),
    ("sigmoid", "Sigmoid"),
    ("silu", "SiLU"),
    ("soft_shrink", "Soft Shrink"),
    ("softmax", "Softmax"),
    ("softplus", "Softplus"),
    ("softsign", "Softsign"),
    ("sparse_plus", "Sparse Plus"),
    ("sparse_sigmoid", "Sparse Sigmoid"),
    ("sparsemax", "Sparsemax"),
    ("squareplus", "Squareplus"),
    ("swish", "Swish"),
    ("tanh", "Tanh"),
    ("tanh_shrink", "Tanh Shrink"),
)
ACTIVATION_VALUES = tuple(value for value, _ in ACTIVATION_CHOICES)
_DENSE_ACTIVATION_FIELDS = ("hidden_activation", "output_activation")
ACTIVATION_RULES = {
    "required": _DENSE_ACTIVATION_FIELDS,
    "choices": dict.fromkeys(_DENSE_ACTIVATION_FIELDS, ACTIVATION_VALUES),
}

CNN_LIST_MINIMUMS = {
    "conv_number_filters": 1, "conv_kernel_size": 1, "conv_pool_size": 0,
    "conv_pool_average_size": 0, "conv_strides": 1,
}
CNN_OPTIONAL_LIST_DEFAULTS = {"conv_pool_average_size": 0, "conv_strides": 1}
CNN_CHOICES = {
    "conv_padding": ("valid", "same"),
    "conv_activation": ACTIVATION_VALUES,
}


def expand_max_pooling(values, layer_count):
    """Expand the single-zero shorthand before passing the list upstream."""
    return [0] * layer_count if values == [0] else values


def validate_cnn_arguments(input_shape, arguments):
    """Return field errors for the supported channels-last CNN subset.

    Equal nonempty lists are interface policy: upstream zip silently truncates.
    Omitted strides are 1 and omitted average pooling is skipped upstream.
    """
    errors = validate_preprocessing("cnn", input_shape, arguments)
    if arguments.get("tokenizer"):
        spatial = [arguments.get("tokenizer_output_sequence_length")]
    elif (not isinstance(input_shape, list) or len(input_shape) not in (2, 3, 4)
            or any(type(d) is not int or d <= 0 for d in input_shape)):
        errors["input_shape"] = (
            "CNN input shape must contain 2, 3, or 4 positive integers: "
            "spatial dimensions followed by channels, without batch size."
        )
    else:
        spatial = input_shape[:-1]
    for name, minimum in CNN_LIST_MINIMUMS.items():
        values = arguments.get(name)
        if values is None and name in CNN_OPTIONAL_LIST_DEFAULTS:
            continue
        if (not isinstance(values, list) or not values
                or any(type(v) is not int or v < minimum for v in values)):
            errors[name] = f"{name} must be a non-empty list of integers at least {minimum}."
    for name, choices in CNN_CHOICES.items():
        if arguments.get(name) not in choices:
            errors[name] = f"{name} must be one of: {', '.join(choices)}."
    if type(arguments.get("conv_batch_normalization", False)) is not bool:
        errors["conv_batch_normalization"] = "conv_batch_normalization must be a boolean flag."
    for message in validate_config_values({"spatial_dropout": arguments.get("spatial_dropout")}, DROPOUT_RULES):
        errors["spatial_dropout"] = message

    if "conv_number_filters" not in errors:
        layer_count = len(arguments["conv_number_filters"])
        for name in CNN_LIST_MINIMUMS:
            values = arguments.get(name)
            if name in errors or values is None:
                continue
            if name == "conv_pool_size":
                values = expand_max_pooling(values, layer_count)
            if len(values) != layer_count:
                errors[name] = (
                    f"{name} and filters must describe the same number of layers. "
                    f"Enter {layer_count} values to match the filter list."
                )
    if errors:
        return errors

    optional_lists = {
        name: arguments.get(name) or [default] * layer_count
        for name, default in CNN_OPTIONAL_LIST_DEFAULTS.items()
    }
    max_pools = expand_max_pooling(arguments["conv_pool_size"], layer_count)
    same = arguments["conv_padding"] == "same"
    for layer, (kernel, average, pool, stride) in enumerate(zip(
            arguments["conv_kernel_size"], optional_lists["conv_pool_average_size"],
            max_pools, optional_lists["conv_strides"], strict=True), start=1):
        # Spatial dropout and batch normalization leave the dimensions unchanged.
        for field, operation, size_label, window, step in (
            ("conv_pool_average_size", "Average pooling", "pooling size", max(1, average), max(1, average)),
            ("conv_kernel_size", "Convolution", "kernel size", kernel, stride),
            ("conv_pool_size", "Max pooling", "pooling size", max(1, pool), max(1, pool)),
        ):
            spatial = [(d - (1 if same else window)) // step + 1 for d in spatial]
            if any(d <= 0 for d in spatial):
                return {field: (
                    f"{operation} at layer {layer} leaves no spatial cells. "
                    f"Use a smaller {size_label} or same padding, or reduce earlier downsampling."
                )}
    return errors

# Zero2Neuro's optional float coefficients default to None; Keras requires
# finite, non-negative values and does not impose an upper bound.
REGULARIZATION_RULES = {
    "minimum": {"L1_regularization": 0.0, "L2_regularization": 0.0},
}

_COMMON_REQUIRED = {"network_type", "input_shape", "output_shape"}
_COMMON_OPTIONAL = {
    "number_hidden_units", "hidden_activation", "output_activation",
    "batch_normalization", "batch_normalization_input", "dropout", "dropout_input",
    "L1_regularization", "L2_regularization",
    *PREPROCESSING_FIELDS,
}

NETWORK_ARCHITECTURES = {
    "fully_connected": {
        "required": _COMMON_REQUIRED.copy(),
        "optional": _COMMON_OPTIONAL.copy(),
    },
    "cnn": {
        "required": _COMMON_REQUIRED | {
            "conv_kernel_size", "conv_number_filters", "conv_pool_size",
        },
        "optional": _COMMON_OPTIONAL | {
            "conv_pool_average_size", "conv_padding", "conv_activation",
            "conv_batch_normalization", "conv_strides", "spatial_dropout",
        },
    },
}


def validate_required_arguments(network_type, arguments):
    """Check presence through registry data; value semantics are checked elsewhere.

    Empty lists count as supplied so this helper does not impose a layer count.
    """
    if network_type not in NETWORK_ARCHITECTURES:
        raise ValueError(f"Unknown network architecture: {network_type}.")
    missing = [
        name for name in sorted(NETWORK_ARCHITECTURES[network_type]["required"])
        if name not in arguments or arguments[name] is None
    ]
    if missing:
        raise ValueError("Missing required arguments: " + ", ".join(missing) + ".")

# Documented string options from the Zero2Neuro parser.
# These are suggested UI choices, not necessarily exhaustive.
STRING_CHOICES = {
    "data_format": (
        "tabular",
        "tabular-indirect",
        "netcdf",
        "pickle",
        "tf-dataset",
    ),
    "data_representation": (
        "numpy",
        "tf-dataset",
    ),
    "data_fold_split": (
        "identity",
        "group-by-file",
        "group-by-example",
        "random",
        "random-stratify",
    ),
}


def get_string_choices(argument_name):
    """Return documented choices for an argument, if available."""
    return STRING_CHOICES.get(argument_name, ())


def validate_config_values(arguments, rules):
    """Validate values using reusable configuration rules."""
    errors = []

    for name in rules.get("required", ()):
        value = arguments.get(name)

        if value is None or (
            isinstance(value, str) and not value.strip()
        ):
            errors.append(f"{name} is required.")

    for bound in ("minimum", "maximum", "exclusive_maximum"):
        for name, limit in rules.get(bound, {}).items():
            value = arguments.get(name)

            if value is None:
                continue

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                message = f"{name} must be a number."
            elif not -float_info.max <= value <= float_info.max:
                message = f"{name} must be a finite number."
            elif bound == "minimum" and value < limit:
                message = f"{name} must be at least {limit}."
            elif bound == "maximum" and value > limit:
                message = f"{name} must be at most {limit}."
            elif bound == "exclusive_maximum" and value >= limit:
                message = f"{name} must be less than {limit}."
            else:
                continue

            if message not in errors:
                errors.append(message)

    for name, allowed_values in rules.get("choices", {}).items():
        value = arguments.get(name)

        if value is None:
            continue

        if value not in allowed_values:
            errors.append(
                f"{name} must be one of: {', '.join(allowed_values)}."
            )

    return errors
