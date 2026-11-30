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
from itertools import zip_longest
from math import prod
from input_preprocessing import PREPROCESSING_FIELDS, validate_preprocessing

# Zero2Neuro dropout rates are optional. TensorFlow training requires 0 <= rate < 1.
_DROPOUT_FIELDS = ("dropout", "dropout_input", "spatial_dropout", "rnn_dropout")
DROPOUT_RULES = {
    "minimum": dict.fromkeys(_DROPOUT_FIELDS, 0.0),
    "exclusive_maximum": dict.fromkeys(_DROPOUT_FIELDS, 1.0),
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
RNN_TYPES = (("simple", "Simple RNN"), ("gru", "GRU"), ("lstm", "LSTM"))
RNN_ACTIVATIONS = tuple(choice for choice in ACTIVATION_CHOICES if choice[0] != "elup1")
RNN_CHOICES = {
    "rnn_type": tuple(value for value, _ in RNN_TYPES),
    "rnn_activation": tuple(value for value, _ in RNN_ACTIVATIONS),
}
RNN_INTEGERS = {"rnn_filters_last": 0, "rnn_pool_average_last": 1}
RNN_REGULARIZERS = ("rnn_L1_regularization", "rnn_L2_regularization")
RNN_FLOATS = ("rnn_dropout", *RNN_REGULARIZERS)
RNN_FLAGS = ("rnn_unroll", "rnn_reverse_time")
CNN_FIELDS = {*CNN_LIST_MINIMUMS, *CNN_CHOICES, "conv_batch_normalization", "spatial_dropout"}
UNET_LIST_MINIMUMS = {"unet_number_filters": 1, "unet_kernel_size": 1, "unet_pool_size": 0}
UNET_CHOICES = {
    "unet_activation": ACTIVATION_VALUES,
    "unet_padding": CNN_CHOICES["conv_padding"],
    "skip_type": ("concat", "add"),
}
UNET_REFINEMENT_LISTS = ("conv_number_filters", "conv_kernel_size", "conv_pool_size")
UNET_OUTPUT_ACTIVATIONS = tuple(value for value in ACTIVATION_VALUES if value != "elup1")


def expand_max_pooling(values, layer_count):
    """Expand the single-zero shorthand before passing the list upstream."""
    return [0] * layer_count if values == [0] else values


def validate_convolution_fields(arguments, *, recurrent=False):
    errors = {}
    for name, minimum in CNN_LIST_MINIMUMS.items():
        values = arguments.get(name)
        if values is None and (recurrent or name in CNN_OPTIONAL_LIST_DEFAULTS):
            continue
        if (not isinstance(values, list) or not values
                or any(type(v) is not int or v < minimum for v in values)):
            errors[name] = f"{name} must be a non-empty list of integers at least {minimum}."
    for name, choices in CNN_CHOICES.items():
        if recurrent and not uses_convolution_option(name, arguments):
            continue
        if arguments.get(name) not in choices:
            errors[name] = f"{name} must be one of: {', '.join(choices)}."
    errors.update(validate_spatial_regularization(arguments))
    return errors


def validate_spatial_regularization(arguments):
    errors = {}
    if type(arguments.get("conv_batch_normalization", False)) is not bool:
        errors["conv_batch_normalization"] = "conv_batch_normalization must be a boolean flag."
    for message in validate_config_values({"spatial_dropout": arguments.get("spatial_dropout")}, DROPOUT_RULES):
        errors["spatial_dropout"] = message
    return errors


def uses_convolution_option(name, arguments):
    """Whether an RNN uses the convolution activation or shared padding."""
    if name == "conv_activation":
        return arguments.get("conv_number_filters") is not None
    return any(arguments.get(field) is not None for field in (
        "conv_number_filters", "conv_pool_average_size", "conv_pool_size", "rnn_pool_average_last",
    ))


def spatial_after_window(spatial, window, step, same):
    return [(d - (1 if same else window)) // step + 1 for d in spatial]


def validate_spatial_stack(spatial, modules, padding):
    """Return effective dimensions and the first collapsing field, if any."""
    same = padding == "same"
    for layer, (kernel, average, pool, stride) in enumerate(modules, start=1):
        # Recurrent layers, spatial dropout and normalization preserve these dimensions.
        for field, operation, size_label, window, step in (
            ("conv_pool_average_size", "Average pooling", "pooling size", average, average),
            ("conv_kernel_size", "Convolution", "kernel size", kernel, stride),
            ("conv_pool_size", "Max pooling", "pooling size", pool, pool),
        ):
            if window is None or (field != "conv_kernel_size" and window <= 1):
                continue
            spatial = spatial_after_window(spatial, window, step, same)
            if any(d <= 0 for d in spatial):
                return spatial, {field: (
                    f"{operation} at layer {layer} leaves no spatial cells. "
                    f"Use a smaller {size_label} or same padding, or reduce earlier downsampling."
                )}
    return spatial, {}


def validate_cnn_arguments(input_shape, arguments):
    """Return field errors for the supported channels-last CNN subset.

    Equal nonempty lists are interface policy: upstream zip silently truncates.
    Omitted strides are 1 and omitted average pooling is skipped upstream.
    """
    errors = validate_preprocessing("cnn", input_shape, arguments)
    spatial = None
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
    _, errors = validate_cnn_stack(spatial, arguments, errors)
    return errors


def validate_cnn_stack(spatial, arguments, errors=None):
    """Validate matched CNN lists and return the resulting spatial dimensions."""
    errors = (errors or {}) | validate_convolution_fields(arguments)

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
        return spatial, errors

    optional_lists = {
        name: arguments.get(name) or [default] * layer_count
        for name, default in CNN_OPTIONAL_LIST_DEFAULTS.items()
    }
    max_pools = expand_max_pooling(arguments["conv_pool_size"], layer_count)
    modules = zip(arguments["conv_kernel_size"], optional_lists["conv_pool_average_size"],
                  max_pools, optional_lists["conv_strides"], strict=True)
    return validate_spatial_stack(spatial, modules, arguments["conv_padding"])


def expand_kernel_size(kernels, filters):
    """Expand a uniform U-Net kernel size to the list the upstream parser needs."""
    if type(kernels) is int:
        kernels = [kernels]
    if isinstance(kernels, list) and len(kernels) == 1 and isinstance(filters, list) and filters:
        return kernels * len(filters)
    return kernels


def unet_refinement_arguments(arguments):
    """Return the options the U-Net builder passes to its optional CNN stack."""
    refinement = {name: arguments.get(name) for name in (*UNET_REFINEMENT_LISTS, *CNN_CHOICES)}
    refinement["conv_kernel_size"] = expand_kernel_size(refinement["conv_kernel_size"], refinement["conv_number_filters"])
    return refinement


def validate_unet_arguments(input_shape, output_shape, arguments):
    """Follow the pinned encoder, skips, decoder, and optional refinement."""
    errors = validate_spatial_regularization(arguments)
    if (not isinstance(input_shape, list) or len(input_shape) not in (2, 3, 4)
            or any(type(dimension) is not int or dimension < 1 for dimension in input_shape)):
        errors["input_shape"] = "Enter 1, 2, or 3 positive spatial dimensions followed by the input channels."

    filters = arguments.get("unet_number_filters")
    kernels = expand_kernel_size(arguments.get("unet_kernel_size"), filters)
    pools = arguments.get("unet_pool_size")
    level_lists = {"unet_number_filters": filters, "unet_kernel_size": kernels, "unet_pool_size": pools}
    for name, minimum in UNET_LIST_MINIMUMS.items():
        values = level_lists[name]
        if not isinstance(values, list) or not values or any(type(value) is not int or value < minimum for value in values):
            errors[name] = f"{name} must contain whole numbers of at least {minimum}."
        elif name != "unet_number_filters" and isinstance(filters, list) and len(values) != len(filters):
            errors[name] = f"Enter {len(filters)} values for {name} to match the number of U-Net filter levels."

    for name, choices in {**UNET_CHOICES, "conv_padding": CNN_CHOICES["conv_padding"]}.items():
        if arguments.get(name) not in choices:
            errors[name] = f"{name} must be one of: {', '.join(choices)}."
    activation = arguments.get("output_activation")
    if activation is not None and activation not in UNET_OUTPUT_ACTIVATIONS:
        errors["output_activation"] = "Choose a supported U-Net output activation. ELU+1 is available inside the U-Net."
    if errors:
        return errors

    spatial = input_shape[:-1]
    encoder_same = arguments["unet_padding"] == "same"
    decoder_same = arguments["conv_padding"] == "same"
    downsampling = prod(pool for pool in pools if pool > 1)
    if any(dimension % downsampling for dimension in spatial):
        return {"input_shape": f"Each spatial dimension must be divisible by the total downsampling factor ({downsampling})."}

    levels = list(zip(filters, kernels, pools, strict=True))
    skips = {}
    for level, (channels, kernel, pool) in enumerate(levels, start=1):
        spatial = spatial_after_window(spatial, kernel, 1, encoder_same)
        if min(spatial) < 1:
            return {"unet_kernel_size": f"Encoder level {level} leaves no spatial cells. Use a smaller kernel or same padding."}
        if pool > 1:
            skips[level] = [*spatial, channels]
            spatial = spatial_after_window(spatial, pool, pool, encoder_same)
            if min(spatial) < 1:
                return {"unet_pool_size": f"Pooling leaves no spatial cells at encoder level {level}."}

    for level, (filters_at_level, kernel, pool) in reversed(list(enumerate(levels, start=1))):
        if level in skips:
            spatial = [dimension * pool for dimension in spatial]
            skip = skips[level]
            if arguments["skip_type"] == "add":
                decoder = [*spatial, channels]
                if any(a != b and a != 1 and b != 1 for a, b in zip(decoder, skip, strict=True)):
                    return {"skip_type": f"Add cannot combine shapes {decoder} and {skip} at level {level}. Use matching dimensions or try concat with matching spatial sizes."}
                spatial = [max(a, b) for a, b in zip(spatial, skip[:-1], strict=True)]
            elif spatial != skip[:-1]:
                return {"unet_pool_size": f"Skip at level {level} needs matching spatial sizes. The decoder has {spatial} and the encoder has {skip[:-1]}. Check pooling and both padding settings."}
        spatial = spatial_after_window(spatial, kernel, 1, decoder_same)
        if min(spatial) < 1:
            return {"unet_kernel_size": f"Decoder level {level} leaves no spatial cells. Use a smaller kernel or same decoder padding."}
        channels = filters_at_level

    if any(arguments.get(name) is not None for name in UNET_REFINEMENT_LISTS):
        spatial, errors = validate_cnn_stack(spatial, unet_refinement_arguments(arguments))
        if errors:
            return errors
    if isinstance(output_shape, list) and len(output_shape) > 1 and output_shape[:-1] != spatial:
        errors["output_shape"] = f"This U-Net produces spatial dimensions {spatial}. Enter those dimensions followed by the channel count, or enter the channel count alone."
    return errors


def validate_rnn_arguments(input_shape, output_shape, arguments):
    """Validate the one-dimensional sequence and the shared module positions."""
    errors = validate_preprocessing("rnn", input_shape, arguments)
    if arguments.get("tokenizer"):
        steps = arguments.get("tokenizer_output_sequence_length")
    elif "input_shape" not in errors:
        rank = 1 if arguments.get("embedding") else 2
        if (not isinstance(input_shape, list) or len(input_shape) != rank
                or any(type(d) is not int or d <= 0 for d in input_shape)):
            errors["input_shape"] = "For numeric RNN input, enter two positive integers: time steps and features per step."
        else:
            steps = input_shape[0]

    for name, choices in RNN_CHOICES.items():
        if arguments.get(name) not in choices:
            errors[name] = ("Choose Simple RNN, GRU, or LSTM." if name == "rnn_type"
                            else "Choose a supported recurrent activation. ELU+1 is available in the dense and convolution layers.")
    filters = arguments.get("rnn_filters")
    if filters is not None and (not isinstance(filters, list) or any(type(n) is not int or n < 1 for n in filters)):
        errors["rnn_filters"] = "Enter one positive unit count per sequence layer, separated by commas."
    for name, minimum in RNN_INTEGERS.items():
        value = arguments.get(name)
        if value is not None and (type(value) is not int or value < minimum):
            errors[name] = f"Enter a whole number of at least {minimum} for {name}."
    if not filters and not arguments.get("rnn_filters_last"):
        errors.setdefault("rnn_filters", "Enter at least one sequence layer or a positive number of final recurrent units.")
    for name in RNN_FLAGS:
        if type(arguments.get(name, False)) is not bool:
            errors[name] = f"{name} must be a boolean flag."
    for rules in (DROPOUT_RULES, REGULARIZATION_RULES):
        for message in validate_config_values({name: arguments.get(name) for name in RNN_FLOATS}, rules):
            errors[message.split(" ", 1)[0]] = message
    if all(arguments.get(name) is not None for name in RNN_REGULARIZERS):
        for name in RNN_REGULARIZERS:
            errors.setdefault(name, "The pinned builder requires choosing either recurrent L1 or recurrent L2. Leave the other blank.")

    errors.update(validate_convolution_fields(arguments, recurrent=True))
    conv_filters = arguments.get("conv_number_filters")
    if "conv_number_filters" not in errors:
        count = len(conv_filters or [])
        for name in ("conv_kernel_size", "conv_strides"):
            values = arguments.get(name)
            if name not in errors and (values is not None or name == "conv_kernel_size"):
                if len(values or []) != count:
                    errors[name] = f"Enter {count} values for {name} to match the convolution filter count." if count else (
                        "Enter convolution filters before specifying kernel sizes or strides."
                    )
    if errors:
        return errors
    kernels = arguments.get("conv_kernel_size") or []
    strides = arguments.get("conv_strides") or [1] * len(kernels)
    average = arguments.get("conv_pool_average_size") or []
    maximum = arguments.get("conv_pool_size") or []
    if arguments.get("conv_batch_normalization") and not (filters or kernels or average or maximum):
        errors["conv_batch_normalization"] = "Module batch normalization requires a sequence layer or a convolution or pooling module."
    padding = arguments.get("conv_padding", "valid")
    spatial, spatial_errors = validate_spatial_stack([steps], zip_longest(kernels, average, maximum, strides), padding)
    if spatial_errors:
        return errors | spatial_errors
    last_pool = arguments.get("rnn_pool_average_last")
    if last_pool is not None:
        spatial = spatial_after_window(spatial, last_pool, last_pool, padding == "same")
        if spatial[0] <= 0:
            errors["rnn_pool_average_last"] = "Final average pooling leaves no time steps. Use a smaller size or same padding."
            return errors
    if not arguments.get("rnn_filters_last") and len(output_shape or []) > 1 and spatial[0] != 1:
        errors["output_shape"] = (
            f"This model keeps {spatial[0]} time steps. Enter only the output features per step, "
            "or add a final recurrent layer to produce one output per sequence."
        )
    return errors

# Zero2Neuro's optional float coefficients default to None; Keras requires
# finite, non-negative values and does not impose an upper bound.
REGULARIZATION_RULES = {
    "minimum": dict.fromkeys(("L1_regularization", "L2_regularization", *RNN_REGULARIZERS), 0.0),
}
JOINT_REGULARIZATION_ERROR = (
    "L1 and L2 regularization cannot be supplied together with the installed "
    "Zero2Neuro/Keras version. Leave one field blank; zero still counts as supplied."
)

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
    "rnn": {
        "required": _COMMON_REQUIRED | {"rnn_type"},
        "optional": (_COMMON_OPTIONAL - {"dropout_input", "batch_normalization_input"}) | CNN_FIELDS | {
            "rnn_filters", "rnn_activation", *RNN_INTEGERS, *RNN_FLOATS, *RNN_FLAGS,
        },
    },
    "unet": {
        "required": _COMMON_REQUIRED | set(UNET_LIST_MINIMUMS),
        "optional": {
            *UNET_CHOICES, *UNET_REFINEMENT_LISTS, *CNN_CHOICES,
            "output_activation", "L1_regularization", "L2_regularization",
            "conv_batch_normalization", "spatial_dropout",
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
