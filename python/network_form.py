"""Values and feedback for the current Network web form.

These choices describe this form's supported options, not every Zero2Neuro
option. Keep generation and underlying network rules in their existing modules.
"""

from config_generator import parse_integer_list, validate_hidden_units, validate_shape
from config_rules import (
    ACTIVATION_CHOICES, CNN_CHOICES, CNN_LIST_MINIMUMS, CNN_OPTIONAL_LIST_DEFAULTS,
    RNN_ACTIVATIONS, RNN_CHOICES, RNN_FLAGS, RNN_FLOATS, RNN_INTEGERS, RNN_TYPES,
    UNET_CHOICES, UNET_LIST_MINIMUMS, UNET_OUTPUT_ACTIVATIONS, UNET_REFINEMENT_LISTS,
    validate_cnn_arguments, validate_rnn_arguments, validate_unet_arguments,
)
from input_preprocessing import (
    EMBEDDING_INTEGERS, PREPROCESSING_FIELDS, TOKENIZER_SELECTS,
    active_preprocessing, parse_vocabulary, validate_preprocessing,
)

CNN_PADDING_LABELS = {
    "valid": "Valid (no added border)",
    "same": "Same (add border zeros)",
}

SELECT_FIELDS = {
    "network_type": {
        "label": "Network Type",
        "default": "fully_connected",
        "choices": (
            ("fully_connected", "Fully Connected"),
            ("cnn", "CNN"),
            ("rnn", "Recurrent Neural Network (RNN)"),
            ("unet", "U-Net"),
        ),
    },
    "hidden_activation": {
        "label": "Hidden Activation",
        "default": "elu",
        "choices": ACTIVATION_CHOICES,
    },
    "output_activation": {
        "label": "Output Activation",
        "default": "elup1",
        "choices": ACTIVATION_CHOICES,
    },
    "conv_padding": {
        "label": "Convolution Padding",
        "default": "valid",
        "choices": tuple(
            (value, CNN_PADDING_LABELS[value]) for value in CNN_CHOICES["conv_padding"]
        ),
    },
    "conv_activation": {
        "label": "Convolution Activation",
        "default": "elu",
        "choices": ACTIVATION_CHOICES,
    },
    "rnn_type": {"label": "Recurrent Layer Type", "default": "", "choices": RNN_TYPES},
    "rnn_activation": {"label": "Recurrent Activation", "default": "tanh", "choices": RNN_ACTIVATIONS},
    "unet_activation": {"label": "U-Net Activation", "default": "elu", "choices": ACTIVATION_CHOICES},
    "unet_padding": {
        "label": "Encoder Padding", "default": "same",
        "choices": tuple(CNN_PADDING_LABELS.items()),
    },
    "skip_type": {
        "label": "Skip Connection", "default": "concat",
        "choices": (("concat", "Concatenate (recommended)"), ("add", "Add")),
    },
}

INTEGER_FIELDS = {
    "input_shape": "Input Shape",
    "hidden_units": "Hidden Layer Sizes",
    "output_shape": "Output Shape",
}
CHECKBOX_FIELDS = ("batch_normalization", "batch_normalization_input")

CNN_LABELS = {
    "conv_number_filters": "Filters per Layer",
    "conv_kernel_size": "Kernel Sizes per Layer",
    "conv_pool_size": "Max-Pooling Sizes per Layer",
    "conv_pool_average_size": "Average-Pooling Sizes per Layer",
    "conv_strides": "Convolution Strides per Layer",
}
UNET_LABELS = {
    "unet_number_filters": "U-Net Filters per Level",
    "unet_kernel_size": "U-Net Kernel Sizes",
    "unet_pool_size": "U-Net Pooling per Level",
}


def prepare_network_form(submitted=None):
    """Return display values, parsed generator arguments, and field errors.

    Keep raw text separate from parsed integers so correcting one field never
    discards the user's other entries. A missing hidden-layer field means zero
    layers, and a missing network type retains the existing Fully Connected
    default for older clients.
    """
    values = {name: "" for name in INTEGER_FIELDS}
    values.update({name: field["default"] for name, field in SELECT_FIELDS.items()})
    values.update({name: False for name in CHECKBOX_FIELDS})
    values.update({name: "" for name in CNN_LIST_MINIMUMS})
    values.update(conv_batch_normalization=False, spatial_dropout="")
    values.update(dict.fromkeys(UNET_LIST_MINIMUMS, ""))
    values.update(unet_refinement=False, inactive_output_activation="")
    values.update(dict.fromkeys(("rnn_filters", *RNN_INTEGERS, *RNN_FLOATS), ""))
    values.update(dict.fromkeys(("rnn_convolution", *RNN_FLAGS), False))
    values.update({name: "" for name in PREPROCESSING_FIELDS})
    values.update(tokenizer=False, embedding=False)
    parsed, errors = {}, {}
    if submitted is None:
        return values, parsed, errors

    architecture = submitted.get("network_type", values["network_type"])
    is_cnn = architecture == "cnn"
    is_rnn = architecture == "rnn"
    is_unet = architecture == "unet"
    values["inactive_output_activation"] = submitted.get("inactive_output_activation", "")
    for name, label in INTEGER_FIELDS.items():
        values[name] = submitted.get(name, "")
        if is_unet and name == "hidden_units":
            continue
        optional = name == "hidden_units"
        if not optional and not values[name].strip():
            errors[name] = f"Enter {label.lower()} using whole numbers greater than zero (for example, 34 or 128, 128, 3)."
            continue
        try:
            numbers = parse_integer_list(values[name], label, allow_empty=optional)
            valid = validate_hidden_units(numbers) if optional else validate_shape(numbers)
            if not valid:
                raise ValueError
            parsed[name] = numbers
        except ValueError:
            errors[name] = f"{label}: use whole numbers greater than zero, separated by commas (for example, 64, 32)."
            if optional:
                errors[name] += " Leave blank for zero hidden layers."

    values["rnn_convolution"] = "rnn_convolution" in submitted
    values["unet_refinement"] = "unet_refinement" in submitted
    refinement_active = is_unet and values["unet_refinement"]
    convolution_active = is_cnn or (is_rnn and values["rnn_convolution"]) or refinement_active
    for name, field in SELECT_FIELDS.items():
        if name in CNN_CHOICES:
            # The pinned RNN builder also applies conv_padding to its final pooling.
            values[name] = submitted.get(name, field["default"])
            if is_cnn and values[name] not in CNN_CHOICES[name]:
                errors[name] = f"Choose a supported {field['label'].lower()} from the list."
            elif convolution_active or ((is_rnn or is_unet) and name == "conv_padding"):
                parsed[name] = values[name]
            continue
        if ((name in RNN_CHOICES and not is_rnn) or (name in UNET_CHOICES and not is_unet)
                or (is_unet and name == "hidden_activation")):
            values[name] = submitted.get(name, field["default"])
            continue
        default = field["default"] if name == "network_type" else ""
        if name in RNN_CHOICES or name in UNET_CHOICES:
            default = field["default"]
        if is_unet and name == "output_activation":
            default = "linear"
        values[name] = submitted.get(name, default)
        choices = UNET_OUTPUT_ACTIVATIONS if is_unet and name == "output_activation" else dict(field["choices"])
        if values[name] not in choices:
            errors[name] = f"Choose a supported {field['label'].lower()} from the list."
        else:
            parsed[name] = values[name]

    for name in CHECKBOX_FIELDS:
        values[name] = name in submitted
        parsed[name] = values[name]

    for name in PREPROCESSING_FIELDS:
        values[name] = name in submitted if name in ("tokenizer", "embedding") else submitted.get(name, "")
    preprocessing = {} if is_unet else active_preprocessing(values)
    for name in (*EMBEDDING_INTEGERS, "tokenizer_output_sequence_length"):
        if name in preprocessing:
            try:
                preprocessing[name] = int(values[name])
            except ValueError:
                preprocessing[name] = None
    if preprocessing.get("tokenizer"):
        preprocessing["tokenizer_vocabulary"] = parse_vocabulary(values["tokenizer_vocabulary"])
        for name in TOKENIZER_SELECTS:
            preprocessing[name] = values[name] or None
    parsed.update(preprocessing)

    for name, convert in (
        *((name, int) for name in RNN_INTEGERS),
        *((name, float) for name in RNN_FLOATS),
    ):
        values[name] = submitted.get(name, "")
        if is_rnn and values[name].strip():
            try:
                parsed[name] = convert(values[name])
            except ValueError:
                errors[name] = "Enter a whole number." if convert is int else "Enter a valid number."
    for name in RNN_FLAGS:
        values[name] = name in submitted
        if is_rnn:
            parsed[name] = values[name]
    values["rnn_filters"] = submitted.get("rnn_filters", "")
    if is_rnn and values["rnn_filters"].strip():
        try:
            parsed["rnn_filters"] = parse_integer_list(values["rnn_filters"], "Recurrent units")
        except ValueError as exc:
            errors["rnn_filters"] = str(exc)

    for name in UNET_LIST_MINIMUMS:
        values[name] = submitted.get(name, "")
        if is_unet:
            try:
                parsed[name] = parse_integer_list(values[name], UNET_LABELS[name])
            except ValueError as exc:
                errors[name] = str(exc)

    for name in CNN_LIST_MINIMUMS:
        values[name] = submitted.get(name, "")
        if is_unet and name not in UNET_REFINEMENT_LISTS:
            continue
        required = (is_cnn and name not in CNN_OPTIONAL_LIST_DEFAULTS) or refinement_active
        if convolution_active and (required or values[name].strip()):
            try:
                parsed[name] = parse_integer_list(values[name], CNN_LABELS[name])
            except ValueError as exc:
                errors[name] = str(exc)
    values["conv_batch_normalization"] = "conv_batch_normalization" in submitted
    values["spatial_dropout"] = submitted.get("spatial_dropout", "")
    if is_cnn or is_rnn or is_unet:
        parsed["conv_batch_normalization"] = values["conv_batch_normalization"]
        if values["spatial_dropout"].strip():
            try:
                parsed["spatial_dropout"] = float(values["spatial_dropout"])
            except ValueError:
                errors["spatial_dropout"] = "Enter a number from 0 up to, but less than, 1."
    if is_cnn:
        input_errors = validate_cnn_arguments(parsed.get("input_shape"), parsed)
    elif is_rnn:
        input_errors = validate_rnn_arguments(parsed.get("input_shape"), parsed.get("output_shape"), parsed)
    elif is_unet:
        input_errors = validate_unet_arguments(parsed.get("input_shape"), parsed.get("output_shape"), parsed)
    else:
        input_errors = validate_preprocessing(values["network_type"], parsed.get("input_shape"), parsed)
        if (architecture == "fully_connected" and "input_shape" in parsed
                and len(parsed["input_shape"]) != 1):
            input_errors.setdefault("input_shape", "Fully Connected input shape must contain exactly one positive integer.")
    for name, message in input_errors.items():
        errors.setdefault(name, message)

    return values, parsed, errors
