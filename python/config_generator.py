from config_rules import (
    ACTIVATION_RULES, CNN_LIST_MINIMUMS, DROPOUT_RULES, JOINT_REGULARIZATION_ERROR, REGULARIZATION_RULES,
    RNN_FLAGS, RNN_FLOATS, RNN_INTEGERS, UNET_CHOICES, UNET_LIST_MINIMUMS, UNET_REFINEMENT_LISTS,
    expand_kernel_size, expand_max_pooling, unet_refinement_arguments, uses_convolution_option,
    validate_config_values, validate_required_arguments, validate_cnn_arguments, validate_rnn_arguments,
    validate_unet_arguments,
)
from input_preprocessing import active_preprocessing, validate_preprocessing


def validate_hidden_units(units):
    """Return True for a list of positive integers, including zero layers ([])."""
    if not isinstance(units, list):
        return False

    return all(isinstance(unit, int) and not isinstance(unit, bool) and unit > 0 for unit in units)


def validate_shape(shape):
    """Shapes need at least one dimension; every dimension must be a positive int."""
    return validate_hidden_units(shape) and bool(shape)


def parse_integer_list(text, field_name, allow_empty=False):
    """Convert a comma-separated form field without silently dropping empty items."""
    if allow_empty and not text.strip():
        return []
    try:
        return [int(value.strip()) for value in text.split(",")]
    except ValueError:
        raise ValueError(f"{field_name} must contain comma-separated integers.") from None


def append_integer_lists(lines, arguments, names):
    for name in names:
        if arguments[name] is not None:
            lines.append(f"--{name}")
            lines.extend(str(value) for value in arguments[name])


def generate_network_config(
    network_type,
    input_shape,
    hidden_units=None,
    hidden_activation=None,
    output_shape=None,
    output_activation=None,
    batch_normalization=False,
    batch_normalization_input=False,
    dropout=None,
    dropout_input=None,
    L1_regularization=None,
    L2_regularization=None,
    conv_number_filters=None,
    conv_kernel_size=None,
    conv_pool_size=None,
    conv_padding="valid",
    conv_activation="elu",
    *,
    conv_pool_average_size=None,
    conv_batch_normalization=False,
    conv_strides=None,
    spatial_dropout=None,
    tokenizer=False,
    embedding=False,
    tokenizer_max_tokens=None,
    embedding_dimensions=None,
    tokenizer_standardize=None,
    tokenizer_split=None,
    tokenizer_output_sequence_length=None,
    tokenizer_vocabulary=None,
    tokenizer_encoding=None,
    rnn_type=None,
    rnn_filters=None,
    rnn_filters_last=None,
    rnn_activation="tanh",
    rnn_dropout=None,
    rnn_L1_regularization=None,
    rnn_L2_regularization=None,
    rnn_unroll=False,
    rnn_pool_average_last=None,
    rnn_reverse_time=False,
    unet_activation="elu",
    unet_kernel_size=None,
    unet_padding="same",
    unet_number_filters=None,
    unet_pool_size=None,
    skip_type="concat",
):
    """Generate a small Zero2Neuro-style network configuration string."""

    is_unet = network_type == "unet"
    preprocessing = {} if is_unet else active_preprocessing({
        "tokenizer": tokenizer, "embedding": embedding,
        "tokenizer_max_tokens": tokenizer_max_tokens, "embedding_dimensions": embedding_dimensions,
        "tokenizer_standardize": tokenizer_standardize, "tokenizer_split": tokenizer_split,
        "tokenizer_output_sequence_length": tokenizer_output_sequence_length,
        "tokenizer_vocabulary": tokenizer_vocabulary, "tokenizer_encoding": tokenizer_encoding,
    })
    cnn_arguments = {
        "conv_number_filters": conv_number_filters,
        "conv_kernel_size": conv_kernel_size,
        "conv_pool_size": conv_pool_size,
        "conv_pool_average_size": conv_pool_average_size,
        "conv_strides": conv_strides,
        "conv_padding": conv_padding,
        "conv_activation": conv_activation,
        "conv_batch_normalization": conv_batch_normalization,
        "spatial_dropout": spatial_dropout,
    }
    rnn_arguments = {
        "rnn_type": rnn_type, "rnn_filters": rnn_filters, "rnn_filters_last": rnn_filters_last,
        "rnn_activation": rnn_activation, "rnn_dropout": rnn_dropout,
        "rnn_L1_regularization": rnn_L1_regularization, "rnn_L2_regularization": rnn_L2_regularization,
        "rnn_unroll": rnn_unroll, "rnn_pool_average_last": rnn_pool_average_last,
        "rnn_reverse_time": rnn_reverse_time,
    }
    unet_arguments = {
        "unet_activation": unet_activation, "unet_padding": unet_padding, "skip_type": skip_type,
        "unet_number_filters": unet_number_filters, "unet_pool_size": unet_pool_size,
        "unet_kernel_size": expand_kernel_size(unet_kernel_size, unet_number_filters) if is_unet else None,
    }
    validate_required_arguments(network_type, {
        "network_type": network_type,
        "input_shape": input_shape,
        "number_hidden_units": hidden_units,
        "hidden_activation": hidden_activation,
        "output_shape": output_shape,
        "output_activation": output_activation,
        **cnn_arguments,
        **rnn_arguments,
        **unet_arguments,
    })

    if not validate_shape(input_shape):
        raise ValueError("Input shape must be a non-empty list of positive integers.")
    if not validate_shape(output_shape):
        raise ValueError("Output shape must be a non-empty list of positive integers.")

    if network_type == "fully_connected" and len(input_shape) != 1:
        raise ValueError(
            "Fully Connected input shape must contain exactly one positive integer, "
            "such as 34 (the number of input features)."
        )

    if network_type == "cnn":
        input_errors = validate_cnn_arguments(input_shape, {**cnn_arguments, **preprocessing})
    elif network_type == "rnn":
        input_errors = validate_rnn_arguments(
            input_shape, output_shape, {**rnn_arguments, **cnn_arguments, **preprocessing},
        )
    elif is_unet:
        input_errors = validate_unet_arguments(
            input_shape, output_shape, {**unet_arguments, **cnn_arguments, "output_activation": output_activation},
        )
    else:
        input_errors = validate_preprocessing(network_type, input_shape, preprocessing)
    if input_errors:
        raise ValueError(" ".join(input_errors.values()))

    if not is_unet and not validate_hidden_units(hidden_units):
        raise ValueError("Hidden layer sizes must be positive integers.")

    if network_type == "rnn":
        dropout_input = None
        batch_normalization_input = False
    if not is_unet:
        for name, enabled in (("batch_normalization", batch_normalization),
                              ("batch_normalization_input", batch_normalization_input)):
            if enabled is not None and type(enabled) is not bool:
                raise ValueError(f"{name} must be a boolean flag.")
    dropout_rates = {} if is_unet else {"dropout": dropout, "dropout_input": dropout_input}
    regularization = {"L1_regularization": L1_regularization, "L2_regularization": L2_regularization}
    errors = validate_config_values(dropout_rates, DROPOUT_RULES)
    errors.extend(validate_config_values(regularization, REGULARIZATION_RULES))
    if not is_unet:
        errors.extend(validate_config_values({
            "hidden_activation": hidden_activation, "output_activation": output_activation,
        }, ACTIVATION_RULES))
    if L1_regularization is not None and L2_regularization is not None:
        errors.append(JOINT_REGULARIZATION_ERROR)
    if errors:
        raise ValueError(" ".join(errors))

    # A bare hidden-units option parses as [] with nargs='*'; omitting it gives None.
    lines = [f"--network_type={network_type}", "--input_shape"]
    lines.extend(str(dimension) for dimension in input_shape)
    for name, value in preprocessing.items():
        if name in ("tokenizer", "embedding"):
            lines.append(f"--{name}")
        elif name == "tokenizer_vocabulary" and value is not None:
            lines.append("--tokenizer_vocabulary")
            lines.extend(value)
        elif value is not None:
            lines.append(f"--{name}={value}")
    if network_type == "rnn":
        lines.append(f"--rnn_type={rnn_type}")
        if rnn_filters:
            lines.extend(("--rnn_filters", *(str(value) for value in rnn_filters)))
        lines.append(f"--rnn_activation={rnn_activation}")
        for name in RNN_INTEGERS:
            if rnn_arguments[name] is not None:
                lines.append(f"--{name}={rnn_arguments[name]}")
        for name in RNN_FLOATS:
            if rnn_arguments[name] is not None:
                lines.append(f"--{name}={float(rnn_arguments[name])}")
        lines.extend(f"--{name}" for name in RNN_FLAGS if rnn_arguments[name])
    if network_type in ("cnn", "rnn"):
        if network_type == "cnn":
            cnn_arguments["conv_pool_size"] = expand_max_pooling(conv_pool_size, len(conv_number_filters))
        elif conv_number_filters and conv_strides is None:
            # Unlike the CNN stack, the pinned RNN stack passes None to Conv1D.
            cnn_arguments["conv_strides"] = [1] * len(conv_number_filters)
        append_integer_lists(lines, cnn_arguments, CNN_LIST_MINIMUMS)
        for name in ("conv_padding", "conv_activation"):
            if network_type == "cnn" or uses_convolution_option(name, {**cnn_arguments, **rnn_arguments}):
                lines.append(f"--{name}={cnn_arguments[name]}")
    if is_unet:
        append_integer_lists(lines, unet_arguments, UNET_LIST_MINIMUMS)
        lines.extend(f"--{name}={unet_arguments[name]}" for name in UNET_CHOICES)
        if conv_number_filters:
            refinement = unet_refinement_arguments(cnn_arguments)
            refinement["conv_pool_size"] = expand_max_pooling(conv_pool_size, len(conv_number_filters))
            append_integer_lists(lines, refinement, UNET_REFINEMENT_LISTS)
            lines.append(f"--conv_activation={conv_activation}")
        # The decoder shares the refinement padding even when refinement is off.
        lines.append(f"--conv_padding={conv_padding}")
    if network_type in ("cnn", "rnn", "unet"):
        if conv_batch_normalization:
            lines.append("--conv_batch_normalization")
        if spatial_dropout is not None:
            lines.append(f"--spatial_dropout={float(spatial_dropout)}")
    if not is_unet:
        lines.append("--number_hidden_units")
        lines.extend(str(unit) for unit in hidden_units)
        lines.append(f"--hidden_activation={hidden_activation}")
        if batch_normalization:
            lines.append("--batch_normalization")
        if batch_normalization_input:
            lines.append("--batch_normalization_input")

    for name, value in {**dropout_rates, **regularization}.items():
        if value is not None:
            lines.append(f"--{name}={float(value)}")

    lines.append("--output_shape")
    lines.extend(str(dimension) for dimension in output_shape)
    if output_activation is not None:
        lines.append(f"--output_activation={output_activation}")

    return "\n".join(lines) + "\n"
