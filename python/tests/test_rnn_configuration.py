"""Recurrent configuration contracts for the generator, Flask, and upstream parser."""

import os
import re
from pathlib import Path

import pytest

from app import app
from config_generator import generate_network_config
from config_rules import ACTIVATION_VALUES, validate_rnn_arguments
from parser_validator import _load_parser


OPTIONS = dict(network_type="rnn", input_shape=[12, 3], hidden_units=[],
               hidden_activation="elu", output_shape=[2], output_activation="linear",
               rnn_type="simple", rnn_filters=[8, 4])
FORM = dict(network_type="rnn", input_shape="12, 3", hidden_activation="elu",
            output_shape="2", output_activation="linear", rnn_type="simple",
            rnn_activation="tanh", rnn_filters="8, 4")


def config(**overrides):
    return generate_network_config(**(OPTIONS | overrides))


def test_exact_serialization_and_inactive_arguments():
    assert config(
        rnn_type="lstm", rnn_filters_last=6, rnn_activation="gelu", rnn_dropout=0,
        rnn_L1_regularization=0, rnn_unroll=True, rnn_pool_average_last=2, rnn_reverse_time=True,
        conv_number_filters=[6], conv_kernel_size=[3], conv_pool_average_size=[0, 2],
        conv_pool_size=[0, 1, 0], conv_padding="same", conv_activation="elup1",
        conv_batch_normalization=True, spatial_dropout=0.1, batch_normalization=True,
        batch_normalization_input=True, dropout_input="inactive",
    ) == """--network_type=rnn
--input_shape
12
3
--rnn_type=lstm
--rnn_filters
8
4
--rnn_activation=gelu
--rnn_filters_last=6
--rnn_pool_average_last=2
--rnn_dropout=0.0
--rnn_L1_regularization=0.0
--rnn_unroll
--rnn_reverse_time
--conv_number_filters
6
--conv_kernel_size
3
--conv_pool_size
0
1
0
--conv_pool_average_size
0
2
--conv_strides
1
--conv_padding=same
--conv_activation=elup1
--conv_batch_normalization
--spatial_dropout=0.1
--number_hidden_units
--hidden_activation=elu
--batch_normalization
--output_shape
2
--output_activation=linear
"""


@pytest.mark.parametrize("rnn_type", ["simple", "gru", "lstm"])
def test_last_only_configuration_and_defaults(rnn_type):
    text = config(rnn_type=rnn_type, rnn_filters=None, rnn_filters_last=4,
                  output_shape=[2, 3], conv_padding="ignored", conv_activation="ignored")
    assert f"--rnn_type={rnn_type}\n" in text
    assert "--rnn_filters_last=4\n" in text
    assert "--rnn_activation=tanh\n" in text
    for unused in ("--rnn_filters\n", "--rnn_dropout", "--rnn_pool_average_last",
                   "--rnn_L1_regularization", "--rnn_L2_regularization",
                   "--rnn_unroll", "--rnn_reverse_time", "--conv_"):
        assert unused not in text


def test_sequence_output_pooling_and_explicit_zero():
    text = config(rnn_filters_last=0, rnn_pool_average_last=3, rnn_L2_regularization=0)
    assert "--rnn_filters_last=0\n" in text
    assert "--rnn_pool_average_last=3\n" in text
    assert "--rnn_L2_regularization=0.0\n" in text
    assert "--conv_padding=valid\n" in text
    assert "--conv_activation" not in text
    # A singleton time axis can be reshaped successfully by the pinned output layer.
    config(conv_pool_size=[12], output_shape=[2, 3])
    config(conv_pool_average_size=[2, 2, 2], conv_pool_size=[0, 1])


@pytest.mark.parametrize("options,field", [
    ({"rnn_type": "bogus"}, "rnn_type"),
    ({"rnn_filters": None}, "rnn_filters"),
    ({"rnn_filters": [0, 2]}, "rnn_filters"),
    ({"rnn_filters": [True]}, "rnn_filters"),
    ({"rnn_filters_last": -2}, "rnn_filters_last"),
    ({"input_shape": [12]}, "input_shape"),
    ({"input_shape": [12, 1, 2]}, "input_shape"),
    ({"embedding": True, "tokenizer_max_tokens": 8, "embedding_dimensions": 3}, "input_shape"),
    ({"output_shape": [12, 2]}, "output_shape"),
    ({"rnn_pool_average_last": 0}, "rnn_pool_average_last"),
    ({"rnn_pool_average_last": 13}, "rnn_pool_average_last"),
    ({"rnn_dropout": 1}, "rnn_dropout"),
    ({"rnn_dropout": float("nan")}, "rnn_dropout"),
    ({"rnn_L1_regularization": -1}, "rnn_L1_regularization"),
    ({"rnn_L2_regularization": float("inf")}, "rnn_L2_regularization"),
    ({"rnn_L1_regularization": 0, "rnn_L2_regularization": 0}, "rnn_L1_regularization"),
    ({"rnn_unroll": "true"}, "rnn_unroll"),
    ({"rnn_activation": "elup1"}, "rnn_activation"),
    ({"rnn_activation": "glu"}, "rnn_activation"),
    ({"rnn_activation": "threshold"}, "rnn_activation"),
    ({"rnn_activation": "serialize"}, "rnn_activation"),
    ({"conv_number_filters": [8]}, "conv_kernel_size"),
    ({"conv_number_filters": [8, 4], "conv_kernel_size": [3, 3], "conv_strides": [1]}, "conv_strides"),
    ({"conv_kernel_size": [3]}, "conv_kernel_size"),
    ({"conv_pool_average_size": [13]}, "conv_pool_average_size"),
    ({"conv_pool_average_size": [3], "conv_number_filters": [6], "conv_kernel_size": [5]}, "conv_kernel_size"),
    ({"conv_pool_size": [2, 2, 4]}, "conv_pool_size"),
    ({"rnn_filters": [], "rnn_filters_last": 5, "conv_batch_normalization": True}, "conv_batch_normalization"),
])
def test_rnn_field_errors(options, field):
    arguments = dict(conv_padding="valid", conv_activation="elu", rnn_activation="tanh") | OPTIONS | options
    assert field in validate_rnn_arguments(arguments["input_shape"], arguments["output_shape"], arguments)
    with pytest.raises(ValueError):
        config(**options)


@pytest.mark.parametrize("text_input", [True, False])
def test_preprocessing_and_effective_time_length(text_input):
    preparation = (dict(tokenizer=True, input_shape=[1], tokenizer_output_sequence_length=10,
                        tokenizer_vocabulary=["apple", "pear"]) if text_input
                   else dict(embedding=True, input_shape=[10]))
    options = dict(preparation, tokenizer_max_tokens=8, embedding_dimensions=3,
                   conv_number_filters=[5], conv_kernel_size=[3], conv_strides=[2])
    text = config(**options, rnn_pool_average_last=4)
    assert "--embedding\n" in text
    assert ("--tokenizer\n" in text) == text_input
    with pytest.raises(ValueError, match="leaves no time steps"):
        config(**options, rnn_pool_average_last=5)


def test_flask_rnn_form_errors_activation_and_review():
    client = app.test_client()
    invalid = client.post("/", data=FORM | {"rnn_type": "", "rnn_filters": "", "rnn_activation": "elup1"})
    for field in ("rnn_type", "rnn_activation", "rnn_filters"):
        assert f'id="{field}-error"' in invalid.text
    assert 'id="config-text"' not in invalid.text
    select = re.search(r'<select id="rnn_activation"[^>]*>(.*?)</select>', invalid.text, re.S).group(1)
    assert tuple(re.findall(r'<option value="([^"]+)"', select)) == tuple(
        value for value in ACTIVATION_VALUES if value != "elup1"
    )
    valid = client.post("/", data=FORM | {"rnn_type": "gru", "rnn_dropout": "0", "conv_kernel_size": "stale"})
    expected = config(rnn_type="gru", rnn_dropout=0)
    assert expected in valid.text
    link = re.search(r'href="(/review/download/network/[^"]+)"', client.get("/review").text).group(1)
    assert client.get(link).text == expected
    # The hidden RNN draft cannot affect Fully Connected or CNN generation.
    fields = FORM | {"rnn_type": "invalid", "rnn_filters": "stale"}
    for network in ("fully_connected", "cnn"):
        page = client.post("/", data=fields | {
            "network_type": network, "input_shape": "12" if network == "fully_connected" else "12, 3",
            "conv_number_filters": "3", "conv_kernel_size": "2", "conv_pool_size": "0",
        }).text
        assert f"--network_type={network}\n" in page
        assert "--rnn_type" not in page


@pytest.mark.skipif(not os.getenv("NEURO_REPOSITORY_PATH"), reason="requires Zero2Neuro checkout")
def test_real_parser_round_trip(tmp_path):
    text = config(rnn_type="gru", conv_number_filters=[5], conv_kernel_size=[2],
                  rnn_pool_average_last=2, rnn_filters_last=3, output_shape=[2, 2],
                  rnn_reverse_time=True, rnn_L2_regularization=0.0, rnn_dropout=0.1)
    path = tmp_path / "network.txt"
    path.write_text(text, encoding="utf-8")
    parser = _load_parser(str(Path(os.environ["NEURO_REPOSITORY_PATH"]).resolve()))
    args = parser.parse_args_from_file(path)
    assert args.rnn_type == "gru"
    assert args.rnn_filters == [8, 4] and args.rnn_filters_last == 3
    assert args.rnn_pool_average_last == 2 and args.rnn_reverse_time
    assert args.rnn_L2_regularization == 0.0 and args.rnn_dropout == 0.1
    assert args.conv_strides == [1] and args.output_shape0 == [2, 2]
