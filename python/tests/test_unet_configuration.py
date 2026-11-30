"""U-Net validation, canonical serialization, and Network form integration."""

import os
import re
from pathlib import Path

import pytest

from app import app
from config_generator import generate_network_config
from config_rules import ACTIVATION_VALUES, validate_unet_arguments
from parser_validator import _load_parser


OPTIONS = dict(network_type="unet", input_shape=[32, 2], output_shape=[3],
               unet_number_filters=[4, 8], unet_kernel_size=3, unet_pool_size=[2, 0],
               conv_padding="same")
FORM = dict(network_type="unet", input_shape="32, 2", output_shape="3",
            unet_number_filters="4, 8", unet_kernel_size="3", unet_pool_size="2, 0",
            conv_padding="same")


def config(**overrides):
    return generate_network_config(**(OPTIONS | overrides))


def test_exact_serialization_with_refinement():
    assert config(
        unet_activation="elup1", output_activation="softmax", output_shape=[16, 3],
        conv_number_filters=[8, 4], conv_kernel_size=[3], conv_pool_size=[0, 2],
        conv_activation="relu", conv_batch_normalization=True, spatial_dropout=0,
        L2_regularization=0, conv_strides=[0], conv_pool_average_size="ignored",
        hidden_units="ignored", hidden_activation="ignored", dropout="ignored", dropout_input="ignored",
        batch_normalization=True, batch_normalization_input=True, tokenizer=True, embedding=True,
    ) == """--network_type=unet
--input_shape
32
2
--unet_number_filters
4
8
--unet_kernel_size
3
3
--unet_pool_size
2
0
--unet_activation=elup1
--unet_padding=same
--skip_type=concat
--conv_number_filters
8
4
--conv_kernel_size
3
3
--conv_pool_size
0
2
--conv_activation=relu
--conv_padding=same
--conv_batch_normalization
--spatial_dropout=0.0
--L2_regularization=0.0
--output_shape
16
3
--output_activation=softmax
"""


@pytest.mark.parametrize("shape", [[32, 2], [32, 16, 2], [8, 16, 24, 2]])
@pytest.mark.parametrize("skip_type", ["concat", "add"])
def test_all_ranks_and_skip_types(shape, skip_type):
    text = config(input_shape=shape, output_shape=[*shape[:-1], 3], skip_type=skip_type,
                  unet_number_filters=[4, 4], unet_kernel_size=[3, 3])
    assert f"--skip_type={skip_type}\n" in text
    assert "--conv_padding=same\n" in text
    assert "--conv_number_filters" not in text
    assert "--output_activation" not in text


def test_disabled_pooling_and_omitted_options():
    text = config(conv_padding="valid", unet_pool_size=[0, 1], output_shape=[28, 3], conv_activation="ignored")
    assert "--unet_pool_size\n0\n1\n" in text
    assert [line for line in text.splitlines() if line.startswith("--conv_")] == ["--conv_padding=valid"]
    assert "--spatial_dropout" not in text
    assert "None" not in text
    text = config(conv_number_filters=[8, 4], conv_kernel_size=3, conv_pool_size=[0])
    assert "--conv_pool_size\n0\n0\n" in text


def test_core_decoder_settings_survive_disabled_refinement():
    response = app.test_client().post("/", data=FORM | {
        "unet_kernel_size": "1", "conv_padding": "valid",
        "spatial_dropout": "0", "conv_batch_normalization": "on",
        "conv_activation": "stale", "conv_kernel_size": "stale",
    })
    expected = config(unet_kernel_size=1, conv_padding="valid", spatial_dropout=0,
                      conv_batch_normalization=True, output_activation="linear")
    assert expected in response.text
    assert "--conv_padding=valid\n--conv_batch_normalization\n--spatial_dropout=0.0\n" in expected
    assert "--conv_kernel_size" not in expected and "--conv_activation" not in expected


@pytest.mark.parametrize("overrides,field", [
    ({"input_shape": [32]}, "input_shape"),
    ({"input_shape": [8, 8, 8, 8, 2]}, "input_shape"),
    ({"input_shape": [31, 2]}, "input_shape"),
    ({"unet_number_filters": None}, "unet_number_filters"),
    ({"unet_number_filters": []}, "unet_number_filters"),
    ({"unet_number_filters": [0, 8]}, "unet_number_filters"),
    ({"unet_number_filters": [True, 8]}, "unet_number_filters"),
    ({"unet_kernel_size": None}, "unet_kernel_size"),
    ({"unet_kernel_size": 0}, "unet_kernel_size"),
    ({"unet_kernel_size": [1, 2, 3]}, "unet_kernel_size"),
    ({"unet_pool_size": None}, "unet_pool_size"),
    ({"unet_pool_size": [0]}, "unet_pool_size"),
    ({"unet_pool_size": [None, 2]}, "unet_pool_size"),
    ({"unet_pool_size": [-1, 2]}, "unet_pool_size"),
    ({"skip_type": "sum"}, "skip_type"),
    ({"skip_type": "add"}, "skip_type"),
    ({"unet_padding": "causal"}, "unet_padding"),
    ({"conv_padding": "causal"}, "conv_padding"),
    ({"conv_padding": "valid"}, "unet_pool_size"),
    ({"input_shape": [4, 2], "unet_padding": "valid", "unet_pool_size": [4, 0]}, "unet_pool_size"),
    ({"input_shape": [4, 2], "conv_padding": "valid", "unet_pool_size": [0, 0]}, "unet_kernel_size"),
    ({"unet_activation": "glu"}, "unet_activation"),
    ({"unet_activation": "threshold"}, "unet_activation"),
    ({"output_activation": "elup1"}, "output_activation"),
    ({"output_shape": [32, 2, 3]}, "output_shape"),
    ({"output_shape": [16, 3]}, "output_shape"),
    ({"conv_number_filters": [5]}, "conv_pool_size"),
    ({"conv_number_filters": [5, 6], "conv_kernel_size": 1, "conv_pool_size": [2]}, "conv_pool_size"),
    ({"conv_number_filters": [5], "conv_kernel_size": 1, "conv_pool_size": [33],
      "conv_padding": "valid", "unet_kernel_size": 1}, "conv_pool_size"),
    ({"spatial_dropout": 1}, "spatial_dropout"),
])
def test_invalid_arguments_link_to_a_field(overrides, field):
    options = dict(unet_padding="same", unet_activation="elu", skip_type="concat", conv_activation="elu") | OPTIONS | overrides
    assert field in validate_unet_arguments(options["input_shape"], options["output_shape"], options)
    with pytest.raises(ValueError):
        config(**overrides)


def test_valid_padding_and_add_singleton_broadcast():
    config(unet_padding="valid", unet_kernel_size=[3, 1], output_shape=[30, 3])
    config(skip_type="add", unet_number_filters=[4, 1], output_shape=[32, 3])
    with pytest.raises(ValueError, match="Output shape"):
        config(output_shape=[0])


def test_flask_u_net_form_round_trip():
    client = app.test_client()
    invalid = client.post("/", data=FORM | {"unet_pool_size": "2", "output_activation": "elup1"})
    assert 'id="unet_pool_size-error"' in invalid.text
    assert 'id="output_activation-error"' in invalid.text
    assert 'id="config-text"' not in invalid.text
    menu = re.search(r'<select id="unet_activation"[^>]*>(.*?)</select>', invalid.text, re.S).group(1)
    assert tuple(re.findall(r'<option value="([^"]+)"', menu)) == ACTIVATION_VALUES
    penalties = client.post("/", data=FORM | {"L1_regularization": "0", "L2_regularization": "0.2"})
    assert 'id="L1_regularization-error"' in penalties.text and 'id="L2_regularization-error"' in penalties.text
    stale = {"conv_number_filters": "bad", "conv_kernel_size": "bad", "conv_pool_size": "bad",
             "tokenizer": "on", "tokenizer_vocabulary": "--force", "hidden_units": "bad",
             "dropout_input": "bad", "dropout": "bad"}
    expected = config(output_activation="linear")
    assert expected in client.post("/", data=FORM | stale).text
    review = client.get("/review").text
    path = re.search(r'href="(/review/download/network/[^"]+)"', review).group(1)
    assert client.get(path).text == expected
    active = FORM | {"unet_refinement": "on", "conv_number_filters": "5, 3", "conv_kernel_size": "2",
                     "conv_pool_size": "0", "conv_activation": "relu", "spatial_dropout": "0.1",
                     "conv_batch_normalization": "on", "conv_pool_average_size": "bad", "conv_strides": "0"}
    assert config(conv_number_filters=[5, 3], conv_kernel_size=2, conv_pool_size=[0],
                  conv_activation="relu", conv_batch_normalization=True, spatial_dropout=.1,
                  output_activation="linear") in client.post("/", data=active).text
    blank = client.post("/", data=FORM | {"unet_refinement": "on"})
    assert 'id="conv_number_filters-error"' in blank.text


def test_other_architectures_ignore_unet_fields():
    client = app.test_client()
    stale = {"unet_number_filters": "bad", "unet_kernel_size": "bad", "unet_pool_size": "bad",
             "unet_activation": "bad", "unet_refinement": "on", "skip_type": "bad"}
    for kind in ("fully_connected", "cnn", "rnn"):
        response = client.post("/", data=stale | dict(
            network_type=kind, input_shape="32" if kind == "fully_connected" else "32, 2",
            output_shape="3", output_activation="linear", hidden_activation="elu",
            conv_number_filters="4", conv_kernel_size="2", conv_pool_size="0",
            rnn_type="simple", rnn_filters="4",
        ))
        assert f"--network_type={kind}\n" in response.text
        assert "--unet_" not in response.text and "--skip_type" not in response.text


@pytest.mark.skipif(not os.getenv("NEURO_REPOSITORY_PATH"), reason="requires Zero2Neuro checkout")
def test_real_parser_round_trip(tmp_path):
    path = tmp_path / "network.txt"
    path.write_text(config(conv_number_filters=[5, 6], conv_kernel_size=3, conv_pool_size=[0],
                           conv_batch_normalization=True, spatial_dropout=0.2), encoding="utf-8")
    parser = _load_parser(str(Path(os.environ["NEURO_REPOSITORY_PATH"]).resolve()))
    args = parser.parse_args_from_file(path)
    assert args.network_type == "unet" and args.skip_type == "concat"
    assert args.unet_kernel_size == [3, 3] and args.unet_pool_size == [2, 0]
    assert args.conv_kernel_size == [3, 3] and args.conv_pool_size == [0, 0]
    assert args.conv_batch_normalization and args.spatial_dropout == 0.2
    assert args.conv_strides is None and args.conv_pool_average_size is None
