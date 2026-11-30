"""CNN generation/form contracts; these tests do not build or train a model."""
import argparse
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app import app
from config_generator import generate_network_config
from config_rules import validate_cnn_arguments


def cnn_arguments(**overrides):
    arguments = dict(
        network_type="cnn", input_shape=[32, 32, 3], hidden_units=[],
        hidden_activation="elu", output_shape=[2], output_activation="softmax",
        conv_number_filters=[8, 16], conv_kernel_size=[3, 3], conv_pool_size=[0, 2],
        conv_padding="valid", conv_activation="elu",
    )
    return dict(arguments, **overrides)


class TestCnnGenerator(unittest.TestCase):
    def test_exact_config_text(self):
        self.assertEqual(generate_network_config(**cnn_arguments()), """--network_type=cnn
--input_shape
32
32
3
--conv_number_filters
8
16
--conv_kernel_size
3
3
--conv_pool_size
0
2
--conv_padding=valid
--conv_activation=elu
--number_hidden_units
--hidden_activation=elu
--output_shape
2
--output_activation=softmax
""")

    def test_valid_spatial_ranks_and_choices(self):
        for shape in ([100, 2], [32, 24, 3], [16, 16, 16, 1]):
            for padding in ("valid", "same"):
                for activation in ("elu", "relu", "sigmoid", "tanh"):
                    with self.subTest(shape=shape, padding=padding, activation=activation):
                        text = generate_network_config(**cnn_arguments(
                            input_shape=shape, conv_padding=padding, conv_activation=activation,
                            conv_pool_average_size=[2, 0], conv_strides=[1, 2]))
                        self.assertIn(f"--conv_activation={activation}\n", text)
                        self.assertIn(f"--conv_padding={padding}\n", text)

    def test_invalid_input_shapes(self):
        for shape in (None, [], [34], [2, 2, 2, 2, 1], [0, 3], [-2, 3],
                      [2.5, 3], [True, 3], "32, 3", (32, 3)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                generate_network_config(**cnn_arguments(input_shape=shape))

    def test_invalid_layer_lists(self):
        for name in ("conv_number_filters", "conv_kernel_size", "conv_pool_size",
                     "conv_pool_average_size", "conv_strides"):
            missing = (None,) if name in ("conv_number_filters", "conv_kernel_size", "conv_pool_size") else ()
            for value in (*missing, [], "3, 3", (3, 3), [True, 3], [3.5, 3],
                          [-1, 3], [None, 3], [float("inf"), 3], [float("nan"), 3]):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    generate_network_config(**cnn_arguments(**{name: value}))
        for name in ("conv_number_filters", "conv_kernel_size", "conv_strides"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                generate_network_config(**cnn_arguments(**{name: [0, 3]}))

    def test_equal_layer_lengths_required(self):
        for name in ("conv_number_filters", "conv_kernel_size", "conv_pool_size",
                     "conv_pool_average_size", "conv_strides"):
            for value in ([3], [3, 3, 3]):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, "same number of layers"):
                        generate_network_config(**cnn_arguments(**{name: value}))

    def test_invalid_choices_and_injection(self):
        for name in ("conv_padding", "conv_activation"):
            for value in (None, "", "unknown", "same\n--force", [], True):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        generate_network_config(**cnn_arguments(**{name: value}))

    def test_unusable_convolution_activations_are_rejected_by_generator(self):
        for value in ("threshold", "get", "deserialize", "serialize", "glu"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "conv_activation"):
                generate_network_config(**cnn_arguments(conv_activation=value))

    def test_pool_zero_and_one_skip_pooling(self):
        for value in (0, 1):
            with self.subTest(pool=value):
                text = generate_network_config(**cnn_arguments(
                    input_shape=[1, 1], conv_number_filters=[1],
                    conv_kernel_size=[1], conv_pool_size=[value], conv_pool_average_size=[value]))
                self.assertIn(f"--conv_pool_size\n{value}\n", text)

    def test_cnn_options_serialize_exactly_and_expand_only_max_pooling_zero(self):
        arguments = cnn_arguments(conv_pool_size=[0], conv_pool_average_size=[2, 1],
                                  conv_strides=[1, 2], conv_batch_normalization=True,
                                  spatial_dropout=0, batch_normalization_input=True)
        text = generate_network_config(**arguments)
        self.assertEqual(text.split("--conv_pool_size\n")[1].split("--number_hidden_units\n")[0],
                         "0\n0\n--conv_pool_average_size\n2\n1\n--conv_strides\n1\n2\n"
                         "--conv_padding=valid\n--conv_activation=elu\n"
                         "--conv_batch_normalization\n--spatial_dropout=0.0\n")
        self.assertEqual(arguments["conv_pool_size"], [0])
        self.assertIn("--batch_normalization_input\n", text)
        self.assertNotIn("--batch_normalization\n", text)
        for name, value in (("conv_pool_size", 1), ("conv_pool_average_size", 0), ("conv_strides", 1)):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                generate_network_config(**cnn_arguments(**{name: [value]}))

    def test_regularization_types_and_spatial_dropout_range(self):
        for rate in (True, "0.2", -0.1, 1, float("nan"), float("inf"), 10**400):
            with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "spatial_dropout"):
                generate_network_config(**cnn_arguments(spatial_dropout=rate))
        self.assertIn("--spatial_dropout=0.15\n", generate_network_config(**cnn_arguments(spatial_dropout=0.15)))
        with self.assertRaisesRegex(ValueError, "conv_batch_normalization"):
            generate_network_config(**cnn_arguments(conv_batch_normalization="false"))

    def test_average_pooling_and_strides_change_later_spatial_checks(self):
        cases = (
            ({"input_shape": [7, 1], "conv_pool_average_size": [8, 0]}, "conv_pool_average_size", 1),
            ({"input_shape": [7, 1], "conv_pool_average_size": [3, 0]}, "conv_kernel_size", 1),
            ({"input_shape": [9, 1], "conv_kernel_size": [3, 1], "conv_strides": [3, 1],
              "conv_pool_size": [4, 0]}, "conv_pool_size", 1),
            ({"input_shape": [9, 1], "conv_pool_average_size": [0, 4],
              "conv_strides": [3, 1], "conv_pool_size": [0]}, "conv_pool_average_size", 2),
        )
        for options, field, layer in cases:
            arguments = cnn_arguments(**options)
            with self.subTest(options=options):
                errors = validate_cnn_arguments(arguments["input_shape"], arguments)
                self.assertIn(f"layer {layer}", errors[field])
                generate_network_config(**(arguments | {"conv_padding": "same"}))

    def test_tokenized_spatial_validation_uses_effective_length(self):
        arguments = cnn_arguments(input_shape=[1], tokenizer=True, tokenizer_max_tokens=20,
                                  embedding_dimensions=3, tokenizer_output_sequence_length=11,
                                  conv_pool_average_size=[2, 0], conv_strides=[2, 1],
                                  conv_pool_size=[0], conv_kernel_size=[3, 2])
        text = generate_network_config(**arguments)
        self.assertIn("--input_shape\n1\n", text)
        self.assertIn("--embedding\n", text)
        with self.assertRaisesRegex(ValueError, "Convolution at layer 2"):
            generate_network_config(**(arguments | {"tokenizer_output_sequence_length": 8}))
        with self.assertRaisesRegex(ValueError, "CNN builder requires tokenization"):
            generate_network_config(**(arguments | {"input_shape": [11], "tokenizer": False, "embedding": True}))

    def test_spatial_collapse_and_boundaries(self):
        cases = (
            ([2, 3], [3], [0], "conv_kernel_size"),
            ([3, 3], [3], [2], "conv_pool_size"),
            ([5, 3], [3, 3, 3], [0, 0, 0], "conv_kernel_size"),
            ([7, 3], [1, 1, 1], [2, 2, 2], "conv_pool_size"),
            ([32, 2, 3], [3], [0], "conv_kernel_size"),
        )
        for shape, kernels, pools, field in cases:
            arguments = cnn_arguments(input_shape=shape, conv_number_filters=[1] * len(kernels),
                                      conv_kernel_size=kernels, conv_pool_size=pools)
            with self.subTest(arguments=arguments):
                self.assertIn(field, validate_cnn_arguments(shape, arguments))
                with self.assertRaisesRegex(ValueError, "layer"):
                    generate_network_config(**arguments)
                # SAME padding permits kernels/pools larger than the remaining domain.
                generate_network_config(**dict(arguments, conv_padding="same"))
        generate_network_config(**cnn_arguments(input_shape=[4, 1], conv_number_filters=[1],
                                               conv_kernel_size=[3], conv_pool_size=[2]))

    def test_same_pooling_rounds_up_before_next_convolution(self):
        # With SAME the 3 cells become 2, then 1; they must never round down to zero.
        generate_network_config(**cnn_arguments(input_shape=[3, 1], conv_pool_size=[2, 2],
                                               conv_padding="same"))

    def test_dense_settings_and_common_validation(self):
        text = generate_network_config(**cnn_arguments(
            hidden_units=[64, 32], output_shape=[2, 3], hidden_activation="tanh",
            batch_normalization=True, dropout=0.2, L2_regularization=0.001))
        for fragment in ("--number_hidden_units\n64\n32\n", "--output_shape\n2\n3\n",
                         "--batch_normalization\n", "--dropout=0.2\n", "--L2_regularization=0.001\n"):
            self.assertIn(fragment, text)
        for overrides in (dict(hidden_units=[0]), dict(output_shape=[]), dict(hidden_activation="bad"),
                          dict(output_activation="bad"), dict(dropout=1), dict(L1_regularization=-1),
                          dict(L1_regularization=0, L2_regularization=0)):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                generate_network_config(**cnn_arguments(**overrides))

    def test_generated_text_parser_contract(self):
        # Lightweight fixture follows inspected upstream types/nargs/aliases.
        # It verifies serialization only, not compatibility with a running model.
        parser = argparse.ArgumentParser()
        for name in ("network_type", "hidden_activation", "output_activation", "conv_padding", "conv_activation"):
            parser.add_argument("--" + name)
        parser.add_argument("--input_shape", dest="input_shape0", nargs="+", type=int)
        parser.add_argument("--output_shape", dest="output_shape0", nargs="+", type=int)
        parser.add_argument("--number_hidden_units", nargs="*", type=int)
        for name in ("conv_number_filters", "conv_kernel_size", "conv_pool_size",
                     "conv_pool_average_size", "conv_strides"):
            parser.add_argument("--" + name, nargs="+", type=int)
        parser.add_argument("--conv_batch_normalization", action="store_true")
        parser.add_argument("--spatial_dropout", "--sdropout", type=float)
        for units in ([], [64, 32]):
            with self.subTest(units=units):
                result = parser.parse_args(generate_network_config(**cnn_arguments(hidden_units=units)).splitlines())
                self.assertEqual(result.input_shape0, [32, 32, 3])
                self.assertEqual(result.output_shape0, [2])
                self.assertEqual(result.number_hidden_units, units)
                self.assertEqual(result.conv_number_filters, [8, 16])
                self.assertEqual(result.conv_kernel_size, [3, 3])
                self.assertEqual(result.conv_pool_size, [0, 2])
                self.assertEqual(result.conv_padding, "valid")
                self.assertEqual(result.conv_activation, "elu")
                self.assertIsNone(result.conv_pool_average_size)
                self.assertIsNone(result.conv_strides)
                self.assertIsNone(result.spatial_dropout)
                self.assertFalse(result.conv_batch_normalization)


class TestCnnForm(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()
        self.fields = dict(network_type="cnn", input_shape="32, 32, 3", hidden_units="",
                           hidden_activation="elu", output_shape="2", output_activation="softmax",
                           conv_number_filters="8, 16", conv_kernel_size="3, 3", conv_pool_size="0, 2")

    def test_valid_form_generates_and_saves_review_section(self):
        page = self.client.post("/", data=self.fields).get_data(as_text=True)
        self.assertIn('id="config-text"', page)
        self.assertIn(generate_network_config(**cnn_arguments()), page)
        self.assertNotIn('id="form-errors"', page)
        self.assertNotIn("under development", page)
        self.assertNotIn('id="fully-connected-fields" hidden disabled', page)
        self.assertIn("--network_type=cnn", self.client.get("/review").get_data(as_text=True))

    def test_invalid_fields_have_links_and_preserve_values(self):
        for name, value in (("input_shape", "34"), ("input_shape", "0, 3"),
                            ("conv_number_filters", ""), ("conv_number_filters", "0, 16"),
                            ("conv_number_filters", "8,,16"), ("conv_kernel_size", "3.5, 3"),
                            ("conv_kernel_size", "3,"), ("conv_pool_size", "-1, 2"),
                            ("conv_pool_size", "2"), ("conv_padding", "causal"),
                            ("conv_pool_average_size", "2"), ("conv_pool_average_size", "-1, 0"),
                            ("conv_strides", "2"), ("conv_strides", "0, 1"),
                            ("spatial_dropout", "1"), ("spatial_dropout", "bad"),
                            ("conv_activation", "threshold")):
            with self.subTest(name=name, value=value):
                page = self.client.post("/", data=dict(self.fields, **{name: value})).get_data(as_text=True)
                self.assertNotIn('id="config-text"', page)
                self.assertIn(f'href="#{name}"', page)
                self.assertIn(f'id="{name}-error"', page)
                self.assertIn('value="32, 32, 3"' if name != "input_shape" else f'value="{value}"', page)
                if name in ("conv_padding", "conv_activation"):
                    self.assertIn('selected disabled>Choose an option', page)

    def test_invalid_cnn_preserves_previous_saved_network(self):
        self.client.post("/", data=self.fields)
        self.client.post("/", data=dict(self.fields, conv_kernel_size="oops"))
        self.assertIn("--network_type=cnn", self.client.get("/review").get_data(as_text=True))

    def test_cnn_common_dense_fields_are_used(self):
        page = self.client.post("/", data=dict(self.fields, hidden_units="64, 32", dropout="0.2",
                                              L1_regularization="0.001", batch_normalization="on")).get_data(as_text=True)
        self.assertIn("--number_hidden_units\n64\n32\n", page)
        self.assertIn("--dropout=0.2", page)
        self.assertIn("--L1_regularization=0.001", page)
        self.assertIn("--batch_normalization\n", page)

    def test_cnn_dropout_blank_missing_or_explicit_zero(self):
        for values, expected in (
            ({}, []),
            ({"dropout": "", "dropout_input": ""}, []),
            ({"dropout": "0", "dropout_input": "0"}, ["--dropout=0.0", "--dropout_input=0.0"]),
        ):
            with self.subTest(values=values):
                page = self.client.post("/", data=dict(self.fields, **values)).get_data(as_text=True)
                self.assertIn('id="config-text"', page)
                self.assertEqual([line for line in page.splitlines() if line.startswith("--dropout")], expected)
                for name in ("dropout", "dropout_input"):
                    self.assertIn(f'value="{values.get(name, "")}"',
                                  page.split(f'name="{name}"', 1)[1].split(">", 1)[0])

    def test_fc_ignores_invalid_cnn_values(self):
        page = self.client.post("/", data=dict(self.fields, network_type="fully_connected", input_shape="34",
                                              conv_kernel_size="bad", conv_padding="bad",
                                              conv_activation="bad", conv_strides="0",
                                              conv_pool_average_size="bad", spatial_dropout="1",
                                              conv_batch_normalization="on")).get_data(as_text=True)
        self.assertIn("--network_type=fully_connected", page)
        self.assertNotIn("--conv_", page)
        self.assertNotIn("--spatial_dropout", page)


if __name__ == "__main__":
    unittest.main()
