"""Network input rules through the generator, Flask form and optional real parser."""
import os
import re
from pathlib import Path

import pytest

from app import app
from config_generator import generate_network_config
from input_preprocessing import parse_vocabulary
from parser_validator import _load_parser, validate_config


FC = dict(network_type="fully_connected", input_shape=[1], hidden_units=[],
          hidden_activation="elu", output_shape=[2], output_activation="linear")
CNN = dict(FC, network_type="cnn", conv_number_filters=[4], conv_kernel_size=[3], conv_pool_size=[2])
TEXT = dict(tokenizer=True, tokenizer_max_tokens=5, embedding_dimensions=3,
            tokenizer_output_sequence_length=4)
FORM = dict(network_type="fully_connected", input_shape="1", output_shape="2",
            hidden_activation="elu", output_activation="linear", tokenizer="on",
            tokenizer_max_tokens="5", embedding_dimensions="3", tokenizer_output_sequence_length="4")


@pytest.mark.parametrize("network", [FC, CNN])
def test_tokenized_network(network):
    options = dict(TEXT, tokenizer_standardize="strip_punctuation", tokenizer_split="character",
                   tokenizer_encoding="iso-8859-1", tokenizer_vocabulary=[" z", "a b", "b"])
    lines = generate_network_config(**network, **options).splitlines()
    assert "--tokenizer" in lines and "--embedding" in lines
    for name in ("tokenizer_max_tokens", "embedding_dimensions", "tokenizer_output_sequence_length",
                 "tokenizer_standardize", "tokenizer_split", "tokenizer_encoding"):
        assert f"--{name}={options[name]}" in lines
    start = lines.index("--tokenizer_vocabulary") + 1
    assert lines[start:start + 3] == [" z", "a b", "b"]


def test_embedding_only_and_inactive_settings():
    garbage = dict(tokenizer_vocabulary=["--loss"], tokenizer_standardize="bogus",
                   tokenizer_output_sequence_length=-1)
    assert generate_network_config(**FC, **garbage, embedding_dimensions=0) == generate_network_config(**FC)
    config = generate_network_config(**dict(FC, input_shape=[8]), embedding=True,
                                     embedding_dimensions=2, tokenizer_max_tokens=1, **garbage)
    assert "--embedding\n" in config and "--embedding_dimensions=2\n" in config
    assert [line for line in config.splitlines() if line.startswith("--tokenizer")] == ["--tokenizer_max_tokens=1"]
    text = generate_network_config(**FC, **TEXT)
    for optional in ("tokenizer_split", "tokenizer_encoding", "tokenizer_standardize", "tokenizer_vocabulary"):
        assert "--" + optional not in text


@pytest.mark.parametrize("network,overrides,error", [
    (FC, {"input_shape": [2]}, "input shape of 1"),
    (CNN, {"input_shape": [1, 1]}, "input shape of 1"),
    (CNN, {"tokenizer_output_sequence_length": 3}, "Max pooling"),
    (CNN, {"tokenizer_output_sequence_length": 2}, "kernel size"),
    (FC, {"tokenizer_max_tokens": 1}, "tokenizer_max_tokens"),
    (FC, {"tokenizer_max_tokens": 2}, "tokenizer_max_tokens"),
    (FC, {"embedding_dimensions": None}, "embedding_dimensions"),
    (FC, {"tokenizer_output_sequence_length": None}, "tokenizer_output_sequence_length"),
    (FC, {"tokenizer_standardize": "None"}, "tokenizer_standardize"),
    (FC, {"tokenizer": "False"}, "boolean flag"),
    (FC, {"tokenizer_split": "word"}, "tokenizer_split"),
    (FC, {"tokenizer_encoding": "bad"}, "tokenizer_encoding"),
    (FC, {"tokenizer_vocabulary": ["x", "x"]}, "unique"),
    (FC, {"tokenizer_vocabulary": ["x", "y", "z", "w"]}, "two slots"),
    (FC, {"tokenizer_vocabulary": ["[UNK]"]}, "reserved"),
    (FC, {"tokenizer_vocabulary": [" x\n--force"]}, "value line"),
    (FC, {"tokenizer_vocabulary": ["--force"]}, "option"),
    (FC, {"tokenizer_vocabulary": ["@other.txt"]}, "file reference"),
    (FC, {"tokenizer_encoding": "utf-16", "tokenizer_split": "character"}, "Character splitting"),
    (FC, {"tokenizer_encoding": "utf-16", "tokenizer_vocabulary": ["a"]}, "learn UTF-16"),
    (FC, {"tokenizer_encoding": "ascii", "tokenizer_vocabulary": ["é"]}, "select UTF-8"),
    (FC, {"tokenizer": False, "embedding": True, "tokenizer_max_tokens": None}, "tokenizer_max_tokens"),
    (CNN, {"tokenizer": False, "embedding": True}, "CNN builder requires tokenization"),
])
def test_invalid_preprocessing(network, overrides, error):
    with pytest.raises(ValueError, match=error):
        generate_network_config(**(network | TEXT | overrides))


def test_form_errors_and_review_download():
    client = app.test_client()
    invalid = client.post("/", data=dict(FORM, input_shape="2", embedding_dimensions="1.2",
                                          tokenizer_max_tokens="", tokenizer_vocabulary="wood"))
    for field in ("input_shape", "embedding_dimensions", "tokenizer_max_tokens"):
        assert f'id="{field}-error"' in invalid.text
    assert ">wood</textarea>" in invalid.text
    assert 'id="config-text"' not in invalid.text
    valid = client.post("/", data=dict(FORM, tokenizer_vocabulary="  oak  # comment\r\n\nred elm  \n fir"))
    expected = generate_network_config(**FC, **TEXT, tokenizer_vocabulary=["  oak", "red elm", " fir"])
    assert expected in valid.text
    review = client.get("/review").text
    assert expected in review
    download = re.search(r'href="(/review/download/network/[^"]+)"', review).group(1)
    assert client.get(download).text == expected


def test_stale_hidden_form_fields_are_ignored():
    fields = dict(FORM, tokenizer_max_tokens="bad", tokenizer_vocabulary="--force")
    del fields["tokenizer"]
    assert generate_network_config(**FC) in app.test_client().post("/", data=fields).text


def test_text_token_capacity_requires_at_least_one_real_token():
    client = app.test_client()
    invalid = client.post("/", data=dict(FORM, tokenizer_max_tokens="2"))
    assert 'id="tokenizer_max_tokens-error"' in invalid.text
    assert 'id="config-text"' not in invalid.text
    assert "--tokenizer_max_tokens=3\n" in client.post("/", data=dict(FORM, tokenizer_max_tokens="3")).text


@pytest.mark.parametrize("encoding", ["utf-8", "latin-1", "iso-8859-1", "ascii", "utf-16"])
def test_documented_encodings_for_learned_vocabulary(encoding):
    page = app.test_client().post("/", data=dict(FORM, tokenizer_encoding=encoding)).text
    assert f"--tokenizer_encoding={encoding}\n" in page


@pytest.mark.skipif(not os.getenv("NEURO_REPOSITORY_PATH"), reason="requires Zero2Neuro checkout")
def test_vocabulary_round_trip_with_real_argument_file(tmp_path):
    tokens = ["  oak", "red elm", "-1", "- another phrase", " @literal", "-", "a\v--inside"]
    path = tmp_path / "network.txt"
    assert parse_vocabulary("\r\n".join(tokens)) == tokens
    options = dict(TEXT, tokenizer_max_tokens=9, tokenizer_vocabulary=tokens)
    path.write_text(generate_network_config(**CNN, **options), encoding="utf-8")
    assert validate_config(path.read_text(encoding="utf-8"))["status"] == "valid"
    parser = _load_parser(str(Path(os.environ["NEURO_REPOSITORY_PATH"]).resolve()))
    args = parser.parse_args_from_file(path)
    assert args.tokenizer_vocabulary == tokens
    assert args.tokenizer and args.embedding and args.embedding_dimensions == 3
