"""Shared text and integer-sequence input options for Zero2Neuro networks."""
import re
from io import StringIO


# A blank selection lets the parser supply its versioned default.
TOKENIZER_SELECTS = {
    "tokenizer_standardize": (
        ("", "Use default (lowercase and strip punctuation)"),
        ("lower_and_strip_punctuation", "Lowercase and strip punctuation"),
        ("lower", "Lowercase"),
        ("strip_punctuation", "Strip punctuation"),
    ),
    "tokenizer_split": (
        ("", "Use default (whitespace)"),
        ("whitespace", "Whitespace"),
        ("character", "Character"),
    ),
    "tokenizer_encoding": (
        ("", "Use default (UTF-8)"),
        ("utf-8", "UTF-8"), ("latin-1", "Latin-1"), ("iso-8859-1", "ISO-8859-1"),
        ("ascii", "ASCII"), ("utf-16", "UTF-16"),
    ),
}
EMBEDDING_INTEGERS = ("tokenizer_max_tokens", "embedding_dimensions")
TOKENIZER_FIELDS = ("tokenizer_output_sequence_length", *TOKENIZER_SELECTS, "tokenizer_vocabulary")
PREPROCESSING_FIELDS = ("tokenizer", "embedding", *EMBEDDING_INTEGERS, *TOKENIZER_FIELDS)


def active_preprocessing(options):
    """Keep the enabled options. Zero2Neuro always embeds tokenized strings."""
    for flag in ("tokenizer", "embedding"):
        if type(options.get(flag, False)) is not bool:
            raise ValueError(f"{flag} must be a boolean flag.")
    active = {}
    if options.get("tokenizer"):
        active["tokenizer"] = True
        active.update((name, options.get(name)) for name in TOKENIZER_FIELDS)
    if options.get("embedding") or options.get("tokenizer"):
        active["embedding"] = True
        active.update((name, options.get(name)) for name in EMBEDDING_INTEGERS)
    return active


def parse_vocabulary(text):
    """Apply CommentedArgumentParser's value-line whitespace and comment rules."""
    tokens = []
    for line in StringIO(text, newline=None):
        token = line.partition("#")[0].rstrip()
        if token:
            # The upstream option-line branch strips leading whitespace too.
            tokens.append(token.lstrip() if token.lstrip().startswith("-") else token)
    return tokens or None


def vocabulary_error(tokens, max_tokens, encoding):
    if tokens is None:
        return
    if not isinstance(tokens, list) or not tokens:
        return "Enter one vocabulary token per line, or leave the vocabulary blank."
    for token in tokens:
        if (not isinstance(token, str) or not token or token != token.rstrip()
                or "\n" in token or "\r" in token or "#" in token or "\x00" in token):
            return "Each vocabulary token must fit on one argument-file value line."
        if token.startswith("@"):
            return "A token starting with @ is interpreted as an argument-file reference."
        if token.lstrip().startswith("-"):
            # argparse accepts negative numbers, a lone dash and unrecognized
            # multiword phrases. -h is a short option and --key=value is split.
            phrase = (" " in token and not token.startswith("-h")
                      and not (token.startswith("--") and "=" in token))
            number = re.fullmatch(r"-(?:\d+|\d*\.\d+)", token)
            if token != token.lstrip() or not (phrase or token == "-" or number):
                return "Vocabulary entries that the parser reads as options cannot be used."
    if "[UNK]" in tokens or len(tokens) != len(set(tokens)):
        return "Use unique vocabulary entries. Keras supplies the reserved [UNK] token."
    if type(max_tokens) is int and len(tokens) + 2 > max_tokens:
        return "Maximum tokens must include the vocabulary plus two slots for padding and unknown tokens."
    # Keras receives fixed strings as UTF-8 bytes and decodes lookup keys in the
    # requested encoding when Zero2Neuro calls get_vocabulary() before training.
    if encoding == "utf-16":
        return "Leave the vocabulary blank to learn UTF-16 tokens from the input data."
    if encoding in ("latin-1", "iso-8859-1", "ascii") and any(not token.isascii() for token in tokens):
        return "For fixed non-ASCII vocabulary entries, select UTF-8."


def validate_preprocessing(network_type, input_shape, options):
    """Validate active parameters at both the HTTP and generator entry points."""
    errors = {}
    tokenize = options.get("tokenizer")
    if not (tokenize or options.get("embedding")):
        return errors
    if tokenize and (input_shape != [1] or type(input_shape[0]) is not int):
        errors["input_shape"] = "Tokenization requires an input shape of 1 (one string per example)."
    if not tokenize:
        if network_type == "cnn":
            errors["tokenizer"] = "The installed CNN builder requires tokenization to use embedding."
        elif (not isinstance(input_shape, list) or len(input_shape) != 1
              or type(input_shape[0]) is not int or input_shape[0] <= 0):
            errors["input_shape"] = "For integer sequences, enter one positive sequence length."

    # TextVectorization needs a real token alongside padding and OOV.
    sizes = {"tokenizer_max_tokens": 3 if tokenize else 1, "embedding_dimensions": 1}
    if tokenize:
        sizes["tokenizer_output_sequence_length"] = 1
    for name, minimum in sizes.items():
        value = options.get(name)
        if type(value) is not int or value < minimum:
            errors[name] = f"{name} must be a whole number of at least {minimum}."
    if tokenize:
        for name, choices in TOKENIZER_SELECTS.items():
            value = options.get(name)
            if value is not None and value not in tuple(key for key, _ in choices if key):
                errors[name] = f"Choose a supported value for {name}."
        encoding = options.get("tokenizer_encoding")
        if encoding == "utf-16" and options.get("tokenizer_split") == "character":
            errors["tokenizer_split"] = "Choose whitespace for UTF-16. Character splitting reads UTF-8 bytes."
        message = vocabulary_error(options.get("tokenizer_vocabulary"), options.get("tokenizer_max_tokens"), encoding)
        if message:
            errors["tokenizer_vocabulary"] = message
    return errors
