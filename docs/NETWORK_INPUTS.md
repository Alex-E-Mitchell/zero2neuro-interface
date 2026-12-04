# Fully Connected arguments and sequence inputs

The Network page targets Zero2Neuro v0.11.4 (`55638d7eab68e8dc1a173af15f567ba607a383d2`)
and keras3_tools v0.2.1 (`c7d63be937a6889fd5b2b4cfe9caa34e0c715f95`).
Runtime checks used Keras 3.10.0 and TensorFlow 2.18.0. Sources include the
[Fully Connected schema](https://symbiotic-computing-laboratory.github.io/zero2neuro/stable/docs/modules/networkbuilder/fully_connected_details.html),
[tokenization and embedding guide](https://symbiotic-computing-laboratory.github.io/zero2neuro/stable/docs/modules/networkbuilder/tokenization_embedding.html),
[argument reference](https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/docs/api/args_list.md),
[parser](https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/src/parser.py)
and [network builder](https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/src/network_builder.py).

## Fully Connected inventory

| Purpose | Network file arguments |
| --- | --- |
| Architecture and shape | `network_type`, `input_shape`, `output_shape` |
| Dense layers | `number_hidden_units`, `hidden_activation`, `output_activation` |
| Normalization | `batch_normalization`, `batch_normalization_input` |
| Regularization | `dropout`, `dropout_input`, `L1_regularization`, `L2_regularization` |
| Text tokenization | `tokenizer`, `tokenizer_standardize`, `tokenizer_split`, `tokenizer_output_sequence_length`, `tokenizer_vocabulary`, `tokenizer_encoding` |
| Embedding table | `embedding`, `embedding_dimensions`, `tokenizer_max_tokens` |

The parser accepts the canonical names above. The schema also mentions
`num_hidden_units`, `embedding_dims` and `embeding_dimensions` in prose.
The UI's Hidden Layer Sizes field writes `number_hidden_units`.
The parser's shape aliases `input_shape0` and `output_shape0` and regularizer
aliases `l1` and `l2` share the same settings as their long names.
The argument reference omits the preprocessing options and still lists
`--network-test`. The inspected parser has that switch commented out.

Optimizer, learning rate, loss, metrics, epochs and callbacks configure compilation
or training. Dataset selection, folds, batching and data representations belong
to data preparation. Checkpoints and `load_trained_model` select saved models.
Device, debugging, plugin, results and reporting arguments control execution.
CNN, RNN and U-Net layer options apply to their own architectures. Input dtype,
flattening, layer names and initializer settings are implementation details of
the Fully Connected builder. These groups are excluded from the FC inventory.

## Shapes and dependencies

| Input mode | Raw input shape | Required settings and effect |
| --- | --- | --- |
| Fully Connected numeric | One positive feature count | Dense layers receive the numeric features. |
| Fully Connected integer IDs | One positive sequence length | Enable embedding. Set a positive maximum token count and embedding width. IDs range from zero through maximum tokens minus one. The builder flattens the vectors before the dense stack. |
| Fully Connected, 1D CNN, or RNN text | `[1]` (enter `1` in the form) | Tokenization enables embedding. Set a maximum token count of at least three, a positive output sequence length and a positive embedding width. |
| RNN integer IDs | One positive sequence length | Enable embedding and set a positive maximum token count and embedding width. |
| Numeric CNN | Spatial dimensions followed by channels | Use the existing 1D, 2D or 3D CNN shape and pooling rules. |

Both switches default to false. The three numeric parameters are parser integers
with a default of `None`. Zero2Neuro checks the token count and sequence length
for tokenization and the embedding width for either mode. Standalone embedding
also needs a token count because Keras uses it as the embedding table's row count.
For text CNNs the convolution and pooling checks start at the tokenizer's output
sequence length. The raw string input shape is what gets written to the file.

On an integer-only CNN the pinned builder selects convolution rank from the raw
shape. A vector of IDs selects Conv3D and yields a rank error after embedding.
The Network form only offers CNN embedding through tokenization. See the
[CNN reproduction and runtime checks](CNN_CONFIGURATION.md#standalone-integer-embedding).
The recurrent builder selects Conv1D for either preprocessing switch. See
[Recurrent Neural Network configuration](RNN_CONFIGURATION.md).
[Fully Connected implementation](https://github.com/Symbiotic-Computing-Laboratory/keras3_tools/blob/c7d63be937a6889fd5b2b4cfe9caa34e0c715f95/src/fully_connected_tools.py)
and [CNN and recurrent implementation](https://github.com/Symbiotic-Computing-Laboratory/keras3_tools/blob/c7d63be937a6889fd5b2b4cfe9caa34e0c715f95/src/cnn_tools.py).

## Tokenizer choices and vocabulary

| Parser argument | Default | Accepted form values |
| --- | --- | --- |
| `tokenizer_standardize` | `lower_and_strip_punctuation` | `lower_and_strip_punctuation`, `lower`, `strip_punctuation` |
| `tokenizer_split` | `whitespace` | `whitespace`, `character` |
| `tokenizer_encoding` | `utf-8` | `utf-8`, `latin-1`, `iso-8859-1`, `ascii`, `utf-16`, subject to the byte-handling limits below |
| `tokenizer_vocabulary` | Unspecified | Ordered string list, one value per line. Blank lets Zero2Neuro adapt to its training inputs. |

The default selections omit the corresponding option. An explicitly selected
value is written verbatim. The parser passes string arguments to Keras, so Python
callables and Python's `None` are unavailable as configurable string choices.

The argument-file parser removes inline comments starting at `#`, trailing
whitespace and blank lines. Ordinary value lines retain leading and internal spaces.
The interface rejects option-like entries and argument-file references. Vocabulary
order determines IDs, starting at 2. Keras reserves 0 for padding and 1 for unknown
tokens. Fixed entries must be unique and fit alongside those two slots. A text
token capacity of two leaves no room for a real token. With the pinned TensorFlow
runtime this can fail during vocabulary adaptation when the lookup table receives
empty keys. Integer-only embeddings still allow a table of size one.
The config download uses UTF-8. The upstream file reader uses Python's default
text encoding. On installations with a different locale encoding, Python's
UTF-8 mode preserves non-ASCII entries when reading the downloaded file.

Keras character splitting reads UTF-8 bytes. For non-ASCII Latin-1 input, use
whitespace splitting and a learned vocabulary. Fixed Python strings reach the
lookup table as UTF-8 bytes. UTF-16 worked with a learned vocabulary, whitespace
splitting and one UTF-16 word per input. Splitting a multiword UTF-16 byte string
can leave incomplete code units and fail when Zero2Neuro reads the vocabulary.
The form rejects UTF-16 with character splitting or a fixed vocabulary.
