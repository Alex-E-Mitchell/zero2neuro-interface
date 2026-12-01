# CNN configuration generator

The Network page exposes all nine CNN-specific arguments passed by the pinned
Zero2Neuro builder. Common network options cover input and output shapes, the
dense stack and regularization. Text inputs use the shared tokenization and
embedding settings. See [Network input arguments](NETWORK_INPUTS.md).

## Inspected sources

The implementation follows these pinned upstream releases.

- Zero2Neuro v0.11.4, commit `55638d7eab68e8dc1a173af15f567ba607a383d2`:
  [parser.py](https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/src/parser.py),
  [network_builder.py](https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/src/network_builder.py),
  [CNN documentation](https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/docs/modules/networkbuilder/cnn.md),
  [published CNN details](https://symbiotic-computing-laboratory.github.io/zero2neuro/stable/docs/modules/networkbuilder/cnn_details.html),
  and [argument reference](https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/docs/api/args_list.md).
- The builder imports the actual CNN from sibling `keras3_tools`.
  Its current release v0.2.1, commit `c7d63be937a6889fd5b2b4cfe9caa34e0c715f95`:
  [cnn_tools.py](https://github.com/Symbiotic-Computing-Laboratory/keras3_tools/blob/c7d63be937a6889fd5b2b4cfe9caa34e0c715f95/src/cnn_tools.py)
  (`create_cnn_network`, `create_cnn_stack`) and
  [fully_connected_tools.py](https://github.com/Symbiotic-Computing-Laboratory/keras3_tools/blob/c7d63be937a6889fd5b2b4cfe9caa34e0c715f95/src/fully_connected_tools.py)
  (activation translation and regularization).
- Keras official [Conv2D](https://keras.io/api/layers/convolution_layers/convolution2d/)
  and [MaxPooling2D](https://keras.io/api/layers/pooling_layers/max_pooling2d/)
  documentation for padding, channel order, and spatial-size arithmetic.

## Arguments and defaults

| Field | Rule |
| --- | --- |
| Input shape | Numeric inputs take 2, 3, or 4 positive integers with channels last. Text input takes a single dimension of 1. Its sequence length determines the spatial size and its embedding dimensions determine the channel count. |
| `conv_number_filters` | Required positive integers, one per layer. This count determines how many values the other lists need. |
| `conv_kernel_size` | Required positive integers, one per layer. Each kernel size applies to all spatial axes. |
| `conv_pool_size` | Required non-negative integers, one per layer. A single `0` expands to one zero per layer. 0 and 1 skip max pooling. |
| `conv_pool_average_size` | Optional non-negative integers, one per layer when supplied. 0 and 1 skip average pooling. Blank omits the argument and skips average pooling throughout. |
| `conv_strides` | Optional positive integers, one per layer when supplied. Each stride applies to all spatial axes. Blank omits the argument and uses stride 1 throughout. |
| `conv_padding` | `valid` by default. `same` is also supported. Applies to convolution and both pooling operations. |
| `conv_activation` | `elu` by default. Shares activation choices with the dense layers and output. |
| `conv_batch_normalization` | Optional flag for convolution layers. `batch_normalization` controls the dense stack and the normalization before the output layer. `batch_normalization_input` concerns the input and is ignored by the pinned CNN builder. |
| `spatial_dropout` | Optional finite rate in `[0, 1)`, including the parser alias `sdropout`. The file uses the canonical name. Blank omits the argument. Explicit 0 is serialized and skips dropout. |

Enter comma-separated whole numbers in the form. Filter and kernel lists must be
nonempty and have the same length. Max pooling and any supplied optional lists
must also match the filter count after expanding the max-pooling zero shorthand.
These checks avoid the pinned builder's shortest-list truncation. Invalid
submissions preserve entered text and previously saved Review configurations.
CNN-only fields stay in the draft during a switch to Fully Connected and are
excluded from validation and export in that mode.

## Spatial validation and serialization

Each layer runs average pooling, convolution and activation, spatial dropout,
convolution batch normalization, then max pooling. A final global max pooling
layer precedes the dense stack. With a dimension `d`, kernel or pooling window
`k`, and stride `s`, `valid` yields `floor((d - k) / s) + 1` and `same`
yields `ceil(d / s)`. Both pooling operations use their window size as their
stride. Spatial dropout and batch normalization preserve dimensions. Every
intermediate spatial dimension must remain positive. For tokenized inputs,
validation starts with the tokenizer's output sequence length. The raw shape
`[1]` is still written to the configuration file.

Lists serialize as an option followed by one integer on each line. Scalar options
use `--name=value` and switches use bare flags. An empty dense stack emits a bare
`--number_hidden_units`, which parses to `[]` rather than the parser's `None`.

## Assumptions and discrepancies

- The parser defaults filters, kernels, and max pooling to `None`. The builder
  passes those values to a stack that expects iterable lists. The form requires
  all three lists and an explicit input shape.
- Tokenized text uses Conv1D. Standalone embedding of an integer sequence selects
  Conv3D in the pinned CNN builder and fails on the embedded tensor's rank.
  See [Network input arguments](NETWORK_INPUTS.md).
- Channel order assumes Keras `channels_last`, matching official Zero2Neuro examples.
  Upstream does not explicitly set `data_format`; a user's Keras configuration can
  change it. Confirm this setting in the actual execution environment.
- The argument reference calls max pooling and strides single integers, but the
  current parser uses `nargs='+'` lists. The details page spells average pooling
  `conv_average_pool_size`; the parser/builder use `conv_pool_average_size`.
  The details page also calls convolution batch normalization `batch_normalization`;
  the actual convolution flag is `conv_batch_normalization`.
- Documentation highlights pooling 0 as disabled; the implementation skips both 0
  and 1 (`p > 1`). Negative values also skip upstream, but the interface rejects them.
- The shared activation list includes `elup1` from keras3_tools and the compatible
  entries from the Keras 3.10 string registry. `threshold` requires extra arguments.
  The registry helpers `get`, `deserialize`, and `serialize` are excluded.
  `glu` halves the last dimension, which breaks downstream layer widths or
  changes the configured output shape in the pinned builders. See the
  [Keras 3.10 activation registry](https://github.com/keras-team/keras/blob/v3.10.0/keras/src/activations/__init__.py).
- U-Net convolutions use the same keras3_tools activation translator. The U-Net
  output and recurrent cell pass their activations directly to Keras and exclude
  `elup1`.
  U-Net refinement uses the decoder padding and supports stride-1 convolution
  and max pooling. See [U-Net configuration](UNET_CONFIGURATION.md).
  See [Recurrent Neural Network configuration](RNN_CONFIGURATION.md) for the
  recurrent convolution and pooling rules.
- Upstream CNN currently ignores input dropout (the implementation is commented
  out) and input batch normalization (passed via unused kwargs). The form explains
  this. Input dropout and hidden-layer dropout default to blank.
- Global max pooling, bias, kernel initialization and input dtype inference are
  internal builder settings without CNN parser options.
- The regularizer helper calls `keras.regularizers.l1l2` when both L1 and L2 are
  supplied. The interface's existing installed-version compatibility guard is also
  applied to CNN, which uses the same helper. Verify against the target Keras
  version before relaxing this rule.

## Verification

The tests cover direct generator validation, exact text, supported CNN ranks and
choices, pooling and stride boundaries, spatial collapse, mismatched lists,
malformed forms, preserved drafts, Review downloads, and FC isolation. The
argparse fixture checks serialization. Browser tests use the real Zero2Neuro
parser. Model checks on Keras 3.10.0 and TensorFlow 2.18.0 exercised the new
options and confirmed layer order and intermediate shapes with both padding
modes for numeric 1D, 2D, and 3D CNNs and tokenized 1D CNNs.

The activation update exercised all shared choices through the pinned parser and
`NetworkBuilder`. All 465 Fully Connected and 1D, 2D, and 3D CNN test cases
completed a forward pass and returned the configured output shape. Training
with compatible data and experiment settings requires separate verification.
