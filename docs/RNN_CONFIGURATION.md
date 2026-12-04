# Recurrent Neural Network configuration

The Network page generates `--network_type=rnn` for the pinned Zero2Neuro v0.11.4
(`55638d7`) and keras3_tools v0.2.1 (`c7d63be`). The published RNN guide introduces
sequence handling and gives a sentiment example. The parser and builder define the
complete argument contract. The published example uses shape `[1]` for text, while
the example file also supplies the tokenizer and embedding settings that make that
shape usable. [Published RNN guide](https://symbiotic-computing-laboratory.github.io/zero2neuro/stable/docs/modules/networkbuilder/rnn.html) · [Sentiment example](https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/examples/sentiment140/demo_network_rnn.txt)

## Recurrent arguments

| Parser argument | Type and upstream default | Interface validation and behavior |
| --- | --- | --- |
| `rnn_type` | String, `None` | Required. Choose `simple`, `gru`, or `lstm`. |
| `rnn_filters` | Integer list (`nargs='*'`), `None` | One positive unit count per sequence-returning layer. Blank omits the list. Supply this list, positive final units, or both. |
| `rnn_filters_last` | Integer, `None` | A positive count adds a final recurrent layer that returns one vector. Explicit zero skips that layer and is serialized as zero. |
| `rnn_activation` | String, `tanh` | Controls the recurrent layer's main activation. Tanh is recommended for most recurrent layers and Sigmoid is another common choice. The shared list excludes `elup1`. GRU and LSTM keep their default gate activation. |
| `rnn_dropout` | Float, `None` (effective 0) | Recurrent-state dropout during training. Finite rate from 0 inclusive to 1 exclusive. |
| `rnn_L1_regularization` | Float, `None` | Non-negative finite coefficient for the recurrent kernel. Alias `rnn_l1`. |
| `rnn_L2_regularization` | Float, `None` | Non-negative finite coefficient for the recurrent kernel. Alias `rnn_l2`. |
| `rnn_unroll` | Flag, false | Unroll recurrent layers over the fixed time axis. |
| `rnn_pool_average_last` | Integer, `None` | Positive window and stride for average pooling after the sequence modules. Also applies when final recurrent units are blank. Blank skips the operation. |
| `rnn_reverse_time` | Flag, false | Reverse time after tokenization and embedding, before sequence modules. |

The generator uses canonical argument names. Lists use one integer per line,
scalars use `--name=value`, and enabled switches use bare flags. Optional
unspecified arguments are omitted. The form requires at least one actual recurrent
layer. The pinned regularizer helper calls the unavailable `keras.regularizers.l1l2`
when both recurrent penalties are supplied, even if one is zero. Choose either
recurrent L1 or recurrent L2. The dense and convolution penalty pair is validated
independently. [Parser](https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/src/parser.py) · [Argument reference](https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/docs/api/args_list.md) · [Regularizer helper](https://github.com/Symbiotic-Computing-Laboratory/keras3_tools/blob/c7d63be937a6889fd5b2b4cfe9caa34e0c715f95/src/fully_connected_tools.py)

## Shared inputs and outputs

| Mode | Input shape and behavior |
| --- | --- |
| Numeric | `[time steps, features per step]`, two positive integers. A scalar timeseries uses one feature per step. |
| Tokenized text | `[1]`, one string per example. Tokenization enables embedding. The tokenizer output sequence length determines the effective time axis. |
| Standalone embedding | `[time steps]`, a vector of integer token IDs. Set `tokenizer_max_tokens` and `embedding_dimensions`. The RNN builder selects Conv1D for either embedding mode. |

The shared text and embedding options keep their existing dependencies and
encoding constraints. Dense settings include `number_hidden_units`,
`hidden_activation`, `batch_normalization`, `dropout`, `L1_regularization`
and `L2_regularization`. Common L1 or L2 also applies to convolution kernels
and the input kernels of recurrent layers. The RNN builder ignores
`dropout_input` and `batch_normalization_input`. The Network form hides those
two controls in RNN mode and the generator omits the options.

`output_shape` and `output_activation` configure the dense output. Without a
final recurrent layer, enter a single output feature count. For example, input
`[12, 3]` with no pooling and output shape `[2]` produces `[12, 2]` per
example because the builder keeps the time axis. If downsampling leaves exactly
one time step, the builder can reshape that singleton time axis to a multi-axis
output. A final recurrent layer removes the time axis and permits any positive
output dimensions. [Shared preprocessing](NETWORK_INPUTS.md) · [Network builder](https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/src/network_builder.py)

## Optional convolution and pooling

Turn on **Configure Convolution and Pooling Modules** to edit the reused lists
and convolution activation:

| Argument | Type and behavior |
| --- | --- |
| `conv_number_filters` | Optional list of positive integers. Adds Conv1D to the corresponding modules. |
| `conv_kernel_size` | Positive integer list. Required when filters are supplied and must match their count. |
| `conv_strides` | Positive integer list matching the filter count. The parser defaults to `None`, which the RNN builder passes to Conv1D and Keras rejects. The interface writes a stride of 1 per convolution when left blank. |
| `conv_pool_average_size`, `conv_pool_size` | Optional lists of non-negative integers. Values 0 and 1 skip pooling at that position. Larger values use the specified window as stride. |
| `conv_activation` | String, `elu` by default. Uses the full shared activation list. |
| `conv_padding` | String, `valid` by default. Also supports `same`. Applies to the convolution, both per-module pools, and final average pooling. |
| `spatial_dropout` | Optional finite rate in `[0, 1)`, alias `sdropout`. Applied as input dropout in each recurrent layer and as spatial dropout after each sequence module's recurrent and convolution operations. Blank and zero skip dropout. |
| `conv_batch_normalization` | Flag, false. Normalizes after spatial dropout in each sequence module, including a recurrent-only or pooling-only module. Requires a sequence module. |

The pinned builder combines lists by position and continues through the longest
list. The recurrent, convolution and pooling lists may therefore have different
lengths. A missing position skips that operation. Kernel and stride lists match
their convolution filter list. A module runs average pooling, the recurrent layer
with sequence output, Conv1D, spatial dropout, batch normalization, then max
pooling. After the modules, the builder applies optional final average pooling,
the optional final recurrent layer, the dense stack, and the output layer. The
interface checks the effective time dimension after every pooling and
convolution window under either padding mode. [Pinned recurrent implementation](https://github.com/Symbiotic-Computing-Laboratory/keras3_tools/blob/c7d63be937a6889fd5b2b4cfe9caa34e0c715f95/src/cnn_tools.py)

## Examples

Numeric Simple RNN with one prediction per step. The per-example output is
`[12, 2]`.

```text
--network_type=rnn
--input_shape
12
3
--rnn_type=simple
--rnn_filters
8
--rnn_activation=tanh
--number_hidden_units
--hidden_activation=elu
--output_shape
2
--output_activation=linear
```

Tokenized GRU with one prediction per example. With a blank vocabulary,
Zero2Neuro learns it from the training data.

```text
--network_type=rnn
--input_shape
1
--tokenizer
--tokenizer_output_sequence_length=12
--embedding
--tokenizer_max_tokens=100
--embedding_dimensions=8
--rnn_type=gru
--rnn_filters
8
--rnn_activation=tanh
--rnn_filters_last=4
--rnn_pool_average_last=2
--conv_padding=valid
--number_hidden_units
--hidden_activation=elu
--output_shape
2
--output_activation=softmax
```

## Scope and verification

Training, dataset, optimizer, debugging, plugin and checkpoint options belong to
their existing workflows. Input dtype, GRU and LSTM gate activation, initializer
choices, masking, statefulness and bidirectional layers are internal Keras
settings or lack switches in the pinned Zero2Neuro parser. The recurrent builder
uses Conv1D and skips global max pooling. The interface exposes every recurrent
construction argument provided by the pinned parser.

Ten generated configurations passed the real parser, model construction, and
forward passes with Keras 3.10.0 and TensorFlow 2.18.0. Checks covered all three
cell types, numeric and preprocessed inputs, both output modes, and Conv1D with
pooling under both padding modes.
