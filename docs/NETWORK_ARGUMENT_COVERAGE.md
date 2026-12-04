# Network argument coverage

The audit covers new-model construction for Fully Connected (FC), CNN, RNN, and U-Net in Zero2Neuro v0.11.4 at `55638d7eab68e8dc1a173af15f567ba607a383d2` and keras3_tools v0.2.1 at `c7d63be937a6889fd5b2b4cfe9caa34e0c715f95`. Runtime verification used Keras 3.10.0 and TensorFlow 2.18.0. The 46 distinct architecture arguments below cover the effective parser-to-builder inputs and two legacy CNN inputs that reach the builder but have no effect.

The parser declarations establish spellings, cardinality and defaults. The dispatch calls and layer implementations establish which arguments actually affect a model. The Zero2Neuro documentation tree supplied the same Network Builder pages as the stable navigation. The public index loaded, and the leaf pages returned cache misses during the audit. Their pinned Markdown sources supplied the page contents. [Stable documentation][stable] · [Pinned Network Builder pages][builder-docs] · [Argument reference][args] · [Parser][parser] · [Dispatch][dispatch]

I compared the Fully Connected and CNN guides and schema details, the recurrent and preprocessing guides, and the builder overview, tutorial and supplementary pages against the implementations. The official XOR, amino-acid CNN and recurrent, Sentiment140 and Chesapeake Bay example files confirmed argument-file conventions and actual combinations. The parser resolves discrepancies such as `conv_pool_average_size` versus the CNN schema's reversed name, the scalar pooling and strides in some prose versus integer lists, `embedding_dimensions` versus the informal `embedding_dims`, and `unet_number_filters` versus the mentor's singular spelling. [XOR][xor] · [Amino CNN][amino-cnn] · [Amino RNN][amino-rnn] · [Sentiment140 GRU][sentiment] · [Chesapeake Bay][chesapeake]

## How to read the matrix

- All listed parser options use optional flags in the argparse sense. **Required** below means model construction or the interface needs an explicit value. **Conditional** means a dependency activates the control. Interface policy is identified where it differs from the parser or builder.
- **Scalar** exports as `--name=value`. **Flag** exports as bare `--name` when enabled. **List** exports the option on its own line and each value on a following line. `+` means one or more parser values and `*` permits a bare option. Optional blanks are omitted unless the row states an exception.
- **Yes** under GUI / validation means the control is available in the indicated modes, and its applicable constraints are checked in HTTP form handling or the generator. **Conditional** means validation and serialization follow the same mode dependency. The browser shows active required fields and input ranges. Flask deliberately handles form submission with `novalidate` so it can return a linked error summary in one response.
- Test references identify the suite exercising the row's applicable behavior. They do not imply that each value was built and executed as a distinct model.

## Shared network arguments

| Exported upstream name and parser alias | Consumption | Parser type / cardinality / default | Requirement and constraints | GUI / validation | Serialization | Tests and upstream evidence |
| --- | --- | --- | --- | --- | --- | --- |
| `network_type` | All, dispatch | str scalar, `None` | Required. Four built-in choices in scope. FC is the form default. Older POST clients may omit the selector. | Yes | Scalar | [Form][form], [parser integration][integration], [dispatch][dispatch] |
| `input_shape` / `input_shape0` | All | int list +, `[10]` | Explicit positive shape. FC uses one dimension. Numeric CNN and U-Net take 1–3 spatial dimensions and channels. Numeric RNN takes time and features. Text requires `[1]`; integer embedding takes one sequence length. | Yes | Canonical list | [Form][form], [text][text-tests], [FC][fc], [CNN/RNN][cnn-rnn], [U-Net][unet] |
| `output_shape` / `output_shape0` | All | int list +, `[10]` | Explicit positive shape. FC/CNN allow multidimensional outputs. RNN sequence outputs keep time; multidimensional target requires a final recurrent layer or one remaining step. U-Net uses the last dimension as channels and verifies any supplied spatial dimensions. | Yes | Canonical list | [Generator][generator], [RNN tests][rnn-tests], [U-Net tests][unet-tests], [dispatch][dispatch] |
| `number_hidden_units` | FC, CNN, RNN | int list *, `None` | Optional layer list of positive widths. Omission upstream supplies `None` to an iterator. The form permits zero hidden layers. | Yes | Bare list option when empty | [Generator][generator], [FC dense stack][fc], [CNN/RNN][cnn-rnn] |
| `hidden_activation` | FC, CNN, RNN | str scalar, `elu` | Shared registry, including ELU+1. Form defaults to ELU and expects a supported selection. | Yes | Scalar | [Form][form], [FC translator][fc], [CNN/RNN][cnn-rnn] |
| `output_activation` | All | str scalar, `None` (linear effective) | Shared registry. Legacy form default is ELU+1 for FC/CNN/RNN. U-Net resolves activation through Keras directly and defaults to Linear in the form. | Yes | Scalar when selected; U-Net generator accepts omission | [Form][form], [U-Net tests][unet-tests], [FC translator][fc], [U-Net output][unet] |
| `batch_normalization` | FC, CNN, RNN | bool flag, false | Optional. Dense modules and normalization before output. Control sits in Fully Connected Settings with the hidden layer controls. | Yes | Flag | [Generator][generator], [FC][fc], [CNN/RNN][cnn-rnn] |
| `batch_normalization_input` | FC effective; CNN/RNN forwarded and ignored | bool flag, false | Optional. FC applies after any embedding and flattening. CNN control remains available for compatibility with an explicit no-effect explanation. Hidden for RNN and U-Net. | Yes for FC/CNN | Flag for FC/CNN | [Form][form], [generator][generator], [dispatch][dispatch], [FC][fc], [CNN/RNN][cnn-rnn] |
| `dropout` | FC, CNN, RNN | float scalar, `None` | Optional. Applies after hidden dense layers; finite rate in [0, 1). Default field blank. | Yes | Scalar, including zero | [Generator][generator], [FC dense stack][fc], [CNN/RNN][cnn-rnn] |
| `dropout_input` | FC effective; CNN/RNN forwarded and ignored | float scalar, `None` | Optional. FC applies before dense layers; finite rate in [0, 1). Default field blank. CNN retains export and explains no effect. Hidden for RNN and U-Net. | Yes for FC/CNN | Scalar for FC/CNN, including zero | [Form][form], [CNN tests][cnn-tests], [dispatch][dispatch], [FC][fc], [CNN/RNN][cnn-rnn] |
| `L1_regularization` / `l1` | All | float scalar, `None` | Optional non-negative finite kernel penalty. FC/CNN/RNN dense and output kernels; CNN/RNN convolution kernels; RNN input kernel; U-Net encoder and decoder. Select L1 or L2, including explicit zero. | Yes | Canonical scalar | [Form][form], [generator][generator], [regularizer helper][fc], [dispatch][dispatch] |
| `L2_regularization` / `l2` | All | float scalar, `None` | Same paths and constraint as L1. Pinned helper calls unavailable `keras.regularizers.l1l2` when both coefficients are present. | Yes | Canonical scalar | [Form][form], [generator][generator], [regularizer helper][fc], [dispatch][dispatch] |

## Preprocessing arguments

Tokenized text is supported by FC, CNN and RNN and automatically enables embedding. Standalone integer embedding is supported by FC and RNN. CNN selects an incompatible convolution rank for integer-only embedding. The U-Net branch forwards neither preprocessing switch. [Dispatch][dispatch] · [FC][fc] · [CNN/RNN][cnn-rnn]

| Exported upstream name | Consumption | Parser type / cardinality / default | Requirement and constraints | GUI / validation | Serialization | Tests and upstream evidence |
| --- | --- | --- | --- | --- | --- | --- |
| `tokenizer` | FC, CNN, RNN | bool flag, false | Optional text mode. Raw shape `[1]`, capacity, output sequence length and embedding width required. | Yes | Flag, with embedding | [Text tests][text-tests], [builder checks][checks] |
| `embedding` | FC, CNN with tokenizer, RNN | bool flag, false | Optional standalone in FC/RNN, implicit with tokenizer. Requires capacity and width. | Conditional | Flag | [Text tests][text-tests], [FC][fc], [CNN/RNN][cnn-rnn] |
| `tokenizer_max_tokens` | FC, CNN, RNN when embedding | int scalar, `None` | Conditional. Minimum 1 for integer-only embedding, 3 for text. Text reserves padding and OOV entries. The fixed vocabulary must fit. | Conditional | Scalar | [Text tests][text-tests], [builder checks][checks], [Keras vectorization][keras-text] |
| `tokenizer_standardize` | FC, CNN, RNN with tokenizer | str scalar, `lower_and_strip_punctuation` | Optional. Also accepts `lower` or `strip_punctuation`. Python callables and a Python `None` value are outside this string argument. | Conditional | Explicit scalar; default selection omits | [Text tests][text-tests], [parser][parser], [Keras vectorization][keras-text] |
| `tokenizer_split` | FC, CNN, RNN with tokenizer | str scalar, `whitespace` | Optional. `whitespace` or `character`. Character splitting uses UTF-8 and is disallowed with UTF-16. | Conditional | Explicit scalar; default selection omits | [Text tests][text-tests], [parser][parser], [Keras vectorization][keras-text] |
| `tokenizer_output_sequence_length` | FC, CNN, RNN with tokenizer | int scalar, `None` | Conditional positive integer. Sets effective spatial/time length for CNN and RNN validation. | Conditional | Scalar | [Text tests][text-tests], [CNN tests][cnn-tests], [RNN tests][rnn-tests], [builder checks][checks] |
| `tokenizer_vocabulary` | FC, CNN, RNN with tokenizer | str list +, `None` | Optional ordered distinct entries. Omit to learn. Reserve padding and `[UNK]`. Entries must round-trip the argument reader. UTF-16 fixed vocabulary is unsupported. Fixed non-ASCII entries use UTF-8. | Conditional | List, omitted when empty | [Text tests][text-tests], [parser][parser], [Keras vectorization][keras-text] |
| `tokenizer_encoding` | FC, CNN, RNN with tokenizer | str scalar, `utf-8` | Optional. UI offers UTF-8, ASCII, Latin-1/ISO-8859-1 and UTF-16. Non-ASCII Latin-1 uses learned vocabulary and whitespace splitting. UTF-16 is limited to learned vocabulary, whitespace splitting and one encoded word per input. | Conditional | Explicit scalar; default selection omits | [Text tests][text-tests], [Keras vectorization][keras-text], [input guide][input-guide] |
| `embedding_dimensions` | FC, CNN, RNN when embedding | int scalar, `None` | Conditional positive vector width. | Conditional | Scalar | [Text tests][text-tests], [builder checks][checks], [FC][fc] |

## Convolution and spatial arguments

| Exported upstream name and alias | Consumption | Parser type / cardinality / default | Requirement and constraints | GUI / validation | Serialization | Tests and upstream evidence |
| --- | --- | --- | --- | --- | --- | --- |
| `conv_number_filters` | CNN, RNN modules, U-Net refinement | int list +, `None` | Positive count per convolution. Required for CNN or enabled refinement; optional in RNN. | Conditional | List | [CNN tests][cnn-tests], [RNN tests][rnn-tests], [U-Net tests][unet-tests], [CNN/RNN][cnn-rnn] |
| `conv_kernel_size` | CNN, RNN modules, U-Net refinement | int list +, `None` | Positive windows matching filters. Single size expands for U-Net refinement. | Conditional | List | [CNN tests][cnn-tests], [RNN tests][rnn-tests], [U-Net tests][unet-tests], [CNN/RNN][cnn-rnn] |
| `conv_strides` | CNN, RNN modules | int list +, `None` | Optional positive list matching filters. CNN supplies unit stride upstream when omitted. RNN passes missing entries to Keras as `None`. U-Net refinement always uses unit stride. | Conditional | List; emit ones for RNN convolution if blank | [CNN tests][cnn-tests], [RNN tests][rnn-tests], [CNN/RNN][cnn-rnn], [U-Net][unet] |
| `conv_pool_average_size` | CNN, RNN modules | int list +, `None` | Optional. Matching CNN layer count; RNN list is positional and may differ. 0 and 1 skip. Average pooling runs first. | Conditional | List when supplied | [CNN tests][cnn-tests], [RNN tests][rnn-tests], [CNN/RNN][cnn-rnn] |
| `conv_pool_size` | CNN, RNN modules, U-Net refinement | int list +, `None` | Required for CNN and enabled U-Net refinement. 0 and 1 skip. For these stacks one 0 expands and supplied sizes match filters. RNN uses a positional list and treats one 0 as one entry. | Conditional | List, preserving zero | [CNN tests][cnn-tests], [RNN tests][rnn-tests], [U-Net tests][unet-tests], [CNN/RNN][cnn-rnn] |
| `conv_padding` | CNN, RNN convolution and pools, U-Net decoder and refinement | str scalar, `valid` | `valid` or `same`. Also applies to final RNN average pooling and the U-Net decoder with refinement off. | Conditional; always shown in U-Net | Scalar when relevant | [CNN tests][cnn-tests], [RNN tests][rnn-tests], [U-Net tests][unet-tests], [U-Net][unet] |
| `conv_activation` | CNN, RNN convolution, U-Net refinement | str scalar, `elu` | Shared registry, including translated ELU+1. RNN uses it only with convolution filters. | Conditional | Scalar when relevant | [CNN tests][cnn-tests], [RNN tests][rnn-tests], [U-Net tests][unet-tests], [CNN/RNN][cnn-rnn] |
| `spatial_dropout` / `sdropout` | CNN, RNN, U-Net | float scalar, `None` | Optional finite rate in [0, 1). RNN also passes it as input dropout to recurrent layers. U-Net applies it to its core and refinement. | Yes | Canonical scalar, including zero | [CNN tests][cnn-tests], [RNN tests][rnn-tests], [U-Net tests][unet-tests], [CNN/RNN][cnn-rnn], [U-Net][unet] |
| `conv_batch_normalization` | CNN, RNN, U-Net | bool flag, false | Normalizes sequence modules in RNN, including recurrent-only or pooling-only modules. Final-only RNN has no module to normalize. U-Net applies this to its core and refinement. | Yes | Flag | [CNN tests][cnn-tests], [RNN tests][rnn-tests], [U-Net tests][unet-tests], [CNN/RNN][cnn-rnn], [U-Net][unet] |

## Recurrent-only arguments

| Exported upstream name and alias | Consumption | Parser type / cardinality / default | Requirement and constraints | GUI / validation | Serialization | Tests and upstream evidence |
| --- | --- | --- | --- | --- | --- | --- |
| `rnn_type` | RNN | str scalar, `None` | Required. `simple`, `gru`, `lstm`. | Yes | Scalar | [RNN tests][rnn-tests], [dispatch][dispatch], [RNN stack][cnn-rnn] |
| `rnn_filters` | RNN | int list *, `None` | Optional list of positive sequence-returning widths. The form requires either this list or a positive final-layer width to build an actual RNN. | Yes | List when nonempty | [RNN tests][rnn-tests], [RNN stack][cnn-rnn] |
| `rnn_filters_last` | RNN | int scalar, `None` | Optional. Positive selects one output per sequence. Zero or omission skips final recurrent layer. | Yes | Scalar, including zero | [RNN tests][rnn-tests], [RNN stack][cnn-rnn] |
| `rnn_activation` | RNN | str scalar, `tanh` | Main layer activation. Shared activation options except ELU+1. GRU and LSTM use their default gate activation. | Yes | Scalar | [RNN tests][rnn-tests], [RNN stack][cnn-rnn], [Keras activations][keras-activations] |
| `rnn_dropout` | RNN | float scalar, `None` (effective 0) | Optional recurrent-state dropout in [0, 1), distinct from spatial dropout. | Yes | Scalar, including zero | [RNN tests][rnn-tests], [RNN stack][cnn-rnn] |
| `rnn_L1_regularization` / `rnn_l1` | RNN | float scalar, `None` | Optional non-negative finite recurrent-kernel penalty. Mutually exclusive with recurrent L2, including explicit zero. Independent of common penalty. | Yes | Canonical scalar | [RNN tests][rnn-tests], [regularizer helper][fc], [RNN stack][cnn-rnn] |
| `rnn_L2_regularization` / `rnn_l2` | RNN | float scalar, `None` | Same constraints as recurrent L1. | Yes | Canonical scalar | [RNN tests][rnn-tests], [regularizer helper][fc], [RNN stack][cnn-rnn] |
| `rnn_unroll` | RNN | bool flag, false | Optional. Unrolls fixed-length sequence computation. | Yes | Flag | [RNN tests][rnn-tests], [RNN stack][cnn-rnn] |
| `rnn_pool_average_last` | RNN | int scalar, `None` | Optional positive window and stride. Applies after sequence modules even if the final layer is absent. Uses shared convolution padding. | Yes | Scalar | [RNN tests][rnn-tests], [RNN stack][cnn-rnn] |
| `rnn_reverse_time` | RNN | bool flag, false | Optional. Reverses time after any preprocessing, before sequence modules. | Yes | Flag | [RNN tests][rnn-tests], [CNN/RNN][cnn-rnn] |

## U-Net-only arguments

| Exported upstream name | Consumption | Parser type / cardinality / default | Requirement and constraints | GUI / validation | Serialization | Tests and upstream evidence |
| --- | --- | --- | --- | --- | --- | --- |
| `unet_activation` | U-Net | str scalar, `elu` | Encoder and decoder convolution activation. Shared registry includes ELU+1. | Yes | Scalar | [U-Net tests][unet-tests], [U-Net stack][unet] |
| `unet_kernel_size` | U-Net | int list +, `None` | Required positive size per level. A single size expands to every level. Applies in both paths. | Yes | Expanded integer list | [U-Net tests][unet-tests], [dispatch][dispatch], [U-Net stack][unet] |
| `unet_padding` | U-Net | str scalar, `same` | Encoder convolution and max pooling accept `same` or `valid`. Decoder uses `conv_padding`. | Yes | Scalar | [U-Net tests][unet-tests], [U-Net stack][unet] |
| `unet_number_filters` | U-Net | int list +, `None` | Required positive channels per level. Parser spelling is plural. | Yes | List | [U-Net tests][unet-tests], [parser][parser], [U-Net stack][unet] |
| `unet_pool_size` | U-Net | int list +, `None` | Required non-negative sizes matching levels. 0 and 1 skip pooling and saving a skip. Factors >1 must jointly divide every original spatial input dimension. | Yes | List, preserving zero | [U-Net tests][unet-tests], [dispatch][dispatch], [U-Net stack][unet] |
| `skip_type` | U-Net | str scalar, `None` | Form uses `concat` by default and offers `add`. Concat requires equal spatial dimensions. Add uses singleton broadcasting. Omitted upstream means upsample without merging, outside the mentor's two form choices. | Yes | Explicit scalar | [U-Net tests][unet-tests], [U-Net stack][unet] |

## Per-architecture inventories

| Architecture | Exported inventory |
| --- | --- |
| Fully Connected (21) | All 12 shared rows and all 9 preprocessing rows, including standalone embedding. |
| CNN (30) | All 12 shared rows, including the two legacy input controls, all 9 preprocessing rows in text mode, and all 9 convolution and spatial rows. |
| RNN (38) | 10 shared rows (excludes input-only normalization and dropout), all 9 preprocessing rows, all 9 convolution and spatial rows, and all 10 recurrent rows. |
| U-Net (19) | 6 shared rows (type, both shapes, output activation, both common penalties), 6 U-Net rows, and 7 convolution and spatial rows (filters, kernel, max pool, padding, activation, spatial dropout and convolution batch normalization). |

Aliases refer to the same setting and are counted once. Optional and conditional fields are counted in the inventory even when a specific file omits them.

## Excluded options and compatibility decisions

| Classification | Options and reason |
| --- | --- |
| Compilation and training | `loss`, `metrics`, `metrics_weighted`, `learning_rate` (alias `lrate`) and `optimizer` reach all four builders' compile paths. They configure optimization and reporting rather than layers. `epochs`, `clipnorm`, the `early_stopping*` options and training and validation batch controls belong to Experiment or dataset execution. |
| Data and result handling | The `dataset_*`, `data_*`, `tabular_*`, `skl_*`, fold, reporting and output path options describe datasets, alternate scikit-learn workflows or result handling. Experiment naming, `cartesian_*`, `wandb*`, `note`, `report*`, `log_*` and render/save switches belong to execution or reporting. |
| Debugging, execution and checkpoints | `verbose` and `debug` reach error reporting and the model summary. `nogo`, `force`, CPU/GPU switches and thread settings control execution. `load_trained_model` and `checkpoint_model` branch around fresh construction when a model is available. `checkpoint_nepochs` controls checkpoint scheduling. |
| Plugins | `plugin_list`, `plugin_path` and `network_type=plugin` activate the plugin path. Plugin arguments are outside these four built-in architectures. |
| Parser-only or inactive for a branch | U-Net ignores text, embedding, dense and input-only settings, and skips refinement strides and average pooling. CNN and RNN ignore input-only dropout and batch normalization. Other branches ignore RNN-only or U-Net-only options. The old reference's `network-test` is a commented-out parser declaration. |
| Builder internals | Input dtype is inferred from preprocessing. Initializers, bias, layer names, flattening, global max pooling, recurrent gate activation, masking, statefulness and bidirectionality have no applicable parser switch. Keras data format is assumed to be channels-last, consistent with the interface and examples. |
| Activation restrictions | `threshold` resolves in Keras but needs extra parameters. `get`, `deserialize` and `serialize` are helpers. GLU halves an axis, conflicting with builder width or output assumptions. ELU+1 works through the upstream translator for dense and convolution layers, including U-Net internals and refinement. The two direct lookups, RNN cell and U-Net output, exclude it. [Keras registry][keras-activations] · [Translator][fc] |
| Shape, padding and list policy | Explicit positive shapes and non-negative pool sizes avoid malformed or silently ignored entries. CNN and U-Net refinement list matching avoids shortest-list truncation. The documented padding set is `same` and `valid`. Keras' Conv1D `causal` padding is outside that set and does not apply to the spatial ranks or pooling API used by the same control. |
| Text data and encoding | Vocabulary and sequence length are validated before export. Actual token distribution, character encoding, integer IDs, and dataset shape remain data-dependent. The form supports a documented encoding set and cannot validate token content absent the dataset. Python UTF-8 mode preserves non-ASCII fixed vocabulary when the upstream reader would otherwise use a non-UTF-8 locale. [Preprocessing guide][input-guide] |

## Verification result

The [final audit report](NETWORK_CONFIGURATION_AUDIT.md) records the original mentor checklist, runtime shapes, exact generated examples, regression suite results, and pull-request readiness.

[stable]: https://symbiotic-computing-laboratory.github.io/zero2neuro/stable/
[builder-docs]: https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/tree/55638d7eab68e8dc1a173af15f567ba607a383d2/docs/modules/networkbuilder
[args]: https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/docs/api/args_list.md
[parser]: https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/src/parser.py#L237-L304
[dispatch]: https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/src/network_builder.py#L90-L324
[checks]: https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/src/network_builder.py#L469
[fc]: https://github.com/Symbiotic-Computing-Laboratory/keras3_tools/blob/c7d63be937a6889fd5b2b4cfe9caa34e0c715f95/src/fully_connected_tools.py
[cnn-rnn]: https://github.com/Symbiotic-Computing-Laboratory/keras3_tools/blob/c7d63be937a6889fd5b2b4cfe9caa34e0c715f95/src/cnn_tools.py
[unet]: https://github.com/Symbiotic-Computing-Laboratory/keras3_tools/blob/c7d63be937a6889fd5b2b4cfe9caa34e0c715f95/src/unet_tools.py
[keras-activations]: https://github.com/keras-team/keras/blob/v3.10.0/keras/src/activations/__init__.py
[keras-text]: https://github.com/keras-team/keras/blob/v3.10.0/keras/src/layers/preprocessing/text_vectorization.py
[xor]: https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/examples/xor/network.txt
[amino-cnn]: https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/examples/amino/network_cnn.txt
[amino-rnn]: https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/examples/amino/network_rnn_complex.txt
[sentiment]: https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/examples/sentiment140/demo_network_gru.txt
[chesapeake]: https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/examples/chesapeake_bay/network_config.txt
[form]: ../python/tests/test_app.py
[generator]: ../python/tests/test_config_generator.py
[integration]: ../python/tests/test_parser_integration.py
[text-tests]: ../python/tests/test_input_preprocessing.py
[cnn-tests]: ../python/tests/test_cnn_configuration.py
[rnn-tests]: ../python/tests/test_rnn_configuration.py
[unet-tests]: ../python/tests/test_unet_configuration.py
[input-guide]: NETWORK_INPUTS.md
