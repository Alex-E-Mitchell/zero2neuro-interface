# Network Configuration final audit

## Result

The four Network architectures are ready for their final pull request against the established Zero2Neuro, keras3_tools, Keras, and TensorFlow pins. The audit traced 46 distinct architecture options from argparse declarations through the selected builder and into the layers that use them. All effective options within the documented four-architecture scope already had interface controls. The corrections address validation, field feedback, serialization, and browser behavior. The two known Experiment export failures still make the unfiltered Python and Chrome suites report a failure. [Argument matrix and upstream evidence](NETWORK_ARGUMENT_COVERAGE.md)

## Mentor requirements

| Area | Original requirement | Status and evidence |
| --- | --- | --- |
| General | One shared activation list | Satisfied. Dense, convolution, recurrent and U-Net selects derive from the same registry. |
| General | Exclude `threshold` | Satisfied. Keras resolves it, but the function requires two additional arguments. |
| General | Exclude `get` | Satisfied. Registry helper. |
| General | Exclude `deserialize` | Satisfied. Registry helper. |
| General | Exclude `serialize` | Satisfied. Registry helper. |
| General | Batch Normalization with the hidden layer settings | Available in Fully Connected Settings for FC, CNN and RNN. U-Net hides it. |
| General | Place input-related settings near Input Shape | Input Batch Normalization, input dropout, preprocessing and RNN time reversal sit in Input where applicable. The input normalization flag affects FC. CNN retains the control and serialization with an explanation of the pinned builder's behavior. RNN and U-Net hide the control. |
| General | Preserve beginner-friendly form and validation | Satisfied. Existing layout, help controls and linked validation summary remain. Required markers follow active architecture and module choices. |
| Fully Connected | All construction arguments exposed | Satisfied. The inventory includes the full dense and input settings. |
| Fully Connected | Implement all supported tokenization arguments | Satisfied. Text mode requires raw shape `[1]` and a valid vocabulary configuration. |
| Fully Connected | Implement all supported embedding arguments | Satisfied. Standalone mode requires a sequence length, vocabulary table capacity and embedding width. |
| Fully Connected | Include preprocessing options and enforce dependencies | Satisfied. Tokenization enables embedding and validates the sequence length, encoding options and vocabulary. The pinned runtime restricts UTF-16 and token capacity. |
| CNN | Match filter and kernel list lengths | Satisfied. Validation requires one kernel per filter. |
| CNN | Allow zero to disable max pooling | Satisfied. A single zero expands across the stack. |
| CNN | Match supplied per-layer pooling lists to layer count | Satisfied. Max and any supplied average-pool list follow the filter count, with the documented max-pool shorthand. |
| CNN | Dropout Rate and Input Dropout Rate blank by default | Satisfied. Both preserve explicit zero. Input Dropout has no effect in the pinned CNN builder. |
| CNN | Expose all applicable construction arguments | Satisfied. Includes stride, average pooling, spatial dropout and convolution batch normalization. |
| CNN | Support applicable tokenization and embedding | Satisfied with a pinned compatibility restriction. Text uses Conv1D and validation follows the tokenized sequence length. Standalone embedding produces an incompatible rank. |
| RNN | Offer RNN alongside Fully Connected and CNN | Satisfied. RNN is a distinct architecture choice. |
| RNN | Expose all applicable recurrent construction arguments | Satisfied. All ten recurrent arguments are covered, with the pinned guard against supplying two recurrent penalties. |
| RNN | Support Simple RNN, GRU and LSTM | Satisfied. All three built and ran under the pinned environment. |
| RNN | Reuse shared network and preprocessing options | Satisfied with pinned compatibility restrictions. Numeric, tokenized and integer-embedded inputs work. Recurrent activations exclude ELU+1 and the two unused input-only controls are hidden. |
| U-Net | Add U-Net as the fourth architecture | Satisfied. Verified 1D, 2D and 3D spatial inputs. |
| U-Net | `unet_activation` | Satisfied. Shared registry includes ELU and translated ELU+1. |
| U-Net | `unet_kernel_size` | Satisfied. One size expands into the integer list required by the builder. |
| U-Net | `unet_padding` | Satisfied. Encoder supports Same and Valid. |
| U-Net | Filter count per level | Satisfied. Exports `unet_number_filters`, the accepted plural name. |
| U-Net | `unet_pool_size` | Satisfied. Disabled pooling exports as integer zero. |
| U-Net | `skip_type` | Satisfied. Concat is the form default and Add is available. Checks match the expected skip merge. |
| U-Net refinement | `conv_activation` | Satisfied. Shared registry includes ELU+1. |
| U-Net refinement | `conv_kernel_size` | Satisfied. Supports a shared size or one per refinement layer. |
| U-Net refinement | `conv_padding` | Satisfied. Visible and exported even with refinement off because it determines decoder padding. |
| U-Net refinement | `conv_number_filters` | Satisfied. Positive filter count per layer. |
| U-Net refinement | `conv_pool_size` | Satisfied. Matches filter count after expanding a single zero. |

## Confirmed corrections

- Text tokenization requires at least three token slots. Capacity two previously passed local validation and the actual upstream parser and builder. Vocabulary adaptation then failed with an empty lookup table. Capacity three worked with both a learned token and a fixed token. Standalone integer embedding still accepts capacity one.
- A stale draft could restore `elup1` into the U-Net output select. The selector now restores Linear for U-Net and preserves ELU+1 for the other modes.
- CNN and U-Net required controls and the RNN layer type now carry required attributes in active modes. The RNN convolution kernel becomes required when its optional filter list has a value. Browser draft restore updates these states.
- A multidimensional FC input, invalid dropout values and simultaneous common L1/L2 penalties now get linked field errors. The generator rejects non-boolean normalization flag values instead of treating truthy strings as enabled switches.
- U-Net always exports the active decoder padding, including the previously implicit `valid` default. The no-refinement regression also verifies that spatial dropout and batch normalization remain effective export settings and that stale refinement arguments are omitted.
- CNN input dropout and input normalization help now describes the pinned no-effect behavior at each control. Shared pooling and RNN output help describe their architecture-specific rules. Copy Config reads the preview text verbatim, including the trailing newline.

No additional applicable parser argument names were missing. The matrix records aliases and separates construction options from compilation, execution, data, plugins, checkpoint loading, and builder internals.

## End-to-end checks

- Local validation checks shapes, preprocessing dependencies, finite scalar ranges, layer-list relationships and relevant architecture choices. Direct form tests verify errors and preservation of the previous valid saved configuration. Inactive controls remain in browser drafts and the generator omits inactive architecture arguments.
- Browser workflows cover switching through all four modes, reload, clearing the Network draft, optional convolution/refinement, and validation feedback. The added Chrome test checks unique DOM IDs on the generated page and compares the exact preview string with the clipboard API payload. Existing workflows compare preview text against individual Review downloads and ZIP entries. Review names the first file `network_1.txt` and numbers additional configurations.
- HTTP validation uses the real Zero2Neuro parser when `NEURO_REPOSITORY_PATH` points at the checkout. The upstream builder's runtime instead expects that variable to point at the parent directory containing `zero2neuro` and `keras3_tools`. Model probes used the actual configuration generator, file parser, compatibility checks and `NetworkBuilder.args2model`.
- Regression runs used the existing test dependencies and installed Chrome. Dependencies and upstream source were preserved. Git comparison confirmed that the inspected parser, builder, Network Builder docs and keras3_tools source matched the pins. The upstream checkout already contained a local edit in the unrelated XOR Experiment example.

| Suite | Result | Known failure |
| --- | --- | --- |
| `python -m pytest python/tests -q` | 324 passed, 815 subtests passed, 1 failed | `test_mae_loss_is_retained_and_exported_without_enabling_a_metric` gets HTTP 404 on the Experiment export. |
| `node --test python/tests/*.test.js` | 20 passed, 0 failed | None. |
| `python -m pytest tests/browser -q --browser-channel chrome` | 13 passed, 1 failed | `test_mae_loss_preview_and_export` waits for the missing `Download experiment.txt` link. |

## Actual upstream model verification

Sixteen generated configurations were parsed from actual files, constructed, and forwarded successfully across the audit. Eleven were executed during completion and five additional RNN combinations were executed before the interruption. The shapes below include a batch size of two. Completion probes asserted finite outputs and called models with `training=True` to exercise dropout and normalization paths. Training, gradient updates, and end-to-end dataset execution were outside these checks.

| Configuration | Output shape |
| --- | --- |
| FC numeric, two hidden layers, both normalization controls, both dropouts and L1 | `(2, 2)` |
| FC learned tokenization and embedding at capacity three | `(2, 2)` |
| FC standalone integer embedding, L2 and multidimensional output | `(2, 2, 2)` |
| CNN numeric 1D, two layers, average pooling, explicit strides, disabled max pooling, spatial dropout and convolution normalization | `(2, 2)` |
| CNN numeric 2D, max pooling, ELU+1 convolution and legacy input flags | `(2, 2)` |
| CNN numeric 3D, disabled max pooling and spatial dropout | `(2, 2)` |
| CNN fixed text vocabulary at capacity three, with Conv1D | `(2, 2)` |
| RNN GRU with final recurrent layer, Conv1D, inferred stride, positional and final pools | `(2, 2)` |
| Simple RNN, sequence output, reverse time, unroll, recurrent and common penalties, dropout and module normalization | `(2, 13, 2)` |
| GRU sequence output with two recurrent layers, one Conv1D and three pooling positions | `(2, 2, 2)` |
| LSTM singleton time axis reshaped to a multidimensional output | `(2, 2, 3)` |
| Tokenized GRU, vocabulary adaptation, final-only recurrent layer and stride-2 convolution | `(2, 2)` |
| Integer-embedded LSTM with sequence and final layers and independent penalties | `(2, 3, 2)` |
| U-Net 1D, Concat, no refinement, ELU+1 internal activation and both spatial controls | `(2, 12, 2)` |
| U-Net 2D, Add, two refinement layers, max pooling and ELU+1 refinement | `(2, 4, 4, 2)` |
| U-Net 3D, Valid decoder, no refinement, disabled downsampling and L2 | `(2, 6, 6, 6, 2)` |

Local rejection probes covered capacity two, CNN spatial collapse, U-Net output ELU+1 and incompatible Add skip channels. Direct builder probes confirmed failures after parser acceptance for standalone CNN embedding (Conv3D receives a rank-three tensor), U-Net output ELU+1, mismatched Add skip channels, recurrent ELU+1, combined recurrent penalties including zero, and an RNN multi-axis reshape with multiple remaining time steps. On the CNN 2D probe, the input dropout and input batch normalization options produced neither layer.

## Generated network.txt examples

These are four of the actual generator outputs used in the runtime checks.

### Fully Connected

```text
--network_type=fully_connected
--input_shape
5
--number_hidden_units
6
4
--hidden_activation=elu
--batch_normalization
--batch_normalization_input
--dropout=0.2
--dropout_input=0.1
--L1_regularization=0.001
--output_shape
2
--output_activation=elup1
```

### CNN

```text
--network_type=cnn
--input_shape
16
2
--conv_number_filters
4
3
--conv_kernel_size
3
1
--conv_pool_size
0
0
--conv_pool_average_size
2
0
--conv_strides
2
1
--conv_padding=valid
--conv_activation=elu
--conv_batch_normalization
--spatial_dropout=0.2
--number_hidden_units
6
4
--hidden_activation=elu
--output_shape
2
--output_activation=elup1
```

### RNN

```text
--network_type=rnn
--input_shape
12
2
--rnn_type=gru
--rnn_filters
4
--rnn_activation=tanh
--rnn_filters_last=3
--rnn_pool_average_last=2
--conv_number_filters
3
--conv_kernel_size
3
--conv_pool_size
0
--conv_pool_average_size
0
2
--conv_strides
1
--conv_padding=valid
--conv_activation=elu
--number_hidden_units
6
4
--hidden_activation=elu
--output_shape
2
--output_activation=elup1
```

### U-Net

```text
--network_type=unet
--input_shape
12
1
--unet_number_filters
3
3
--unet_kernel_size
3
3
--unet_pool_size
2
0
--unet_activation=elup1
--unet_padding=same
--skip_type=concat
--conv_padding=same
--conv_batch_normalization
--spatial_dropout=0.2
--output_shape
2
--output_activation=linear
```

## Changed files

- Form and generator logic in `app.py`, `python/network_form.py`, `python/input_preprocessing.py` and `python/config_generator.py`.
- Interface behavior and help in `static/network_selector.js` and `templates/network.html`, `templates/network_preprocessing.html`, `templates/network_recurrent.html` and `templates/network_unet.html`.
- Regression coverage in `python/tests/network_selector.test.js`, `python/tests/test_config_generator.py`, `python/tests/test_form_feedback.py`, `python/tests/test_input_preprocessing.py`, `python/tests/test_unet_configuration.py` and `tests/browser/test_workflow.py`.
- Guide updates in `README.md`, `docs/NETWORK_INPUTS.md` and `docs/UNET_CONFIGURATION.md`. The [argument matrix](NETWORK_ARGUMENT_COVERAGE.md) and this report are new.

## Remaining limitations

The two Experiment failures are the only observed test failures. Compatibility guardrails remain for encoding and token data, combined L1/L2, architecture-specific ELU+1, spatial shapes and list sizes. Padding is limited to the documented Same and Valid modes. U-Net offers the two mentor-specified skip modes and uses the pinned builder's supported refinement operations. Network-file acceptance and successful forward passes were verified using representative configurations. Dataset compatibility and actual training depend on the downstream workflow. [Exclusions and compatibility decisions](NETWORK_ARGUMENT_COVERAGE.md#excluded-options-and-compatibility-decisions)
