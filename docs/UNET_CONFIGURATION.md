# U-Net configuration

The Network page exports `--network_type=unet` for Zero2Neuro v0.11.4
(`55638d7`) and keras3_tools v0.2.1 (`c7d63be`). The published documentation
lists U-Net as a supported architecture. The pinned parser, builder and
Chesapeake Bay example supply the argument and shape details. [Zero2Neuro documentation](https://symbiotic-computing-laboratory.github.io/zero2neuro/stable/) · [Parser](https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/src/parser.py) · [Argument reference](https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/docs/api/args_list.md) · [Network builder](https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/src/network_builder.py) · [Chesapeake Bay network example](https://github.com/Symbiotic-Computing-Laboratory/zero2neuro/blob/55638d7eab68e8dc1a173af15f567ba607a383d2/examples/chesapeake_bay/network_config.txt)

## U-Net arguments

| Parser argument | Type and parser default | Interface behavior |
| --- | --- | --- |
| `unet_number_filters` | Integer list (`nargs='+'`), `None` | Required. Enter one positive filter count per level, from shallowest to deepest. The parser uses the plural spelling. |
| `unet_kernel_size` | Integer list (`nargs='+'`), `None` | Required. Enter one positive size per level. The form expands a single size into a complete list before export. Each size applies to every spatial axis and to both encoder and decoder convolutions at that level. |
| `unet_pool_size` | Integer list (`nargs='+'`), `None` | Required. Enter one non-negative value per level. Zero and one skip downsampling and the corresponding skip connection. Larger values are the downsampling and upsampling factors. |
| `unet_activation` | String, `elu` | Uses the shared activation registry, including `elup1`. |
| `unet_padding` | String, `same` | Encoder convolutions and max pooling support `same` and `valid`. |
| `skip_type` | String, `None` | The form explicitly defaults to `concat`, as recommended by the mentor. `add` is also supported. The parser forwards its own `None` default and the decoder then upsamples without merging the skip. |

The Discord example uses `unet_number_filter` and lists with `None` for disabled
pooling. The pinned parser accepts `unet_number_filters` and integer pooling
values. The interface writes integers, with `0` as the disabled-pooling
convention. The helper's scalar kernel default does not broadcast through the
pinned builder. Exported files therefore contain a complete kernel list even
when the user enters one shared size. The form leaves the required lists blank
until the user supplies values.

## Input, output, and shared settings

- Numeric 1D, 2D and 3D inputs use one to three positive spatial dimensions followed by channels. For example, `[64, 64, 3]` describes a 2D input with three channels. The builder uses Keras channel ordering, and the interface validates channels-last shapes.
- The final convolution has a size-1 kernel and uses the last value of `output_shape` as its filter count. Enter the output channel count alone or the full shape after the decoder and refinement. The interface validates the full spatial shape because the builder itself reads only the last value.
- `output_activation` is optional in the parser. The form starts with Linear, which matches the builder's effective default. Keras resolves this activation directly, so `elup1` is available inside the U-Net and in refinement but unavailable at the output layer.
- `L1_regularization` and `L2_regularization` are optional non-negative coefficients for encoder and decoder kernels. The pinned helper can use either one, including explicit zero. Its combined L1/L2 constructor is unavailable in Keras 3.10. The refinement and final output convolutions receive neither coefficient.
- Tokenization, embedding, dense hidden layers, dense dropout, input dropout, ordinary batch normalization and input batch normalization are global options that the U-Net branch does not use. The form hides them in U-Net mode and preserves their drafts for other architectures. Compilation and training settings belong to the Experiment workflow.

## Decoder and optional CNN refinement

| Argument | Type and parser default | Application |
| --- | --- | --- |
| `conv_padding` | String, `valid` | Shared by the U-Net decoder and the optional refinement stack. Choose `same` to preserve decoder convolution sizes. This field remains visible with refinement off. |
| `spatial_dropout` | Float, `None` | Drops whole feature channels in the encoder, decoder and any refinement. Accepts finite rates from 0 inclusive to 1 exclusive. Blank omits the option and explicit zero is exported. Alias `sdropout`. |
| `conv_batch_normalization` | Flag, false | Normalizes the encoder, decoder and any refinement after spatial dropout. |
| `conv_number_filters` | Integer list, `None` | Enables refinement. Supply one positive filter count per layer. |
| `conv_kernel_size` | Integer list, `None` | Required for refinement. Supply one positive size per layer or enter a single size to expand. |
| `conv_pool_size` | Integer list, `None` | Required for refinement. Supply one non-negative size per layer. Zero and one skip pooling. A single zero expands across the stack. |
| `conv_activation` | String, `elu` | Uses the shared activation registry, including `elup1`. |

With refinement off, the interface omits the refinement lists and activation.
The file always includes the chosen decoder padding, including `valid` with
refinement off. Spatial dropout and convolution batch normalization still
configure the U-Net itself. The pinned builder omits `conv_pool_average_size`
and `conv_strides` from its U-Net call. Refinement uses stride 1 and max pooling,
with no average pooling or global max pooling.

## Spatial and skip validation

Each encoder level applies convolution, spatial dropout, batch normalization
and optional max pooling. The input's spatial dimensions must be divisible by
the product of all pooling factors greater than one. The encoder saves a skip
only at a pooled level. The decoder traverses levels in reverse and upsamples and
merges each saved skip before its convolution. Concatenation requires matching
spatial dimensions. Add accepts matching sizes or a size of one along any
merged axis, including channels. The validator checks the actual intermediate
shapes and rejects shrinking convolutions, pooling or skip merges that would
fail. Refinement runs after the decoder and can reduce the output resolution.
[Pinned U-Net implementation](https://github.com/Symbiotic-Computing-Laboratory/keras3_tools/blob/c7d63be937a6889fd5b2b4cfe9caa34e0c715f95/src/unet_tools.py)

## Examples

2D U-Net with one downsampling level, concat skips, three output channels, and
no additional refinement. The output shape is `[32, 16, 3]`.

```text
--network_type=unet
--input_shape
32
16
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
--unet_activation=elu
--unet_padding=same
--skip_type=concat
--conv_padding=same
--output_shape
3
--output_activation=softmax
```

To add a two-layer refinement stack to this example, add the options below. It
produces the spatial shape `[16, 8]` before the final three-channel convolution.
For `add` skips in this example, use the same filter count at both U-Net levels.

```text
--conv_number_filters
8
4
--conv_kernel_size
3
3
--conv_pool_size
0
2
--conv_activation=elu
```

## Verification

Ten generated configurations passed the real argument-file parser, model
construction and training-mode forward passes with Keras 3.10.0 and TensorFlow
2.18.0. The cases exercised 1D, 2D and 3D inputs, both skip modes, singleton
broadcasting for Add, valid padding, disabled pooling, and refinement. Browser
tests compared the preview with both Review download formats.
