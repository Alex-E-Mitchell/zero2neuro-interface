// Run with: node --test python/tests/network_selector.test.js
// Execute the production script against a small DOM fixture; no browser packages needed.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const script = fs.readFileSync(path.join(__dirname, "../../static/network_selector.js"), "utf8");

function page(initialType, includeResult = true) {
    const elements = Object.fromEntries([
        "network_type", "fully-connected-fields", "cnn-fields", "cnn-status", "generate-button",
        "input_shape", "output_shape", "fc-input-help", "cnn-input-help",
        "tokenizer", "embedding", "standalone-embedding", "embedding-fields", "tokenizer-fields",
        "cnn-embedding-help", "token-input-help", "tokenizer_max_tokens",
        "conv_number_filters", "conv_kernel_size", "conv_pool_size", "conv_padding", "conv_activation",
        "rnn-fields", "rnn-input-help", "rnn-output-help", "rnn_type", "rnn_convolution", "rnn_pool_average_last",
        "reverse-time-setting", "input-normalization-setting", "input-dropout-setting",
        "cnn-settings-title", "cnn-lists-help", "rnn-modules-title", "rnn-lists-help",
        "convolution-lists", "convolution-activation-setting", "convolution-padding-setting",
        "unet_refinement", "output_activation", "inactive_output_activation",
        "input-preprocessing-settings", "unet-fields", "unet-decoder-title", "unet-refinement-help",
        "unet-padding-label", "unet-decoder-help", "unet-regularization-title", "unet-regularization-help",
        "unet-input-help", "unet-output-help", "batch-normalization-setting", "convolution-average-setting",
        "convolution-strides-setting", "conv-padding-label", "dense-settings-title", "dense-settings-help",
        "dense-units-setting", "dense-activation-setting", "dense-dropout-setting",
        "unet_number_filters", "unet_kernel_size", "unet_pool_size",
    ].map(id => [id, { hidden: false, disabled: false, required: false }]));
    elements.network_type.value = initialType;
    elements.input_shape.value = "34";
    elements.output_shape.value = "10, 20";
    elements.conv_number_filters.value = "8, 16";
    elements.conv_kernel_size.value = "3, 3";
    elements.conv_pool_size.value = "0, 2";
    elements.conv_padding.value = "same";
    elements.conv_activation.value = "relu";
    const eluOption = {};
    elements.output_activation.querySelector = () => eluOption;
    elements.output_activation.value = initialType === "unet" ? "linear" : "elup1";
    elements.inactive_output_activation.value = "";
    // Child controls retain their values when their fieldset is hidden/disabled.
    const hiddenUnits = { value: "64, 32" };
    const normalization = { checked: true };
    elements["fully-connected-fields"].children = [hiddenUnits, normalization];
    if (includeResult) {
        elements["generated-config"] = { hidden: false };
        elements["form-errors"] = { hidden: false };    
    }
    const changes = {};
    elements.rnn_pool_average_last.value = "";
    elements.rnn_pool_average_last.addEventListener = (event, callback) => {
        assert.equal(event, "input");
        changes.pool = callback;
    };
    elements.conv_number_filters.addEventListener = (event, callback) => {
        assert.equal(event, "input");
        changes.filters = callback;
    };
    for (const id of ["network_type", "embedding", "tokenizer", "rnn_convolution", "unet_refinement"]) {
        elements[id].checked = false;
        elements[id].addEventListener = (event, callback) => {
            assert.equal(event, "change");
            changes[id] = callback;
        };
    }
    vm.runInNewContext(script, { document: { getElementById: id => elements[id] ?? null } });
    return { elements, eluOption, hiddenUnits, normalization, filters(value) {
        elements.conv_number_filters.value = value;
        changes.filters();
    }, pool(value) {
        elements.rnn_pool_average_last.value = value;
        changes.pool();
    }, toggle(id, checked) {
        elements[id].checked = checked;
        changes[id]();
    }, select(type) {
        elements.network_type.value = type;
        changes.network_type();
    } };
}

test("U-Net preserves per-mode activation, refinement and hidden preprocessing drafts", () => {
    const { elements, eluOption, select, toggle } = page("fully_connected");
    toggle("tokenizer", true);
    select("unet");
    assert.equal(elements["unet-fields"].hidden, false);
    assert.equal(elements["input-preprocessing-settings"].hidden, true);
    assert.equal(elements["dense-units-setting"].hidden, true);
    assert.equal(elements["convolution-padding-setting"].hidden, false);
    assert.equal(elements["convolution-lists"].hidden, true);
    assert.equal(elements.output_activation.value, "linear");
    assert.equal(eluOption.disabled, true);
    elements.output_activation.value = "softmax";
    toggle("unet_refinement", true);
    assert.equal(elements["convolution-lists"].hidden, false);
    assert.equal(elements["convolution-strides-setting"].hidden, true);
    assert.equal(elements["convolution-average-setting"].hidden, true);
    select("rnn");
    assert.equal(elements.output_activation.value, "elup1");
    assert.equal(eluOption.disabled, false);
    assert.equal(elements.tokenizer.checked, true);
    assert.equal(elements["unet-fields"].hidden, true);
    select("unet");
    assert.equal(elements.output_activation.value, "softmax");
    assert.equal(elements["convolution-lists"].hidden, false);
});

test("RNN switches module visibility and shares padding with final pooling", () => {
    const { elements, filters, pool, select, toggle } = page("rnn");
    assert.equal(elements["rnn-fields"].hidden, false);
    assert.equal(elements["input-dropout-setting"].hidden, true);
    assert.equal(elements["convolution-lists"].hidden, true);
    assert.equal(elements["convolution-padding-setting"].hidden, true);
    pool("2");
    assert.equal(elements["convolution-padding-setting"].hidden, false);
    toggle("rnn_convolution", true);
    assert.equal(elements["convolution-lists"].hidden, false);
    assert.equal(elements.rnn_type.required, true);
    assert.equal(elements.conv_kernel_size.required, true);
    filters("");
    assert.equal(elements.conv_kernel_size.required, false);
    toggle("embedding", true);
    assert.equal(elements.input_shape.placeholder, "e.g. 20 (sequence length)");
    select("cnn");
    assert.equal(elements["rnn-fields"].hidden, true);
    assert.equal(elements.rnn_type.required, false);
    assert.equal(elements.conv_kernel_size.required, true);
    assert.equal(elements["input-dropout-setting"].hidden, false);
    assert.equal(elements.embedding.disabled, true);
    select("rnn");
    assert.equal(elements["convolution-lists"].hidden, false);
    assert.equal(elements["embedding-fields"].hidden, false);
});

test("preprocessing controls follow tokenizer, standalone embedding and network type", () => {
    const { elements, toggle, select } = page("fully_connected");
    assert.equal(elements["tokenizer-fields"].disabled, true);
    assert.equal(elements["embedding-fields"].disabled, true);
    toggle("embedding", true);
    assert.equal(elements["embedding-fields"].disabled, false);
    select("cnn");
    assert.equal(elements.embedding.disabled, true);
    assert.equal(elements["embedding-fields"].disabled, true);
    toggle("tokenizer", true);
    assert.equal(elements["tokenizer-fields"].hidden, false);
    assert.equal(elements["embedding-fields"].disabled, false);
    assert.equal(elements.tokenizer_max_tokens.min, "3");
    toggle("tokenizer", false);
    select("fully_connected");
    assert.equal(elements.embedding.checked, true);
    assert.equal(elements["embedding-fields"].hidden, false);
    assert.equal(elements.tokenizer_max_tokens.min, "1");
});

function assertMode(elements, isFullyConnected) {
    assert.equal(elements["fully-connected-fields"].hidden, false);
    assert.equal(elements["fully-connected-fields"].disabled, false);
    assert.equal(elements["cnn-fields"].hidden, isFullyConnected);
    assert.equal(elements["cnn-status"].hidden, isFullyConnected);
    // Hidden CNN draft values are submitted with FC forms, so an error does not erase them.
    assert.equal(elements["cnn-fields"].disabled, false);
    assert.equal(elements["generate-button"].disabled, false);
    assert.equal(elements.input_shape.required, true);
    assert.equal(elements.output_shape.required, true);
    assert.equal(elements.input_shape.hidden, false);
    assert.equal(elements.output_shape.hidden, false);
    assert.equal(elements["fc-input-help"].hidden, !isFullyConnected);
    assert.equal(elements["cnn-input-help"].hidden, isFullyConnected);
    assert.equal(elements.input_shape.placeholder, isFullyConnected ? "e.g. 34" : "e.g. 128, 128, 3");
}

test("switch FC to CNN and back, preserving values and hiding stale output", () => {
    const view = page("fully_connected");
    assertMode(view.elements, true);
    assert.equal(view.elements["generated-config"].hidden, false);
    view.select("cnn");
    assertMode(view.elements, false);
    assert.equal(view.elements["generated-config"].hidden, true);
    assert.equal(view.elements["form-errors"].hidden, true);    
    view.select("fully_connected");
    assertMode(view.elements, true);
    assert.equal(view.elements.input_shape.value, "34");
    assert.equal(view.elements.output_shape.value, "10, 20");
    assert.equal(view.hiddenUnits.value, "64, 32");
    assert.equal(view.normalization.checked, true);
    assert.equal(view.elements["generated-config"].hidden, true);
});

test("initialize a server-rendered CNN selection and switch back without results", () => {
    const view = page("cnn", false);
    assertMode(view.elements, false);
    view.select("fully_connected");
    assertMode(view.elements, true);
});

test("crafted unknown client selection cannot enable generation", () => {
    const view = page("fully_connected", false);
    view.select("unknown");
    assert.equal(view.elements["generate-button"].disabled, true);
    assert.equal(view.elements["fully-connected-fields"].disabled, true);
    assert.equal(view.elements["cnn-fields"].hidden, true);
    assert.equal(view.elements["cnn-status"].hidden, true);
});

test("CNN draft and multidimensional input survive switching to FC and back", () => {
    const view = page("cnn", false);
    view.elements.input_shape.value = "128, 128, 3";
    view.select("fully_connected");
    assertMode(view.elements, true);
    view.select("cnn");
    assertMode(view.elements, false);
    assert.equal(view.elements.input_shape.value, "128, 128, 3");
    assert.equal(view.elements.conv_number_filters.value, "8, 16");
    assert.equal(view.elements.conv_kernel_size.value, "3, 3");
    assert.equal(view.elements.conv_pool_size.value, "0, 2");
    assert.equal(view.elements.conv_padding.value, "same");
    assert.equal(view.elements.conv_activation.value, "relu");
});
