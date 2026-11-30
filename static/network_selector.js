const networkType = document.getElementById("network_type");
const fullyConnectedFields = document.getElementById("fully-connected-fields");
const cnnFields = document.getElementById("cnn-fields");
const cnnStatus = document.getElementById("cnn-status");
const generateButton = document.getElementById("generate-button");
const tokenizer = document.getElementById("tokenizer");
const embedding = document.getElementById("embedding");
const rnnConvolution = document.getElementById("rnn_convolution");
const finalAveragePool = document.getElementById("rnn_pool_average_last");
const unetRefinement = document.getElementById("unet_refinement");
const convFilters = document.getElementById("conv_number_filters");
const outputActivation = document.getElementById("output_activation");
const inactiveOutputActivation = document.getElementById("inactive_output_activation");
const eluPlusOneOutput = outputActivation.querySelector('option[value="elup1"]');
let wasUnet;

function updateNetworkType() {
    const isFullyConnected = networkType.value === "fully_connected";
    const isCnn = networkType.value === "cnn";
    const isRnn = networkType.value === "rnn";
    const isUnet = networkType.value === "unet";
    wasUnet = isUnet;
    const isSupported = isFullyConnected || isCnn || isRnn || isUnet;
    const showConvolution = isCnn || (isRnn && rnnConvolution.checked) || (isUnet && unetRefinement.checked);
    const useTokenizer = !isUnet && tokenizer.checked;
    const standalone = (isFullyConnected || isRnn) && !useTokenizer;
    const embedded = useTokenizer || (standalone && embedding.checked);
    document.getElementById("input-preprocessing-settings").hidden = isUnet;
    document.getElementById("standalone-embedding").hidden = !standalone;
    embedding.disabled = !standalone;
    document.getElementById("cnn-embedding-help").hidden = !isCnn || tokenizer.checked;
    const embeddingFields = document.getElementById("embedding-fields");
    embeddingFields.hidden = embeddingFields.disabled = !embedded;
    const tokenizerFields = document.getElementById("tokenizer-fields");
    tokenizerFields.hidden = tokenizerFields.disabled = !useTokenizer;
    document.getElementById("tokenizer_max_tokens").min = useTokenizer ? "3" : "1";
    fullyConnectedFields.hidden = !isSupported;
    fullyConnectedFields.disabled = !isSupported;
    // Hidden controls retain their values for browser drafts and POST re-renders.
    cnnFields.hidden = !(isCnn || isRnn || isUnet);
    cnnStatus.hidden = !isCnn;
    document.getElementById("rnn-fields").hidden = !isRnn;
    document.getElementById("reverse-time-setting").hidden = !isRnn;
    document.getElementById("input-normalization-setting").hidden = isRnn || isUnet;
    document.getElementById("input-dropout-setting").hidden = isRnn || isUnet;
    document.getElementById("cnn-settings-title").hidden = !isCnn;
    document.getElementById("cnn-lists-help").hidden = !isCnn;
    document.getElementById("rnn-modules-title").hidden = !isRnn;
    document.getElementById("rnn-lists-help").hidden = !isRnn;
    document.getElementById("convolution-lists").hidden = !showConvolution;
    document.getElementById("convolution-activation-setting").hidden = !showConvolution;
    document.getElementById("convolution-padding-setting").hidden =
        !(isUnet || showConvolution || (isRnn && finalAveragePool.value.trim()));
    for (const id of ["unet-fields", "unet-decoder-title", "unet-refinement-help", "unet-padding-label",
        "unet-decoder-help", "unet-regularization-title", "unet-regularization-help", "unet-input-help", "unet-output-help"]) {
        document.getElementById(id).hidden = !isUnet;
    }
    for (const id of ["batch-normalization-setting", "convolution-average-setting", "convolution-strides-setting",
        "conv-padding-label", "dense-settings-title", "dense-settings-help", "dense-units-setting",
        "dense-activation-setting", "dense-dropout-setting"]) {
        document.getElementById(id).hidden = isUnet;
    }
    eluPlusOneOutput.hidden = eluPlusOneOutput.disabled = isUnet;
    if (isUnet && outputActivation.value === "elup1") {
        inactiveOutputActivation.value = "elup1";
        outputActivation.value = "linear";
    }
    generateButton.disabled = !isSupported;
    document.getElementById("input_shape").required = isSupported;
    document.getElementById("output_shape").required = isSupported;
    document.getElementById("rnn_type").required = isRnn;
    for (const id of ["unet_number_filters", "unet_kernel_size", "unet_pool_size"]) {
        document.getElementById(id).required = isUnet;
    }
    const requiresConvLists = isCnn || (isUnet && unetRefinement.checked);
    convFilters.required = requiresConvLists;
    document.getElementById("conv_pool_size").required = requiresConvLists;
    document.getElementById("conv_kernel_size").required =
        requiresConvLists || (isRnn && rnnConvolution.checked && !!convFilters.value.trim());
    document.getElementById("fc-input-help").hidden = !isFullyConnected || tokenizer.checked;
    document.getElementById("token-input-help").hidden = !useTokenizer;
    document.getElementById("cnn-input-help").hidden = !isCnn || tokenizer.checked;
    document.getElementById("rnn-input-help").hidden = !isRnn || tokenizer.checked;
    document.getElementById("rnn-output-help").hidden = !isRnn;
    const inputShape = document.getElementById("input_shape");
    document.getElementById("output_shape").placeholder = isUnet ? "e.g. 3 channels" : "e.g. 1 or 10, 20";
    if (isUnet) inputShape.placeholder = "e.g. 64, 64, 3";
    else if (useTokenizer) inputShape.placeholder = "1 (one string)";
    else if (embedded) inputShape.placeholder = "e.g. 20 (sequence length)";
    else if (isRnn) inputShape.placeholder = "e.g. 20, 3";
    else inputShape.placeholder = isCnn ? "e.g. 128, 128, 3" : "e.g. 34";
}

function onNetworkSettingsChange() {
    updateNetworkType();
    // Results and errors belong to the previously submitted network type.
    for (const id of ["generated-config", "form-errors"]) {
        const element = document.getElementById(id);
        if (element) element.hidden = true;
    }
}
networkType.addEventListener("change", () => {
    const isUnet = networkType.value === "unet";
    if (isUnet !== wasUnet) {
        const previous = inactiveOutputActivation.value;
        inactiveOutputActivation.value = outputActivation.value;
        outputActivation.value = previous || (isUnet ? "linear" : "elup1");
    }
    onNetworkSettingsChange();
});
for (const control of [tokenizer, embedding, rnnConvolution, unetRefinement]) {
    control.addEventListener("change", onNetworkSettingsChange);
}
finalAveragePool.addEventListener("input", updateNetworkType);
convFilters.addEventListener("input", updateNetworkType);

updateNetworkType();
