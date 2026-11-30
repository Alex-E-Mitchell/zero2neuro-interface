const networkType = document.getElementById("network_type");
const fullyConnectedFields = document.getElementById("fully-connected-fields");
const cnnFields = document.getElementById("cnn-fields");
const cnnStatus = document.getElementById("cnn-status");
const generateButton = document.getElementById("generate-button");
const tokenizer = document.getElementById("tokenizer");
const embedding = document.getElementById("embedding");
const rnnConvolution = document.getElementById("rnn_convolution");
const finalAveragePool = document.getElementById("rnn_pool_average_last");

function updateNetworkType() {
    const isFullyConnected = networkType.value === "fully_connected";
    const isCnn = networkType.value === "cnn";
    const isRnn = networkType.value === "rnn";
    const isSupported = isFullyConnected || isCnn || isRnn;
    const showConvolution = isCnn || (isRnn && rnnConvolution.checked);
    const standalone = isSupported && !isCnn && !tokenizer.checked;
    const embedded = tokenizer.checked || (standalone && embedding.checked);
    document.getElementById("standalone-embedding").hidden = !standalone;
    embedding.disabled = !standalone;
    document.getElementById("cnn-embedding-help").hidden = !isCnn || tokenizer.checked;
    const embeddingFields = document.getElementById("embedding-fields");
    embeddingFields.hidden = embeddingFields.disabled = !embedded;
    const tokenizerFields = document.getElementById("tokenizer-fields");
    tokenizerFields.hidden = tokenizerFields.disabled = !tokenizer.checked;
    document.getElementById("tokenizer_max_tokens").min = tokenizer.checked ? "2" : "1";
    fullyConnectedFields.hidden = !isSupported;
    fullyConnectedFields.disabled = !isSupported;
    // Hidden controls retain their values for browser drafts and POST re-renders.
    cnnFields.hidden = !(isCnn || isRnn);
    cnnStatus.hidden = !isCnn;
    document.getElementById("rnn-fields").hidden = !isRnn;
    document.getElementById("reverse-time-setting").hidden = !isRnn;
    document.getElementById("input-normalization-setting").hidden = isRnn;
    document.getElementById("input-dropout-setting").hidden = isRnn;
    document.getElementById("cnn-settings-title").hidden = !isCnn;
    document.getElementById("cnn-lists-help").hidden = !isCnn;
    document.getElementById("rnn-modules-title").hidden = !isRnn;
    document.getElementById("rnn-lists-help").hidden = !isRnn;
    document.getElementById("convolution-lists").hidden = !showConvolution;
    document.getElementById("convolution-activation-setting").hidden = !showConvolution;
    document.getElementById("convolution-padding-setting").hidden =
        !(showConvolution || (isRnn && finalAveragePool.value.trim()));
    generateButton.disabled = !isSupported;
    document.getElementById("input_shape").required = isSupported;
    document.getElementById("output_shape").required = isSupported;
    document.getElementById("fc-input-help").hidden = !isFullyConnected || tokenizer.checked;
    document.getElementById("token-input-help").hidden = !tokenizer.checked;
    document.getElementById("cnn-input-help").hidden = !isCnn || tokenizer.checked;
    document.getElementById("rnn-input-help").hidden = !isRnn || tokenizer.checked;
    document.getElementById("rnn-output-help").hidden = !isRnn;
    const inputShape = document.getElementById("input_shape");
    if (tokenizer.checked) inputShape.placeholder = "1 (one string)";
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
for (const control of [networkType, tokenizer, embedding, rnnConvolution]) {
    control.addEventListener("change", onNetworkSettingsChange);
}
finalAveragePool.addEventListener("input", updateNetworkType);

updateNetworkType();
