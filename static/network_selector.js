const networkType = document.getElementById("network_type");
const fullyConnectedFields = document.getElementById("fully-connected-fields");
const cnnFields = document.getElementById("cnn-fields");
const cnnStatus = document.getElementById("cnn-status");
const generateButton = document.getElementById("generate-button");
const tokenizer = document.getElementById("tokenizer");
const embedding = document.getElementById("embedding");

function updateNetworkType() {
    const isFullyConnected = networkType.value === "fully_connected";
    const isCnn = networkType.value === "cnn";
    const isSupported = isFullyConnected || isCnn;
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
    // CNNs also use a dense stack after global max pooling.
    fullyConnectedFields.hidden = !isSupported;
    fullyConnectedFields.disabled = !isSupported;
    // Retain CNN values when switching back to FC; the backend ignores them for FC.
    cnnFields.hidden = !isCnn;
    cnnStatus.hidden = !isCnn;
    generateButton.disabled = !isSupported;
    document.getElementById("input_shape").required = isSupported;
    document.getElementById("output_shape").required = isSupported;
    document.getElementById("fc-input-help").hidden = !isFullyConnected || tokenizer.checked;
    document.getElementById("token-input-help").hidden = !tokenizer.checked;
    document.getElementById("cnn-input-help").hidden = !isCnn || tokenizer.checked;
    const inputShape = document.getElementById("input_shape");
    if (tokenizer.checked) inputShape.placeholder = "1 (one string)";
    else if (embedded) inputShape.placeholder = "e.g. 20 (sequence length)";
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
for (const control of [networkType, tokenizer, embedding]) {
    control.addEventListener("change", onNetworkSettingsChange);
}

updateNetworkType();
