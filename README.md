# Zero2Neuro Interface

A beginner-friendly web interface for creating configuration files for the [Zero2Neuro](https://github.com/Symbiotic-Computing-Laboratory/zero2neuro) deep neural network toolbox.

This project is developed as part of the CS4273 Capstone course. It provides guided forms for configuring neural networks, datasets, and training experiments without requiring users to manually write Zero2Neuro configuration arguments.

## Features

The Flask application currently provides five pages:

**Network:** Supports Fully Connected, CNN, RNN, and U-Net architectures, including architecture-specific settings and input preprocessing.

**Data:** Supports tabular, pickle, and TF-Dataset files; input, output, weight, and tag columns; tabular header and column options; five Fold Generators, including Group-by-File with a group number after each file name; fixed and cross-validation data sets; and the Numpy Arrays or Tensorflow Datasets representation.

**Experiment:** Provides options for loss functions, evaluation metrics, learning rate, epochs, early stopping, model saving, and report generation.

**Review:** Allows users to save multiple configurations, manage duplicates, remove unwanted configurations, and download individual files or ZIP archives. Previously saved configurations are preserved when a new submission fails validation.

**Information:** Provides information about Zero2Neuro, the application, and its development team.

## Validation

The interface uses built-in validation rules to check required fields, numeric ranges, supported arguments, and architecture-specific requirements.

python/parser_metadata.py provides utilities for extracting argument names, types, defaults, choices, and other metadata from an existing argparse.ArgumentParser.

python/parser_validator.py validates generated configuration arguments using Zero2Neuro's existing create_parser() function. This integration does not require modifications to the main Zero2Neuro repository.

If the external parser is unavailable, the interface continues using its built-in validation rules.

Parser metadata and architecture-specific rules are maintained separately in python/parser_metadata.py and python/config_rules.py.

The application also uses Flask-WTF for Cross-Site Request Forgery (CSRF) protection.

Parser validation does not guarantee successful model construction or training.

## Installation

Python and Git are required to run the application locally.

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/Alex-E-Mitchell/zero2neuro-interface.git
cd zero2neuro-interface
python -m venv .venv
```

Activate the virtual environment.

Windows PowerShell:

```bash
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the virtual environment again:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies and start the application:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in a web browser.

### Optional Parser Integration

The interface can run independently of Zero2Neuro. To enable additional parser validation, clone the main repository separately:

```bash
git clone https://github.com/Symbiotic-Computing-Laboratory/zero2neuro.git
```

Set NEURO_REPOSITORY_PATH to the root of the Zero2Neuro repository containing src/parser.py.

Windows PowerShell:

```bash
$env:NEURO_REPOSITORY_PATH = "C:\path\to\zero2neuro"
```

Linux/macOS:

```bash
export NEURO_REPOSITORY_PATH="/path/to/zero2neuro"
```

Replace the example path with the location of your repository.

The parser's dependencies must also be installed in the active environment. The environment variable must be set before starting the application.

The upstream training framework uses this environment variable differently. The XOR example handles the training environment separately.

## Testing

Install the development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

### Python Tests

The repository contains Python tests for configuration generation, validation, Flask routes, parser integration, and review/export behavior.

Run the test suite from the repository root:

```powershell
python -m pytest -q
```

Alternatively, run the unittest suite:

```powershell
python -m unittest discover -s python/tests -v
```

Some parser tests use mocks and do not require the full Zero2Neuro training environment.

### JavaScript Tests

The repository includes Node.js tests for network selection, dropout validation, and form persistence.

With Node.js installed, run:

```powershell
node --test python/tests/*.test.js
```

On Windows PowerShell, if wildcard expansion is not supported by the Node.js command, specify the test files:

```powershell
node --test python/tests/network_selector.test.js python/tests/dropout_validation.test.js python/tests/form_persistence.test.js
```

These tests verify browser-side behavior independently of the Python test suite.

Passing the automated tests does not guarantee that every generated configuration will successfully train in Zero2Neuro.

## XOR Training Verification

The repository includes an XOR example demonstrating how configurations generated by the interface can be used for actual training with Zero2Neuro.

See [XOR Verification Walkthrough](examples/xor/README.md).

The example includes:

- A four-row XOR dataset
- Reference Network, Data, and Experiment configurations
- A Python training and verification script
- Recorded results from a successful run

The runner:

1. Loads the configuration files.
2. Validates them using the upstream parser.
3. Runs training through Zero2Neuro.
4. Reloads the trained model.
5. Checks predictions for all four XOR inputs.

The example was verified using pinned Zero2Neuro and keras3_tools revisions, with Python 3.12 on Apple Silicon macOS.

The recorded verification completed successfully and classified all four training rows correctly.

The example is a small training demonstration, not a held-out evaluation or proof that every configuration supported by the interface will train successfully.

### Running the XOR Example

The XOR walkthrough uses a separate Python 3.12 environment because training requires additional dependencies, including TensorFlow.

Follow the setup instructions in:

```text
examples/xor/README.md
```

The documented runner is:

```text
examples/xor/run_demo.py
```

It can use either the included reference configurations or files exported from the web interface.

Training runs outside the Flask application. The web interface does not directly start or manage training jobs.

## Current Limitations

The current implementation supports configuration generation, validation, review, and export.

Known limitations include:

- The interface does not directly launch Zero2Neuro training or display training results.
- Parser validation does not guarantee successful data loading, network construction, or training.
- Only a subset of Zero2Neuro's available configuration options is exposed.
- Generated configurations are stored temporarily on the server and are lost when the server restarts.
- The XOR verification covers a specific Fully Connected example, not CNN training or every possible configuration.

## Additional Documentation

- [Implementation Plan](docs/IMPLEMENTATION_PLAN.md)
- [Network Inputs](docs/NETWORK_INPUTS.md)
- [CNN Configuration](docs/CNN_CONFIGURATION.md)
- [RNN Configuration](docs/RNN_CONFIGURATION.md)
- [U-Net Configuration](docs/UNET_CONFIGURATION.md)
- [Data Page](docs/DATA_PAGE.md)
- [Experiment Page](docs/EXPERIMENT_PAGE.md)
- [XOR Training Verification](examples/xor/README.md)
- [Network Argument Coverage](docs/NETWORK_ARGUMENT_COVERAGE.md)

## Browser workflow tests

See [Browser testing](docs/BROWSER_TESTING.md) for setup and commands to watch
Chromium fill forms, check errors and navigation, and verify downloaded files.
These tests use the real Zero2Neuro parser and run separately from XOR training.

## License

Original contributions to this interface are dedicated to the public domain under
[CC0 1.0 Universal](LICENSE). You may copy, modify, and redistribute that work,
including for commercial purposes, without requesting permission.

Third-party dependencies, assets, and the separate upstream Zero2Neuro framework
retain their own licenses. This dedication does not relicense those works or
grant patent or trademark rights.