import os
import sys
from pathlib import Path

from flask import Flask, render_template, request
from flask_wtf.csrf import CSRFProtect

sys.path.insert(0, str(Path(__file__).resolve().parent / "python"))

from config_generator import generate_network_config
from parser_validator import validate_config
from config_store import save_config
from config_rules import (
    NETWORK_ARCHITECTURES,
    DROPOUT_RULES,
    JOINT_REGULARIZATION_ERROR,
    REGULARIZATION_RULES,
    validate_config_values,
)
from network_form import SELECT_FIELDS, prepare_network_form
from input_preprocessing import TOKENIZER_SELECTS
from data_page import register_data_page
from review_page import register_review_page
from experiment_page import register_experiment_page

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(32)
csrf = CSRFProtect()
csrf.init_app(app)
register_data_page(app)
register_review_page(app)
register_experiment_page(app)


@app.route("/", methods=["GET", "POST"])
def network():
    config = None
    config_id = None
    error = None

    values, arguments, errors = prepare_network_form(
        request.form if request.method == "POST" else None
    )
    selected_network_type = values["network_type"]

    if request.method == "POST":
        if (
            len(request.form.getlist("network_type")) > 1
            or selected_network_type not in NETWORK_ARCHITECTURES
        ):
            errors["network_type"] = "Unknown network type. Choose Fully Connected, CNN, RNN, or U-Net."
            
        optional_values = {}

        for name in (
            "dropout",
            "dropout_input",
            "L1_regularization",
            "L2_regularization",
        ):
            if ((name == "dropout_input" and selected_network_type in ("rnn", "unet"))
                    or (name == "dropout" and selected_network_type == "unet")):
                continue
            raw = request.form.get(name, "").strip()

            if not raw:
                optional_values[name] = None
                continue

            try:
                optional_values[name] = float(raw)
            except ValueError:
                errors[name] = "Enter a valid number."

        for rules in (DROPOUT_RULES, REGULARIZATION_RULES):
            for message in validate_config_values(optional_values, rules):
                field_name = message.split(" ", 1)[0]
                errors[field_name] = message

        penalties = ("L1_regularization", "L2_regularization")
        if all(optional_values.get(name) is not None for name in penalties):
            for name in penalties:
                errors.setdefault(name, JOINT_REGULARIZATION_ERROR)

        if not errors:
            try:
                config = generate_network_config(
                    **arguments,
                    **optional_values,
                )

                validation = validate_config(config)
                if validation["status"] == "invalid":
                    error = validation["message"]
                    config = None
                else:
                    # Save when valid, or when parser validation
                    # is unavailable and existing checks passed.
                    saved = save_config("network", config)
                    config_id = saved["config"]["id"]

            except (ValueError, KeyError) as exc:
                error = str(exc)

    return render_template(
        "network.html",
        config=config,
        config_id=config_id,
        error=error,
        errors=errors,
        values=values,
        select_fields=SELECT_FIELDS,
        tokenizer_selects=TOKENIZER_SELECTS,
        selected_network_type=selected_network_type,
    )


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True)
