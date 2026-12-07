"""Real browser checks: forms, JavaScript, validation, sessions and downloaded bytes."""
from pathlib import Path
from urllib.parse import urljoin
from zipfile import ZipFile

import pytest
from playwright.sync_api import expect


def navigate(page, label):
    page.get_by_role('navigation', name='Configuration pages').get_by_role('link', name=label, exact=True).click()
    expect(page.get_by_role('navigation').get_by_role('link', name=label, exact=True)).to_have_attribute('aria-current', 'page')


def generate(page):
    page.get_by_role('button', name='Generate Configuration').click()


def fill_network(page, cnn=False):
    page.locator('#network_type').select_option('cnn' if cnn else 'fully_connected')
    page.locator('#input_shape').fill('28, 28, 1' if cnn else '2')
    page.locator('#hidden_units').fill('4')
    page.locator('#hidden_activation').select_option('tanh')
    page.locator('#output_shape').fill('1')
    page.locator('#output_activation').select_option('sigmoid')
    if cnn:
        expect(page.locator('#cnn-fields')).to_be_visible()
        page.locator('#conv_number_filters').fill('8')
        page.locator('#conv_kernel_size').fill('3')
        page.locator('#conv_pool_size').fill('2')
        page.locator('#conv_padding').select_option('same')


def fill_data(page):
    page.locator('#data_files').fill('xor_data.csv')
    page.locator('#data_inputs').fill('In 0\nIn 1')
    page.locator('#data_outputs').fill('Out 0')


def fill_experiment(page):
    page.locator('#experiment_name').fill('xor-demo')
    page.locator('#learning_rate').fill('0.001')
    page.locator('#epochs').fill('5000')


@pytest.mark.parametrize('cnn', [False, True], ids=['fully-connected', 'cnn'])
def test_forms_to_review_and_downloaded_zip(page, tmp_path, cnn):
    # CNN here checks serialization/export, not compatibility with the XOR CSV.
    fill_network(page, cnn)
    if cnn:
        page.locator('#batch_normalization').check()
        page.locator('#batch_normalization_input').check()
        page.locator('#conv_number_filters').fill('8, 16')
        page.locator('#conv_kernel_size').fill('3, 3')
        page.locator('#conv_pool_size').fill('0')
        page.locator('#conv_pool_average_size').fill('2, 0')
        page.locator('#conv_strides').fill('2, 1')
        page.locator('#conv_batch_normalization').check()
        page.locator('#spatial_dropout').fill('0.15')
    generate(page)
    expect(page.locator('#config-text')).to_be_visible()
    network = page.locator('#config-text').inner_text()
    assert '--network_type=' + ('cnn' if cnn else 'fully_connected') in network
    assert '--input_shape\n' + ('28\n28\n1' if cnn else '2') in network
    if cnn:
        for fragment in ('--conv_number_filters\n8\n16\n', '--conv_pool_size\n0\n0\n',
                         '--conv_pool_average_size\n2\n0\n', '--conv_strides\n2\n1\n',
                         '--batch_normalization\n', '--batch_normalization_input\n',
                         '--conv_batch_normalization\n', '--spatial_dropout=0.15\n'):
            assert fragment in network
    navigate(page, 'Data')
    fill_data(page)
    generate(page)
    expect(page.locator('#config-text')).to_contain_text('In 0\nIn 1')
    data = page.locator('#config-text').inner_text()
    navigate(page, 'Experiment')
    fill_experiment(page)
    generate(page)
    expect(page.locator('#config-text')).to_contain_text('--epochs=5000')
    experiment = page.locator('#config-text').inner_text()
    navigate(page, 'Review')
    expect(page.get_by_text('3 saved configuration(s) are ready for export.')).to_be_visible()
    expected = {'network_1.txt': network, 'data_1.txt': data, 'experiment_1.txt': experiment}
    if not cnn:
        reference = Path(__file__).resolve().parents[2] / 'examples/xor'
        for name, content in expected.items():
            reference_name = name.replace('_1.txt', '.txt')
            assert content.strip() == (reference / reference_name).read_text().strip()
    # Check individual downloads as well as the ZIP, not just the button labels.
    for name, content in expected.items():
        config_type = name.split('_')[0]
        with page.expect_download() as event:
            page.locator(
                f'a[href^="/review/download/{config_type}/"]'
            ).click()
        download = event.value
        assert download.suggested_filename.startswith(f'{config_type}_')
        assert download.suggested_filename.endswith('.txt')
        assert Path(download.path()).read_text().strip() == content.strip()
    with page.expect_download() as event:
        page.get_by_role('link', name='Download ZIP', exact=True).click()
    download = event.value
    assert download.suggested_filename == 'zero2neuro_config.zip'
    target = tmp_path / download.suggested_filename
    download.save_as(target)
    with ZipFile(target) as archive:
        assert set(archive.namelist()) == set(expected)
        for name, content in expected.items():
            assert archive.read(name).decode().strip() == content.strip()


@pytest.mark.parametrize('architecture', ['fully_connected', 'cnn', 'rnn', 'unet'])
def test_network_submission_scrolls_to_preview_or_first_invalid_field(page, app_url, architecture):
    page.emulate_media(reduced_motion='reduce')
    page.add_init_script('''
        window.scrollTargets = [];
        const scrollIntoView = Element.prototype.scrollIntoView;
        Element.prototype.scrollIntoView = function (options) {
            window.scrollTargets.push(this.id);
            return scrollIntoView.call(this, options);
        };
        document.addEventListener('DOMContentLoaded', () => {
            const style = document.createElement('style');
            style.textContent = '.page-navigation { position: fixed; top: 0; z-index: 10; }';
            document.head.append(style);
        });
    ''')
    page.goto(app_url)
    assert page.evaluate('window.scrollTargets') == []

    fill_network(page, cnn=architecture == 'cnn')
    page.locator('#network_type').select_option(architecture)
    if architecture == 'rnn':
        page.locator('#input_shape').fill('12, 2')
        page.locator('#rnn_type').select_option('gru')
        page.locator('#rnn_filters').fill('4')
    if architecture == 'unet':
        page.locator('#input_shape').fill('12, 1')
        page.locator('#unet_number_filters').fill('4')
        page.locator('#unet_kernel_size').fill('1')
        page.locator('#unet_pool_size').fill('0')
    assert page.evaluate('window.scrollTargets') == []

    generate(page)
    preview = page.locator('#generated-config')
    expect(preview).to_be_in_viewport()
    assert page.evaluate('window.scrollTargets') == ['generated-config']
    header_bottom = page.locator('.page-navigation').evaluate('(nav) => nav.getBoundingClientRect().bottom')
    assert preview.bounding_box()['y'] >= header_bottom

    page.reload()
    assert page.evaluate('window.scrollTargets') == []

    page.locator('#input_shape').fill('0')
    page.locator('#output_shape').fill('0')
    generate(page)
    expect(page.locator('#input_shape')).to_be_focused()
    expect(page.locator('#input_shape-error')).to_be_in_viewport()
    assert page.evaluate('window.scrollTargets') == ['input_shape']

    page.goto(app_url)
    expect(page.locator('#network_type')).to_have_value(architecture)
    expect(page.locator('#input_shape')).to_have_value('0')
    assert page.evaluate('window.scrollTargets') == []


def test_normalization_controls_follow_architecture(page):
    network_type = page.locator('#network_type')
    dense = page.locator('#fully-connected-fields').get_by_label('Batch Normalization', exact=True)
    inputs = page.locator('section').filter(has=page.get_by_role('heading', name='Input', exact=True))
    input_normalization = inputs.get_by_label('Input Batch Normalization', exact=True)
    convolution = page.locator('#cnn-fields').get_by_label('Convolution Batch Normalization', exact=True)
    expect(dense).to_be_visible()
    expect(dense).not_to_be_checked()
    dense.check()

    for architecture in ('cnn', 'rnn', 'unet', 'fully_connected'):
        network_type.select_option(architecture)
        if architecture == 'unet':
            expect(dense).to_be_hidden()
        else:
            expect(dense).to_be_visible()
        if architecture in ('fully_connected', 'cnn'):
            expect(input_normalization).to_be_visible()
        else:
            expect(input_normalization).to_be_hidden()
        if architecture == 'fully_connected':
            expect(convolution).to_be_hidden()
        else:
            expect(convolution).to_be_visible()

    page.reload()
    expect(dense).to_be_checked()


def test_network_error_correction_preserves_saved_configuration(page):
    fill_network(page)
    generate(page)
    expect(page.locator('#config-text')).to_be_visible()
    page.locator('#hidden_units').fill('4, nope')
    generate(page)
    expect(page.locator('#form-errors')).to_be_visible()
    expect(page.locator('#hidden_units')).to_have_value('4, nope')
    expect(page.locator('#input_shape')).to_have_value('2')
    expect(page.locator('#config-text')).to_have_count(0)
    # Read Review in a second tab without discarding the form being corrected.
    review = page.context.new_page()
    review.goto(page.url + 'review')
    expect(review.locator('a[href^="/review/download/network/"]')).to_have_count(1)
    expect(review.get_by_role('link', name='Download ZIP', exact=True)).to_be_visible()
    review.close()
    page.locator('#form-errors').get_by_role('link').first.click()
    expect(page.locator('#hidden_units')).to_be_focused()
    page.locator('#hidden_units').fill('4')
    generate(page)
    expect(page.locator('#form-errors')).to_have_count(0)
    expect(page.locator('#config-text')).to_be_visible()


def test_cnn_dropout_is_optional_and_serializes_explicit_zero(page):
    fill_network(page, cnn=True)
    dropout_fields = [page.locator('#dropout'), page.locator('#dropout_input')]
    for field in dropout_fields:
        expect(field).to_have_value('')

    generate(page)
    preview = page.locator('#config-text')
    expect(preview).to_be_visible()
    expect(preview).not_to_contain_text('--dropout')

    for field in dropout_fields:
        field.fill('0')
    generate(page)
    expect(preview).to_contain_text('--dropout=0.0\n--dropout_input=0.0\n')


@pytest.mark.parametrize("cnn", [False, True], ids=["dense", "conv1d"])
def test_text_preprocessing_draft_validation_and_review(page, cnn):
    fill_network(page, cnn)
    tokenizer = page.locator("#tokenizer")
    embedding = page.locator("#embedding")
    vocabulary = page.locator("#tokenizer_vocabulary")
    expect(vocabulary).to_be_hidden()
    if cnn:
        expect(embedding).to_be_hidden()
    else:
        embedding.check()
    tokenizer.check()
    generate(page)
    for field in ("input_shape", "tokenizer_max_tokens", "embedding_dimensions",
                  "tokenizer_output_sequence_length"):
        expect(page.locator(f"#{field}-error")).to_be_visible()
    page.locator("#input_shape").fill("1")
    page.locator("#tokenizer_max_tokens").fill("7")
    page.locator("#embedding_dimensions").fill("2")
    page.locator("#tokenizer_output_sequence_length").fill("6")
    page.locator("#tokenizer_standardize").select_option("lower")
    vocabulary.fill(" pear\nred apple")
    page.reload()
    expect(tokenizer).to_be_checked()
    expect(vocabulary).to_have_value(" pear\nred apple")
    generate(page)
    preview = page.locator("#config-text")
    expect(preview).to_be_visible()
    text = preview.text_content()
    assert "--tokenizer_vocabulary\n pear\nred apple\n" in text
    assert "--embedding\n" in text
    navigate(page, "Review")
    link = page.locator('a[href^="/review/download/network/"]')
    assert page.request.get(urljoin(page.url, link.get_attribute("href"))).text() == text
    navigate(page, "Network")
    tokenizer.uncheck()
    expect(vocabulary).to_be_hidden()
    if cnn:
        page.locator("#input_shape").fill("8, 2")
    else:
        expect(embedding).to_be_checked()
        page.locator("#input_shape").fill("8")
    generate(page)
    expect(preview).to_be_visible()
    lines = preview.text_content().splitlines()
    assert "--tokenizer" not in lines and "--tokenizer_vocabulary" not in lines
    assert ("--embedding" in lines) == (not cnn)
    tokenizer.check()
    expect(vocabulary).to_have_value(" pear\nred apple")

def test_group_by_file_selection_and_export(page):
    navigate(page, 'Data')
    files = page.locator('#data_files')
    group_by_file = page.locator('#data_fold_split option[value="group-by-file"]')

    files.fill('train_a.csv,0\nvalidation.csv')
    expect(group_by_file).to_be_disabled()

    files.fill('train_a.csv,0\nvalidation.csv,1')
    expect(group_by_file).to_be_enabled()
    page.locator('#data_fold_split').select_option('group-by-file')
    page.locator('#data_inputs').fill('In 0\nIn 1')
    page.locator('#data_outputs').fill('Out 0')
    generate(page)

    preview = page.locator('#config-text')
    expect(preview).to_contain_text('--data_fold_split=group-by-file')
    config = preview.text_content()
    assert '--data_files\ntrain_a.csv,0\nvalidation.csv,1\n' in config

    navigate(page, 'Review')
    with page.expect_download() as download:
        page.locator('a[href^="/review/download/data/"]').click()

    downloaded_text = Path(download.value.path()).read_text(encoding='utf-8')
    assert downloaded_text == config

def test_data_dynamic_fields_and_error_correction(page):
    navigate(page, 'Data')
    fill_data(page)
    page.locator('#data_fold_split').select_option('random')
    expect(page.locator('#data_n_folds')).to_be_visible()
    page.locator('#data_n_folds').fill('3')
    page.locator('#data_outputs').fill('-bad')
    generate(page)
    expect(page.locator('.error-message')).to_be_visible()
    expect(page.locator('#data_inputs')).to_have_value('In 0\nIn 1')
    expect(page.locator('#config-text')).to_have_count(0)
    page.locator('#data_outputs').fill('Out 0')
    generate(page)
    expect(page.locator('#config-text')).to_contain_text('--data_n_folds=3')
    expect(page.locator('.error-message')).to_have_count(0)


def test_data_submission_scrolls_to_preview_or_error_summary(page):
    page.add_init_script('''
        window.dataScrollTargets = [];
        const scrollIntoView = Element.prototype.scrollIntoView;
        Element.prototype.scrollIntoView = function (options) {
            window.dataScrollTargets.push(this.id);
            return scrollIntoView.call(this, options);
        };
        document.addEventListener('DOMContentLoaded', () => {
            const style = document.createElement('style');
            style.textContent = '.page-navigation { position: sticky; top: 0; z-index: 10; }';
            document.head.append(style);
        });
    ''')
    navigate(page, 'Data')
    assert page.evaluate('window.dataScrollTargets') == []
    fill_data(page)

    outputs = page.locator('#data_outputs')
    outputs.fill('-bad')
    generate(page)
    error = page.locator('#form-errors')
    expect(error).to_be_focused()
    expect(error).to_be_in_viewport()
    assert page.evaluate('window.dataScrollTargets') == ['form-errors']
    page.reload()
    assert page.evaluate('window.dataScrollTargets') == []

    outputs.fill('Out 0')
    generate(page)
    preview = page.locator('#generated-config')
    expect(preview).to_be_in_viewport()
    assert page.evaluate('window.dataScrollTargets') == ['generated-config']
    header_bottom = page.locator('.page-navigation').evaluate('(nav) => nav.getBoundingClientRect().bottom')
    assert preview.bounding_box()['y'] >= header_bottom
    page.reload()
    assert page.evaluate('window.dataScrollTargets') == []

    navigate(page, 'Network')
    navigate(page, 'Data')
    expect(outputs).to_have_value('Out 0')
    assert page.evaluate('window.dataScrollTargets') == []


def test_experiment_early_stopping_and_error_correction(page):
    navigate(page, 'Experiment')
    fill_experiment(page)
    expect(page.locator('#early-stopping-fields')).to_be_hidden()
    page.locator('#early_stopping').check()
    expect(page.locator('#early-stopping-fields')).to_be_visible()
    page.locator('#early_stopping_patience').fill('20')
    page.locator('#early_stopping_min_delta').fill('0.01')
    page.locator('#metric_mae').check()
    page.locator('#metric_mse').check()
    page.locator('#epochs').fill('1.5')
    generate(page)
    expect(page.locator('#form-errors')).to_be_visible()
    expect(page.locator('#experiment_name')).to_have_value('xor-demo')
    expect(page.locator('#early_stopping')).to_be_checked()
    page.locator('#epochs').fill('50')
    generate(page)
    expect(page.locator('#config-text')).to_contain_text('--early_stopping')
    expect(page.locator('#config-text')).to_contain_text('--metrics\nmse\nmae')
    page.locator('#early_stopping').uncheck()
    generate(page)
    expect(page.locator('#config-text')).not_to_contain_text('--early_stopping')


def test_fresh_browser_session_cannot_download_another_users_config(page, new_context, app_url):
    fill_network(page)
    generate(page)
    navigate(page, 'Review')
    expect(page.locator('a[href^="/review/download/network/"]')).to_be_visible()
    other = new_context().new_page()
    other.goto(app_url + '/review')
    expect(other.get_by_text(
        'No network configuration has been generated yet.'
    )).to_be_visible()
    expect(other.locator('a[href^="/review/download/network/"]')).to_have_count(0)
    download_path = page.locator(
        'a[href^="/review/download/network/"]'
    ).get_attribute('href')

    assert download_path is not None
    assert other.request.get(app_url + download_path).status == 404


def test_unsent_drafts_return_and_clear_is_scoped_to_one_page(page):
    fill_network(page, cnn=True)
    page.locator('#batch_normalization').check()
    page.locator('#batch_normalization_input').check()
    page.locator('#conv_activation').select_option('elup1')
    page.locator('#dropout').fill('0')
    page.locator('#dropout_input').fill('0.25')
    page.locator('#conv_pool_average_size').fill('2')
    page.locator('#conv_strides').fill('2')
    page.locator('#spatial_dropout').fill('1')
    page.locator('#conv_batch_normalization').check()
    page.locator('#network_type').select_option('fully_connected')
    page.locator('#input_shape').fill('4')
    generate(page)
    expect(page.locator('#config-text')).to_be_visible()
    assert '--conv_' not in page.locator('#config-text').inner_text()
    assert '--spatial_dropout' not in page.locator('#config-text').inner_text()
    expect(page.locator('#cnn-fields')).to_be_hidden()
    page.locator('#network_type').select_option('cnn')
    page.locator('#input_shape').fill('28, 28, 1')
    expect(page.locator('#spatial_dropout')).to_have_value('1')
    generate(page)
    expect(page.locator('#spatial_dropout-error')).to_be_visible()
    page.locator('#spatial_dropout').fill('0.25')
    navigate(page, 'Data')
    fill_data(page)
    page.locator('#data_fold_split').select_option('random')
    page.locator('#data_n_folds').fill('3')
    navigate(page, 'Experiment')
    fill_experiment(page)
    page.locator('#early_stopping').check()
    page.locator('#early_stopping_patience').fill('20')
    page.locator('#early_stopping_min_delta').fill('0.01')
    page.locator('#metric_mae').check()
    navigate(page, 'Network')
    expect(page.locator('#network_type')).to_have_value('cnn')
    expect(page.locator('#cnn-fields')).to_be_visible()
    expect(page.locator('#conv_number_filters')).to_have_value('8')
    expect(page.locator('#batch_normalization')).to_be_checked()
    expect(page.locator('#batch_normalization_input')).to_be_checked()
    expect(page.locator('#conv_activation')).to_have_value('elup1')
    expect(page.locator('#dropout')).to_have_value('0')
    expect(page.locator('#dropout_input')).to_have_value('0.25')
    expect(page.locator('#conv_pool_average_size')).to_have_value('2')
    expect(page.locator('#conv_strides')).to_have_value('2')
    expect(page.locator('#spatial_dropout')).to_have_value('0.25')
    expect(page.locator('#conv_batch_normalization')).to_be_checked()
    # Cancel preserves entries; accepting resets only Network's browser draft.
    page.once('dialog', lambda dialog: dialog.dismiss())
    page.get_by_role('button', name='Clear Inputs', exact=True).click()
    expect(page.locator('#input_shape')).to_have_value('28, 28, 1')
    page.once('dialog', lambda dialog: dialog.accept())
    page.get_by_role('button', name='Clear Inputs', exact=True).click()
    expect(page.locator('#input_shape')).to_have_value('')
    expect(page.locator('#network_type')).to_have_value('fully_connected')
    page.locator('#network_type').select_option('cnn')
    expect(page.locator('#conv_activation')).to_have_value('elu')
    expect(page.locator('#batch_normalization')).not_to_be_checked()
    expect(page.locator('#batch_normalization_input')).not_to_be_checked()
    expect(page.locator('#dropout')).to_have_value('')
    expect(page.locator('#dropout_input')).to_have_value('')
    expect(page.locator('#conv_pool_average_size')).to_have_value('')
    expect(page.locator('#conv_strides')).to_have_value('')
    expect(page.locator('#spatial_dropout')).to_have_value('')
    expect(page.locator('#conv_batch_normalization')).not_to_be_checked()
    navigate(page, 'Data')
    expect(page.locator('#data_inputs')).to_have_value('In 0\nIn 1')
    expect(page.locator('#data_n_folds')).to_be_visible()
    expect(page.locator('#data_n_folds')).to_have_value('3')
    navigate(page, 'Experiment')
    expect(page.locator('#experiment_name')).to_have_value('xor-demo')
    expect(page.locator('#early_stopping')).to_be_checked()
    expect(page.locator('#early-stopping-fields')).to_be_visible()
    expect(page.locator('#metric_mae')).to_be_checked()


def test_rnn_draft_model_settings_and_review_downloads(page):
    fill_network(page)
    page.locator("#network_type").select_option("rnn")
    page.locator("#input_shape").fill("12, 2")
    expect(page.locator("#rnn-fields")).to_be_visible()
    expect(page.locator("#input-dropout-setting")).to_be_hidden()
    expect(page.locator("#convolution-lists")).to_be_hidden()
    activation = page.locator("#rnn_activation")
    expect(activation).to_have_value("tanh")
    assert activation.locator("option").evaluate_all("(options) => options.map(option => option.value)") == (
        page.locator("#hidden_activation option:not([value=elup1])")
        .evaluate_all("(options) => options.map(option => option.value)")
    )
    activation_help = page.get_by_role("button", name="About recurrent activation")
    activation_help.hover()
    tooltip = activation_help.locator(".tooltip")
    expect(tooltip).to_be_visible()
    for guidance in ("main activation", "Tanh is the default and recommended", "Sigmoid is another common choice",
                     "GRU and LSTM keep their default gate activation"):
        expect(tooltip).to_contain_text(guidance)
    generate(page)
    expect(page.locator("#rnn_type-error")).to_be_visible()
    expect(page.locator("#rnn_filters-error")).to_be_visible()

    page.locator("#rnn_type").select_option("lstm")
    page.locator("#rnn_filters").fill("8, 4")
    page.locator("#rnn_reverse_time").check()
    page.locator("#rnn_pool_average_last").fill("2")
    expect(page.locator("#convolution-padding-setting")).to_be_visible()
    page.locator("#rnn_convolution").check()
    page.locator("#conv_number_filters").fill("5")
    page.locator("#conv_kernel_size").fill("3")
    page.locator("#conv_pool_size").fill("0")
    page.locator("#rnn_convolution").uncheck()
    expect(page.locator("#conv_number_filters")).to_be_hidden()
    page.locator("#network_type").select_option("cnn")
    expect(page.locator("#rnn-fields")).to_be_hidden()
    expect(page.locator("#conv_number_filters")).to_have_value("5")
    page.locator("#network_type").select_option("fully_connected")
    expect(page.locator("#cnn-fields")).to_be_hidden()
    page.locator("#network_type").select_option("rnn")
    page.locator("#rnn_convolution").check()
    page.reload()
    expect(page.locator("#rnn_reverse_time")).to_be_checked()
    expect(page.locator("#rnn_type")).to_have_value("lstm")
    expect(page.locator("#rnn_filters")).to_have_value("8, 4")
    expect(page.locator("#conv_kernel_size")).to_have_value("3")

    page.locator("#output_shape").fill("2, 2")
    generate(page)
    expect(page.locator("#output_shape-error")).to_contain_text("keeps 5 time steps")
    page.locator("#rnn_filters_last").fill("3")
    generate(page)
    preview = page.locator("#config-text")
    expect(preview).to_be_visible()
    text = preview.text_content()
    for line in ("--network_type=rnn", "--rnn_type=lstm", "--rnn_filters_last=3",
                 "--rnn_pool_average_last=2", "--rnn_reverse_time", "--conv_strides"):
        assert line in text.splitlines()

    navigate(page, "Review")
    with page.expect_download() as event:
        page.locator('a[href^="/review/download/network/"]').click()
    assert Path(event.value.path()).read_text(encoding="utf-8") == text
    with page.expect_download() as event:
        page.get_by_role("link", name="Download ZIP", exact=True).click()
    with ZipFile(event.value.path()) as archive:
        assert archive.read("network_1.txt").decode() == text

    navigate(page, "Network")
    expect(page.locator("#rnn_filters_last")).to_have_value("3")
    page.once("dialog", lambda dialog: dialog.accept())
    page.get_by_role("button", name="Clear Inputs", exact=True).click()
    expect(page.locator("#network_type")).to_have_value("fully_connected")
    page.locator("#network_type").select_option("rnn")
    expect(page.locator("#rnn_filters_last")).to_have_value("")
    expect(page.locator("#rnn_reverse_time")).not_to_be_checked()
    expect(page.locator("#convolution-lists")).to_be_hidden()


def test_unet_drafts_refinement_errors_and_review_exports(page):
    fill_network(page)
    page.locator("#output_activation").select_option("elup1")
    page.locator("#tokenizer").check()
    page.locator("#network_type").select_option("unet")
    expect(page.locator("#unet-fields")).to_be_visible()
    expect(page.locator("#tokenizer")).to_be_hidden()
    expect(page.locator("#hidden_units")).to_be_hidden()
    expect(page.locator("#output_activation")).to_have_value("linear")
    expect(page.locator('#output_activation option[value="elup1"]')).to_be_disabled()
    expect(page.locator("#convolution-padding-setting")).to_be_visible()
    expect(page.locator("#convolution-lists")).to_be_hidden()
    page.locator("#input_shape").fill("31, 16, 3")
    page.locator("#unet_number_filters").fill("4, 8")
    page.locator("#unet_kernel_size").fill("3")
    page.locator("#unet_pool_size").fill("2, 0")
    page.locator("#conv_padding").select_option("same")
    generate(page)
    expect(page.locator("#input_shape-error")).to_contain_text("downsampling factor (2)")
    page.locator("#input_shape").fill("32, 16, 3")
    page.locator("#output_activation").select_option("softmax")
    page.locator("#unet_refinement").check()
    expect(page.get_by_role("heading", name="Additional CNN Stack")).to_be_visible()
    expect(page.locator("#conv_strides")).to_be_hidden()
    expect(page.locator("#conv_pool_average_size")).to_be_hidden()
    page.locator("#conv_number_filters").fill("4, 3")
    page.locator("#conv_kernel_size").fill("3")
    page.locator("#conv_pool_size").fill("0, 2")
    page.locator("#spatial_dropout").fill("0.2")
    page.locator("#conv_batch_normalization").check()
    for architecture in ("fully_connected", "cnn", "rnn"):
        page.locator("#network_type").select_option(architecture)
        expect(page.locator("#unet-fields")).to_be_hidden()
        expect(page.locator("#output_activation")).to_have_value("elup1")
    page.locator("#network_type").select_option("unet")
    page.reload()
    expect(page.locator("#unet_refinement")).to_be_checked()
    expect(page.locator("#unet_number_filters")).to_have_value("4, 8")
    expect(page.locator("#conv_number_filters")).to_have_value("4, 3")
    expect(page.locator("#output_activation")).to_have_value("softmax")
    generate(page)
    preview = page.locator("#config-text")
    expect(preview).to_be_visible()
    text = preview.text_content()
    for fragment in ("--unet_kernel_size\n3\n3\n", "--conv_kernel_size\n3\n3\n",
                     "--conv_pool_size\n0\n2\n", "--conv_batch_normalization\n", "--spatial_dropout=0.2\n"):
        assert fragment in text
    assert "--tokenizer" not in text

    navigate(page, "Review")
    with page.expect_download() as event:
        page.locator('a[href^="/review/download/network/"]').click()
    assert Path(event.value.path()).read_text(encoding="utf-8") == text
    with page.expect_download() as event:
        page.get_by_role("link", name="Download ZIP", exact=True).click()
    with ZipFile(event.value.path()) as archive:
        assert archive.read("network_1.txt").decode() == text

    navigate(page, "Network")
    page.locator("#conv_pool_size").fill("bad")
    page.locator("#unet_refinement").uncheck()
    generate(page)
    expect(preview).to_be_visible()
    assert "--conv_pool_size" not in preview.text_content()
    assert "--conv_padding=same" in preview.text_content()
    page.locator("#unet_refinement").check()
    expect(page.locator("#conv_pool_size")).to_have_value("bad")
    page.once("dialog", lambda dialog: dialog.accept())
    page.get_by_role("button", name="Clear Inputs", exact=True).click()
    expect(page.locator("#network_type")).to_have_value("fully_connected")
    page.locator("#network_type").select_option("unet")
    expect(page.locator("#unet_number_filters")).to_have_value("")
    expect(page.locator("#unet_refinement")).not_to_be_checked()


def test_network_restores_compatible_activation_and_copies_exact_preview(page):
    page.evaluate('''localStorage.setItem('zero2neuro:draft:v1:network', JSON.stringify({
        network_type: 'unet', output_activation: 'elup1',
        input_shape: '8, 1', output_shape: '2',
        unet_number_filters: '4', unet_kernel_size: '1', unet_pool_size: '0'
    }))''')
    page.reload()
    expect(page.locator('#output_activation')).to_have_value('linear')
    expect(page.locator('#unet_number_filters')).to_have_attribute('required', '')
    expect(page.locator('#conv_kernel_size')).not_to_have_attribute('required', '')
    architecture = page.locator('#network_type')
    architecture.select_option('cnn')
    expect(page.locator('#output_activation')).to_have_value('elup1')
    expect(page.locator('#conv_kernel_size')).to_have_attribute('required', '')
    architecture.select_option('unet')
    generate(page)
    preview = page.locator('#config-text')
    expect(preview).to_be_visible()
    text = preview.text_content()
    assert text.endswith('--output_activation=linear\n')
    page.evaluate('''Object.defineProperty(navigator, 'clipboard', {value: {
        writeText(text) { window.copiedConfig = text; return Promise.resolve(); }
    }})''')
    copy = page.get_by_role('button', name='Copy Config')
    copy.click()
    expect(page.get_by_role('button', name='Copied!')).to_be_visible()
    assert page.evaluate('window.copiedConfig') == text
    ids = page.locator('[id]').evaluate_all('(elements) => elements.map(element => element.id)')
    assert len(ids) == len(set(ids))


def test_mae_loss_preview_and_export(page):
    navigate(page, 'Experiment')
    fill_experiment(page)
    page.get_by_label('Loss Function', exact=True).select_option('mae')
    generate(page)

    preview = page.locator('#config-text')
    expect(preview).to_be_visible()
    expected = preview.inner_text()

    assert '--loss=mae' in expected
    assert '--metrics' not in expected

    navigate(page, 'Review')

    download_link = page.locator(
        'a[href^="/review/download/experiment/"]'
    )
    expect(download_link).to_have_count(1)
    expect(download_link).to_be_visible()

    with page.expect_download() as event:
        download_link.click()

    download = event.value
    assert download.suggested_filename.startswith('experiment_')
    assert download.suggested_filename.endswith('.txt')
    assert (
        Path(download.path()).read_text(encoding='utf-8').strip()
        == expected.strip()
    )

def test_information_page_preserves_experiment_draft(page, app_url):
    navigate(page, 'Experiment')
    page.get_by_label('Experiment Name', exact=True).fill('information-demo')

    navigate(page, 'Information')
    expect(
        page.get_by_role('heading', name='About the Interface')
    ).to_be_visible()
    expect(
        page.get_by_role('heading', name='Who we are')
    ).to_be_visible()

    workflow = page.get_by_role('region', name='How the pages fit together')
    network = workflow.get_by_role('listitem').filter(has_text='Fully Connected')
    expect(network).to_contain_text('Convolutional Neural Network (CNN)')
    expect(network).to_contain_text('Recurrent Neural Network (Simple RNN, GRU, or LSTM)')
    expect(network).to_contain_text('U-Net with optional CNN refinement')
    expect(network).to_contain_text('Fully Connected, 1D CNN, and RNN configurations can tokenize and embed text')
    expect(network).to_contain_text('Fully Connected and RNN configurations can also embed sequences of integer token IDs')
    for label, path in (('Network', '/'), ('Data', '/data'),
                        ('Experiment', '/experiment'), ('Review', '/review')):
        link = workflow.get_by_role('link', name=label, exact=True)
        expect(link).to_have_attribute('href', path)
        assert page.request.get(app_url + path).ok

    page.locator('#page-content').get_by_role(
        'link', name='Experiment', exact=True
    ).click()

    expect(
        page.get_by_label('Experiment Name', exact=True)
    ).to_have_value('information-demo')