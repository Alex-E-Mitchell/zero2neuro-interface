# Data page

`/data` accepts GET and POST and builds the Data part of a Zero2Neuro configuration
(`data.txt`). The page follows the order of Zero2Neuro's own data pipeline:

1. **File Loader**: Data Format, Data File Location, Data Files.
2. **Selecting Fields from Files**: Data Inputs, Data Outputs, Data Weights, Data Tag
   Examples, and the Tabular File Options box.
3. **Fold Generator**: how examples are divided into folds.
4. **Data Set Generator**: how folds become training, validation and testing sets,
   with Rotation, Validation Folds and Training Folds for cross-validation.
5. **Internal Data Representation**: Numpy Arrays or Tensorflow Datasets, with Cache
   and Batch Size for the latter.

Names on the page come from the official
[Zero2Neuro documentation](https://symbiotic-computing-laboratory.github.io/zero2neuro/dev/)
or, where the documentation does not give one, from the Zero2Neuro parser.
Generated text can be copied or downloaded, and is saved for the Review page.

## How the rules are stored

The rules are dictionaries, not if-statements, in `python/data_rules.py`. The
generator (`python/data_generator.py`) and the page (`templates/data.html`) both read
the same dictionaries, so they always agree about which options each choice needs.

- `DATA_FORMATS`, `FOLD_SPLITS`, `SET_TYPES` and `REPRESENTATIONS` map a choice to what
  it needs or rules out.
- `OPTIONS` has one row per option: its label, its kind, its limits and when it is used.
- To add a choice or an option, add an entry to the matching dictionary. The generator
  and the page pick it up.

## Data formats

| Data Format | `--data_format` value | Notes |
|---|---|---|
| Tabular | `tabular` | Tabular File Options available |
| Pickle | `pickle` | - |
| TF-Dataset | `tf-dataset` | Data Inputs and Data Outputs are optional; uses Tensorflow Datasets; no Random Split, Random-Stratify Split, Group-by-Example |

## Fold Generator

| Fold Generator | `--data_fold_split` value | Needs | How the folds are counted |
|---|---|---|---|
| Identity | `identity` (default, not written) | nothing extra | one fold per data file |
| Random Split | `random` | Number of folds | the Number of folds you enter |
| Random-Stratify Split | `random-stratify` | Number of folds, Class column | the Number of folds you enter |
| Group-by-File | `group-by-file` | a number after every file name | the different numbers written after the file names |
| Group-by-Example | `group-by-example` | Data Groups | from the Data Groups column |

## Data Set Generator

| Data Set Generator | `--data_set_type` value | Folds | Extra options |
|---|---|---|---|
| Fixed Assignment | `fixed` | at most 3 | - |
| Holistic Cross-Validation | `holistic-cross-validation` | at least 3 | Rotation (also Validation Folds and Training Folds, optional) |
| Hold-Out N-1 Fold Cross-Validation | `hold-out-cross-validation` | at least 3 | Rotation (also Validation Folds and Training Folds, optional) |

Cross-validation limits (checked in `data_generator.py`):

- Hold-Out N-1 Fold Cross-Validation has N-1 rotations (0 to N-2). Holistic
  Cross-Validation has N rotations (0 to N-1).
- Training Folds plus Validation Folds cannot be more than the number of folds minus 1.
- Fixed Assignment allows at most three folds: fold 0 trains, fold 1 validates,
  fold 2 tests.

## Internal Data Representation

| Internal Data Representation | `--data_representation` value | Extra options |
|---|---|---|
| Numpy Arrays | `numpy` (default, not written) | - |
| Tensorflow Datasets | `tf-dataset` | Cache and Batch Size |

Cache choices for Tensorflow Datasets: No cache, Cache in memory (RAM), Cache on disk (give a folder). Caching in
memory is written as `--data_tf_cache=` with an empty value. Caching on disk writes the
folder name.

## Data Files

Enter one file per line, relative to the Data File Location. A file name can be followed
by a comma and a whole number, for example `data_A.csv,0`.

- Group-by-File needs a number after every file name and uses it as that file's fold.
  Numbers must start at 0 and have no gaps.
- Group-by-File is grayed out in the Fold Generator until every file has a number. If it
  is selected and the numbers are removed, the Fold Generator goes back to the default
  split.
- With any other Fold Generator, the numbers are left out of `data.txt`.
- A single file is written as `--data_file=`. Several files, or Group-by-File, are written
  as `--data_files` with one file per line. File names with spaces are rejected when
  several files are listed, because Zero2Neuro splits those lines at spaces.

## Option table

Output follows this order: format, dataset directory, files, Fold Generator and the
options it needs, Data Set Generator, then the rows below in table order. An option that
does not apply to the current choices is left out of the file.

| Option | Page label | Kind | Used |
|---|---|---|---|
| `--data_n_folds` | Number of folds | whole number, at least 2 | when the Fold Generator needs it |
| `--data_groups` | Data Groups | text | when the Fold Generator needs it |
| `--data_stratify` | Class column | text | when the Fold Generator needs it |
| `--data_rotation` | Rotation | whole number, at least 0 | with a cross-validation Data Set Generator |
| `--data_n_validation_folds` | Validation folds | whole number, at least 1 | with a cross-validation Data Set Generator |
| `--data_n_training_folds` | Training folds | whole number, at least 1 | with a cross-validation Data Set Generator |
| `--data_inputs` | Data Inputs | list, one per line | always |
| `--data_outputs` | Data Outputs | list, one per line | always |
| `--data_weights` | Data Weights | text | always |
| `--data_tag_examples` | Data Tag Examples | list, one per line | always |
| `--tabular_header_row` | Header row | whole number, at least 0 | Tabular data format only |
| `--tabular_header_names` | Header names | list, one per line | Tabular data format only |
| `--tabular_column_range` | Column range | whole numbers, one per line, at least 0, exactly 2, smaller first | Tabular data format only |
| `--tabular_column_list` | Column list | whole numbers, one per line, at least 0 | Tabular data format only |
| `--data_representation` | Data representation | text | always |
| `--data_tf_cache` | Cache folder | text | Tensorflow Datasets only |
| `--data_batch` | Batch size | whole number, at least 1 | Tensorflow Datasets only |

Options that cannot be used together:

- Header row and Header names
- Column range and Column list

## Checks on every value

- Text cannot contain `#` (Zero2Neuro reads it as a comment) and cannot start with `-` or `@`.
- Options that do not apply to the chosen format, split or set type are ignored, except
  the Tabular File Options, which raise an error if used with another data format.
- Data Inputs and Data Outputs are required unless the format is TF-Dataset.
- The generated text is also checked by the Zero2Neuro parser when it is available.

## Known limits

- The page does not check that data files exist, or that column names match the files.
- The Zero2Neuro documentation names the dataset directory option `--data_set_directory`
  and the fold option `--data_split`. The parser uses `--dataset_directory` and
  `--data_fold_split`, and the generator follows the parser.
- The documentation says header row and column numbers count from 1, but the code appears
  to count from 0. The page does not state a starting number.
- Text Encoding and the other Tensorflow Dataset tuning options (prefetch, shuffle,
  parallel calls) are not offered.

## Files

- `python/data_rules.py`: the dictionaries of rules and names.
- `python/data_generator.py`: checks the values and writes the configuration text.
- `python/data_page.py`: reads the form, calls the generator, and passes the rules to the page.
- `templates/data.html`: the form, plus the script that shows, hides and grays out options.
- `static/data.css`: styles for the Data page.
- `python/tests/test_data_generator.py` and `python/tests/test_data_page.py`: tests.