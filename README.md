# NFL Contract Survival Lab

An interactive tool for sport management students. It estimates the chance that a veteran NFL player keeps the full terms of his contract through each contract year, from 961 multi-year contracts signed 2011 to 2018 and hand-collected from Spotrac.

## Using the tool

Open `index.html` through a web server (GitHub Pages, a university web host, or a Shiny server's static folder). It does not work when opened directly from a folder on your computer, because the browser blocks it from loading the data files.

The page is static. All calculation happens in the visitor's browser; nothing is collected or sent anywhere.

## Files

| File | Purpose |
|---|---|
| `index.html` | The page |
| `engine.js` | Prediction code used by the page |
| `model.json` | Fitted models, bootstrap draws and cross-validation results |
| `contracts.json` | 20 example contracts students can load as a starting point. The full data set is not published. |
| `presets.json` | Low, typical and high fill values and typical contract shapes from the sample |
| `analysis/` | Python code that produced `model.json`, `contracts.json` and `presets.json` |

## Reproducing the model

The source data file (`Surv_at_Sign.csv`) is not included. With it, and Python with numpy, pandas and scikit-learn 1.x:

```
mkdir site
SURV_CSV=/path/to/Surv_at_Sign.csv python3 analysis/analysis.py
SURV_CSV=/path/to/Surv_at_Sign.csv python3 analysis/presets.py
```

Then choose the example contracts for the public page:

```
mv site/contracts.json full_contracts.json
python3 analysis/select_examples.py full_contracts.json site/contracts.json
```

The selection is deterministic: five contracts of each length, at most three per position group, seven that were completed.

Outputs are written to `site/`. All random seeds are fixed, so `model.json` is reproduced exactly with the same scikit-learn version (recorded inside `model.json`). `analysis/parity_test.js` checks that the browser code matches the Python model; run it with Node from a folder that holds `site/` and the `parity_python.csv` that `analysis.py` writes.

## Limits

See the "Method and data" section of the page. In short: veterans with four or more seasons, contracts of two to five years, signed 2011 to 2018. Estimates for current offers assume teams behave as they did then.

## Accessibility

Built to WCAG 2.1 Level AA. It has not yet been tested with screen readers by a person.
