# Digital Lab Rat

Digital Lab Rat is an educational computational neuroscience workbench. Compare a disorder model’s default or edited inputs with a shared neurotypical reference, explore time courses and inspect compound–target evidence. The source library includes 156 model files. Individual model parameters, units, equations, references and assumptions are available inside the application. Model outputs are illustrative and have no established interpretation for individual diagnosis or treatment.

[Open the public workbench](https://digitallabrat.com/)

## Run locally

Use Python 3.12 in a virtual environment. Internet access is needed to install dependencies once. The standard simulator runs locally from the packaged models and evidence.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r brain-ui/requirements.txt
./brain-ui/start.sh
```

Open <http://127.0.0.1:8765>. If that port is in use, run `./brain-ui/start.sh --port 8766` and open <http://127.0.0.1:8766>. On Linux, DejaVu fonts provide the main PDF typography. Install the optional distribution package `fonts-wqy-zenhei` for embedded Chinese, Japanese and Korean glyphs. Noto Thai and Noto Sans are included with their notices. Local report snapshots are stored under `~/.cache/neuroworkbench/reports`. Set `BRAIN_REPORT_DIR` to choose a different directory.

## Command line

For guided entry, run `./digital-lab-rat interactive`. To look up a model and run a batch directly, use its displayed model ID.

```sh
./digital-lab-rat list models "major depressive"
./digital-lab-rat inputs major_depressive_disorder_model.py
./digital-lab-rat run --model major_depressive_disorder_model.py Bipolar-I-Disorder.py \
  --compound escitalopram sertraline --target sert --days 30 --ramp-days 14 \
  --step-days 2 --output comparison.json
./digital-lab-rat run --help
```

The example tests each compound independently on both models and saves the reference at matching times in `comparison.json`. With the default zero input changes, the hypothetical compound traces stay at the disorder baseline. Choose a fresh output filename for each batch or add `--overwrite` to replace an earlier file. To add a hypothetical combination, pass `--combine` and an explicit `--effect COMPOUND:INPUT=DELTA` for each compound using input keys returned by `inputs`. Unreported evidence, reported inactivity and measured affinity have distinct meanings. Timeline durations and coupling assumptions are displayed with the results.

## Data and reproduction

* The browser includes the source viewer and PDF, plain text, Markdown and JSON exports. Reports retain the source and settings used for the saved run.
* The compound catalog and four prepared structure benchmarks are included. The catalog records release versions, source URLs, units and evidence limitations. Rebuilding the catalog from upstream data requires the inputs described by the scripts in `brain-ui/molecular_catalog/`. Running the simulator only requires the packaged catalog.
* Sixteen local literature catalogs contain bibliographic metadata for 2,000 papers apiece. Additional chapter text is optional. Set `BRAIN_CHAPTER_DIR` to a directory containing lawfully available manuscripts matching the filenames in `brain-ui/chapters.py`. The default public checkout works offline without these manuscripts and identifies unavailable chapter text.
* To stage the web application for Docker, run `python brain-ui/build_context.py --output tmp/web-context`, then `docker build -t digital-lab-rat tmp/web-context` and `docker run --rm -p 8080:8080 digital-lab-rat`. Only the allowlisted runtime files enter the build context.
* To run the tests, install `pypdf` in the virtual environment and run `python -m unittest discover -s brain-ui`. Five tests that inspect original chapter content run when the optional chapter collection is installed. The separate historical release audit in `validate_skill_models.py` requires its original pre-remake source snapshots and validation records. Its byte-preservation helper is exercised by the public unit tests.

## Software license

Contact dan@danbroz.com to arrange sharing under a different license.

The first-party source is available under GNU GPL version 3 only (`GPL-3.0-only`). See [LICENSE](LICENSE) and [LICENSING.md](LICENSING.md). See [third-party credits](THIRD_PARTY.md) for data, illustrations and font terms.
