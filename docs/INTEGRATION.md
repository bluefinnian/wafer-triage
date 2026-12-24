# Putting wafer triage into a fab

This guide is for the person who connects the tool to a fab's test data. It runs on one ordinary computer or
server, on the CPU, with no internet connection and no cloud account. Nothing leaves the machine it runs on.

## What goes in and what comes out

**In:** wafer test results in any of these formats. The tool works out which one a file is from its content.

| Format | What it is | What the tool reads |
|---|---|---|
| STDF V4 (`.stdf`, `.std`) | The standard output of wafer probers and testers | Lot, product (part type), tester, start time, and per die: x, y, hard bin, soft bin and pass/fail flag |
| SEMI E142 XML (`.xml`) | The standard substrate-map format used by map servers and assembly | Lot, wafer, die grid and bin codes; bins the file marks as Good or Pass are passing dies |
| CSV (`.csv`) | Any export from a yield system | Columns `x`, `y` and either `pass` (1/0) or `bin`; optional `lot`, `wafer`, `product`, `tester`, `time`. Comma, semicolon or tab separated. A value that can't be read stops the file with its line number |
| NumPy `.npz` | Maps already as arrays (0 = no die, 1 = pass, 2 = fail) | One array per wafer, named `LOT__WAFER` |

A file can hold one wafer or many (one STDF per lot is normal).

**Out:** for every wafer, a row with lot, wafer, product, tester, time, the call (`none` or the defect types found,
for example `Edge-Loc + Scratch`), the reason in plain words, the probability of any defect, the hard and soft bins
the failing dies carry, and for a flagged wafer one sentence on which bins make up the pattern (`bin_note`, for
example "The pattern is mostly bin 7 (Continuity): 40 of its 44 failing dies (91%), against 12% of the scattered
fails elsewhere."). Results are written as CSV and JSON, and optionally as one E142 XML per wafer with the tool's call stored
as an extra overlay, so map viewers and MES systems that read E142 can show it. Every scored wafer is also added to a
history database, which the trend alerts and the Trends page read.

## Pilot report: one command

For trying the tool on old lots. It needs Python 3.12 or newer and NumPy, or Docker.

```bash
pip install "numpy>=2.2"
python src/pilot_report.py /path/to/wafer_files
```

It reads every STDF, E142, CSV and `.npz` file in the folder and its subfolders (gzipped files too), scores them on this
computer and writes a folder `wafer_triage_report` next to them:

| File | What it is |
|---|---|
| `send/pilot_report.html` | The report. Open it in a browser and read it before deciding whether to send it |
| `send/pilot_report.csv` | The same counts as a table |
| `engineer_calls.csv` | One row per wafer, for what your engineers decided |
| `keep_private/` | The real names behind the report's codes, the call for every wafer, the disagreements with real lot and wafer names, and the files that could not be read. Keep this folder |

**To compare with your engineers,** fill in the `engineer_call` column of `engineer_calls.csv` and run the same command
again. Write `pass`, `flag` (also `hold`, `scrap`) or a pattern name such as `Edge-Ring` or `Edge-Loc + Scratch`, and
leave it blank where nobody looked. If you already have an export with the columns `lot`, `wafer` and `decision`, pass it
with `--engineer decisions.csv`. Say what your own codes mean with `--code`, for example
`--code ER=Edge-Ring --code H2=hold`; an entry the tool doesn't know stops the run rather than being guessed.

**What the report says:** per product, how many wafers were flagged, not flagged or not judged (a die grid the tool has
never seen); how many of the engineers' flagged wafers the tool caught or missed, and how many passed wafers it flagged;
the same counts at all four sensitivity settings; trend alerts lot by lot; and the list of disagreements.

**What it leaves out:** wafer maps, die counts, yield, bins, dates, and the real names of lots, wafers, products, testers
and files. Products and lots appear as `PROD-A` and `LOT001`. `--counts-only` leaves out the list of disagreements too.
The command makes no network connections, doesn't change your files and doesn't write to the trend history.
Per-product settings (`WT_PRODUCT_CONFIG`) and good bins (`WT_GOOD_BINS`) apply as described below.

In Docker, with the network switched off so that you can be sure nothing leaves:

```bash
docker build -t wafer-triage .
docker run --rm --network none --user "$(id -u):$(id -g)" -v /path/to/wafer_files:/data wafer-triage python pilot_report.py /data
```

## Three ways to run it

All three use the same scoring code and write to the same history.

### 1. Command line

```bash
pip install -r requirements-service.txt          # numpy, fastapi, uvicorn, python-multipart
cd src
WT_ENGINE=numpy python triage_service.py /path/to/LOT123.stdf --out results --e142
```

Prints how many wafers were scored and how many were called defective, and writes `results/LOT123.csv`,
`results/LOT123.json` and (with `--e142`) one XML per wafer. `--no-store` skips the history database.

### 2. Web API

```bash
cd src && WT_ENGINE=numpy WT_API_KEY=choose-a-long-secret uvicorn api:app --host 0.0.0.0 --port 8000
```

| Call | What it does |
|---|---|
| `GET /health` | Is it running, which engine and model version |
| `POST /v1/score` (multipart field `file`, add `?e142=true` for E142 XML) | Score one uploaded file; answers with one result per wafer |
| `GET /v1/alerts` | Current trend alerts and new-pattern candidates |
| `GET /v1/history?since=2026-12-01` | Scored wafers from the history |

When `WT_API_KEY` is set every call except `/health` needs the header `X-API-Key: <key>`. Uploads are capped at
`WT_MAX_UPLOAD_MB` (default 200). Interactive documentation is at `http://<host>:8000/docs`.

Example:

```bash
curl -H "X-API-Key: $KEY" -F file=@LOT123.stdf "http://triage-server:8000/v1/score?e142=true"
```

### 3. Drop folder (no programming on the fab side)

Point the tester's or yield system's export at a shared folder:

```bash
cd src && WT_ENGINE=numpy python drop_folder.py --in /share/wafer_in --out /share/wafer_out
```

Every few seconds it scores new files in `--in`, writes results to `--out`, and moves each input file to
`processed/` (or to `failed/` with a `.error.txt` saying why). Files still being written are left alone: it skips
files that changed in the last 2 seconds and names ending in `.part`, so a writer can copy to `name.part` and rename.

## Docker

The image holds only the NumPy engine (no PyTorch), is about 310 MB, and runs as a non-root user.

```bash
docker build -t wafer-triage .
docker run -d -p 8000:8000 -v $PWD/data:/data -e WT_API_KEY=choose-a-long-secret wafer-triage
```

`docker compose up -d` starts the API and the drop folder together, sharing `./data`
(`./data/in` for files, `./data/out` for results, `./data/history.sqlite` for the history).

## Settings

All are environment variables and all are optional.

| Variable | Default | Meaning |
|---|---|---|
| `WT_ENGINE` | `torch` if installed, else `numpy` | `numpy` needs only NumPy and gives the same calls (checked by `check_numpy_twin.py`) |
| `WT_MODEL_DIR` | `models/final` | Model folder |
| `WT_NO_REVIEW` | `1` | `1`: no-reviewer mode (about 1% missed defects, both checks on). `0`: route uncertain wafers to a person |
| `WT_DB` | `runs/history.sqlite` (`/data/history.sqlite` in Docker) | History database |
| `WT_GOOD_BINS` | STDF pass flag, else bin 1 | Hard bins counted as passing, for example `1,2` |
| `WT_PRODUCT_CONFIG` | none | JSON file with per-product settings (next section) |
| `WT_API_KEY` | none | Key the API asks for |
| `WT_MAX_UPLOAD_MB` | `200` | Largest upload the API accepts |

## Per-product settings and bin codes

Products differ: which bins count as good, what each bin means, and how many missed defects a product can afford.
Put these in a JSON file and point `WT_PRODUCT_CONFIG` at it (example: `docs/product_config.example.json`).
`default` applies to every product; a product's own entry overrides it key by key. A typo in a key is refused at
start-up rather than ignored.

```json
{
  "default": {"good_bins": [1], "sensitivity": "default",
              "bin_names": {"1": "Pass", "5": "Leakage", "6": "Functional", "7": "Continuity", "8": "Speed"}},
  "products": {
    "AUTO-MCU-28":   {"sensitivity": "strict", "alerts": {"ratio": 1.5}},
    "CONSUMER-PMIC": {"good_bins": [1, 2], "sensitivity": "relaxed", "bin_names": {"2": "Pass (grade B)"}}
  }
}
```

| Key | Meaning |
|---|---|
| `good_bins` | Bins counted as passing for this product. Applied after the file is read, so pass/fail follows the product's own bin list |
| `sensitivity` | How hard the tool looks for defects (table below), or a number: the threshold on the tool's defect score, 0 to 1. Numbers set before the second check was added (December 2026) mean something different now, so set them again |
| `bin_names` | Names shown next to bin numbers in results and in the reviewer workspace |
| `alerts` | Overrides for this product's trend alerts, for example `{"ratio": 1.5}` to alert at 1.5 times the usual rate |

Sensitivity levels, set on WM-811K validation lots and checked on test lots (`models/final/sensitivity.json`, `src/fit_second_check.py`):

| Level | Target missed defects | Missed on test lots | Good wafers flagged on test lots |
|---|---|---|---|
| `strict` | 0.5% | 0.63% | 4.1% |
| `default` | 1% | 1.15% | 2.5% |
| `relaxed` | 2% | 1.88% | 1.6% |
| `lenient` | 5% | 5.64% | 0.5% |

The product field comes from the STDF MIR part type or the CSV `product` column. E142 files carry no product, so they
use `default`.

What bins can and cannot tell: the model looks at where dies fail, not at their bins, because no public wafer data
has bin codes to learn from. Bins are kept through scoring and shown next to the call so an engineer can see
whether a pattern is one failure mechanism. A model that uses bins needs a fab's own labelled data.

## Trend alerts

After each lot, the tool compares the share of wafers with each defect type in the newest lot against the 20 lots
before it, separately for all wafers, each product and each tester. It raises an alert when the newest lot is clearly
worse: at least 3 wafers, at least twice the usual share, and a one-sided binomial test that passes a 1% false-alarm
level shared out over every product, tester and type tested. Lots under 10 wafers are pooled with the lots just
before them (at most 3).

On WM-811K lots (in file order, one product at a time) the rule fired about 3 times per 100 lots on the data as it
is; some of those look like real excursions in the data. With a simulated scratch problem on 20% of wafers for 3
lots it fired within 3 lots in 97% of trials where lots had 10 or more wafers, and in all of them at 30%
(`reports/trends_eval.json`, `src/eval_trends.py`).

An alert says where to look (which type, product or tester), not what caused it. "New-pattern candidates" lists
recent wafers the tool could not place, such as row stripes, unknown products or maps unlike any labelled wafer.

## Process causes: where in the fab to look

Two steps, on the **Process causes** page or from the command line.

1. **Shape to process area.** Each defect type comes with the process areas that usually cause it, why, and what to
   check (`src/process_causes.py`; for example Scratch: CMP, handling, brush scrubbers). These are rules of thumb from
   fab practice, not learned from data, and they cannot name a machine. Trend alerts show the same hint.
2. **Commonality on route history.** Export each lot's route from the MES (lot history or WIP history report) as a
   CSV with one row per lot and step:

   ```
   lot,step,tool,chamber,area
   LOT1234,Poly etch,ETCH-02,B,Etch
   LOT1234,Oxide CMP,CMP-01,,CMP
   ```

   `chamber` and `area` are optional (the area is guessed from the step name). Lot ids must match the history.
   For a defect type, every tool and chamber is compared with the other tools at the same step. A suspect must have
   at least 1.5 times the share of affected wafers, at least 3 such wafers, stand out in lots as well as wafers
   (wafers in a lot share a route), and pass a 1% level shared over all tools tested. Tools that ran almost the same
   lots are shown as impossible to tell apart.

   ```
   python src/commonality.py --history runs/history.sqlite --routes routes.csv [--type Scratch] [--last-lots 60]
   ```

No public dataset has route history, so the demo uses **simulated** routes (`app/demo_routes.csv`,
`src/build_demo_routes.py`) with one planted cause (Edge-Loc lots sent mostly through ETCH-02 chamber B). On simulated
routes over the demo's real calls (`reports/commonality_eval.json`, `src/eval_commonality.py`): 1 of 800 analyses with no
cause named a suspect; a tool that added the defect to 20% of its wafers for 120 lots was named first in all but 1 of
400 trials, and one bad for the newest 40 lots was named first in 92% when the newest 60 lots were analysed. A suspect
is where to look; confirm it with the tool's own logs and sensor data.

## Checking an installation

```bash
python -m pytest tests -q
```

The end-to-end test writes synthetic STDF files for 26 lots on two testers, scores them through the service and the
API, and checks that an edge-ring problem in the newest lot on one tester raises an alert naming that type and tester,
and that no alert fires before it. It needs no dataset.

## What the tool does not know yet

- It was trained on public data (WM-811K and MixedWM38), which has no bin codes, testers or times. On a new fab's
  products, run it alongside the current process for a few weeks and compare before relying on it.
- Products whose grid size it has never seen are routed as "unknown product" rather than guessed.
- Corrections made in the reviewer workspace are saved as labelled data (`reviews/`) for retraining; retraining
  itself is a separate step.
