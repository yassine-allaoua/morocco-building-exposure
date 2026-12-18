# Per-building residential exposure of Morocco: code of the paper

**[Open the map viewer](https://morocco-building-exposure.pages.dev/)**: every building of the 961 communes of the study zone, in 2D and 3D (password protected).

This repository holds the code behind the results of *From census tables to individual buildings: seismic exposure in Morocco
using satellite imagery and artificial intelligence* (article in review; its reference is added here on publication).
For every building of the study zone
(961 communes), the model estimates the wall material group, the building type, the storeys, the homes, the age group and the code
level from open building outlines, census tables, global layers, OpenStreetMap and satellite imagery. The data are on Zenodo
([doi:10.5281/zenodo.24805838](https://doi.org/10.5281/zenodo.24805838)); this version of the code is archived at
[doi:10.5281/zenodo.24806864](https://doi.org/10.5281/zenodo.24806864).

<a href="https://morocco-building-exposure.pages.dev/"><img src="docs/overview.png" alt="Overview: zone figures by region, held-out test AUCs, the study zone map, Meknès in the 3D map viewer and a close view of Tounfite" width="100%"></a>


## FAQ

**Why is the type, storeys or homes of a building wrong? Why are some buildings missing?** These are model estimates, not a
survey: errors occur for single buildings. The buildings are those of the outline datasets (Google Open Buildings first,
GlobalBuildingAtlas where Google has none), so a building missing there is missing here too, and the storeys are derived from
GlobalBuildingAtlas heights. See the [paper](#how-to-cite) for the held-out test results and further details.

**Are the images or image features included?** No. The imagery (Esri World Imagery Wayback; Mapbox Satellite for labelling) and the
features computed from it are not redistributed; `zone_gpu_features.py` computes them from your own tiles. No code here downloads
imagery.

**Where are the SIG-Maroc commune outlines?** Not redistributed: SIG-Maroc's terms forbid reproducing or distributing its content
without its permission. Obtain the layer from [SIG-Maroc](https://sig-maroc.com/donnees/limites-administratives-maroc); the
outputs carry the HCP commune codes.

**Is the GEM grid included?** No; the GEM Foundation provides its 1 km residential exposure grid on request.

**Every residential building of the zone?** Yes: the record holds every building of the 961 communes of the study zone, keyed
by outline source and id.

## Data access

| File | Content | Licence |
|---|---|---|
| `main.zip`, `zone_frame.zip`, `zone_inputs.zip`, `zone_place.zip` | per-building results for every building of the study zone, keyed by `source` and `id`; the fixed inputs of the frame and placement steps (model files, villa parameters, storey parameters, home-score fits); wall and occupancy labels and the held-out test sets | CC BY-NC 4.0 |
| `odbl.zip` (folder `odbl/`) | the outlines that GlobalBuildingAtlas takes from OpenStreetMap and Microsoft, with their area, perimeter, shape and centre point; OpenStreetMap tags and values; the medina layer (OpenStreetMap outlines and wall rings, and outlines drawn by the authors) | ODbL 1.0 |
| `google.zip` (folder `google/`) | the Google Open Buildings outlines used | CC BY 4.0 |
| `buildings_<code>_<province>.gpkg` (43), `buildings_<code>_<province>_odbl.gpkg` (34), `ready_files_check.csv`, `README_ready_files.md` | every building of the study zone ready to use, one file per province (see below) | CC BY-NC 4.0; Google Open Buildings outlines CC BY 4.0; `_odbl` files ODbL 1.0 |

A table whose rows mix licences is split by cell: the main file keeps every row and leaves those cells empty, and the file of
the same name in `odbl/` or `google/` holds them with their row number and building key. `docs/FILES.md` gives the licence of
each file and lists the inputs you obtain from their providers. Not in the record: the provider data, the imagery and the image
features, the inputs of step 3 that only serve to make the zone frames (zone keys, strata, frame preparation, mask cache), and
the national attributes with the heights of the added tiles (they cover communes outside the study zone).

### Buildings ready to use: one file per province

The record also holds every building of the study zone ready to use, in one GeoPackage per province (EPSG:4326, 10 to 255 MB
each). No code is needed:

1. Choose the area: one or several communes, a whole city, province or region, or a bounding box. `data/communes.csv` lists the
   961 communes with their province and region, the province file that holds each one (`file`, and `odbl_file` when the province
   also has OpenStreetMap or Microsoft outlines) and the commune's extent (`min_lon`, `min_lat`, `max_lon`, `max_lat`, EPSG:4326).
   For a bounding box, take the communes whose extent overlaps the box. A city can be several communes, and some commune names
   exist in several provinces: check the province column.
2. Download the files named in `file` and `odbl_file` for those communes from the record (https://doi.org/10.5281/zenodo.24805838).
   The `_odbl` file holds the outlines that come from OpenStreetMap or Microsoft (ODbL 1.0), which the main file cannot hold.
3. Open the files in QGIS, or with `geopandas.read_file`. Keep your communes with a filter on `iso` (or `commune`), or your box
   with `geopandas.read_file(file, bbox=(min_lon, min_lat, max_lon, max_lat))` or the QGIS Clip tool. To draw the OpenStreetMap
   and Microsoft buildings, join the two files on `building_key` (for a box, select them in the `_odbl` file, which holds their
   outline and centre point).

Each row is one outline: commune, province and region; building type and its name; wall material group (earthen or stone,
concrete, other); storeys; homes (census dwellings placed in the building); code level; GlobalBuildingAtlas height; centre point,
area and outline. Outlines without homes are non-residential buildings or urban outlines under 20 m², which the method does not
count as buildings (`type_name` says which). `README_ready_files.md` in the record lists the columns and the licences: values
CC BY-NC 4.0, Google Open Buildings outlines CC BY 4.0, GlobalBuildingAtlas outlines CC BY-NC 4.0, OpenStreetMap and Microsoft
outlines ODbL 1.0.

With an AI agent that can run Python and reach the internet, copy the text below and replace `<AREA>` with communes, a city,
a province, a region or a bounding box (min_lon, min_lat, max_lon, max_lat) in the study zone:

```text
Get the per-building exposure data of <AREA> (Morocco). Use Python in a new folder.
1. Read data/communes.csv of https://github.com/yassine-allaoua/morocco-building-exposure (columns iso, commune, province,
   region, file, odbl_file, min_lon, min_lat, max_lon, max_lat). If <AREA> is names, find their communes: a city can be several
   communes, and some names exist in several provinces. If <AREA> is a bounding box, take the communes whose extent overlaps it.
   Show me the communes with their province and wait for my confirmation. If none is found, <AREA> is outside the study zone:
   say so and stop.
2. From the record https://doi.org/10.5281/zenodo.24805838 (file list: https://zenodo.org/api/records/24805838), download the
   files named in the columns file and odbl_file (when not empty) of those communes.
3. Read layer buildings of each file and keep the chosen communes (column iso). Give the rows without an outline the outline,
   centre point and area of the _odbl file (layer odbl_outlines), joining on building_key. For a bounding box, then keep the
   buildings whose outline intersects the box. Write one GeoPackage (layer buildings) and one CSV without the outline.
4. Tell me the licences (README_ready_files.md of the record) and how to cite the record and the article.
```

The codes in the results (types, code levels) are explained under [Codes in the data and the logs](#codes-in-the-data-and-the-logs).
In `data/communes.csv`, the commune code and the province and region names come from the HCP 2024 legal population table and the
commune name from the record; `folder` is the folder of the record's zips that holds the commune. For the other per-building
columns (age group, the frame columns) and to re-run the code, use the zips above and `assemble_record.py`.

## Run the code

Python 3.13.9 on CPU, except `zone_gpu_features.py` (a CUDA GPU; its docstring names the image decoder it needs). `requests` only
for `capture_dates.py fetch`:

```
conda create -n exposure python=3.13
conda activate exposure
pip install numpy==2.3.5 pandas==2.3.3 scipy==1.16.3 scikit-learn==1.7.2 statsmodels==0.14.5 geopandas==1.1.3 shapely==2.1.2 pyproj==3.7.2 pyogrio==0.12.1 rasterio==1.5.0 pyarrow==21.0.0 duckdb==1.5.5 matplotlib==3.10.6 pillow==12.0.0 openpyxl==3.1.5 threadpoolctl==3.5.0 torch==2.11.0 torchvision==0.26.0 requests==2.32.5
```

Download the six zip files of the record, unzip them all into one folder `RECORD` and put its tables back together first, into
a new folder (the record stays as downloaded):

```
python src/assemble_record.py --record RECORD --out DATA
```

The scripts read their inputs through a json file of key -> path, named by the environment variable `EXPOSURE_DATA` or given with
`--data` (relative paths from the json's folder). `DATA` holds four: `zone_place_data.json` (step 4, `zone_place.py --data`),
`demo_data.json` (the 14 demonstration communes), `tables_data.json` (`EXPOSURE_DATA` of `run_table8.sh` and step 5) and
`fit_data.json` (steps 1 and 2); `out` is the folder the scripts write to. Put the inputs you obtain from their providers
(`docs/FILES.md`) into `DATA` under the names these json files give them. Run every script as `python -I -X utf8 src/<script>` with `NUMEXPR_MAX_THREADS=1`. Each script's docstring gives
its inputs, outputs, checks and options.

The chain, in order. Each step reads the outputs of the steps before it, or the deposited copies of those outputs, so a run can
start at any step:

1. **Building-type model.** `storeys.py estimate` (storey parameters from OpenStreetMap `building:levels`); `model_refit.py <tag>`
   (final fit: `final_refit.py` with the storey and dwelling rules; writes `final_model_<tag>.pkl` and the predictions in `out`).
   The villa parameters of the dwelling rule (`villa_fit_model`) are a fixed input of the fit: `villa_fit_v4.py` made them from
   the predictions of the previous fitting round. The image features of the labelled buildings and of the national sample are not
   redistributed; they were computed with the method of `zone_gpu_features.py`.
2. **Held-out tests.** `heldout_rerun.py <job> <final tag> <suffix>` for the jobs `fresh`, `checks`, `random_province` and
   `earthen_region`; `bash run_mountain.sh <suffix of the earthen_region job>` (mountain test, run twice and compared);
   `score_occupancy_test.py <tag>`; `villa_checks.py`.
3. **Zone frame.** Every zone commune, one at a time, with the fitted parts fixed (`frozen`, `model`, `villa_fit_model`,
   `storey_params`):
   ```
   python -I -X utf8 src/zone_frame_prep.py mode=zone stage=A
   python -I -X utf8 src/zone_frame_prep.py mode=zone
   python -I -X utf8 src/zone_attributes.py mode=zone
   PIL12_DIR=<dir> python src/zone_gpu_features.py <your tile folder> <features folder> mode=run     # GPU
   python -I -X utf8 src/zone_frame.py mode=zone
   python -I -X utf8 src/zone_mask.py mode=cache
   python -I -X utf8 src/zone_mask.py mode=zone
   python -I -X utf8 src/zone_heights.py mode=zone absent=<cells not in the GBA height archive>
   ```
4. **Placement and ages.** `zone_place.py --data <placement json> --out <folder>` places the census dwellings of each commune in
   its outlines and dates them (`placement.py`, then `age_code.py`, with the switches of `zone_settings.py`); `bash run_table8.sh`
   places the 14 demonstration communes (base case) and the sensitivity cases of Table 8 on 15 communes.
5. **Tables and figures.** `national_census_units.py` (census units of every commune); `shares.py --gem` (the GEM side of the
   comparison in the 961 communes, `gem_compare.csv` and `gem_compare_counts.csv`: only their GEM columns are read);
   `zone_numbers_every_building.py`, `zone_numbers_table7.py`, `gem_code_by_dwellings.py` (Table 7 and the GEM comparison on
   every placed building); `zone_tally.py` and `zone_tally_tables.py` (tallies by type, age group, code level and storeys);
   `t8_table.py`, `t9_table.py` (Tables 8 and 9); `make_table_heldout.py`, `make_table5.py`, `make_table6.py`,
   `make_table_occupancy.py`, `make_fig4_fig5.py` (held-out tables and figures); `capture_dates.py summary` (imagery dates).

The frames of the 14 demonstration communes and of the Table 8 cases are inputs of step 4 (`table8_frame`, `table8_heights`).
In the 5 communes of `zone_settings.TALL_TABLE` (Casablanca and Rabat), step 4 also reads `data/tall_buildings.csv` (key
`tall_override`): 13 outlines of listed buildings set non-residential by hand, and 10 outlines of 8 towers whose height was
set by hand (40 to 64 m); the `note` column of each row says which.

**Reproducibility.** The released code was run again and its outputs compared with the stored outputs of the final version.
Step 4 (placement and ages), all 947 zone communes: every output table equal; the run summaries differ only in two reworded
rule descriptions and one added key; the 5 communes of `data/tall_buildings.csv` were also run from that file: equal. From the
record itself (unzipped and put back together, provider files added): `zone_place.py` on 9 communes of every placement variant,
and `run_table8.sh` (the 14 demonstration communes and the Table 8 cases on 15 communes): every output table equal to the final
version, and Tables 8 and 9 equal.
Step 3, on small communes: `zone_frame_prep.py` (second pass, from the stored first-pass shards) on the tiles of three communes,
`full_wrap.py` (the worker of `zone_attributes.py`) on one, `zone_frame.py` on six, `zone_mask.py mode=zone` (stored cache) on
one and `zone_heights.py` on three: equal. Step 5, from the stored placements and test logs: Tables 7, 8 and 9, the held-out
tables of `make_table_heldout.py` (Table 5 and Table S13), the occupancy table, Figures 4 and 5 and the zone tallies:
equal, apart from reworded labels; `make_table5.py` and `make_table6.py` were compared on one other test configuration only
(equal), as no stored copy of their output for the final configuration exists. Not run again: the model fits and held-out test
fits of steps 1 and 2, the first pass of `zone_frame_prep.py`, `zone_attributes.py` as a whole, `zone_mask.py mode=cache` and the image
features of `zone_gpu_features.py`. The test logs in the record are copies with internal run markers removed; the tables made
from them are byte-equal to those made from the original logs.

## Code map

The modules are in `src/`.

| Part | Module | What it does |
|---|---|---|
| Common | `common.py` | input table, shared names, GBA tile list |
| | `assemble_record.py` | puts the tables of the record back together from their licence folders |
| | `zone_settings.py` | the communes of the study zone and the placement switches of each |
| Model | `model_train.py`, `two_stage.py` | building-type model: two-stage fit to the census shares and the wall labels |
| | `storeys.py`, `storey_rule_v2.py`, `storey_rule_v2_patch.py` | storey rule from the GBA height; its parameters from OSM `building:levels` |
| | `dwelling_rule_v4.py`, `villa_share.py`, `villa_fit_v4.py` | dwellings per building; census villa targets; villa parameters per commune |
| | `model_refit.py`, `final_refit.py` (+ `_tail`) | the final fit on all provinces and all labels |
| | `event_attributes.py` | building attributes of a keys table: strata, area, GBA height, GHS-OBAT, WSF, roads, terrain |
| Tests | `heldout_rerun.py` (+ `_tail3`), `two_stage_fresh.py`, `model_checks.py` (+ `_tail`), `eval_final.py` (+ `_tail`), `zone_fit_earthen_region.py` (+ `_tail`) | held-out tests with the final configuration: development split, random-province and earthen-region tests |
| | `run_mountain.sh`, `mountain_scores_dump.py`, `mountain_dump_tail.py`, `score_mountain.py`, `score_mountain_run.py` | mountain test |
| | `score_occupancy_test.py` | occupancy test |
| | `villa_checks.py`, `heldout.py`, `shares.py` | villa checks (Online Resource 1, Section S9); `shares.py --gem`: GEM side of Table 7 |
| | `gem_compare.py` | GEM exposure model shares in the covered communes, against the model's |
| Zone frame | `zone_frame_prep.py`, `zone_lib.py` | frame outlines: Google first, GBA where Google has none; strata, hosts, isolation |
| | `zone_attributes.py`, `full_wrap.py` | building attributes of the frame outlines |
| | `zone_gpu_features.py` | DINOv2 image features from a local tile folder (GPU) |
| | `zone_frame.py` | predictions, dwelling multiplier, census match, home score and whole-number fill per commune |
| | `zone_mask.py`, `osm_nonres.py` | non-residential mask: GHS-OBAT, OpenStreetMap tags, outline swap |
| | `zone_heights.py`, `raster_heights_zone.py` | heights input of the placement |
| | `capture_dates.py` | imagery capture dates (the only network call: metadata, no image) |
| Placement | `zone_place.py` | placement and ages of every zone commune |
| | `placement_inputs.py` | placement inputs: census types, apartment size, shop floors, non-residential mask, heights |
| | `placement.py` | places the census dwellings of one commune in its outlines |
| | `apartment_cap.py` | apartment floor area: at least one home per 150 m², no flat under 50 m² |
| | `age_code.py` | building ages and code levels of the placed dwellings |
| | `t8_common.py`, `t8_common_rules.py`, `t8_place.py`, `t8_check.py`, `run_table8.sh` | the Table 8 cases on 15 communes |
| Outputs | `national_census_units.py` | census units of every commune |
| | `zone_numbers_every_building.py`, `zone_numbers_table7.py`, `gem_code_by_dwellings.py` | Table 7 and the GEM comparison |
| | `zone_tally.py`, `zone_tally_tables.py` | tallies by type, age group, code level and storeys |
| | `t8_table.py`, `t9_table.py` | Tables 8 and 9 |
| | `make_table_heldout.py`, `make_table5.py`, `make_table6.py`, `make_table_occupancy.py`, `make_fig4_fig5.py`, `figure_style.py` | held-out tables and figures |

## Codes in the data and the logs

| Code | Meaning |
|---|---|
| `ours2`, `ms`, `osm`, `google` | source of a GlobalBuildingAtlas outline: its own polygon, or one it takes from Microsoft, OpenStreetMap or Google (`ms` and `osm` are ODbL) |
| `gob` | source: Google Open Buildings outline (`gob` / `gba` in the names of the image-feature parts) |
| `piece` | part of a GBA polygon that holds several Google buildings |
| `PS`, `CH`, `AV`, `MK` | earthen or stone house, concrete house, apartment or villa building, makeshift (`qPS` … `qMK`: class shares) |
| `ES`, `C` | earthen or stone, concrete (material groups) |
| `villa`, `apt`, `AV0` | placement types: villa, apartment building, apartment-or-villa building without homes |
| `NR`, `NR_removed`, `NONRES` | annex of a villa (outline < 100 m², no homes); outline removed when the placement loads the outlines; both, in the figures |
| `CDN`, `CDL`, `CDM` | code level: no code, low code, moderate code |
| `A` … `E` | commune input class: A full inputs inside the Google extract box, B other fit commune, C drawn after the fit, D an input missing, E not extracted; study zone = A or C with GBA cover ≥ 0.90 |
| `DESERT_T`, `MOUNTAIN_T`, `PLAIN_T` | the three zones of the earthen-region test |
| `round1`, `round2` | first and second labelling rounds |
| `GATE`, `CHECK` | checks printed in the logs (True / False and counts) |

## Licence

Code: MIT licence with the Commons Clause (no commercial use), see `LICENSE`. Data: CC BY-NC 4.0, with `odbl.zip`
(ODbL 1.0) and `google.zip` (CC BY 4.0); see `docs/FILES.md`. Reused data:
GlobalBuildingAtlas (Zhu et al. 2025; CC BY-NC 4.0, ODbL for its OpenStreetMap and Microsoft polygons); Google Open Buildings v3
(Sirko et al. 2021; CC BY 4.0); OpenStreetMap © OpenStreetMap contributors, ODbL 1.0; GHSL, including GHS-OBAT, © European Union,
CC BY 4.0 (Pesaresi et al. 2024; Florio et al. 2024); WSF evolution and WSF-3D © DLR, CC BY 4.0; WorldPop, CC BY 4.0; Relative
Wealth Index (Chi et al. 2022), CC BY-NC 4.0; Copernicus DEM; census tables of the Haut-Commissariat au Plan (HCP).

## How to cite

```bibtex
@dataset{allaoua_exposure_data,
  author    = {Allaoua, Yassine},
  title     = {From census tables to individual buildings: seismic exposure in Morocco using satellite imagery and artificial intelligence (data)},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24805838}
}
@software{allaoua_exposure_code,
  author    = {Allaoua, Yassine},
  title     = {From census tables to individual buildings: seismic exposure in Morocco using satellite imagery and artificial intelligence (code)},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24806864}
}
```

The article reference and the year of the records are added on publication.
