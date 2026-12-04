# Input files and their licences

One row per data key read by the scripts (`common.data_path(key)`; the key -> path json is named by `EXPOSURE_DATA` or given with
`--data`). Where: **record** = in the Zenodo record; **yours** = you obtain it from its provider (licence of the provider);
**made** = written by a script of this repository from other inputs (the step in brackets), also in the record where noted;
**not redistributed** = made from the imagery: compute it from your own tiles. The record holds everything needed to re-run steps 4 and 5 (placement, ages, tables). The large inputs of steps 1 to 3 that are
not needed for steps 4 and 5 are not in it, since those steps also need the image features, which are not redistributed
(computed from the imagery under its provider's terms: recompute them with `zone_gpu_features.py` from your own tiles).

The record is a set of zip files (Zenodo keeps a flat list of files); unzip them all into one folder `RECORD`. Each zip has one licence:

- `main.zip`, `zone_frame.zip`, `zone_inputs.zip`, `zone_place.zip`: CC BY-NC 4.0 (in keeping with the non-commercial licences of
  GlobalBuildingAtlas and the Relative Wealth Index);
- `odbl.zip` (folder `odbl/`), ODbL 1.0: the outlines that GlobalBuildingAtlas takes from OpenStreetMap and Microsoft (outline source
  `osm`, `ms`) with their area, perimeter, shape and centre point, the OpenStreetMap tags and values, and the files drawn from OpenStreetMap;
- `google.zip` (folder `google/`), CC BY 4.0: the Google Open Buildings outlines used (source `gob`).

A table whose rows mix licences is split by cell. The main file keeps every row, with those cells left empty. The file of the
same name in `odbl/` or `google/` holds them, with the row number and the building key (`source`, `id`). Before a run,
`python src/assemble_record.py --record RECORD --out DATA` puts the tables back together. Model values, GBA heights (GBA.LoD1,
CC BY-NC 4.0), the other columns of these rows and the outlines of GlobalBuildingAtlas's own polygons stay in the main files.

The record holds four data tables (json of key -> path, paths relative to the record): `zone_place_data.json` (`zone_place.py`,
step 4), `demo_data.json` (the 14 demonstration communes), `tables_data.json` (`EXPOSURE_DATA` of `run_table8.sh` and the table
makers of step 5) and `fit_data.json` (steps 1 and 2). They name the files you obtain from their providers under the file names of
`src/common.py` (`FILES`): put those files into `DATA` under these names. Files whose content differs between the zone run and the
demonstration communes are under `zone/` and `demo/`.

`out` is the folder the scripts write to; a key marked made (step) can point at that step's output in `out` or at the deposited copy.

## Building-type model and held-out tests

| Key | Content | Where | Licence |
|---|---|---|---|
| strata | national table of the GBA outlines: commune, region, GHS-SMOD class, terrain class, area | not in the record (input of steps 1 to 3, which also need the image features) | - |
| national_attributes | building attributes of the national sample (`event_attributes.py`) | record | CC BY-NC 4.0 |
| national_attributes_all_tiles | the same with the GBA heights of the added tiles | not in the record (it covers communes outside the study zone); the fits of steps 1 and 2 read it | - |
| sample_attributes | the drawn buildings of the first label set, in task order | record | CC BY-NC 4.0 |
| labels_train, labels_targeted, labels_adobe_areas, labels_al_round1, labels_round2_train | wall labels of the development sets | record | CC BY-NC 4.0 (labels by the authors) |
| frozen_random_province, frozen_earthen_region, frozen_mountain, labels_batch4, batch4_points | labels of the held-out tests, frozen before scoring | record | CC BY-NC 4.0 |
| mountain_sample, occupancy_sample, occupancy_scores, labels_occupancy_f, _s, _w, _urban | mountain and occupancy tests: drawn buildings, scores written before labelling, labels | record | CC BY-NC 4.0 |
| event_keys, event_attributes, event_taxonomy_wide, event_taxonomy_pre2023 | buildings of the earthquake-zone communes: keys, attributes, visible classes | record | CC BY-NC 4.0 |
| visual_model | visible-class model (region list and coefficients) | record | CC BY-NC 4.0 |
| heldout_split_model, first_split_model, two_stage_model | the held-out province lists of the earlier fits (only `held_out` is read) and the two-stage model they are compared with | record | CC BY-NC 4.0 |
| event_pred_two_stage, national_pred_final | predictions of the two-stage model and of the final fit (`model_refit.py`) | made (fit), record | CC BY-NC 4.0 |
| national_pred_covered | covered communes of the national GEM comparison (`gem_compare.py`; column iso) | record | CC BY-NC 4.0 |
| villa_fit_model | villa parameters of the dwelling rule per commune (`villa_fit_v4.py`) | made (fit), record | CC BY-NC 4.0 |
| model | the final model (`final_model_<tag>.pkl` of `model_refit.py`) | made (fit), record | CC BY-NC 4.0 |
| osm_levels | OpenStreetMap buildings with an integer `building:levels` matched to GBA outlines (input of `storeys.py estimate`) | record (`odbl.zip`) | ODbL 1.0 |
| storey_params, case_storey_params | storey parameters; the Table 8 ends (`storeys.py estimate`) | made, record | CC BY-NC 4.0 (fitted on OpenStreetMap `building:levels`; contains information from OpenStreetMap, ODbL 1.0) |
| image_features_sample, _targeted, _adobe_areas, _al_round1, _random_province, _round2_zone, national_features_dir, event_features_dir | image features of the labelled and sampled buildings (method of `zone_gpu_features.py`) | not redistributed | - |
| log_dev, log_random_province, log_earthen_region, log_mountain, log_occupancy | the logs of the tests (`model_checks`, `eval_final`, `zone_fit_earthen_region`, `score_mountain_run`, `score_occupancy_test`), read by the table makers | made (tests), record (copies with internal run markers removed; the tables made from them are byte-equal) | CC BY-NC 4.0 |
| heldout_villa_close, _tagged, _location, _cities, _points, _reference, _places | villa checks (`villa_checks.py`, `heldout.py`) | record | CC BY-NC 4.0; OSM points, tags and OSM-tagged buildings in `odbl/` |
| gem_compare, gem_compare_counts | GEM side of the comparison in the 961 communes (`shares.py --gem`) | made, record | CC BY-NC 4.0 |

## Zone frame

| Key | Content | Where | Licence |
|---|---|---|---|
| zone_keys_dir | zone keys per region: Google buildings (confidence ≥ 0.70, area ≥ 10 m²) and GBA outlines, and their communes | not in the record (input of step 3, which also needs the image features) | - |
| frozen | fitted parts of the frame: home-score coefficients, residential buildings per size cell | record | CC BY-NC 4.0 |
| zone_features_dir | image features of the zone frame outlines (`zone_gpu_features.py`) | not redistributed | - |
| dinov2_repo, dinov2_weights | DINOv2 code and ViT-B/14 weights | yours: Meta (facebookresearch/dinov2) | Apache 2.0 |
| no_imagery | communes without imagery | record | CC BY-NC 4.0 |
| terrain | 30 arc-second terrain grids: elevation, slope, relief (from GLO-90) | record | CC BY-NC 4.0 (Copernicus DEM licence) |
| medina | medina outlines | record | ODbL 1.0, in `odbl/` (OpenStreetMap outlines and wall rings, and outlines drawn by the authors) |
| zone_frame, zone_attributes_index | frame of each commune (`zone_frame.py`); its attribute files (`zone_attributes.py`) | made, record | CC BY-NC 4.0; OSM / Microsoft outline columns in `odbl/` |
| product, product_communes | non-residential rows of each commune (`zone_mask.py`) | made, record | CC BY-NC 4.0; outlines in `odbl/`, `google/` |
| heights | heights input of each commune (`zone_heights.py`) | made, record | CC BY-NC 4.0 |

## Placement, ages and tables

| Key | Content | Where | Licence |
|---|---|---|---|
| share_keys, share_rows, predictions, villa_fit | placement inputs of the zone communes: share rows, per-outline predictions, villa parameters | record | CC BY-NC 4.0 |
| tall_override | listed tall buildings of 5 communes (`zone_settings.TALL_TABLE`): outlines set non-residential by hand and towers whose height was set by hand (`note` column) | this repository, `data/tall_buildings.csv`; record | CC BY-NC 4.0 |
| zone_place_data, demo_data | the data tables of `zone_place.py` (zone communes) and of the 14 demonstration communes (Table 8) | record (`zone_place_data.json`, `demo_data.json`, paths relative to the record) | CC BY-NC 4.0 |
| zone_place_out, table8_place | placement and ages: zone communes (`zone_place.py`), Table 8 cases (`t8_place.py`) | made, record | CC BY-NC 4.0 |
| table8_frame, table8_heights | frames and heights of the 15 communes of each Table 8 case | record | CC BY-NC 4.0 |
| zone_numbers_communes, gem_code_by_dwellings, national_census_units | per-commune numbers of every placed building; GEM code shares by dwellings; census units of every commune | made (tables), record | CC BY-NC 4.0 |
| census_targets | census dwelling targets per commune | record | CC BY-NC 4.0 (from HCP tables, CC BY 4.0: source named) |
| house_young_shares, frame_communes, zone_communes, zone_rows, zone_meta, zone_villa_fit | young-house shares (age step); commune tables of the shares step | record | CC BY-NC 4.0 |
| capture_points | drawn points and their imagery capture dates (`capture_dates.py`) | not in the record (made from the imagery metadata) | - |

## Inputs from their providers

| Key | Content | Where | Licence |
|---|---|---|---|
| communes | commune layer | yours: SIG-Maroc (not redistributed) | provider's terms |
| census_urban, census_douars, cee_communes, cee_tabulations, rgph2014_communes | RGPH 2024 urban housing and douars tables; CEE 2024; RGPH 2014 per commune | yours: HCP | HCP terms (CC BY 4.0 for the indicators) |
| gba_outlines, gba_lod1_dir, gba_height_dir | GlobalBuildingAtlas outlines, LoD1 heights, height raster (0.2-degree cells) | yours: GlobalBuildingAtlas | CC BY-NC 4.0 / ODbL 1.0 |
| google_buildings_csv | Google Open Buildings v3, Morocco | yours: Google (HDX) | CC BY 4.0 |
| osm_pbf, osm_roads | OpenStreetMap extract of Morocco; its highway lines | yours: Geofabrik | ODbL 1.0 |
| ghs_obat, smod_dir, ghs_built_s, ghs_built_s_2020 | GHS-OBAT; GHS-SMOD R2023A; GHS-BUILT-S R2023A | yours: GHSL (JRC) | CC BY 4.0, © European Union |
| wsf_dir, wsf_evolution | WSF evolution | yours: DLR | CC BY 4.0 |
| glo90_dir | Copernicus DEM GLO-90 | yours: Copernicus | Copernicus DEM licence |
| gem_1km, gem_summary | GEM residential exposure 1 km grid; taxonomy summary | yours: GEM Foundation (grid on request) | GEM terms |

The file names of every key are in the four data tables of the record.
