"""common.py - shared by the release modules: the input table (default file names in a --data folder, or a json of key ->
path), the hash multiplier of the fixed-number orders (64-bit Fibonacci hashing of the map position), the names of the held-out
predictors, the GBA tile list in frame order and the columns of the Google Open Buildings csv."""
import glob, json, os
import numpy as np

HASH_MUL = np.uint64(11400714819323198485)
FILES = dict(
    frame='buildings_frame.parquet',            # outlines + model shares, storeys, home scores, census units per commune
    occupancy='occupancy_fill.parquet',         # whole-number occupancy fill
    attributes='building_attributes.parquet',   # road distance
    share_keys='share_rows_keys.parquet',       # final-fit share rows: keys, area, SMOD
    share_rows='share_rows.parquet',            # final-fit share rows: W, class shares, storeys
    predictions='predictions.parquet',          # model predictions per outline (p_3plus)
    product='product_buildings.parquet',        # product table (non-residential mask)
    product_communes='product_communes.json',   # product commune index
    capture_points='capture_points.csv',        # drawn points (one per zone commune) and their imagery capture dates (capture step)
    communes='communes.shp',                    # commune boundaries
    census_urban='rgph2024_urban_housing.xlsx', # RGPH 2024 urban housing by commune
    census_douars='rgph2024_douars.xlsx',       # RGPH 2024 douars population and households
    cee_communes='cee_communes.xlsx',           # CEE 2024 communes
    cee_tabulations='cee_tabulations.xlsx',     # CEE 2024 tabulations
    census_targets='census_targets.csv',        # census dwelling targets per commune
    villa_fit='villa_fit.csv',                  # villa share fit per commune
    storey_params='storey_params.json',         # storey blend parameters
    medina='medina_layer.gpkg',                 # medina outlines
    heights='heights/heights_{iso}.parquet',    # heights step output per commune
    house_young_shares='house_young_shares.csv',  # young-house share per commune (shares step)
    ghs_built_s='ghs_built_s/{name}.tif',       # GHS-BUILT-S R2023A 100 m, epochs 1975-2015
    ghs_built_s_2020='ghs_built_s/{name}.tif',  # GHS-BUILT-S R2023A 100 m, epoch 2020
    wsf_evolution='wsf_evolution/WSFevolution_v1_{tx}_{ty}.tif',  # WSF evolution 2 x 2 degree tiles
    zone_rows='zone_share_rows.parquet',        # study-zone share rows (shares step)
    zone_communes='zone_communes.parquet',      # sample communes: N_c, census dwellings, zone flag (shares step)
    zone_villa_fit='zone_villa_fit.csv',        # villa share fit per commune of the study-zone run (shares step)
    frame_communes='frame_communes.csv',       # every commune of the national frame (census young-share pool)
    zone_meta='zone_meta.json',                 # bootstrap draw order size (shares step)
    zone_villa_fit_sensH='zone_villa_fit_sensH.csv',   # villa fit of the Table 8 villa case (height only where no urban census)
    case_rows='cases/{case}_rows.parquet',     # Table 8 case: the per-building columns the case changes
    case_storey_params='case_storey_params.json',   # Table 8 cases with their own storey rule
    gem_1km='Exposure_MAR_RES_1km.csv',         # GEM residential exposure model for Morocco, 1 km grid (user download)
    gem_summary='Exposure_Summary_Taxonomy.csv',  # GEM public summary by taxonomy (user download)
    heldout_mountain='heldout/mountain_rows.parquet',  # mountain test: drawn buildings, labels, model predictions (held-out step)
    heldout_earthen_region='heldout/earthen_region_rows.parquet',  # earthen-region test: labelled buildings, held-out fit predictions (held-out step)
    heldout_random_province='heldout/random_province_rows.parquet',  # random-province test: labelled buildings, held-out fit predictions (held-out step)
    heldout_dev='heldout/dev_rows.parquet',      # development set: labels and predictions of the same fit (held-out step)
    heldout_dev_communes='heldout/dev_communes.parquet',  # development communes: shares of each version (held-out step)
    heldout_layers='heldout/layers_rows.parquet',  # layers test: drawn buildings, labels, predictions with / without layers (held-out step)
    heldout_repeat='heldout/repeat_rows.parquet',   # blind repeat of 100 wall labels: first and second answers (held-out step)
    heldout_occupancy='heldout/occupancy_rows.parquet',   # occupancy test: drawn outlines, home score, lookup, answers (held-out step)
    heldout_occupancy_context='heldout/occupancy_context.parquet',   # labels the home score was fitted on, frame cells (held-out step)
    heldout_villa_close='heldout/villa_close_rows.parquet',   # villa closeness check: GBA sample of the zone, residential (held-out step)
    heldout_villa_tagged='heldout/villa_tagged_rows.parquet',   # villa check: OSM-tagged sample buildings in urban cells (held-out step)
    heldout_villa_location='heldout/villa_location_rows.parquet',   # villa check: sample buildings in urban cells of the cities (held-out step)
    heldout_villa_cities='heldout/villa_location_cities.parquet',   # villa check: city names and centre markers (held-out step)
    heldout_villa_points='heldout/villa_location_points.parquet',   # villa check: OSM city / town points inside each city (held-out step)
    heldout_villa_reference='heldout/villa_reference_rows.parquet',   # villa reference: OSM-tagged GBA buildings in urban cells (held-out step)
    heldout_villa_places='heldout/villa_place_points.parquet',   # villa reference: OSM city / town points of the extract (held-out step)
    heldout_label_smod='heldout/label_smod.parquet',  # GHS-SMOD class of the labelled held-out buildings (held-out step)
    heldout_meta='heldout/heldout_meta.json',    # per test set: constant-rate baseline, held-out provinces, label-set sizes (held-out step)
    labels_targeted='labels/targeted.csv',      # targeted label set
    labels_adobe_areas='labels/adobe_areas.csv',   # label set of the earthen-wall areas
    no_imagery='no_imagery_communes.txt',       # communes without imagery (left out)
    model='model/final_model.pkl',              # the final building-type model (model_refit.py: final_model_<tag>.pkl)
    # storey parameters (storeys.py estimate)
    osm_levels='osm_levels.csv',                # OSM buildings with integer building:levels matched to GBA footprints (IoU >= 0.5)
    gba_tiles='raw/gba_tiles',                  # GBA footprint tiles, parquet (user download, converted)
    terrain='frame/terrain.npz',                # 30 arc-second terrain grid: elevation, slope, relief (zone frame strata)
    # building-type model and held-out tests (model_refit.py, heldout_rerun.py and the scripts they run)
    strata='model/strata.parquet',              # national table of the GBA outlines: commune, region, GHS-SMOD, terrain class, area
    national_attributes='model/national_attributes.parquet',   # attributes of the national sample (event_attributes.py)
    national_attributes_all_tiles='model/national_attributes_all_tiles.parquet',   # the same with the GBA heights of the added tiles
    sample_attributes='labels/sample_attributes.csv',   # the drawn buildings of the first label set, in task order
    labels_train='labels/train.csv',            # first label set
    labels_al_round1='labels/al_round1.csv',    # first round of model-chosen labels
    labels_round2_train='labels/round2_train.csv',   # second round of model-chosen labels (training part)
    frozen_random_province='labels/random_province_frozen.csv',   # random-province test labels, frozen before scoring
    frozen_earthen_region='labels/earthen_region_frozen.csv',     # earthen-region test labels, frozen before scoring
    frozen_mountain='labels/mountain_frozen.csv',   # mountain test labels, frozen before scoring
    labels_batch4='labels/batch4.csv',          # labels of the fourth batch (second use, random-province test)
    batch4_points='labels/batch4_points.csv',   # points of the fourth batch
    mountain_sample='heldout/mountain_sample.csv',   # mountain test: drawn buildings
    occupancy_sample='heldout/occupancy_sample.csv',   # occupancy test: drawn outlines
    occupancy_scores='heldout/occupancy_scores.parquet',   # occupancy test: scores written before labelling
    labels_occupancy_f='labels/occupancy_f.csv',   # occupancy labels, sets F, S, W and urban {k}
    labels_occupancy_s='labels/occupancy_s.csv',
    labels_occupancy_w='labels/occupancy_w.csv',
    labels_occupancy_urban='labels/occupancy_urban_{k}.csv',
    event_keys='model/event_keys.parquet',      # buildings of the earthquake-zone communes: keys
    event_attributes='model/event_attributes.parquet',   # their attributes
    event_taxonomy_wide='model/event_taxonomy_wide.parquet',   # their visible-class probabilities and medina flag
    event_taxonomy_pre2023='model/event_taxonomy_pre2023.parquet',   # their visible classes
    visual_model='model/visual_model.pkl',      # visible-class model
    heldout_split_model='model/heldout_split_model.pkl',   # held-out provinces of the earlier fits (only held_out is read)
    first_split_model='model/first_split_model.pkl',
    two_stage_model='model/two_stage_model.pkl',   # two-stage model the final fit is compared with
    event_pred_two_stage='model/event_pred_two_stage.parquet',   # its predictions in the earthquake-zone communes
    national_pred_covered='model/national_pred_covered.parquet',   # covered communes of the GEM comparison (column iso)
    national_pred_final='model/national_pred_final.parquet',   # predictions of the final fit (model_refit.py)
    villa_fit_model='model/villa_fit_model.csv',   # villa parameters of the dwelling rule per commune (villa_fit_v4.py)
    national_features_dir='features/national',  # image features of the national sample (not redistributed)
    event_features_dir='features/event',        # image features of the earthquake-zone buildings (not redistributed)
    image_features_sample='features/labels/sample.npz',   # image features of the labelled buildings, one file per label set
    image_features_targeted='features/labels/targeted.npz',
    image_features_adobe_areas='features/labels/adobe_areas.npz',
    image_features_al_round1='features/labels/al_round1.npz',
    image_features_random_province='features/labels/random_province.npz',
    image_features_round2_zone='features/labels/round2_zone.npz',
    log_dev='logs/model_checks_{tag}.txt',      # logs of the tests, read by the table makers
    log_random_province='logs/eval_final_{tag}.txt',
    log_earthen_region='logs/zone_fit_earthen_region_{tag}.txt',
    log_mountain='logs/score_mountain_run_{tag}.txt',
    log_occupancy='logs/occupancy_test_scores.txt',
    gem_compare='gem/gem_compare.csv',          # GEM side of the comparison (gem_compare.py)
    gem_compare_counts='gem/gem_compare_counts.csv',
    # zone frame (zone_frame_prep.py, zone_attributes.py, zone_gpu_features.py, zone_frame.py, zone_mask.py, zone_heights.py)
    zone_keys_dir='zone/keys',                  # zone keys per region: Google (conf >= 0.70, area >= 10 m2) and GBA outlines
    frozen='zone/frozen.json',                  # fitted parts of the frame: home-score coefficients, residential buildings per size cell
    zone_features_dir='features/zone',          # image features of the zone frame outlines (zone_gpu_features.py; not redistributed)
    dinov2_repo='raw/dinov2',                   # DINOv2 hub code (user download)
    dinov2_weights='raw/dinov2_vitb14_pretrain.pth',   # DINOv2 ViT-B/14 weights (user download)
    gba_outlines='raw/gba_outlines.parquet',    # GBA outlines of Morocco (user download, converted)
    gba_lod1_dir='raw/gba_lod1',                # GBA LoD1 height tiles (user download)
    gba_height_dir='raw/gba_height',            # GBA height raster, 0.2-degree cells (user download)
    google_buildings_csv='raw/open_buildings_v3.csv.gz',   # Google Open Buildings v3 polygons (user download)
    osm_pbf='raw/morocco.osm.pbf',              # OpenStreetMap extract of Morocco (user download)
    osm_roads='raw/osm_roads.gpkg',             # OSM highway lines
    ghs_obat='raw/ghs_obat_mar.gpkg',           # GHS-OBAT building use and epoch, Morocco (user download)
    smod_dir='raw/smod',                        # GHS-SMOD R2023A tiles (user download)
    wsf_dir='raw/wsf_evolution',                # WSF evolution tiles (user download)
    glo90_dir='raw/glo90',                      # Copernicus GLO-90 DEM tiles (user download)
    rgph2014_communes='rgph2014_communes.csv',  # RGPH 2014 rural-dwelling share per commune
    # placement of the zone communes (zone_place.py: its own --data json) and the tables
    zone_frame='zone/frame/{iso}',              # frame of a commune (zone_frame.py)
    zone_attributes_index='zone/attr/iso_batch.json',   # commune -> attribute file (zone_attributes.py)
    tall_override='tall_buildings.csv',         # listed tall buildings, heights set by hand (data/tall_buildings.csv; zone_settings.TALL_TABLE)
    zone_place_out='zone/place',                # placement and ages of the zone communes (zone_place.py)
    zone_place_data='zone_place_data.json',     # the --data json of zone_place.py
    demo_data='demo_data.json',                 # the data json of the 14 demonstration communes (Table 8)
    table8_frame='table8/{case}/frame/{iso}',   # frame of a commune in a Table 8 case
    table8_heights='table8/{case}/heights',     # heights of a Table 8 case
    table8_place='table8/{case}/place',         # placement and ages of a Table 8 case (t8_place.py)
    zone_numbers_communes='tables/zone_numbers_communes.csv',   # per-commune numbers of every placed building (zone_numbers_every_building.py)
    gem_code_by_dwellings='tables/gem_code_by_dwellings.csv',   # GEM code shares by dwellings (gem_code_by_dwellings.py)
    national_census_units='tables/national_census_units.csv',   # census units of every commune (national_census_units.py)
    out='out',                                  # the folder the scripts write to
)
DATA = {}
# names of the predictors and baselines in the held-out outputs (the paper's wording); a label-set suffix marks the fits of the
# earthen-region test on fewer labels
CURRENT, PRE_EVENT, RANKING = "current-stock version", "pre-event version", "building-ranking model alone"
CENSUS_BASE, GEM_BASE, CONSTANT_BASE = "census-share baseline", "GEM grid baseline", "constant baseline"
NO_EQ_LABELS, NO_ROUND = " (without the earthquake-zone labels)", " (without the earthen-region labelling round)"


def set_data(path):
    """--data: a folder holding the FILES names, or a json of key -> path (relative paths from the json's folder)"""
    if os.path.isdir(path):
        DATA.update({k: os.path.join(path, v) for k, v in FILES.items()})
    else:
        J = json.load(open(path, encoding='utf-8')); b = os.path.dirname(os.path.abspath(path))
        DATA.update({k: (v if os.path.isabs(v) or v.startswith('/vsi') else os.path.join(b, v)) for k, v in J.items()})


def data_path(key, **kw):
    """path of input key (FILES); {iso} etc. filled from kw"""
    if key not in DATA:
        raise KeyError(f'input {key!r} is not in --data')
    return DATA[key].format(**kw)


NO_CENSUS = ("MA-01-573-0100", "MA-02-381-0100")   # Sebta and Melilia: in the footprint table, no census


def dropped():
    """communes left out of the fit: no imagery, and the two communes without census"""
    return set(open(data_path("no_imagery"), encoding="utf-8").read().split()) | set(NO_CENSUS)


GOOGLE_COLS = """columns={'latitude':'DOUBLE','longitude':'DOUBLE','area_in_meters':'DOUBLE','confidence':'DOUBLE','geometry':'VARCHAR',
    'full_plus_code':'VARCHAR','last_detection_date':'VARCHAR'}"""


def gba_tiles(folder):
    """the GBA tile files (parquet, EPSG:4326, source / id / geometry) of the folder and its subfolders, in path order"""
    F = sorted(glob.glob(os.path.join(folder, "**", "*.parquet"), recursive=True)); assert F, f"no GBA tiles in {folder}"
    return F


def frame_tiles():
    """the GBA tiles in frame order: the ODbL layer (odbl_*.parquet) first, then the other tiles, each in path order"""
    return sorted(gba_tiles(data_path("gba_tiles")), key=lambda f: (not os.path.basename(f).startswith("odbl_"), f))
