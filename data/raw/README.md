# OpenWaterAtlas Spot–Climate–Species–Routes Dataset

**Version 1.0.0 · Released 2026-06-12 · CC-BY 4.0**

An integrated dataset that joins **2,928 published dive, kitesurf, surf and freedive spots** to:
- daily climate aggregates (wind, air temperature, precipitation) at each spot,
- marine species occurrences (OBIS + GBIF, terrestrial-noise filtered) at each spot,
- the global direct-route airline graph (OpenFlights, 34,876 non-stop pairs) for trip-planning queries.

This is the structured-data layer behind [openwateratlas.com](https://openwateratlas.com).
We publish the aggregated tables here because, while every individual upstream source is open,
the join — *spot ↔ climate ↔ species ↔ direct-route* — does not exist anywhere else as a single file
and is awkward to recreate without our spot polygons + de-duplication.

If you use this dataset in research, journalism, or a product, please cite it (see
[How to cite](#how-to-cite) below). If you spot a factual error, please open an issue at
<https://github.com/openwateratlas/data-issues> or write to support@openwateratlas.com.

---

## What is in the bundle

| File                       | Rows    | Size   | Description |
|----------------------------|---------|--------|-------------|
| `countries.csv`            | 64      | 3 KB   | Countries covered with ISO-3166 codes, slug, English name, centroid lat/lon |
| `spots.csv`                | 2,928   | 424 KB | One row per published spot. Activity (dive / kite / surf / freedive), coordinates, water-temp range, depth, difficulty, MPA flag, best months |
| `airports.csv`             | 4,563   | 362 KB | IATA airport reference table (name, city, country, lat/lon) |
| `airport_routes.csv`       | 34,876  | 750 KB | Direct non-stop airline route pairs from OpenFlights `routes.dat` (CC-BY 3.0). Origin/destination IATA + stops |
| `daily_climate.csv`        | 749,568 | 50 MB  | Per-spot, per-day-of-year climate percentiles (wind p25/p50/p75/p90, mean air-temp, mean precipitation) derived from Open-Meteo Marine + ERA5 archives, ~5-year window |
| `monthly_climate.csv`      | 24,576  | 800 KB | Same data aggregated by month for users who don't need day-of-year resolution |
| `species_observations.csv` | 112,548 | 24 MB  | OBIS + GBIF occurrences within 5 km of each spot, after terrestrial-noise filtering (see Methodology). One row per observation |
| `species_by_spot.csv`      | 63,163  | 4.9 MB | Convenience aggregation: one row per (spot × species) with total observation count and first / last seen years |

**Total: 81 MB uncompressed, 8 CSV files.**

All CSVs are UTF-8, comma-separated, with a header row. Coordinates are WGS 84 (EPSG:4326),
longitude in `lon`, latitude in `lat`. Dates are ISO 8601 (`YYYY-MM-DD`). Booleans are `t`/`f`
following PostgreSQL convention.

---

## Methodology

### Spots (`spots.csv`)

Each spot is a named, human-curated diving / kitesurfing / surfing / freediving site that has
passed editorial review at OpenWaterAtlas. The 2,928 published spots in this bundle were
ingested from a combination of:

- OpenStreetMap nodes tagged `sport=scuba_diving`, `sport=kitesurfing`, `sport=surfing`,
- operator-published site lists (PADI, SSI, NAUI, EFR, plus regional federations),
- author-contributed sites with on-the-ground verification (coordinates, photos, recent visit date).

Each spot carries:
- a stable `slug` matching the URL pattern `https://openwateratlas.com/en/spots/<country_slug>/<slug>/`,
- WGS 84 lat/lon,
- water-temperature range (`water_temp_c_min` / `water_temp_c_max`) derived from NOAA Coral Reef
  Watch + Copernicus Marine reanalysis at the closest 0.05° grid cell,
- depth range, difficulty, typical current strength,
- the `best_months` field as a comma-separated list `1,2,...,12` (decoded from a 12-bit
  bitmask in the source database),
- a marine-protected-area flag (`in_mpa`) and the MPA name where applicable,
- bleaching status (NOAA Coral Reef Watch) and Degree Heating Weeks (`bleaching_dhw`) where
  the spot is on a reef.

### Climate (`daily_climate.csv`, `monthly_climate.csv`)

For each spot, daily climatology was queried from the [Open-Meteo Archive
API](https://open-meteo.com/en/docs/historical-weather-api) using the spot's exact coordinates.
The daily-of-year aggregate is built from a five-year window (2019–2023) of hourly observations
at the closest ERA5 grid cell. We report the 25th, 50th, 75th and 90th percentiles of wind
speed (in knots) so users can decide whether a spot is divable on a "calm" or "windy" typical
day at that day of year; mean air temperature and mean precipitation are provided as point
estimates.

The monthly aggregate (`monthly_climate.csv`) takes the mean of the daily values within each
calendar month for convenience.

### Species observations (`species_observations.csv`, `species_by_spot.csv`)

Marine species occurrences are sourced from:

- the [Ocean Biodiversity Information System (OBIS)](https://obis.org/) v3 occurrence API
  (CC-BY 4.0; ~18 K occurrences),
- the [Global Biodiversity Information Facility (GBIF)](https://www.gbif.org/) occurrence
  API filtered to `basisOfRecord=HUMAN_OBSERVATION` (CC0/CC-BY; ~95 K occurrences after
  noise filtering).

Each spot is queried with a 5 km radius bounding box. The raw GBIF query returned a substantial
volume of terrestrial records (garden snails, isopods, land crabs) which we discarded via a
family-level blacklist built from the source `family` field:
`Helicidae`, `Achatinidae` (terrestrial gastropods),
`Coenobitidae` (land hermit crabs), `Gecarcinidae` (land crabs),
`Porcellionidae`, `Oniscidae`, `Armadillidiidae` (terrestrial isopods).
The filtered dataset is exposed in our database as `spot_marine_observations` and is what
is published here. Total dropped: ~76 K records (40 %).

We do **not** publish records where the source dataset's licence is more restrictive than
CC-BY 4.0. If a future OBIS or GBIF dataset becomes more restrictive after our ingest date
(2026-05-31), please consult the upstream source for the current licence before redistributing.

`species_by_spot.csv` is a convenience aggregation users typically build first anyway. It
gives total observation count and first / last observed year per (spot, scientific_name).

### Airport routes (`airports.csv`, `airport_routes.csv`)

The airline route graph is the OpenFlights `routes.dat` snapshot (accessed 2024) deduplicated
to one row per `(source_iata, dest_iata)` pair. The original carries up to ~67 K rows because
many city pairs are served by multiple airlines on multiple equipment codes; we collapse to
the 34,876 distinct direct routes for the dataset. The IATA airport reference table is the
matching `airports.dat` join, included for users who want lat/lon for each endpoint.

OpenFlights is licensed CC-BY 3.0. The redistribution in this dataset is permitted under that
licence; users must attribute OpenFlights downstream as well as this dataset (see
[Attribution chain](#attribution-chain) below).

### What we did NOT include

- **Real-time** SST, wave, wind or visibility. The published values are climatological
  aggregates, not nowcasts. For real-time data go to NOAA / Copernicus / Open-Meteo directly.
- **Coordinates for operators or dive shops.** This dataset is about sites; operator data
  is more sensitive and is held separately on openwateratlas.com.
- **Photos.** All photos on the site are licensed by their photographers (Pexels, iNaturalist,
  Wikimedia Commons). They are not in the dataset bundle to keep within the upstream
  licences and the bundle small.

---

## How to cite

When you use this dataset, please cite **all** of the following:

**This dataset (primary attribution):**

> Nitrovic, A. (2026). *OpenWaterAtlas Spot–Climate–Species–Routes Dataset (v1.0.0)*
> [Data set]. Zenodo. https://doi.org/10.5281/zenodo.XXXXXXX

(The Zenodo DOI will be assigned at publication time and added to this README.)

**Upstream data sources you must cite as well:**

- **OBIS** — Ocean Biodiversity Information System (2026). OBIS v3 occurrence data.
  Intergovernmental Oceanographic Commission of UNESCO. <https://obis.org/>
- **GBIF.org** (2026). GBIF Occurrence Download. <https://doi.org/10.15468/dl.xxxxxx>
  (replace with the DOI generated for your specific subset)
- **OpenFlights** (2024). Routes Database. <https://openflights.org/data.html>. CC-BY 3.0
- **NOAA Coral Reef Watch** (Liu et al. 2014; <https://coralreefwatch.noaa.gov/>) for sea-surface
  temperature and bleaching status
- **Open-Meteo** (2026). Marine and historical-weather APIs. <https://open-meteo.com/>
- **Copernicus Marine Service** — CMEMS Global Ocean Physics Reanalysis. <https://marine.copernicus.eu/>
- **OpenStreetMap contributors** (2026). © OpenStreetMap. ODbL. <https://www.openstreetmap.org/copyright>

### Attribution chain

This dataset is licensed **CC-BY 4.0**. The bundle includes redistributed material that is
under different but compatible licences (CC-BY 3.0 for OpenFlights, CC-BY 4.0 for OBIS, CC0
or CC-BY for GBIF records depending on the contributing dataset). When redistributing this
bundle or derivatives, you must:

1. credit "OpenWaterAtlas" with a link back to <https://openwateratlas.com> or the Zenodo DOI,
2. credit OpenFlights, OBIS, GBIF, NOAA Coral Reef Watch, Open-Meteo, Copernicus Marine,
   and OpenStreetMap downstream,
3. **not** apply a more restrictive licence than CC-BY 4.0 to the bundle as a whole.

---

## Versioning

This is **v1.0.0** — the first release. Future versions will be deposited as separate
Zenodo records (each with its own DOI) cross-linked via the `relatedIdentifiers` field of
the deposit metadata. We expect updates roughly quarterly as upstream OBIS / GBIF refreshes
land in the OWA database.

`updated_at` columns on individual rows reflect the database ingest timestamp, not the
upstream observation date (which is `observed_at` for species).

---

## Contact

- Author: Alex Nitrovic, OpenWaterAtlas founder
- Website: <https://openwateratlas.com>
- Email: support@openwateratlas.com
- Methodology and per-source explanation: <https://openwateratlas.com/en/methodology/>
- Bug reports / suggested data corrections: same email or open an issue at
  <https://github.com/openwateratlas/data-issues>

If you publish work using this dataset, we'd love to hear about it.
