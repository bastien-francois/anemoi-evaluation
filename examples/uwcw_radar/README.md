# tp (6 h) against KNMI radar on the UWC-West grid

Two radar references, switched by two paths: the radar zarr and the mask file. The masks ship in `radar_masks/`:

| reference | radar zarr | mask (`points:` region) | cells |
|---|---|---|---|
| RFCOR NL (main) | KNMI RFCOR (`nl_rdr_data_rfcor_5m`, final reanalysis of the NL/BE/DE composite) | `radar_masks/rfcor_nl_land.npz` | 7,878 |
| MFBS filtered | KNMI MFBS (`rad_nl25_rac_mfbs_5min`, Dutch radars, gauge adjusted) | `radar_masks/mfbs_mask_beam.npz` | 7,196 |

Cells: UWC-West land (`lsm > 0.5`), within 175 km of a radar, outside England, with radar data in every month; the MFBS mask
also removes the MFBS beam-blockage cells (lines of too little precipitation seen from a radar, 2020-2023 MFBS mean). The
RFCOR mask is the same area without that cut, so it contains the 7,196 MFBS cells. Each `.npz` holds float64 `latitudes`,
`longitudes` and `grid_index` (cell index on the UWC-West grid); the `points:` region uses only the coordinates, so the same
file works on any grid holding these cells (UWC-West, or a global grid with a UWC-West cutout).

Radar zarr: one anemoi-datasets zarr per month on the UWC-West grid, `tp` (6 h total over (t - 6 h, t], m, remapped
conservatively, NaN unless valid pixels cover the cell) and `tp_max5m` (largest 5-minute pixel value in the window, m).
The file holds raw values; every filter is applied at score time:

- forecast tp below 0 is set to 0 (`forecast_minimum`);
- only the mask cells are scored (`regions`, `only_grid`);
- a cell's window is dropped if a 5-minute value exceeds 50 mm (`drop_where` on `tp_max5m > 0.05` m);
- a 6 h total above 200 mm is dropped (`valid_range` max 0.2 m);
- windows with missing 5-minute files keep their partial total; no date is dropped; no lead 0.

## Config block (RFCOR NL; for MFBS filtered change the two zarr paths and the mask)

```yaml
truths:
  radar:
    targets:
      anemoi_dataset:
        dataset:
          cutout:
          - dataset: /path/to/radar-rfcor-6h-uwcwest-conservative-2026-07-anemoi.zarr
            select: [tp]
          - dataset: /path/to/global-n320-analysis.zarr   # any global dataset with tp, to complete the grid
            select: [tp]
          min_distance_km: 0           # global (stretched) model; a LAM model adds max_distance_km: 620
          adjust: all
          check_variables_compatibility:
            ignore_processing_period: [tp]
        qc:
        - only_grid: {variables: [tp], grid: 0}
        - drop_where:
            variables: [tp]
            grid: 0
            dataset: /path/to/radar-rfcor-6h-uwcwest-conservative-2026-07-anemoi.zarr
            variable: tp_max5m
            above: 0.05
        - valid_range: {variables: [tp], max: 0.2}
    variables: [tp]
    regions:
      rfcornl:
        points: /path/to/anemoi-evaluation/examples/uwcw_radar/radar_masks/rfcor_nl_land.npz
    forecast_minimum:
      tp: 0.0
```

The same masks and rules give the same cases in mxalign (`select_points`, `clip`, `drop_where`, `mask_ranges`); the two
packages do not depend on each other.
