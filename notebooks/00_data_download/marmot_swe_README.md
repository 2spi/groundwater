# marmot_swe.csv: how it was made

`marmot_swe.csv` holds snow water equivalent (SWE, mm) from the manual snow surveys at five Marmot Creek sites,
water years 2007–2016. Each row is a survey date (`date`, YYYY-MM-DD). Each column is a site: Fisera Ridge,
Hay Meadow, Level Forest, Upper Clearing, Vista View. A blank cell means that site was not surveyed that day, or
was surveyed without usable density cores (see step 8).

193 dates, 2007-01-19 to 2016-06-02, 269 values in all (FR 79, HM 28, LF 36, UC 74, VV 52). Surveys are
irregular (roughly every 2–6 weeks, mostly Nov–Jun), and sites were often visited on different days, so most rows
have only one or two values.

Code: `notebooks/bow_valley/snow_marmotcreek.ipynb`. Rerunning it reproduces the file.

## Raw data

`Water_Year_YYYY/<Site> YYYY.xlsx`: one Excel workbook per site per water year (Oct 1 to Sep 30), 47 files.
At every point along a transect, snow depth (cm) was measured. At roughly every 5th point, a snow tube
(ESC-30, or Mt Rose in 2012–13) took a core. The tube scale reading minus the empty-tube tare gives the
core's water content in cm.

The workbooks were filled by hand over ten years, and the layout changes:
- 2007–2012: one sheet per site, with each survey date as a column block (a `Date:` cell above it) and transects
  stacked below each other.
- 2013–2016, Fisera Ridge 2008–09 and Upper Clearing 2009: one sheet per survey, named by its date.

## Steps

1. **Find the point tables.** Every sheet is read cell by cell. Each cell reading `Depth` (or `Depth (cm)`,
   `Snow depth`) starts a table: the point number is in the column to its left, and the columns to its right are
   identified by their header and unit text (tare, tube reading, net, density, notes...). Sheets named `graphs`,
   `GPS`, `Snowpits` or `Lysimeter` are skipped, and so are the Upper Clearing 2014 snow-fork profiles
   (depth ranges like `0-10`, not transect points).
2. **Read the rows.** Rows are read down from the header until a summary row (`Mean`, `STDEV`, `CV`, `max`...),
   the next table, or three blank rows. Text in a depth cell becomes missing (`see point 18`: the same spot as an
   earlier point, so not counted twice). The one exception: Upper Clearing 2010-05-19 transect B says `all 0` and
   is set to 0 cm.
3. **Date each table.** For one-sheet-per-survey workbooks, the date comes from the sheet name, with the year set
   by the water year (Oct–Dec belong to the previous calendar year). Otherwise it is the nearest date written above
   the table. Ten tables have a typed date that disagrees with the sheet name. These are copy-paste leftovers,
   for example Vista View "Nov 27" (WY2016) typed as 2016-11-27. In those cases the sheet name was used.
4. **Drop empty tables.** Template tables with no depth values are removed (4 of 555 tables).
5. **Mark repeated measurements.** In Fisera Ridge 2012 and at several sites Dec 2012–Feb 2013, the same points
   were measured again with a second (Mt Rose) tube. Those rows are kept in the point table but not used below,
   so each point counts once.
6. **Core density.** For each core: water = (tube reading − tare) cm × 10 → mm, and density (kg/m³) =
   water (mm) ÷ snow depth (cm) × 100. Where a separate core length was recorded, it replaces snow depth (a few
   2007–08 cores). Cores outside 50–650 kg/m³ are treated as bad readings and not used: 35 of 2,513, mostly tube
   reading below tare, missing tare, or grams entered where cm were expected. The densities and SWE values
   already computed inside the workbooks were not used, because some contain formula and unit errors.
7. **Survey SWE.** For each site and date: SWE (mm) = mean snow depth of all points (cm) × mean density of the
   valid cores (kg/m³) ÷ 100. All transects of a site are pooled, including both clearing and forest points, and
   points with 0 cm depth count as 0. A survey where every point is 0 cm gets SWE = 0.
8. **Leave out surveys without valid cores.** 33 of the 302 surveys have depth but no usable core, so they get no
   SWE and do not appear in this file:
   - Jan–Mar 2007 at Fisera Ridge, Level Forest and Vista View (6 surveys): tube readings recorded without tare,
     or as weights in grams.
   - Fisera Ridge (14 more): Nov 2007 and Mar–Jun 2008, when most surveys were a distance transect whose SWE came
     from snowpit densities, plus single surveys in June 2009, May 2010 and May 2011.
   - Hay Meadow (4) and Level Forest (6 more): depth-only visits.
   - Upper Clearing (3): 2007-11-17 had no cores; on 2008-04-28 and 05-05, density was measured with a scoop in
     snowpits, not tubes.
9. **Reshape and save.** Survey SWE is pivoted to one row per date and one column per site, rounded to 0.1 mm,
   and written to `marmot_swe.csv`.

## Checks

- Every date falls inside its water year.
- For the 146 tables that have a plain `Mean` row, the mean depth of the extracted points equals the
  workbook's own value in 144. In the other two, the workbook's formula leaves out the last point.

## Limitations

- SWE values come from snow courses, not a continuous sensor. Do not interpolate between dates without care.
- Pooling clearing and forest points gives a site-average SWE. The original workbooks also report clearing and
  forest averages separately for Vista View, Upper Clearing and Fisera Ridge.
- A few dates when a site was visited and found snow-free appear only in the workbooks' `Summary` column, with no
  point data. They are not included.
- The older `swe_long.csv` in this folder was made separately and has known errors. Use this file instead.
