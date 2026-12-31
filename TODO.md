# NEMO viewer to-do list

Last updated: 2026-12-30.

This is the shared project backlog. Keep this file up to date when tasks,
requirements or decisions change, so it can be used without access to the
original Copilot conversation. Chat-local task lists are working aids, not a
replacement for this file.

Unchecked items are outstanding. Deferred items should not be started
automatically, and possible/optional enhancements are not commitments to change
existing behaviour. Section order is not a request to implement everything in
that order.

The canonical viewer is [NEMO_nc_slevel_viewer.py](NEMO_nc_slevel_viewer.py).

Current milestone: **feature freeze for user testing** following the optional
configuration and geographical-axis changes in section 9. Leave the other
feature/refactoring items pending unless the user explicitly resumes them.
Exception approved 2026-12-30: the bounded input-loading work in section 10,
using the Mersea, hourly analysis and separate-file forecasts as test cases.

## Overall requirements

- Preserve scientific calculations, results and existing functionality.
- Preserve command-line behaviour, direct Python calls, keyboard shortcuts,
  mouse interactions, function buttons and saved-plot reproduction behaviour.
- Avoid slowing startup, navigation or redraws. Measure representative
  before/after timings and memory use; disclose unavoidable overhead rather
  than assuming changes are free.
- Reuse existing navigation, coordinate conversion, loading, caching and
  plotting mechanisms. Avoid unnecessary data reloads and full redraws.
- Keep code straightforward enough to understand, debug and maintain without
  relying on AI tools. Prefer familiar, explicit patterns over clever tricks,
  unnecessary abstractions, elaborate frameworks or extra dependencies.
- Use clear names and manageable functions. Maintain useful, accurate
  docstrings describing purpose, inputs, outputs, units, array shapes and
  important side effects where relevant.
- Preserve useful comments. Explain non-obvious scientific reasoning,
  constraints and ordering without narrating obvious code.
- Explain significant design choices and necessary new concepts plainly.
  Keep related documentation and focused tests current.
- Prefer small, reviewable changes. When extracting existing blocks, preserve
  names, comments and calculation order wherever possible; separate extractions
  from behavioural changes.
- Inspect the current code, tests and uncommitted changes before editing.
  Do not overwrite unrelated work.
- Keep cmocean optional. Colour-map features must also work without it.
- Preserve the existing pycnocline hard rejection limits. The approved bug
  fixes did not authorise changing those limits.

## 1. Organise defaults and runtime options

- [ ] Complete the incremental options-organisation work below.

### 1.1 Inventory initialised values and establish baselines

- [ ] Inventory and classify genuine options throughout initialisation,
  including the first roughly 500 lines and later setup switches, not just
  command-line arguments.

Distinguish:

1. User-adjustable configuration.
2. Startup/resource configuration.
3. Current selection and view state.
4. Derived information and feature availability.
5. Working resources, caches, reload flags and plot artists.

Cover display/layout, figure dimensions and fonts, colour maps/scaling,
contours, gradients, current vectors, playback delay, loading/model
configuration, output and timing options.

For each candidate, identify its source, effective default, override rules,
special `None`/sentinel meanings, consumers, mutation sites, dependencies,
availability, side effects and runtime suitability. Check API/CLI differences,
model configuration resolution, timing snapshots and recipe generation.
Capture representative behaviour, output, timing and memory baselines before
implementation.

### 1.2 Centralise genuine defaults in a library initialiser

- [ ] Extract suitable defaults into a small library initialisation function.

- Include hard-coded settings as well as argument-derived values.
- Preserve names, effective defaults, explicit overrides and normalisation
  order, including meaningful `None`, `False` and zero values.
- Resolve dataset-dependent settings only when their inputs are available,
  at the existing safe stage of initialisation.
- Define each default once; coordinate with metadata rather than creating
  conflicting copies.
- Preserve public arguments, CLI conversion and explicit scientific-library
  interfaces.
- Keep file opening, grid discovery, large arrays, caches and figure creation
  outside the defaults function.
- Initially keep existing local variables authoritative. Returned startup
  values are not a second mutable live settings store.
- Avoid dynamic mutation of `locals()`, `exec`, new global state or enormous
  positional return tuples.
- Extract coherent groups incrementally and test default/override resolution.

### 1.3 Add lightweight option metadata

- [ ] Describe suitable options in a modest metadata registry.

Include names, labels, groups, types, choices, default references, units/help,
availability and change impact: immediate display update, recalculation,
reload, control rebuilding or startup-only.

- Treat `do_grad` as off/horizontal/vertical choices, not an unrestricted
  integer. Preserve the existing disabled/off/on meanings of `vis_curr`.
- Represent automatic/nullable settings appropriately.
- Separate feature availability from user visibility preferences.
- `do_z_spike_mag` affects the list of available depth methods. Making it
  live-editable requires rebuilding controls and validating the current
  selection; initially leaving it startup-only/read-only is acceptable.
- Reuse the useful value/label/choice pattern in existing popup definitions,
  not their blocking interaction model.
- Support future checkboxes, choice controls, validated numeric fields,
  automatic/manual settings and read-only information.
- Do not require a heavyweight schema framework or wholesale dataclass
  migration. Do not process all metadata on every frame or mouse movement.

### 1.4 Share current-value reading and change application

- [ ] Introduce explicit read/apply adapters for existing controls and future
  GUI controls.

Use a shared path: request a change, validate it, apply coupled assignments,
update button appearance and invalidation flags, then refresh only what is
necessary.

- Retain one authoritative owner per live value. Do not maintain diverging
  local variables and a supposedly live dictionary.
- Reuse existing application logic instead of duplicating handlers.
- Preserve left/right cycling and middle-button behaviour; do not simulate
  mouse clicks to apply settings.
- Distinguish invalid requests from unavailable or startup-only settings, with
  clear feedback.
- Use existing conversion and update paths for coupled position/depth/time
  changes.
- Process requests safely around the existing Matplotlib input waits. Avoid
  competing event loops, reentrant reloads, background plot mutation and
  perpetual polling.
- Refresh control values after relevant changes and protect edits in progress.
- A small typed runtime-options object is a possible later step, not a
  prerequisite. If values move, update all readers/writers, timing snapshots
  and recipe serialization together.

### 1.5 Pilot a representative group

- [ ] Prove the approach with contours first, then gradient settings and
  current-vector visibility.

Route existing buttons through the shared interface before requiring a new
panel. Preserve mode cycling, selected states, styling, availability rules,
cache/reload behaviour and current-value reporting. Expand only after this
small group works correctly.

### 1.6 Verify before wider migration

- [ ] Verify compatibility and performance of the initialiser and pilot.

Check defaults, direct API calls, CLI overrides, explicit false/zero values,
dependent settings, current-value consistency, invalid requests, scientific
outputs, timing diagnostics and recipes. Compare startup, warmed navigation
and redraws, no-op updates, memory and repeated-use resource behaviour.
Reading settings or metadata must not trigger scientific work.

Dependencies: inventory precedes default extraction and metadata. Metadata
precedes shared adapters, which precede the pilot. Verify both the initialiser
and pilot before considering this work complete or expanding live storage.

## 2. Function-button pages and interactive control panel

- [ ] Complete the core control-panel work below, including performance
  verification. Optional enhancements do not block core completion.

### 2.1 Inspect GUI and update integration

- [ ] Inspect the actual Matplotlib backend/event loop, current popups,
  callbacks, selection handling and reload/plot paths.

Do not assume Tkinter compatibility. Identify safe non-modal integration and
capture baseline navigation, redraw, page-switch and selected-value timings
and memory behaviour before implementation.

### 2.2 Paginate function buttons

- [ ] Extend the variable-button pagination approach to right-hand function
  buttons.

- Preserve existing first-page layout and behaviour.
- Add page navigation and an entry point for the control panel.
- Avoid unnecessarily reducing the plotting area.
- Reuse fitted-label caches and avoid duplicate artists or callbacks.
- Browsing pages must not reload scientific data or regenerate scientific
  plots.

### 2.3 Create the panel window

- [ ] Add an independently closable, non-modal window with logical groups or
  tabs, opened from a function button.

Use Tkinter only if compatible with the running backend; otherwise use the
backend's GUI framework. Preserve Matplotlib event handling and avoid
duplicate windows or handlers.

### 2.4 Position, depth and time

- [ ] Add synchronised inspection/editing of grid indices, longitude/latitude,
  depth/index and time index/date.

Convert geographical input to the nearest appropriate model grid point using
existing logic. Display actual selected-grid coordinates. Update the same
plots and crosshairs as existing navigation. Synchronise in both directions
without overwriting fields being edited.

### 2.5 Live selected model value

- [ ] Prominently display the full variable name, indices, actual coordinates,
  depth/index, date/time/index, value and units.

Initially show the actual model value at the selected grid point, not an
interpolated value. Handle masked/missing values explicitly. Update following
existing mouse/keyboard navigation, variable/depth/time changes and panel
edits, reusing already available data wherever possible.

### 2.6 Limits and colour controls

- [ ] Add synchronised geographical/grid zoom, vertical-axis and colour-limit
  controls.

Provide Apply/Reset and automatic colour scaling, and expose colour maps where
appropriate. Follow existing zoom/pan and variable changes. Include editable
colour-limit percentiles from section 3.1. Respect colour-map availability
from section 3.2 and avoid unnecessary reloads or redraws.

### 2.7 Further runtime settings

- [ ] Expose additional suitable hard-coded and argument-derived settings
  incrementally.

Reuse section 1's metadata and common update path. Distinguish display-only
changes from recalculation, reloads and startup-only settings. Do not expose
derived capabilities as ordinary writable preferences.

### 2.8 Verify responsiveness

- [ ] Verify the integrated core controls against the original baseline.

Measure with the panel closed, open/idle and actively updating. Check existing
navigation, variable/depth/time changes, redraws and repeated use. Confirm
that page browsing and settings inspection do not trigger scientific work,
cached labels are reused, callbacks remain non-blocking, and handlers or
memory do not accumulate. Verify throughout implementation, not just at the
end; report unavoidable overhead explicitly.

### 2.9 Optional later enhancements

- [ ] Consider configuration save/restore, named presets, text commands such
  as `xi=10`, `lon=5.25` or `depth=20`, clipboard copying, and simultaneous
  values from multiple variables.

Dependencies: inspect GUI integration before function pagination and window
creation; pagination also precedes the window entry point. Panel controls
depend on the window. Additional runtime controls depend on the shared-options
pilot. Colour-limit controls include editable percentiles. Final core
verification covers position/depth/time, selected values, limits and runtime
options. The options groundwork and panel construction need not be one large
serial refactor.

## 3. Colour enhancements

### 3.1 Editable colour-limit percentiles

- [ ] Add lower/upper percentile controls to the appropriate colour-limit
  options popup and future panel.

- Inspect and reuse existing percentile calculations, defaults and scope.
- Show current effective values, clear labels and Apply/Reset controls.
- Validate finite values with `0 <= lower < upper <= 100`; report invalid
  input clearly.
- Preserve masking/valid-data behaviour and existing defaults.
- Define interaction with manual limits, automatic scaling, regional limits,
  paired/shared dataset limits and symmetric limits without silently
  overriding existing modes.
- Decide and clearly communicate whether settings apply globally, per
  variable or per panel.
- Recompute affected colour limits on application, not on every keystroke.
  Do not reload scientific data merely to change percentiles.
- Test actual computed limits, reset behaviour, masked data and existing
  scaling modes, including performance.

### 3.2 Variable-aware colour maps: possible enhancement

- [ ] Consider selecting appropriate colour maps for the current variable,
  potentially using cmocean.

- Inspect existing names, aliases, metadata/units and colour-map selection.
- Consider sequential, diverging and cyclic maps, with appropriate treatment
  of differences/comparisons and transformed fields.
- Allow manual overrides. Do not silently change existing defaults; use an
  explicit mode unless a default change is agreed.
- Decide mapping coverage, unknown-variable behaviour and override scope
  during design.
- Keep cmocean optional. If unavailable, use suitable built-in Matplotlib
  alternatives and clearly indicate substitutions without crashing, repeated
  warning spam or automatic package installation.
- Preserve existing behaviour when cmocean is available.
- Update selection only when relevant variables/modes change; do not reload
  data or repeatedly infer mappings during redraws.
- Test startup and selection without cmocean, variable switching, manual
  overrides, comparison modes and responsiveness.

## 4. Smaller UI improvements

- [ ] Make the `|<`, `<`, `{}`, `>` and `>|` navigation buttons square.
- [ ] Ensure function-button labels fit their boxes. Variable-label fitting,
  cached truncation and full-name hover tooltips are already implemented.
- [ ] Standardise closing and cleanup for secondary windows, including T-S
  diagrams, cross-sections and other diagnostic windows.

## 5. Continue intact-block extractions

- [ ] Continue reducing the main viewer function through separately reviewed,
  behaviour-preserving extractions.

Check what remains before selecting a block. Candidates include time-distance,
forecast and remaining cross-section diagnostics; figure/button setup; action
handlers; reload/slice preparation; and individual panel drawing.

Use explicit inputs and outputs, preserve comments/names/calculation order,
and verify each move independently. Take particular care with mouse callbacks
and global state.

## 6. Deferred work

### 6.1 Reuse QuadMesh artists

- [ ] Deferred: investigate artist reuse when geometry is unchanged, updating
  data rather than recreating meshes.

Redraws became acceptable after the plot-thinning fix, so this is not an
immediate priority. Earlier ORCA12 profiling showed about 112 MB of allocations
and 1-1.5 seconds in the investigated redraw case. Remeasure before changing
anything. Handle zoom/geometry/mask changes correctly and benchmark
representative `pxy=500` and `dxy=2` cases.

### 6.2 Reduce depth-interpolation weight cost

- [ ] Deferred: investigate smaller/broadcast index arrays, reusable
  grid-derived metadata and a bounded interpolation-weight cache.

The user rarely changes interpolated depth. Earlier AMM15 measurements were
roughly 0.5 seconds and 90-130 MB per new depth; remeasure first. Avoid retaining
full-grid weights for every visited depth.

### 6.3 Refine saved-plot recipes

- [ ] Deferred: improve reproduction completeness for specialist
  configuration/observation inputs and very large file lists.

Consider a companion manifest for cases such as 500 input files. Retain the
legacy recipe reference unless its removal is explicitly requested.

## 7. Assess accumulated changes later

- [ ] After the planned discussions/changes are finished, assess the overall
  work against current main and the true pre-collaboration baseline.

Confirm the baseline commit rather than assuming current main is unchanged.
Review scientific behaviour, usability, code structure, maintainability,
performance and regression risks.

## 8. CO9p2 WW3 grid index file and generation function

- [x] Write an improved function (`create_WW3_nn_weights`, ~6 s vs ~25 min) to produce WW3 grid index files.

Inspect the existing generation method, required source data, index-file format
and viewer loading/lookup code first. Keep the function straightforward and
maintainable, with explicit inputs/outputs, useful docstrings and clear errors.
Preserve the format and indexing conventions expected by existing consumers
unless a change is explicitly agreed. Validate the generated indices against
the source grid, including boundaries and invalid/masked locations as
applicable. Add focused checks for the mapping rather than only checking that
an output file exists.

- [x] Use the improved function to generate a new index file for the
  **CO9p2 WW3 grid (`amm153`)**.

Confirm the appropriate grid inputs and output location before generation.
Verify that the viewer can load the file and that representative lookups match
the actual grid. Document the required inputs and generation command so the
file can be reproduced without AI assistance. Do not overwrite index files
for other grids.

Dependency: the new `amm153` index file should be produced and verified using
the improved generation function.

## 9. Final changes before user testing

- [x] Make the leading configuration optional while preserving both command
  forms: `Nslv amm15 "*.nc"` and `Nslv "*.nc"`.

Automatic detection reads recognised full-grid dimension lengths from file
headers. Each unspecified dataset is detected independently; explicit
configurations and `--configs` overrides are respected. Where AMM15 and CO9P2
share dimensions, assume CO9P2 and print that assumption, as requested.
Unsupported layouts/cutouts require an explicit configuration rather than
an arbitrary guess. Specialist products can share dimensions, so use an
explicit configuration when the canonical detected configuration is unsuitable.

- [x] Extend Axis to Auto, Equal, Geo X and Geo Y, with left-click cycling
  forwards and right-click backwards.

Geo X preserves longitude limits and adjusts latitude limits; Geo Y preserves
latitude limits and adjusts longitude limits. Use the existing geographical
limit calculation, adapted into the viewer library without an external module
dependency or extra canvas draw. Account for the central latitude and axes
dimensions, preserve centres/directions and keep section limits aligned.

- [ ] User-test these changes with representative datasets and the interactive
  Matplotlib backend before resuming further development.

Automated verification: 51 affected I/O and plotting tests passed, including
the new CLI integration and geographical-axis cases. Desktop interaction and
real-data user testing remain to be done. Check both command forms, explicit
AMM15 versus default CO9P2, comparisons/overrides, all four Axis modes in both
directions, zooming and layout changes.

## 10. Explicit analysis/forecast input interpretation

- [x] Add clearly named input modes: ordinary series, first record, first
  24-hour window, record-position leads and declared filename leads.
- [x] If neither a mode nor existing `--ld_lst` is supplied, detect ambiguous
  overlapping times and ask the user; do not infer forecast semantics.
  Batch/headless runs require an explicit choice.
- [x] Preserve all 24 hourly analysis samples per already-selected analysis-day
  file. Reuse the ordinary lazy connection for unambiguous default series.
- [x] Group one-record `*YYYYMMDD_HH.LEAD.nc` files using that explicitly
  declared convention, retaining equal valid times across distinct runs/leads.
- [x] Cache dates for each lead; update dates on lead switching. Use actual
  valid dates in the forecast diagram rather than adding labels as offsets.
- [x] Preserve existing `--ld*` selections and record loading choices/selected
  leads in draft saved-plot commands.
- [x] Reject incompatible record counts/offsets and duplicate run/lead pairs.
  Keep missing runs as gaps and mask them in the forecast diagram.
- [x] Fix the slow pre-chooser path reported for all 810 separate forecast
  files. Probe a few actual time coordinates before bulk opening; hide choices
  already proved invalid (first-day cannot separate overlapping one-record
  files). Validate filename-lead records while opening instead of scanning all
  headers twice, and print progress for longer scans and lead-group opens.
- [x] Offer both first filename lead only and all filename leads in the chooser.
  `--input_mode first-lead` filters to the lowest numeric filename lead before
  any dataset is opened. Display that actual tag (-36 h, -12 h, etc.); do not
  infer it from configuration or assume how many days are analysis.
- [x] Expand that chooser to list every available filename lead separately,
  alongside loading all leads. Open only the selected group and preserve its
  hour tag in saved commands using `--filename_lead`. Resize the chooser so
  all nine available leads and the all-leads option remain visible.
  Selecting several but not all leads remains deferred.
- [x] Use plain-language startup chooser labels: time steps instead of record
  positions, explicit signed lead hours, and all lead times instead of filename
  leads. Keep loading behaviour and command-line mode names unchanged.
- [x] Make LD time cycle forwards on left-click and backwards on right-click,
  wrapping at either end while keeping the selected source run and valid dates.
- [x] For `run_YYYYMMDD/*.mersea.*`, calculate record-lead hour labels from
  valid times minus the run-directory date, checking agreement across all
  supplied files/grids. Never use the CF time-units epoch as a run reference.
  Keep explained record-position labels where that convention is unavailable
  or inconsistent.
- [x] Initialise the forecast-diagram figure independently of T-S profile
  availability, fixing the first-click crash for surface-only forecast files.
  Preserve an explicitly selected initial lead during button setup.
- [ ] Desktop user testing: Mersea analysis and all records, the 24-hour
  analysis files, and the 2D forecast files. Check the startup chooser
  (including cancel), lead dates, same-run selection, diagram and saved replay.

Scope of this first version: one interpretation for all supplied native grids.
Compared grids/datasets must share record positions or filename lead hours.
New run-file modes do not replace the specialist WW3/increment paths.
`first-day` starts at the first timestamp, not an inferred run/reference date.
Six-hourly analysis windows use time differences, not hard-coded record counts.
Unrecognised filename conventions require a future explicit profile, not
automatic guessing. Other backlog features remain paused.

Verification before the startup-delay follow-up: 59 affected I/O and plotting tests passed, including chooser
selection/cancellation, the actual lead-button handler, missing-run diagram
rendering and saved-command parsing. Real-file lazy checks retained all 2160
hourly analysis records, all nine positions from three Mersea files, and all
27 separate forecast files across nine leads. No model fields were computed
in those real-file checks. Desktop interaction remains a user-testing task.

Startup-delay follow-up: 62 affected tests pass. With all 810 real forecast
filenames, the choice callback was reached in approximately 1.1 seconds after
four small time-coordinate reads, before any bulk dataset open. All filenames
were then grouped without an additional header scan. A complete 90-file lead
retained all 90 daily records during lazy-open validation.

Remaining cost: the current forecast viewer still opens all selected lead
groups before displaying data. One 90-file group took about 30 seconds in the
shared-storage check, so the complete nine-lead load can still take minutes.
The early-choice fix does not make that actual I/O instantaneous. For analysis
alone, restrict the pattern to one lead (e.g. `*_00.-36.nc`), rather than
loading all nine. Deferring other leads until selected would be separate work.

The first-lead choice now does that filtering within the viewer, without
requiring a narrower wildcard. Regression checks cover both -36 h and -12 h
starts, opening only the selected group, saved-command replay, and creating
and reopening the forecast diagram without T-S profiles or visible Hov/Time.
Latest verification: 64 affected tests pass. With all 810 real filenames
supplied, first-lead passed only the 90 -36 h files to the bulk loader and
retained all 90 dates. Omitting -36 h from the supplied inputs selected -12 h
without a model/grid setting. Actual loading still depends on shared-storage
speed; the complete single-group lazy check took about 32 seconds here.

Any-single-lead follow-up: 66 affected tests pass, covering all nine chooser
buttons plus all-leads, signed/zero lead selection, opening only the chosen
files, explicit errors for unavailable leads, and saved-command replay.

Reverse-cycling/Mersea-label follow-up: 68 affected tests pass. Checks cover
both wrap directions, unchanged source-run selection, -36 h/-12 h starts,
six-hourly and fractional-hour labels, and uncertain-reference fallbacks.
Time-coordinate-only validation of all 10 supplied real Mersea files gives
-36, -12, 12, 36, 60, 84, 108, 132, 156 h; no model fields were read.

## Completed or superseded context

- [x] Handle variable-button overflow: the original popup idea was superseded
  by implemented pagination.
- [x] Categorise the main function: see the historical
  [main-function breakdown](main_function_breakdown_2026-12-29.md). Do not
  rewrite its historical line counts to match subsequent changes.

Other implemented work to preserve includes CSV timing/memory logging,
variable-label fitting/caching and hover tooltips, T-S diagnostic extraction,
and pycnocline bug fixes. Inspect the current repository rather than
reimplementing them.

AI/ML emulation and streamfunction redesign were exploratory discussions, not
approved implementation tasks.

## 9. Open items from the WW3 lead / CO9p2 weights work

- [ ] `tests/test_plotting_ui.py::test_overlap_chooser_selection_cancellation_and_headless_error` fails.
- [ ] Test a mixed NEMO + WW3 run and WW3/NEMO lead-label agreement.
- [ ] Check the Fcst Diag rewrite against a known `--ld_lst` run.
- [ ] Update `create_weightings_bilin_nn_WW3_amm15_func` / `main()` in SSF to use `create_WW3_nn_weights`.
