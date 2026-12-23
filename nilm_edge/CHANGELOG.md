# Changelog

## 1.1.12.1

- Keep offline Dashboard predictions continuous across gaps of up to five minutes in mains history by using the last valid power reading. Longer gaps remain unfilled.

## 1.1.12

- Link an existing Home Assistant power sensor to monitor an appliance in the Dashboard without training a model. Save each sensor's display name and mains assignment and prevent duplicate links. The Add power sensor dialog shows friendly names and explains how optional subtraction works.
- Combine readings and estimates across selected feeds with Decompose Mains. The pie chart shows the energy balance, including a rolling Base Load estimate and Other.
- Choose which measured loads to subtract before offline NILM predictions. Subtraction is off by default for new sensors. Align readings by time, correct brief timing mismatches, and let users inspect the residual mains signal. Subtraction does not affect training or real-time publishing.
- Compare multiple sensors and individual model estimates with Show readings and Disaggregate. Each bar shows an independent percentage of the original mains energy. Hide a series from the legend or remove it from its appliance card.
- Update both energy charts as series are shown or hidden. Flag sustained excess consumption on individual feeds in full decompositions.
- Use earlier mains and sensor history to start offline estimates at the beginning of the selected range. Show a notice when history is incomplete.
- Run offline predictions at the sampling interval of each model. Process compatible appliances together and preserve energy when displaying results at eight-second intervals. Distinguish identically named appliances by model bundle.
- Ask users to confirm that all ON intervals are marked before preparing training data. Skip this check for power sensors and unchanged intervals imported from a binary sensor.

## 1.1.11

- Mark live appliance power, ON/OFF, and energy entities as `unavailable` when their assigned mains sensor reports `unknown` or `unavailable`. Resume publishing when a valid prediction becomes available.
- Preserve cumulative energy during mains interruptions and skip integration across the interruption, including after an add-on restart.
- Add a feedback link to the dashboard when disaggregation results are displayed, with matching links in the documentation.
- Replace the repository README preview with an animated ON-Interval Supervision tutorial covering interval selection, disaggregation, and real-time publishing.

## 1.1.10

- Added dark mode throughout the dashboard and Training interface, including forms, model cards, training summaries, dialogs, charts, and date pickers. The interface follows Home Assistant theme changes automatically and uses the system color preference when opened directly.
- Improved browser cache handling so the interface loads updated application assets after add-on updates.
- Increased the default `sensor_max_gap_s` from 60 to 300 seconds for mains sensors with slower update cadences.

## 1.1.9

- Added support for configuring multiple mains power sensors and assigning each appliance model to the correct mains source.
- Preserved compatibility with existing single-mains installations while migrating legacy models to the primary mains sensor.
- Added unassigned-model handling so models remain available after their mains sensor is deleted and can be reassigned without retraining.
- Updated live disaggregation and offline previews to run each model against its assigned mains feed.
- Added the `All Mains` view, which aggregates differently paced, non-overlapping mains feeds and runs each appliance model against its own source.
- Constrained combined-preview estimates to the available non-baseload power on each mains feed and kept appliance overlay colors distinct across all feeds.
- Treated Home Assistant historical power data as state-change history during training and previews, preserving recorded values through quiet intervals while retaining the configurable freshness limit for live inference.
- Improved mains management, training diagnostics, model assignment controls, and the dashboard preview workflow for multi-mains installations.

## 1.1.8

- Added a configurable `sensor_max_gap_s` add-on option for mains sensors with slower update cadences, defaulting to 60 seconds.
- Applied the configured sensor gap consistently across live disaggregation, training preparation, sensor-derived training intervals, and offline prediction previews.

## 1.1.7

- Added an optional ON/OFF helper for interval supervision, allowing users to select a binary sensor and automatically prefill editable ON intervals from its history.
- Added a binary-sensor discovery endpoint and filtered out HA-NILM virtual binary sensors from helper choices.
- Improved interval supervision controls with a clear-all action in the Selected Windows Preview section and clearer success/status modals after helper intervals are created.
- Fixed published Home Assistant entity IDs for appliance names with non-English letters by transliterating names into ASCII-safe slugs while preserving the original friendly name.

## 1.1.6

- Publish persistent per-appliance cumulative energy-consumed sensors in `kWh`, ready for the Home Assistant Energy dashboard.
- Preserve cumulative energy across add-on restarts and avoid integrating long stale-data gaps.
- Show each live model's native energy entity in its dashboard card.

## 1.1.5

- Added support for mains and appliance power sensors reported in `kW` by normalizing them to `W` across training and live disaggregation.
- Improved compatibility for existing configurations by resolving the mains sensor unit automatically when needed.

## 1.1.4

- Added support for external training servers, so training can run on another machine using a saved URL such as `http://<host>:<port>/train`.
- Added a `Custom External Server` option in the Training page alongside the autodetected internal Home Assistant training app.
- Improved training server selection so the internal app is selected by default when available, while custom mode only appears when chosen explicitly.
- Tightened training server validation and readiness checks to reject incomplete selections and invalid endpoints.
- Improved status messaging in the Training page so the active training server is shown clearly as internal or custom.
