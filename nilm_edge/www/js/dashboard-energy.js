// Dashboard histories and inference results share the original mains time grid.
const DashboardEnergy = (() => {
    function sampler(series, measured) {
        let i = -1;
        return time => {
            while (i + 1 < series.length && series[i + 1].x <= time) i++;
            const point = series[i];
            if (!Number.isFinite(point?.y)) return null;
            // A streamed estimate is only available through its last computed point.
            if (!measured && i === series.length - 1 && time > point.x) return null;
            return Math.max(0, point.y);
        };
    }

    function align(raw, grid, unit) {
        if (!["W", "kW"].includes(unit)) return [];
        const points = raw.filter(Boolean).map(({x, y}) => {
            const watts = Number.isFinite(y) ? y * (unit === "kW" ? 1000 : 1) : NaN;
            return {x: typeof x === "number" ? x : Date.parse(x), y: Number.isFinite(watts) ? Math.max(0, watts) : null};
        }).filter(p => Number.isFinite(p.x)).sort((a, b) => a.x - b.x);

        // Integrate state changes inside each interval, including short pulses.
        // HA history records state changes. A numeric state (including zero)
        // lasts until the next event. Only an explicit unknown/unavailable
        // event or the absence of an initial state leaves a gap.
        let index = -1;
        return grid.map(({x}, i) => {
            const end = grid[i + 1]?.x ?? x;
            let t = x, wattMs = 0;
            do {
                while (index + 1 < points.length && points[index + 1].x <= t) index++;
                const point = points[index];
                const until = Math.min(end, points[index + 1]?.x ?? end);
                if (!Number.isFinite(point?.y)) return {x, y: null};
                if (end === x) return {x, y: point.y};
                wattMs += point.y * (until - t);
                t = until;
            } while (t < end);
            return {x, y: wattMs / (end - x)};
        });
    }

    // Each prediction covers [x, x + step). Integrate its overlap with each
    // display interval. Carry incomplete bins across streamed responses.
    function predictionProjector(grid, step) {
        let bin = 0, last = -Infinity, wattMs = 0, covered = 0;
        const end = grid.at(-1).x;
        return points => {
            const out = [];
            for (const {x, y} of points) {
                if (!Number.isFinite(x) || x <= last || x > end) continue;
                if (last === -Infinity) {
                    while (bin + 1 < grid.length && grid[bin + 1].x <= x) bin++;
                }
                last = x;
                const until = x + step;
                while (bin + 1 < grid.length && grid[bin].x < until) {
                    const start = grid[bin].x, stop = grid[bin + 1].x;
                    const duration = Math.max(0, Math.min(stop, until) - Math.max(start, x));
                    if (duration && Number.isFinite(y)) {
                        covered += duration;
                        wattMs += y * duration;
                    }
                    if (until < stop) break;
                    out.push({x:start, y:covered === stop - start ? wattMs / covered : null});
                    bin++;
                    wattMs = covered = 0;
                }
                if (x <= end && until > end) out.push({x:end, y});
            }
            return out;
        };
    }

    // Allocate whole tenths by largest remainder. Chart geometry still uses Wh.
    function percentages(energies, totalWh) {
        if (!(totalWh > 0) || !energies.length) return energies.map(() => 0);
        const exact = energies.map(wh => 1000 * (wh / totalWh));
        const tenths = exact.map(Math.floor);
        const missing = 1000 - tenths.reduce((a, b) => a + b, 0);
        const order = exact.map((value, i) => ({i, remainder: value - tenths[i]}))
            .sort((a, b) => b.remainder - a.remainder);
        for (let j = 0; j < missing && j < order.length; j++) tenths[order[j].i]++;
        return tenths.map(n => n / 10);
    }

    const baseWindowMs = 6 * 3600000;
    const quantile = 0.05;

    function lowerBound(values, value) {
        let lo = 0, hi = values.length;
        while (lo < hi) {
            const mid = (lo + hi) >>> 1;
            if (values[mid] < value) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    // Aligned mains and physical meters only. A missing reading is not a
    // measured zero. Exclude that interval from the percentile population.
    function residual(grid, meters) {
        return grid.map(({x, y}, i) => {
            let watts = y;
            for (const meter of meters) {
                const reading = meter[i];
                if (reading?.x !== x || !Number.isFinite(reading.y)) return {x, y: null};
                if (Number.isFinite(watts)) watts -= Math.max(0, reading.y);
            }
            return {x, y: Number.isFinite(watts) ? Math.max(0, watts) : null};
        });
    }

    function baseLoad(grid, meters, history = []) {
        const samples = history.concat(residual(grid, meters));
        const result = new Float64Array(grid.length).fill(NaN);
        const sorted = [];
        let first = 0;
        for (let i = 0; i < samples.length; i++) {
            const {x, y} = samples[i];
            while (first < i && samples[first].x <= x - baseWindowMs) {
                const old = samples[first++].y;
                if (Number.isFinite(old)) sorted.splice(lowerBound(sorted, old), 1);
            }
            if (Number.isFinite(y)) sorted.splice(lowerBound(sorted, y), 0, y);
            const j = i - history.length;
            // Require at least one observation in the lower 5% tail.
            if (j < 0 || !Number.isFinite(y) || sorted.length < 1 / quantile) continue;
            const rank = (sorted.length - 1) * quantile;
            const k = Math.floor(rank);
            const p5 = sorted[k] + (rank - k) * (sorted[k + 1] - sorted[k]);
            result[j] = Math.min(y, p5);
        }
        return result;
    }

    // Discard isolated timing errors. Accumulate excess before allocation,
    // never offsetting a mismatch with spare power elsewhere or later.
    function excessCounter() {
        let runHours = 0, runWh = 0, hours = 0, wh = 0;
        function flush() {
            if (runHours * 3600 >= 32) {
                hours += runHours;
                wh += runWh;
            }
            runHours = runWh = 0;
        }
        return {
            add(load, mains, dt) {
                const extra = load - mains;
                if (!Number.isFinite(mains) || extra <= Math.max(30, 0.05 * mains)) return flush();
                runHours += dt;
                runWh += extra * dt;
            },
            finish() {
                flush();
                return {hours, wh};
            },
        };
    }

    // Independent series can describe the same load. Never share a budget,
    // cap at mains, or round the group to a total of 100% in comparison mode.
    function compare(feeds, predictions, mainsWh) {
        return predictions.map(p => {
            const grid = feeds.get(p.mainSensorId) || [];
            const sample = sampler(p.powerSeries, p.measured);
            let wh = 0, observed = false;
            for (let i = 0; i + 1 < grid.length; i++) {
                if (!Number.isFinite(grid[i].y)) continue;
                const watts = sample(grid[i].x);
                if (watts === null) continue;
                observed = true;
                wh += watts * (grid[i + 1].x - grid[i].x) / 3600000;
            }
            return {prediction:p, energyWh:observed ? wh : null,
                percent:observed && mainsWh > 0 ? 100 * wh / mainsWh : null};
        });
    }

    function balance(feeds, predictions, includeBase = true, baseByFeed = null) {
        const energy = new Map(predictions.map(p => [p.modelKey, 0]));
        // All selected feeds use the same time grid. Sum only after allocating
        // each feed's available power to its own appliances and base load.
        const baseSeries = [];
        const warnings = [];
        let baseWh = 0;
        let limited = false;
        for (const [id, grid] of feeds) {
            const group = predictions.filter(p => p.mainSensorId === id);
            const base = baseByFeed ? baseByFeed.get(id)
                : includeBase ? baseLoad(grid, group.filter(p => p.measured).map(p => p.powerSeries)) : null;
            const sources = group.map(p => ({
                key: p.modelKey, entity: p.entity, measured: p.measured,
                sample: sampler(p.powerSeries, p.measured),
            }));
            // Prefer a physical reading, including a measured zero. A supervised
            // model can fill missing intervals without duplicating that entity.
            const tiers = [sources.filter(s => s.measured), sources.filter(s => !s.measured)];
            const used = new Set();
            const measured = excessCounter(), combined = excessCounter();
            let validHours = 0, mainsWh = 0;
            for (let i = 0; i < grid.length; i++) {
                const {x, y} = grid[i];
                let remaining = Number.isFinite(y) ? Math.max(0, y) : 0;
                const hours = i + 1 < grid.length ? (grid[i + 1].x - x) / 3600000 : 0;
                used.clear();
                let load = 0;
                if (Number.isFinite(y)) {
                    validHours += hours;
                    mainsWh += remaining * hours;
                }
                for (const tier of tiers) {
                    // Reserve base after physical readings and before estimates.
                    // Hiding it transfers its share to Other, not to NILM.
                    if (tier === tiers[1] && base) {
                        if (includeBase && !baseSeries[i]) baseSeries[i] = {x, y: null};
                        if (Number.isFinite(base[i])) {
                            const watts = Math.min(remaining, base[i]);
                            remaining -= watts;
                            if (includeBase) {
                                load += watts;
                                baseSeries[i].y = (baseSeries[i].y ?? 0) + watts;
                                baseWh += watts * hours;
                            }
                        }
                    }
                    let sum = 0;
                    for (const s of tier) {
                        const value = s.sample(x);
                        s.watts = 0;
                        if (value === null || (s.entity && used.has(s.entity))) continue;
                        if (s.entity) used.add(s.entity);
                        s.watts = value;
                        sum += value;
                    }
                    load += sum;
                    (tier === tiers[0] ? measured : combined).add(load, y, hours);
                    // Scale only the oversubscribed tier, never the displayed curves.
                    const factor = sum > remaining ? remaining / sum : 1;
                    if (sum > remaining + 0.01) limited = true;
                    for (const s of tier) {
                        energy.set(s.key, energy.get(s.key) + s.watts * factor * hours);
                    }
                    remaining = Math.max(0, remaining - sum);
                }
            }
            const physical = measured.finish(), total = combined.finish();
            const sensorIssue = physical.wh > 0.02 * mainsWh || physical.hours > 0.05 * validHours;
            if (sensorIssue || total.wh > 0.10 * mainsWh) {
                warnings.push({id, sensorIssue, mainsWh, ...(sensorIssue ? physical : total)});
            }
        }
        return {energy, baseWh, baseSeries, limited, warnings};
    }

    return {align, predictionProjector, balance, compare, percentages, baseWindowMs, baseLoad, residual};
})();
if (typeof module !== "undefined") module.exports = DashboardEnergy;
