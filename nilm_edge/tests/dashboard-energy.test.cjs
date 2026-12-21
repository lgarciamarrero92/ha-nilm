const {test} = require("node:test");
const assert = require("node:assert/strict");
const {align, balance, compare, percentages, baseLoad, residual, predictionProjector} = require("../www/js/dashboard-energy.js");

test("native intervals conserve energy on the 8s display grid across chunk boundaries", () => {
    const grid = Array.from({length:6},(_,i)=>({x:i*8000}));
    for (const step of [1000, 4000, 7500, 8000, 10000, 16000, 20000]) {
        const samples = Array.from({length:Math.floor(40000/step)+1},(_,i)=>({x:i*step,y:10+i*20}));
        const native = samples.reduce((wh,p)=>wh+p.y*Math.min(step,40000-p.x),0);
        const push = predictionProjector(grid,step);
        const projected = samples.flatMap(p=>push([p]));
        assert.deepEqual(push(samples),[]); // duplicate final payload
        assert.deepEqual(projected.map(p=>p.x),grid.map(p=>p.x));
        assert.equal(projected.slice(0,-1).reduce((wh,p)=>wh+p.y*8000,0),native);
    }
});

test("a streamed estimate neither fills gaps nor extrapolates an incomplete bin",()=>{
    const push=predictionProjector([0,8000,16000,24000,32000].map(x=>({x})),4000);
    assert.deepEqual(push([{x:0,y:100}]),[]);
    assert.deepEqual(push([{x:4000,y:0}]),[{x:0,y:50}]);
    assert.deepEqual(push([{x:16000,y:5},{x:20000,y:7}]),[{x:8000,y:null},{x:16000,y:6}]);
});

const hour = 3600000;
const series = (...values) => values.map((y, i) => ({x: i * hour, y}));
const feeds = new Map([["a", series(100, 100, 100)], ["b", series(30, 30, 30)]]);
const sensor = {
    mainSensorId: "a", modelKey: "physical:plug", entity: "sensor.plug",
    measured: true, powerSeries: series(0, null, 50),
};
const model = {
    mainSensorId: "a", modelKey: "m", entity: "sensor.plug",
    powerSeries: series(80, 60, 10),
};

test("align kW, repeated timestamps, missing states and held values", () => {
    const grid = series(0, 0, 0, 0, 0, 0);
    const raw = [{x: 2 * hour, y: null}, {x: hour, y: 1}, {x: hour, y: 0.25}, {x: 3 * hour, y: 0.1}];
    assert.deepEqual(align(raw, grid, "kW"), series(null, 250, null, 100, 100, 100));
    assert.deepEqual(align([], grid, "W"), series(null, null, null, null, null, null));
    assert.deepEqual(align(raw, grid, "kWh"), []);
});

test("short pulses and small loads survive alignment up to an explicit unavailable event", () => {
    const grid = [0, 8000, 16000, 24000].map(x => ({x}));
    const raw = [{x: 0, y: 10}, {x: 2000, y: 1010}, {x: 4000, y: 10}, {x: 17000, y: null}];
    assert.deepEqual(align(raw, grid, "W").map(p => p.y), [260, 10, null, null]);
});

test("displayed shares sum to 100.0% at one decimal, including ties and zero energy", () => {
    assert.deepEqual(percentages([1, 1, 1], 3), [33.4, 33.3, 33.3]);
    assert.deepEqual(percentages([0, 0], 0), [0, 0]);
    for (let n = 1; n <= 100; n++) {
        const values = Array.from({length: n}, (_, i) => (i + 1) ** 2 / 3);
        const total = values.reduce((a, b) => a + b);
        const result = percentages(values, total);
        assert.equal(result.reduce((sum, pct) => sum + Math.round(pct * 10), 0), 1000);
        result.forEach((pct, i) => assert.ok(Math.abs(pct - values[i] / total * 100) < 0.1));
    }
});

test("supervised estimates cover only gaps and respect measured zeroes", () => {
    const result = balance(feeds, [model, sensor]);
    assert.equal(result.energy.get("m"), 60);
    assert.equal(result.energy.get(sensor.modelKey), 0);
    assert.equal(result.baseWh, 0); // No complete window in this short fixture.
});

test("each feed has its own power budget", () => {
    const second = {...model, modelKey: "m2", entity: "sensor.oven"};
    const third = {...model, mainSensorId: "b", modelKey: "m3", powerSeries: series(0, 0)};
    const {energy, baseWh, limited} = balance(feeds, [model, second, third]);
    assert.equal(energy.get("m"), 100);
    assert.equal(energy.get("m2"), 100);
    assert.equal(baseWh, 0);
    assert.equal(limited, true);
});

const grid = (watts, count = 601, offset = 0) =>
    Array.from({length: count}, (_, i) => ({x: (i + offset) * 8000, y: watts}));

test("P5 uses the metered residual before the percentile and ignores isolated dips", () => {
    const a = grid(100);
    const plug = grid(40);
    for (let i = 0; i < 300; i++) {
        a[i].y = 200;
        plug[i].y = 160;
    }
    a[310].y = 0;
    plug[320].y = null;
    const base = baseLoad(a, [plug]);
    assert.equal(base[309], 40);
    assert.equal(base[310], 0);
    assert.equal(base[311], 40);
    assert.ok(Number.isNaN(base[320]));
    assert.equal(base[321], 40);
    assert.equal(base[600], 40);
    assert.equal(a[0].y, 200);
});

test("six hours of prior readings provide the first estimate and expire by time", () => {
    const history = residual(grid(100, 2700, -2700), [grid(40, 2700, -2700)]);
    const base = baseLoad(grid(150, 2701), [grid(50, 2701)], history);
    assert.equal(base[0], 60);
    assert.equal(base[2700], 100);
    const short = baseLoad(grid(100, 20), []);
    assert.ok(Number.isNaN(short[18]));
    assert.equal(short[19], 100);
});

test("rolling percentile matches a sorted reference with repeated values and gaps", () => {
    const mains = grid(0, 5600);
    mains.forEach((point, i) => { point.y = i % 59 === 0 ? null : (i * 13) % 191; });
    const base = baseLoad(mains, []);
    for (const i of [25, 300, 2699, 2700, 3901, 5517]) {
        const sorted = mains.slice(Math.max(0, i - 2699), i + 1).map(p => p.y).filter(Number.isFinite).sort((a,b) => a-b);
        const rank = (sorted.length - 1) * 0.05;
        const k = Math.floor(rank);
        const expected = sorted[k] + (rank - k) * (sorted[k + 1] - sorted[k]);
        assert.equal(base[i], Math.min(mains[i].y, expected));
    }
});

test("base is independent of NILM and legend visibility, counted once per feed", () => {
    const mains = new Map([["a", grid(100)], ["b", grid(20)]]);
    const measured = {...sensor, powerSeries: grid(40)};
    const estimate = {...model, entity: "sensor.other", powerSeries: grid(80)};
    const bases = new Map([["a", baseLoad(mains.get("a"), [measured.powerSeries])],
                           ["b", baseLoad(mains.get("b"), [])]]);
    const expected = 80 * (600 - 19) * 8000 / hour;
    for (const visible of [[], [measured], [estimate], [measured, estimate]]) {
        const {baseWh, baseSeries, energy} = balance(mains, visible, true, bases);
        assert.ok(Math.abs(baseWh - expected) < 1e-10);
        assert.deepEqual(baseSeries.slice(17, 21).map(p => p.y), [null, null, 80, 80]);
        const hidden = balance(mains, visible, false, bases);
        assert.equal(hidden.baseWh, 0);
        assert.deepEqual(hidden.baseSeries, []);
        assert.deepEqual(hidden.energy, energy);
    }
});

test("measurements take precedence without modifying model or mains points", () => {
    const plug = {...sensor, entity: "sensor.other", powerSeries: series(90, 50)};
    const result = balance(feeds, [model, plug]);
    assert.equal(result.energy.get(plug.modelKey), 140);
    assert.equal(result.energy.get(model.modelKey), 60);
    assert.equal(result.baseWh, 0);
    assert.deepEqual(model.powerSeries, series(80, 60, 10));
    assert.deepEqual(feeds.get("a"), series(100, 100, 100));
});

test("warn per feed on sustained excess before allocation, ignoring isolated spikes and small errors", () => {
    const mains = new Map([["a",grid(100,101)],["b",grid(9000,101)]]);
    const reading = {...sensor,powerSeries:grid(120,101)};
    const check = items => balance(mains,items,false).warnings;
    reading.powerSeries[4].y=5000;
    assert.deepEqual(check([reading]),[]);
    reading.powerSeries = grid(160,101);
    const [warn] = check([reading]);
    assert.equal(warn.id,"a");
    assert.equal(warn.sensorIssue,true);
    assert.ok(Math.abs(warn.wh/warn.mainsWh-0.6)<1e-8);
    reading.powerSeries = grid(70,101);
    const estimate = {...model,entity:undefined,powerSeries:grid(80,101)};
    assert.equal(check([reading,estimate])[0].sensorIssue,false);
    assert.deepEqual(check([estimate]),[]);
    assert.deepEqual(check([reading]),[]);
});

test("fridge holds zero and constant watts through 30-minute gaps at 8 s cadence", () => {
    const timeline = grid(0, 451);
    const mains = align([{x:-hour, y:400}], timeline, "W");
    const readings = align([{x:0, y:0}, {x:hour/2, y:110}], timeline, "W");
    assert.ok(readings.slice(0,225).every(p=>p.y===0));
    assert.ok(readings.slice(225).every(p=>p.y===110));
    const measured = {...sensor, powerSeries:readings};
    const result = balance(new Map([["a",mains]]),[measured]);
    assert.ok(Math.abs(result.energy.get(sensor.modelKey)-55)<1e-8);
    assert.equal(result.baseSeries[200].y,400);
    assert.equal(result.baseSeries[450].y,290);
});

test("unknown periods stay empty until recovery even after a long hold", () => {
    const timeline = grid(0,901);
    const readings = align([{x:hour/2,y:10},{x:hour,y:null},{x:1.5*hour,y:0}],timeline,"W");
    assert.ok(readings.slice(0,225).every(p=>p.y===null));
    assert.ok(readings.slice(225,450).every(p=>p.y===10));
    assert.ok(readings.slice(450,675).every(p=>p.y===null));
    assert.ok(readings.slice(675).every(p=>p.y===0));
});

test("do not extrapolate partially streamed NILM estimates", () => {
    const result = balance(feeds,[{...model,powerSeries:series(25)}],false);
    assert.equal(result.energy.get("m"),25);
});

test("independent percentages use original mains without clipping, sharing or deduplication",()=>{
    const measured={...sensor,powerSeries:series(120,120,120)};
    const estimate={...model,powerSeries:series(80,80,80)};
    const mains=new Map([["a",series(100,100,100)]]);
    const rows=compare(mains,[measured,estimate],200);
    assert.deepEqual(rows.map(r=>r.percent),[120,80]);
    assert.deepEqual(rows.map(r=>r.energyWh),[240,160]);
    assert.equal(compare(mains,[estimate],200)[0].percent,80);
    assert.equal(compare(mains,[estimate],0)[0].percent,null);
    assert.equal(compare(feeds,[estimate],260)[0].percent,16000/260);
    assert.equal(compare(mains,[{...measured,powerSeries:series(null,0,0)}],200)[0].percent,0);
});
