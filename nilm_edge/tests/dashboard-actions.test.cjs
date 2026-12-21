const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "../www/components/dashboard.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function dashboard() {
    const context = vm.createContext({window: {}, AbortSignal, requests: [], DashboardEnergy: require('../www/js/dashboard-energy.js')});
    const run = code => vm.runInContext(code, context);
    run(script);
    run(`
        renderSignalChart = focusSignalChartOnMobile = () => {};
        signalPredictionPanel = {classList: {add() {}, remove() {}}};
        signalPredictionMeta = {style: {}};
        signalPredictionList = {};
        let pieKeys = "";
        renderInlinePredictionShareChart = visible => { pieKeys = visible.map(p => p.modelKey).join(); };
        showChartLoading = hideChartLoading = showMessage = () => {};
        currentMains = [{sensor_id: "main"}];
        selectedMainsValue = () => "main";
        currentEmbeddings = [{model_key: "washer", name: "Washer", mains_sensor_id: "main"}];
        physicalSensors = [{sensor_id: "plug", main_sensor_id: "main"}];
        activeInlinePredictions = [
            {modelKey: "washer", modelName: "Washer", mainSensorId: "main", batchSignature:batchSignature(currentEmbeddings), powerSeries:[{x:0,y:50}]},
            {modelKey: sensorKey("plug"), modelName: "Plug", measured: true, mainSensorId: "main"},
        ];
        const replies = new Map([
            ["110,30", {signed_w:[-10,170],inference_w:[0,170]}],
            ["120,120", {signed_w:[-20,-20],inference_w:[0,0]}],
            ["70,70", {signed_w:[430,430],inference_w:[430,430]}],
        ]);
        let fetch = async (url,options) => {
            const payload = JSON.parse(options.body);
            requests.push({url,payload});
            return {ok:true,json:async()=>replies.get(payload.meters_w.flat().join())};
        };
        const realPreviewFeed = previewFeed, realLoadReadings = loadReadings;
        previewFeed = async () => requests.push("estimate");
        loadReadings = async items => { if (items.length) requests.push("readings"); return []; };
    `);
    return {run, requests: context.requests};
}

test("comparison adds, hides and removes independently, then restores the joint view", async () => {
    const {run, requests} = dashboard();
    run('individualPredictions = [{modelKey:"washer",modelName:"Washer",mainSensorId:"main"}]');
    run('activateAppliance("washer")');
    assert.equal(run("pieKeys"), "washer");
    run('activateAppliance(sensorKey("plug"), physicalSensors[0])');
    assert.equal(run("pieKeys"), "washer,physical:plug");
    run('toggleSeries("washer")');
    assert.equal(run("pieKeys"), "physical:plug");
    assert.equal(run("legendSeries().length"), 2);
    run('activateAppliance("washer")');
    assert.equal(run("legendSeries().length"), 1);
    run('activateAppliance(sensorKey("plug"), physicalSensors[0])');
    assert.equal(run("legendSeries().length"), 0);
    run('activateAppliance("washer")');
    assert.equal(run("pieKeys"), "washer");
    await run("openAllPredictionPreviews()");
    assert.equal(run("pieKeys"), "washer,physical:plug,__baseload__");
    assert.deepEqual(requests, []);
});

test("legend toggles preserve all chips and restore either curve without reloading", () => {
    const {run, requests} = dashboard();
    run('toggleSeries("washer")');
    assert.equal(run("pieKeys"), "physical:plug,__baseload__");
    assert.match(run("signalPredictionList.innerHTML"), /aria-pressed="false"/);
    run('toggleSeries(sensorKey("plug"))');
    assert.equal(run("pieKeys"), "__baseload__");
    run('toggleSeries("__baseload__")');
    assert.equal(run("pieKeys"), "");
    assert.equal(run("plotted().length"), 0);
    assert.equal(run("signalPredictionList.innerHTML.match(\/data-toggle-series\/g).length"), 3);
    run('toggleSeries("washer")');
    assert.equal(run("pieKeys"), "washer");
    run('toggleSeries(sensorKey("plug"))');
    assert.equal(run("pieKeys"), "washer,physical:plug");
    run('toggleSeries("__baseload__")');
    assert.equal(run("pieKeys"), "washer,physical:plug,__baseload__");
    assert.deepEqual(requests, []);
});

test("decomposition loads only missing sources", async () => {
    const {run, requests} = dashboard();
    run('activeInlinePredictions.pop()');
    await run("openAllPredictionPreviews()");
    assert.deepEqual(requests, ["readings"]);
    run('activeInlinePredictions = []');
    await run("openAllPredictionPreviews()");
    assert.deepEqual(requests, ["readings", "readings", "estimate"]);
});

test("residual is opt-in on the plot, signed and independent of the pie and inference visibility", async () => {
    const {run,requests} = dashboard();
    run(`
        fullSignalSeries = [{x:0,y:100},{x:8000,y:200}];
        feedSignals.set("main",fullSignalSeries);
        physicalSensors[0].subtract=true;
        Object.assign(activeInlinePredictions[1],{entity:"plug",powerSeries:[{x:0,y:110},{x:8000,y:30}]});
        activateAppliance("physical:plug",physicalSensors[0]);
    `);
    assert.equal(run("residualOverlay.hidden"),true);
    await run('toggleSeries("__residual__")');
    assert.equal(run("residualOverlay.powerSeries[0].y"),-10);
    assert.equal(run("pieKeys"),"physical:plug");
    run('toggleSeries("physical:plug")');
    assert.equal(run("pieKeys"),"");
    assert.equal((await run("inferenceInput('main')")).map(p=>p.y).join(),"0,170");
    assert.equal(requests.length,1);
    assert.equal(requests[0].url,"dashboard/residual");
    assert.equal(JSON.stringify(requests[0].payload),JSON.stringify({
        timestamps_ms:[0,8000],mains_w:[100,200],meters_w:[[110,30]],
    }));
    run('activateAppliance("physical:plug",physicalSensors[0])');
    assert.equal(run("legendSeries().length"),0);
    run("showJointSeries()");
    assert.equal(run("residualOverlay.hidden"),true);
    assert.equal(run("legendSeries().length"),4);
    run("physicalSensors[0].subtract=false");
    assert.equal(run("legendSeries().length"),3);
    assert.equal((await run("inferenceInput('main')"))[0].y,100);
});

test("combined residual sums independently processed feeds and ignores unselected sensors", async () => {
    const {run,requests} = dashboard();
    await run(`
        const pair = y => [{x:0,y},{x:8000,y}];
        fullSignalSeries = pair(600);
        feedSignals.set("main",pair(100));
        feedSignals.set("other",pair(500));
        physicalSensors[0].subtract=true;
        Object.assign(activeInlinePredictions[1],{entity:"plug",powerSeries:pair(120)});
        for (const [id,subtract] of [["a",true],["b",false]]) {
            physicalSensors.push({sensor_id:id,main_sensor_id:"other",subtract});
            activeInlinePredictions.push({entity:id,mainSensorId:"other",measured:true,
                modelName:id,modelKey:sensorKey(id),powerSeries:pair(70)});
        }
        showJointSeries();
        toggleSeries("__residual__");
    `);
    assert.equal(run("residualOverlay.powerSeries[0].y"),410);
    assert.equal((await run("inferenceInput('main')"))[0].y,0);
    assert.equal((await run("inferenceInput('other')"))[0].y,430);
    await run('activateAppliance("physical:a");toggleSeries("__residual__")');
    assert.equal(run("residualOverlay.powerSeries[0].y"),530);
    assert.equal(requests.length,2);
});

test("a cold individual preview fetches the configured sensors before inference", async () => {
    const {run,requests} = dashboard();
    run(`
        signalBounds = {startUtc:new Date(0),endUtc:new Date(8000)};
        activeInlinePredictions=[];
        physicalSensors[0].subtract=true;
        physicalSensors.push({main_sensor_id:"main",sensor_id:"off",subtract:false});
        physicalSensors.push({main_sensor_id:"other",sensor_id:"elsewhere",subtract:true});
        loadReadings=async items=>{requests.push(items.map(s=>s.sensor_id).join());return [];};
    `);
    await run('activateAppliance("washer")');
    assert.deepEqual(requests,["plug","estimate"]);
});

test("energy warning opens feed details and disappears on a coherent balance", () => {
    const {run} = dashboard();
    run(`
        const nodes={balanceWarning:{},balanceDetails:{},balanceModal:{showModal(){this.open=true;}}};
        const document={getElementById:id=>nodes[id]};
        renderBalanceWarning([{id:"main",sensorIssue:true,wh:120,mainsWh:1000,hours:0.5}]);
        nodes.balanceWarning.onclick();
    `);
    assert.equal(run("nodes.balanceModal.open"),true);
    assert.equal(run("nodes.balanceWarning.hidden"),false);
    assert.match(run("nodes.balanceDetails.textContent"),/main.*120.0 Wh.*12.0%.*30 min/s);
    run("renderBalanceWarning([])");
    assert.equal(run("nodes.balanceWarning.hidden"),true);
});

test("failed residuals cannot silently fall back to mains or poison the next request", async () => {
    const {run} = dashboard();
    run(`
        const validFetch = fetch;
        fullSignalSeries = [{x:0,y:100},{x:8000,y:200}];
        feedSignals.set("main",fullSignalSeries);
        physicalSensors[0].subtract=true;
        Object.assign(activeInlinePredictions[1],{entity:"plug",powerSeries:[{x:0,y:110},{x:8000,y:30}]});
        fetch = async () => ({ok:true,json:async()=>({signed_w:[],inference_w:[]})});
    `);
    await assert.rejects(run("inferenceInput('main')"), /Invalid residual/);
    run("fetch = validFetch");
    assert.equal((await run("inferenceInput('main')"))[1].y,170);
});

function batchDashboard() {
    const fixture = dashboard();
    fixture.run(`
        previewFeed = realPreviewFeed;
        scheduleStreamedPredictionRender = () => {};
        signalBounds = {startUtc:new Date(0),endUtc:new Date(8000)};
        fullSignalSeries = [{x:0,y:100},{x:8000,y:100}];
        feedSignals.set("main",fullSignalSeries);
        baseByFeed.set("main",[]);
        physicalSensors = [];
        activeInlinePredictions = [];
        currentEmbeddings = ["washer","oven","dryer"].map(model_key=>({model_key,mains_sensor_id:"main"}));
        let messages=[];
        showMessage = message=>messages.push(message);
        fetch = async (url,options) => {
            const id = JSON.parse(options.body).main_sensor_id;
            requests.push(url+"@"+id);
            return {ok:true,json:async()=>({job_id:id})};
        };
        let fail = "";
        waitForPredictionPreviewJob = async (id,{onChunk}) => {
            if (!requests.at(-1).startsWith("embeddings/preview-all@")) return {power_series:[{x:0,y:99}]};
            const predictions = currentEmbeddings.filter(m=>m.mains_sensor_id===id)
                .map((m,i)=>({model_key:m.model_key,power_series:[{x:0,y:10+i}]}));
            onChunk({predictions:predictions.slice(0,1)});
            if (fail==="partial") return {};
            if (fail==="error") throw Error("worker failed");
            return {predictions};
        };
    `);
    return fixture;
}

test("joint results replace solo estimates even at identical timestamps and are reusable",async()=>{
    const cold = batchDashboard();
    await cold.run("openAllPredictionPreviews()");
    const {run,requests} = batchDashboard();
    await run('activateAppliance("washer")');
    assert.equal(run("legendSeries()[0].powerSeries[0].y"),99);
    await run("openAllPredictionPreviews()");
    const values = "JSON.stringify(activeInlinePredictions.map(p=>p.powerSeries))";
    assert.equal(run(values),cold.run(values));
    assert.equal(run("activeInlinePredictions[0].powerSeries[0].y"),10);
    await run('activateAppliance("washer")');
    assert.equal(run("legendSeries()[0].powerSeries[0].y"),99);
    await run('openAllPredictionPreviews()');
    assert.equal(run("legendSeries()[0].powerSeries[0].y"),10);
    assert.deepEqual(requests,["embeddings/washer/preview@main","embeddings/preview-all@main"]);
    await run('currentEmbeddings[0].updated_at="new";openAllPredictionPreviews()');
    assert.equal(requests.length,3);
    assert.equal(requests[2],"embeddings/preview-all@main");
});

test("even a full set of single predictions cannot replace a joint run per feed",async()=>{
    const {run,requests} = batchDashboard();
    for (const key of ["washer","oven","dryer"]) await run('activateAppliance("'+key+'")');
    run(`
        currentMains.push({sensor_id:"second"});
        currentEmbeddings.push({model_key:"lamp",mains_sensor_id:"second"});
        feedSignals.set("second",fullSignalSeries);
        baseByFeed.set("second",[]);
        selectedMainsValue=()=>"__all__";
    `);
    await run("openAllPredictionPreviews()");
    assert.deepEqual(requests.slice(3),["embeddings/preview-all@main","embeddings/preview-all@second"]);
    assert.equal(run("activeInlinePredictions.length"),4);
});

test("partial and failed batches are discarded and retried as a group",async()=>{
    const {run,requests} = batchDashboard();
    for (const failure of ["partial","error"]) {
        await run('fail="'+failure+'";openAllPredictionPreviews()');
        assert.equal(run("activeInlinePredictions.length"),0);
        assert.match(run("messages.at(-1)"),/Unavailable/);
    }
    await run('fail="";openAllPredictionPreviews()');
    assert.equal(run("activeInlinePredictions.length"),3);
    assert.deepEqual(requests,Array(3).fill("embeddings/preview-all@main"));
});

test("overlapping history reads are bounded, ordered and tolerate one unavailable sensor",async()=>{
    const {run} = dashboard();
    await run(`
        activeInlinePredictions=[];
        const grid=[{x:0,y:200},{x:8000,y:200}];
        feedSignals.set("main",grid);
        const items=Array.from({length:9},(_,i)=>({sensor_id:"s"+i,label:"S"+i,main_sensor_id:"main"}));
        let pending=0,peak=0,release;
        const barrier=new Promise(resolve=>release=resolve);
        dashboardHistory=async id=>{
            peak=Math.max(peak,++pending);
            await barrier;
            pending--;
            if(id==="s2") throw Error("offline");
            return grid;
        };
        const started=realLoadReadings(items);
        release();
        let failures;
        started.then(result=>failures=result);
    `);
    assert.equal(run("peak"),4);
    assert.equal(run("failures.join()"),"S2");
    assert.equal(run("feedMeters('main').map(p=>p.entity).join()"),"s0,s1,s3,s4,s5,s6,s7,s8");
});

test("joint first never substitutes for independent estimates of multiple models", async()=>{
    const {run,requests}=batchDashboard();
    await run("openAllPredictionPreviews()");
    await run('activateAppliance("washer")');
    await run('activateAppliance("oven")');
    assert.equal(run("legendSeries().map(p=>p.powerSeries[0].y).join()"),"99,99");
    await run("openAllPredictionPreviews()");
    assert.equal(run("legendSeries().filter(p=>p!==baseOverlay).map(p=>p.powerSeries[0].y).join()"),"10,11,12");
    await run('activateAppliance("oven")');
    assert.equal(run("legendSeries().length"),1);
    assert.deepEqual(requests,["embeddings/preview-all@main","embeddings/washer/preview@main","embeddings/oven/preview@main"]);
    run("clearInlinePrediction()");
    assert.equal(run("individualPredictions.length+legendSeries().length"),0);
});

test("failed individual stream leaves selected curves and joint results intact", async()=>{
    const {run,requests}=batchDashboard();
    await run("openAllPredictionPreviews()");
    await run('activateAppliance("washer")');
    await run(`
        waitForPredictionPreviewJob=async(id,{onChunk})=>{
            onChunk({predictions:[{model_key:"oven",power_series:[{x:0,y:5}]}]});
            throw Error("interrupted");
        };
        activateAppliance("oven");
    `);
    assert.equal(run("legendSeries().map(p=>p.modelKey).join()"),"washer");
    assert.equal(run("individualPredictions.length"),1);
    assert.equal(run("comparisonKeys.has('oven')"),false);
    await run("openAllPredictionPreviews()");
    assert.equal(run("legendSeries().length"),4);
    assert.equal(requests.length,3);
});
