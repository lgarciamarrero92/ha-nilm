// Opt-in integration test for the seeded HA mock + Edge demo.
// NILM_DASHBOARD_DEMO=http://127.0.0.1:8109/ node --test nilm_edge/tests/dashboard.browser.test.cjs
const {test} = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const demo = process.env.NILM_DASHBOARD_DEMO;

test("dashboard sensors, offline inference and responsive themes", {skip: !demo}, async () => {
    const {chromium} = require("playwright");
    const browser = await chromium.launch({channel: process.env.NILM_BROWSER_CHANNEL || undefined});
    try {
        const page = await browser.newPage({colorScheme:"dark", viewport:{width:1366,height:930}});
        page.setDefaultTimeout(12000);
        const errors = [];
        page.on("pageerror", e => errors.push(e.message));
        const get = selector => page.locator(selector);
        const click = selector => get(selector).first().click();
        const capture = async (name, fullPage=true) => {
            if (process.env.NILM_SCREENSHOTS) await page.screenshot({
                path:path.join(process.env.NILM_SCREENSHOTS,name+".png"), fullPage
            });
        };
        // Exercise the add/edit/remove UI without ever writing the demo config.
        const writes = [];
        await page.route("**/config", route => {
            if (route.request().method() !== "POST") return route.continue();
            writes.push(route.request().postDataJSON().power_sensors);
            return route.fulfill({json:{status:"ok"}});
        });
        await page.goto(demo);
        await get('html[data-theme="dark"] [data-add-physical]:enabled').first().waitFor();
        await click("[data-add-physical]");
        assert.ok(await get("#physicalIntro").isVisible());
        assert.equal(await get("#physicalSubtract").isChecked(),false);
        assert.doesNotMatch(await get("#physicalFeed").innerText(),/\(sensor\.[^)]+\)$/);
        assert.ok(await get("#physicalEntity option").evaluateAll(nodes =>
            nodes.every(n => !n.value || !n.textContent.endsWith("(" + n.value + ")"))));
        const options = await get("#physicalEntity option").evaluateAll(nodes=>nodes.map(n=>n.value).filter(Boolean));
        const linked = await get("[data-physical]").evaluateAll(nodes=>nodes.map(n=>n.dataset.physical));
        assert.ok(options.length && linked.length && linked.every(id=>!options.includes(id)));
        const id = options[0];
        await get("#physicalEntity").selectOption(id);
        await get("#physicalSubtract").check();
        await get("#physicalName").fill("Test device");
        await click("#physicalSave");
        const sensor = '[data-physical="'+id+'"]';
        await click(sensor+" summary");
        assert.equal(await get(sensor+" .embedding-entity-name").innerText(),id);
        await click(sensor+' [data-physical-action="edit"]');
        assert.equal(await get("#physicalIntro").isVisible(),false);
        assert.equal(await get("#physicalEntity").inputValue(),id);
        assert.ok(await get("#physicalSubtract").isChecked());
        await get("#physicalSubtract").uncheck();
        await get("#physicalName").fill("Renamed device");
        await click("#physicalSave");
        await click(sensor+' [data-physical-action="unlink"]');
        assert.match(await get("#removeSensorMessage").innerText(),/Renamed device/);
        await click("#removeSensorCancel");
        await click(sensor+' [data-physical-action="unlink"]');
        await click("#removeSensorConfirm");
        await get(sensor).waitFor({state:"detached"});
        assert.deepEqual(writes.map(items=>items.find(item=>item.sensor_id===id)?.subtract),[true,false,undefined]);
        await click('[data-physical-action="plot"]');
        const residual = '[data-toggle-series="__residual__"]';
        const residualRequest = page.waitForRequest(r => new URL(r.url()).pathname === "/dashboard/residual");
        await click(residual);
        const timeline = (await residualRequest).postDataJSON().timestamps_ms;
        await get(residual+'[aria-pressed="true"]').waitFor();
        const rows = get("[data-comparison-key]");
        assert.equal(await rows.count(),1);
        assert.equal(await get("#signalPredictionShareWrap").isVisible(),false);
        const jobs = [];
        const checkAlignment = async () => {
            const series = await page.evaluate(() => Chart.getChart("mainsSignalChart").data.datasets.map(d => {
                const points = d.fullPredictionPowerSeries || d.data;
                const aligned = points.every((p,i) => p.x === points[0].x + i*8000);
                return [d.label, points.length, points[0]?.x, points.at(-1)?.x, aligned];
            }));
            assert.ok(series.some(([label]) => label.includes("Estimated")), JSON.stringify(series));
            const [, , start, end] = series[0];
            assert.equal(end-start, 86400000);
            // Chart rendering decimates the mains. The subtraction request
            // contains its full grid, with exactly 598 extra online_v1 samples.
            assert.equal(timeline.length, 10801 + 598);
            assert.ok(timeline.every((x,i) => x === start + (i-598)*8000));
            for (const [, n, first, last, aligned] of series.slice(1)) {
                assert.deepEqual([n,first,last,aligned], [10801,start,end,true], JSON.stringify(series));
            }
        };
        page.on("request", request => {
            const url = new URL(request.url());
            if (request.method()==="POST" && url.pathname.startsWith("/embeddings/")) jobs.push(url.pathname);
        });
        await click("[data-embedding-preview]");
        await get("#previewAllEmbeddingsButton:enabled").waitFor({timeout:60000});
        assert.equal(await rows.count(),2);
        await checkAlignment();
        const individual = await rows.last().innerText();
        await click('[data-physical-action="plot"]:not(.remove-from-plot)');
        await rows.nth(2).waitFor();
        assert.equal(await rows.count(),3);
        assert.equal(await get(".remove-from-plot").count(),3);
        await capture("comparison");
        await page.setViewportSize({width:360,height:800});
        await capture("comparison-mobile");
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=360));
        await page.setViewportSize({width:1366,height:930});
        await click('[data-toggle-series^="physical:"]');
        assert.equal(await rows.count(),2);
        assert.equal(await get(".remove-from-plot").count(),3);
        await click('[data-physical-action="plot"]');
        assert.equal(await rows.count(),2);
        assert.equal(await get(".remove-from-plot").count(),2);
        assert.equal(await get(residual).count(),0);
        await click("#previewAllEmbeddingsButton");
        await page.getByText("Mains decomposition complete.",{exact:true}).waitFor({timeout:60000});
        await checkAlignment();
        assert.match(jobs[0],/\/preview$/);
        assert.deepEqual(jobs.slice(1),["/embeddings/preview-all"]);
        await click("#previewAllEmbeddingsButton");
        await get("#previewAllEmbeddingsButton:enabled").waitFor({timeout:60000});
        assert.equal(jobs.length,2);
        assert.equal(await rows.count(),0);
        assert.equal(await get(".remove-from-plot").count(),0);
        const pie = get("#signalPredictionShareList");
        const before = await pie.innerText();
        await click(residual);
        await get(residual+'[aria-pressed="true"]').waitFor();
        assert.equal(await pie.innerText(),before);
        await click('[data-toggle-series="__baseload__"]');
        assert.notEqual(await pie.innerText(),before);
        await click('[data-toggle-series="__baseload__"]');
        assert.equal(await pie.innerText(),before);
        const overflow = [];
        for (const [width,scheme] of [[1366,"dark"],[390,"dark"],[320,"dark"],[768,"light"],[390,"light"],[1366,"light"]]) {
            await page.setViewportSize({width,height:844});
            await page.emulateMedia({colorScheme:scheme});
            await get('html[data-theme="'+scheme+'"]').waitFor();
            await page.waitForFunction(() => {
                const canvas = document.querySelector("#mainsSignalChart");
                return Math.abs(canvas.width / devicePixelRatio - canvas.clientWidth) <= 1;
            });
            await capture(scheme+width);
            const wide = await page.evaluate(()=>document.documentElement.scrollWidth);
            if (wide>width) overflow.push({width,wide});
            await click('[data-physical-action="edit"]');
            const modal = get("#physicalModal");
            const box = await modal.boundingBox();
            assert.ok(box.x>=0 && box.x+box.width<=width && box.y>=0);
            assert.equal(await modal.evaluate(e=>getComputedStyle(e).backgroundColor),
                scheme==="dark"?"rgb(30, 41, 59)":"rgb(255, 255, 255)");
            assert.ok(await get("#physicalFeed").evaluate(e=>e.scrollWidth<=e.clientWidth));
            if (width===390) await capture(scheme+"-sensor-dialog",false);
            await click("#physicalCancel");
        }
        await click("[data-share-help]");
        await click("#closeBaseLoadHelpButton");
        await click("[data-embedding-preview]");
        assert.equal(await get("[data-toggle-series]").count(),1);
        assert.equal(await rows.count(),1);
        assert.equal(await rows.first().innerText(),individual);
        assert.equal(jobs.length,2);
        await click("[data-embedding-preview]");
        assert.equal(await get("[data-toggle-series]").count(),0);
        assert.equal(await get("#comparisonBars").isVisible(),false);
        // Simulate an oversized plug on this page only.
        await page.route("**/history/period/**", async route => {
            if (new URL(route.request().url()).searchParams.get("filter_entity_id") !== linked[0]) {
                return route.continue();
            }
            const response = await route.fetch();
            const data = await response.json();
            for (const p of data[0]) if (p.y !== null) p.y = 10000;
            await route.fulfill({json:data});
        });
        await page.reload();
        await click('[data-physical-action="plot"]');
        await rows.first().waitFor();
        assert.equal(await get("#balanceWarning").isVisible(),false);
        assert.ok(parseFloat(await get(".comparison-percent").innerText())>100);
        await click("#previewAllEmbeddingsButton");
        await page.getByText("Mains decomposition complete.",{exact:true}).waitFor({timeout:60000});
        await click("#balanceWarning");
        assert.match(await get("#balanceDetails").innerText(),/Power sensors exceeded mains/);
        await click("#balanceModal button");
        await click("[data-toggle-series]");
        assert.equal(await get("#balanceWarning").isVisible(),false);
        // HA reports only changes: half an hour at 0 W, half at 100 W,
        // repeated all day on a constant 400 W feed (50 / 400 = 12.5%).
        await page.route("**/history/period/**", route => {
            const url = new URL(route.request().url());
            const start = Date.parse(decodeURIComponent(url.pathname.split("/").pop()));
            const points = url.searchParams.get("filter_entity_id") === linked[0]
                ? Array.from({length:48}, (_,i)=>({x:start+i*1800000,y:i%2*100}))
                : [{x:start,y:400}];
            return route.fulfill({json:[points]});
        });
        await page.reload();
        await click('[data-physical-action="plot"]');
        await rows.first().waitFor();
        assert.match(await rows.first().innerText(), /12\.5%/);
        await capture("held-fridge");
        assert.deepEqual(overflow,[]);
        assert.deepEqual(errors,[]);
    } finally {
        await browser.close();
    }
});
