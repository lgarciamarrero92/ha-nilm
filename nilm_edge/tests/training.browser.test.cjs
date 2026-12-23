const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {chromium} = require("playwright");

test("manual ON intervals require review before Prepare, including stepper navigation", async () => {
    const browser = await chromium.launch({channel:process.env.NILM_BROWSER_CHANNEL || undefined});
    try {
        const page = await browser.newPage({viewport:{width:360,height:720}});
        page.setDefaultTimeout(3000);
        const read = name => fs.readFileSync(path.join(__dirname,"../www",name),"utf8");
        await page.setContent(read("components/training.html"));
        await page.addStyleTag({content:read("css/theme.css")});
        await page.evaluate(() => {
            // Keep network initialization pending and seed the wizard at Labels.
            window.fetch = () => new Promise(()=>{});
            window.initializeTrainingUI();
            document.documentElement.dataset.theme = "dark";
            trainingServerConnectionReady = trainingIntervalConfirmed = true;
            applianceNameInput.value = "Fridge";
            supervisionModeSelect.value = "intervals";
            fullSensorHistoryData = [{x:1000,y:100},{x:9000,y:200}];
            currentChartMinTime = 1000;
            currentChartMaxTime = 9000;
            trainingStepper.querySelector('[data-step="labels"]').click();
        });
        const modal = page.locator("#intervalReviewDialog");
        const next = () => page.click("#trainingWizardNextBtn");
        const step = () => page.evaluate(()=>trainingWizardCurrentStep);
        await next();
        assert.equal(await modal.isVisible(),false);
        await page.click("#closeValidationResultModalBtn");
        await page.evaluate(()=>selectedWindows.push({start:2000,end:4000}));
        await next();
        assert.equal(await step(),"labels");
        assert.match(await modal.innerText(),/OFF \(0 W\)/);
        assert.ok(await modal.evaluate(el=>el.scrollWidth<=el.clientWidth));
        await modal.getByText("Review intervals").click();
        assert.deepEqual(await page.evaluate(()=>selectedWindows),[{start:2000,end:4000}]);
        await page.click('[data-step="prepare"]');
        await modal.waitFor();
        await page.keyboard.press("Escape");
        await modal.waitFor({state:"hidden"});
        assert.equal(await step(),"labels");
        await page.evaluate(()=>selectedWindows.push({start:6000,end:8000}));
        await next();
        await modal.getByText("Confirm and continue").click();
        await page.waitForFunction(()=>trainingWizardCurrentStep==="prepare");
        await page.click("#trainingWizardPrevBtn");
        await next();
        await modal.waitFor();
        await page.keyboard.press("Escape");
        await modal.waitFor({state:"hidden"});
        // Use the real helper change handler, including its selector reset.
        await page.evaluate(()=>{
            window.Chart = class {};
            powerChart = {options:{plugins:{annotation:{annotations:{}}}},update(){}};
            selectedWindows=[];
            firstTimestamp=1000;
            lastTimestamp=9000;
            fullSensorHistoryData=Array.from({length:9},(_,i)=>({x:(i+1)*1000,y:100}));
            binaryIntervalSensorSelect.add(new Option("Fridge","binary_sensor.fridge"));
            window.fetch=async()=>({ok:true,json:async()=>[
                [0,1,1,0,0,1,1,0,0].map((y,i)=>({x:new Date((i+1)*1000).toISOString(),y}))
            ]});
        });
        await page.selectOption("#binaryIntervalSensorSelect","binary_sensor.fridge");
        await page.getByText("ON Intervals Drawn",{exact:true}).waitFor();
        await page.click("#closeValidationResultModalBtn");
        assert.equal(await page.evaluate(()=>selectedWindows.length),2);
        assert.equal(await page.inputValue("#binaryIntervalSensorSelect"),"");
        await next();
        assert.equal(await step(),"prepare");
        assert.equal(await modal.isVisible(),false);
        await page.click("#trainingWizardPrevBtn");
        await page.evaluate(()=>selectedWindows[0].start+=1000);
        await next();
        await modal.waitFor();
        await modal.getByText("Review intervals").click();
        await page.evaluate(()=>selectedWindows[0].start-=1000);
        await page.locator(".preview-card button").first().click();
        await page.click('[data-step="prepare"]');
        await modal.waitFor();
        await modal.getByText("Review intervals").click();
        await page.evaluate(()=>{
            supervisionModeSelect.value="sensor";
            applianceSensorSelect.add(new Option("Fridge","sensor.fridge",true,true));
        });
        await next();
        assert.equal(await step(),"prepare");
        assert.equal(await modal.isVisible(),false);
    } finally {
        await browser.close();
    }
});
