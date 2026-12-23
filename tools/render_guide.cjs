// Test the static site and print the same lesson for readers who prefer a PDF.
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const {pathToFileURL} = require('node:url');
const root = path.resolve(process.argv[2] || 'build/guide');
const preview = process.env.GUIDE_SCREENSHOTS;
const online = process.env.GUIDE_URL;

async function run(browser) {
  const page = await browser.newPage({viewport:{width:1200, height:800}});
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  if (!online) await page.route('https://**/*', route => route.abort());
  const url = online || pathToFileURL(path.join(root, 'index.html')).href;
  const response = await page.goto(url);
  if (online) assert(response.ok(), 'Could not load public guide');
  await page.locator('#begin').waitFor({timeout:10000});
  assert.deepEqual(errors, []);
  const data = JSON.parse(await page.locator('#data').textContent());
  const ids = await page.locator('section').evaluateAll(nodes => nodes.map(n => n.id));
  assert.equal(new Set(ids).size, ids.length);
  assert.equal(await page.locator('#topics option').count(), ids.length);
  assert(await page.locator('.cover img').evaluate(img => img.naturalWidth > 0));
  if (!online) {
    await page.locator('.cover').screenshot({path:path.join(root,'preview.png')});
    await page.emulateMedia({media:'print'});
    const layout = await page.locator('section').evaluateAll(pages => pages.map(s => {
      const box = s.getBoundingClientRect();
      const children = [...s.children].filter(e => e.offsetHeight && !e.matches('.source'));
      const last = Math.max(...children.map(e => e.getBoundingClientRect().bottom));
      const foot = s.querySelector('.source');
      return [s.id, box.width, box.height, s.scrollWidth, s.scrollHeight,
        Math.round((foot ? foot.getBoundingClientRect().top : box.bottom) - last)];
    }));
    for (const [id,w,h,sw,sh,gap] of layout) {
      assert(sw <= w+1 && sh <= h+1 && gap >= 0, 'Print overflow on ' + id + ' ' + [w,h,sw,sh,gap]);
    }
    await page.pdf({path:path.join(root,'weightscan.pdf'),preferCSSPageSize:true,printBackground:true,tagged:true});
    await page.emulateMedia({media:'screen'});
  }
  if (preview) fs.mkdirSync(preview, {recursive:true});
  for (const [width,height] of [[1280,800],[1024,720],[820,660],[390,844],[320,640]]) {
    await page.setViewportSize({width,height});
    for (const id of ids) {
      await page.selectOption('#topics', id);
      await page.waitForSelector('#' + id + ':visible', {timeout:4000});
      const metrics = await page.evaluate(() => {
        const visible = [...document.querySelectorAll('main section')].filter(s => s.offsetHeight);
        const s = visible[0];
        const source = s.querySelector('.source');
        const last = Math.max(...[...s.children].filter(e => e.offsetHeight && e !== source)
          .map(e => e.getBoundingClientRect().bottom));
        return [document.documentElement.scrollWidth, visible.length,
          source ? source.getBoundingClientRect().top - last : 0];
      });
      assert(metrics[0] <= width && metrics[1] === 1 && metrics[2] >= -1,
             'Screen overflow or overlap on ' + id + ' at ' + width + ' ' + metrics);
      if (preview && [1280,390].includes(width)) {
        await page.screenshot({path:path.join(preview, width+'-'+id+'.png'),fullPage:true});
      }
    }
  }
  await page.setViewportSize({width:1280,height:800});
  await page.click('#next');
  await page.click('#begin');
  await page.click('[data-correct=false]');
  assert.match(await page.innerText('#feedback'), /different inputs/);
  await page.click('[data-correct=true]');
  assert.match(await page.innerText('#feedback'), /Yes/);
  await page.keyboard.press('ArrowRight');
  await page.waitForSelector('#evidence:visible');
  await page.click('#prev');
  await page.waitForSelector('#audit:visible');
  await page.goto(url + '#gates');
  await page.reload();
  for (const [a,b,score] of [[false,false,data.mixed.baseline],[true,false,data.mixed.gates[0].correct],
                             [false,true,data.mixed.gates[11].correct],[true,true,data.mixed.pairs['0+11'].correct]]) {
    await page.setChecked('#g0',a);
    await page.setChecked('#g11',b);
    assert.equal(await page.innerText('#result strong'), score+'/'+data.count);
  }
  await page.selectOption('#topics','map');
  for (const [block,g] of Object.entries(data.mixed.gates)) {
    await page.click('[data-block="'+block+'"]');
    const text = await page.innerText('#blockInfo');
    assert(text.includes('Block '+block+' scored '+g.correct+'/'));
    assert(text.includes('fixed '+g.fixed+' mistake') && text.includes('lost '+g.lost+'.'));
  }
  assert.deepEqual(errors, []);
  console.log('Checked '+ids.length+' pages at five screen sizes, navigation, both audit choices, four gate settings and every mapped block.');
}
(async () => {
  const browser = await chromium.launch({executablePath:process.env.CHROME_PATH, args:['--disable-background-networking']});
  try { await run(browser); } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode=1; });
