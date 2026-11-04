const { chromium } = require('playwright');
(async () => {
  const [,, src, dst, clipSel] = process.argv;
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1030, height: 900 }, deviceScaleFactor: 2 });
  await p.goto('file://' + src);
  let clip;
  if (clipSel) {
    const el = await p.$(clipSel);
    const box = await el.boundingBox();
    clip = { x: 0, y: 0, width: 1030, height: Math.ceil(box.y) - 4 };
  }
  await p.screenshot({ path: dst, fullPage: true, clip });
  await b.close();
})();
