const { test, before, after, beforeEach } = require("node:test");
const assert = require("node:assert/strict");
const { resolve } = require("node:path");
const { pathToFileURL } = require("node:url");
const { readFileSync } = require("node:fs");
const engine = process.env.FIT_ENGINE || "chromium";
const failures = [];
let browser, page, sample, fixture;
const load = (name, buffer) => ({
  name,
  mimeType: "application/octet-stream",
  buffer: Buffer.from(buffer),
});
const file = async (id, name, bytes) => page.setInputFiles("#" + id, load(name, bytes));
const ui = (id) => page.locator("#" + id);
before(async () => {
  browser = await require("playwright")[engine].launch({
    headless: true,
    channel: engine === "chromium" ? process.env.FIT_CHANNEL : undefined,
  });
  console.log(engine, browser.version());
  const mod = await import("./sample.mjs");
  sample = mod.sample;
  fixture = mod.fixtureBytes;
  page = await browser.newPage();
  page.setDefaultTimeout(5200);
  page.on("pageerror", (e) => failures.push(e.message));
  page.on("request", (r) => {
    if (/^https?:/.test(r.url())) failures.push(r.url());
  });
});
beforeEach(async () => {
  await page.setViewportSize({ width: 1190, height: 920 });
  await page.goto(pathToFileURL(resolve("index.html")).href);
  await ui("results").waitFor();
});
after(async () => {
  await browser?.close();
  assert.deepEqual(failures, []);
});
test("fixture selection and filtering", async () => {
  assert.equal(await page.locator("#grid button").count(), 24);
  await ui("filter").selectOption("flagged");
  assert.equal(await page.locator("#grid button").count(), 4);
  await ui("search").fill("overlap");
  await page.locator("#grid button").click();
  assert.match(await ui("diagnosis").innerText(), /Rank rules disagree/);
  await ui("correct").click();
  await page.waitForFunction(() => document.querySelectorAll("#grid button.fit").length === 24);
});
test("local file flow including optional config", async () => {
  const s = sample(false);
  await file("base", "model.safetensors", s.base);
  await ui("waiting").waitFor();
  await file("adapter", "adapter_model.safetensors", s.adapter);
  await ui("results").waitFor();
  assert.match(await ui("source").innerText(), /Local files/);
  await file("config", "adapter_config.json", JSON.stringify(s.config));
  await page.locator("#grid button.review").waitFor();
  await ui("reset").click();
  await ui("results").waitFor();
  assert.match(await ui("source").innerText(), /Synthetic/);
});
test("bad file and incomplete shard set cannot leave a stale pass", async () => {
  const s = sample(true);
  await file("adapter", "a.safetensors", s.adapter);
  await file("base", "bad.safetensors", "short");
  await ui("error").waitFor();
  assert.equal(await ui("results").isVisible(), false);
  await file("base", "b-00001-of-00003.safetensors", s.base);
  await page.getByText(/Incomplete or mixed/).waitFor();
});
test("pagination, literal keys and mapped shard numbers", async () => {
  const key = (i) => "a." + i + ".<tag>";
  const adapter = Array.from({ length: 14 }, (_, i) => [
    [key(i) + ".lora_A.weight", [1, 4]],
    [key(i) + ".lora_B.weight", [3, 1]],
  ]).flat();
  const base = Array.from({ length: 14 }, (_, i) => [key(i) + ".weight", [3, 4]]);
  await file("adapter", "a.safetensors", fixture(adapter));
  await page.setInputFiles("#base", [
    load("b-00001-of-00002.safetensors", fixture(base.slice(0, 7))),
    load("b-00002-of-00002.safetensors", fixture(base.slice(7))),
  ]);
  await ui("next").waitFor();
  await ui("next").click();
  assert.equal(await page.locator("#grid button").count(), 2);
  assert.equal(await page.locator("tag").count(), 0);
  assert.match(await ui("path").textContent(), /<tag>/);
  assert.match(await ui("math").textContent(), /shard 2/);
});
test("export contains only report, no input values or working directory", async () => {
  const pending = page.waitForEvent("download");
  await ui("download").click();
  const d = await pending;
  const r = JSON.parse(readFileSync(await d.path(), "utf8"));
  assert.equal(r.rows.length, 24);
  assert.equal(r.inputs.files, 2);
  assert.equal(r.clean, false);
  assert.ok(!JSON.stringify(r).includes(process.cwd()));
  await d.delete();
});
test("no horizontal page overflow at compact and large widths", async () => {
  for (const width of [320, 355, 414, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: 840 });
    assert.equal(
      await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
      true,
      String(width),
    );
  }
});
