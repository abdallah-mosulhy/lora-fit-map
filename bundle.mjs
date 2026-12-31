import { readFileSync, writeFileSync, mkdirSync } from "node:fs";

const text = (f) => readFileSync(f, "utf8").replace(/\r\n/g, "\n");
const scripts = ["headers", "linear", "fit", "sample", "lab"]
  .map((name) =>
    text(name + ".mjs")
      .replace(/^import [^;]+;\s*/gm, "")
      .replace(/^export /gm, ""),
  )
  .join("\n");
if (/<\/script/i.test(scripts) || /^(?:import |export )/m.test(scripts))
  throw Error("Cannot inline source");
const template = text("lab.html");
if (!template.includes("/* bundle */")) throw Error("Missing script placeholder");
const html =
  template.replace(/[ \t]*\/\* bundle \*\//, () => '\n"use strict";\n(()=>{\n' + scripts + "\n})();\n") +
  "\n<!--\n" +
  text("LICENSE") +
  "-->\n";
writeFileSync("index.html", html);
mkdirSync("dist", { recursive: true });
writeFileSync("dist/lora-fit-map.html", html);
