#!/usr/bin/env node
// Validate a Meaning Budget Benchmark result file (mbb_version 1).
// Usage: node scripts/validate_mbb.mjs <mbb.json> [--protocol <name>]
import { readFileSync } from "node:fs";

const [file, flag, expected] = process.argv.slice(2);
const errors = [];
const err = (m) => errors.push(m);

let doc;
try {
  doc = JSON.parse(readFileSync(file, "utf8"));
} catch (e) {
  console.error(`mbb: cannot read ${file}: ${e.message}`);
  process.exit(1);
}

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const UNITS = new Set(["tokens", "bits", "bytes", "bits_per_byte", "percent_kv"]);

if (doc.mbb_version !== 1) err("mbb_version must be 1");
for (const k of ["protocol", "protocol_version", "task", "quality_metric", "budget_unit", "generated_by"]) {
  if (typeof doc[k] !== "string" || doc[k].length === 0) err(`${k} must be a non-empty string`);
}
if (flag === "--protocol" && doc.protocol !== expected) err(`protocol is '${doc.protocol}', expected '${expected}'`);
if (!UNITS.has(doc.budget_unit)) err(`budget_unit must be one of ${[...UNITS].join(", ")}`);
if (!doc.environment || typeof doc.environment !== "object") err("environment object required");
else if (!Number.isInteger(doc.environment.seed)) err("environment.seed must be an integer");

if (!Array.isArray(doc.runs) || doc.runs.length < 2) err("runs must contain the method and at least one baseline");
else {
  const methods = new Set();
  let hasBaseline = false;
  doc.runs.forEach((run, i) => {
    if (typeof run.method !== "string" || !run.method) return err(`runs[${i}].method missing`);
    if (methods.has(run.method)) err(`duplicate method ${run.method}`);
    methods.add(run.method);
    if (run.method.startsWith("baseline:")) hasBaseline = true;
    if (!Array.isArray(run.points) || run.points.length === 0) return err(`runs[${i}].points empty`);
    let prev = -Infinity;
    run.points.forEach((p, j) => {
      const at = `runs[${i}].points[${j}]`;
      for (const k of ["budget", "quality", "ci_low", "ci_high"]) if (!isNum(p[k])) err(`${at}.${k} must be a finite number`);
      if (!Number.isInteger(p.n) || p.n < 1) err(`${at}.n must be a positive integer`);
      if (isNum(p.budget) && p.budget <= prev) err(`${at}: budgets must be strictly increasing`);
      if (isNum(p.budget)) prev = p.budget;
      if (isNum(p.ci_low) && isNum(p.quality) && isNum(p.ci_high) && !(p.ci_low <= p.quality && p.quality <= p.ci_high)) {
        err(`${at}: require ci_low <= quality <= ci_high`);
      }
    });
  });
  if (!hasBaseline) err("at least one run must be named 'baseline:<name>'");
}

if (errors.length) {
  for (const e of errors) console.error(`mbb: ${e}`);
  process.exit(1);
}
console.log(`mbb: ${file} OK (${doc.runs.length} runs)`);
