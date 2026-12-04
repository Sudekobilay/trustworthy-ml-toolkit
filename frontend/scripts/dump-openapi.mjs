// Dump the backend OpenAPI document to frontend/openapi.json.
// Uses $PYTHON if set, otherwise "python" (the venv with the package installed).
import { spawnSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, "..", "..");
const python = process.env.PYTHON || "python";
const code =
  "import json,sys;from fastapi_boilerplate.app.main import create_app;" +
  "sys.stdout.write(json.dumps(create_app().openapi(),indent=2,sort_keys=True))";
const result = spawnSync(python, ["-c", code], { cwd: repoRoot, encoding: "utf8", maxBuffer: 64 * 1024 * 1024 });
if (result.status !== 0) {
  console.error(result.stderr || result.error?.message || "python failed");
  process.exit(1);
}
writeFileSync(resolve(here, "..", "openapi.json"), result.stdout + "\n");
console.log("Wrote frontend/openapi.json");
