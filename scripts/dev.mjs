// Cross-platform helper behind `npm run dev`. It only uses Node's standard library.
//   app      create .venv + install packages if needed, then start the Streamlit app
//   setup    create .venv + install packages only
//   analyze  run the full analysis (python -m churn)
//   test     run the test suite
import { spawn, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const isWin = process.platform === "win32";
const venvPython = join(root, ".venv", isWin ? "Scripts" : "bin", isWin ? "python.exe" : "python");
const stamp = join(root, ".venv", ".requirements.sha");
const reqFile = join(root, "requirements-dev.txt");

function run(cmd, args) {
  const r = spawnSync(cmd, args, { cwd: root, stdio: "inherit" });
  if (r.error || r.status !== 0) {
    console.error(`\nCommand failed: ${cmd} ${args.join(" ")}`);
    process.exit(r.status || 1);
  }
}

function findPython() {
  const candidates = isWin ? [["py", ["-3"]], ["python", []]] : [["python3", []], ["python", []]];
  for (const [cmd, pre] of candidates) {
    const r = spawnSync(cmd, [...pre, "-c", "import sys; print(sys.version_info[:2] >= (3, 10))"],
      { encoding: "utf8" });
    if (r.status === 0 && r.stdout.trim() === "True") return [cmd, pre];
  }
  console.error("Python 3.10 or newer was not found. Install it from https://www.python.org/downloads/ " +
    "(on Windows tick 'Add python.exe to PATH'), then run this again.");
  process.exit(1);
}

function ensureEnv() {
  if (!existsSync(venvPython)) {
    const [cmd, pre] = findPython();
    console.log("Creating virtual environment in .venv ...");
    run(cmd, [...pre, "-m", "venv", ".venv"]);
  }
  const hash = createHash("sha256").update(readFileSync(reqFile)).digest("hex");
  if (!existsSync(stamp) || readFileSync(stamp, "utf8") !== hash) {
    console.log("Installing packages (first time takes a minute or two) ...");
    run(venvPython, ["-m", "pip", "install", "--disable-pip-version-check", "-r", "requirements-dev.txt"]);
    writeFileSync(stamp, hash);
  }
}

const task = process.argv[2] || "app";
if (!["app", "setup", "analyze", "test"].includes(task)) {
  console.error(`Unknown task '${task}'. Use: app, setup, analyze, test.`);
  process.exit(1);
}
ensureEnv();
if (task === "setup") {
  console.log("Environment ready.");
} else if (task === "analyze") {
  run(venvPython, ["-m", "churn"]);
} else if (task === "test") {
  run(venvPython, ["-m", "pytest", "-q"]);
} else if (task === "app") {
  console.log("\nStarting the app at http://localhost:8501  (Ctrl+C to stop)\n");
  const child = spawn(venvPython, ["-m", "streamlit", "run", "app.py"], { cwd: root, stdio: "inherit" });
  child.on("exit", (code) => process.exit(code ?? 0));
  process.on("SIGINT", () => child.kill("SIGINT"));
  process.on("SIGTERM", () => child.kill("SIGTERM"));
}
