// Runs the Python translator off the main thread so the page stays responsive.
// Served from this site; build_site.py downloads and verifies it.
const PYODIDE = new URL("pyodide/", import.meta.url).href;

let bridge;
let pyodide;

async function start() {
  postMessage({ type: "progress", value: 0.1, label: "Loading Python…" });
  const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");
  pyodide = await loadPyodide({ indexURL: PYODIDE });
  postMessage({ type: "progress", value: 0.4, label: "Loading image tools…" });
  await pyodide.loadPackage(["numpy", "opencv-python"]);
  postMessage({ type: "progress", value: 0.85, label: "Reading the alphabet…" });
  pyodide.FS.mkdirTree("/app");
  for (const name of ["translate.py", "bridge.py", "characters.png"]) {
    const response = await fetch(name);
    if (!response.ok) throw new Error(`Could not load ${name}`);
    pyodide.FS.writeFile(`/app/${name}`, new Uint8Array(await response.arrayBuffer()));
  }
  pyodide.runPython("import sys; sys.path.insert(0, '/app')");
  bridge = pyodide.pyimport("bridge");
  postMessage({ type: "ready", keyBoxes: JSON.parse(bridge.key_boxes()) });
}

const ready = start().catch((error) => {
  postMessage({ type: "fatal", message: String(error.message || error) });
  throw error;
});

onmessage = async ({ data }) => {
  const { id, bytes, space } = data;
  try {
    await ready;
    pyodide.FS.writeFile("/tmp/input", new Uint8Array(bytes));
    const result = JSON.parse(bridge.translate_picture("/tmp/input", space));
    postMessage({ type: "result", id, ...result });
  } catch (error) {
    console.error(error);
    postMessage({ type: "result", id, error: "Something went wrong while reading that picture." });
  }
};
