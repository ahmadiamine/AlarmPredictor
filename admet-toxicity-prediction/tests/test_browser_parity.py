"""
Does the website agree with PyTorch?

The browser recomputes the fingerprint with RDKit.js and re-applies the network
in JavaScript. If either step drifts from the Python it came from, the site will
confidently show numbers the trained model never produced.

This runs docs/predict.js under Node, with the same RDKit WebAssembly build the
website uses, and compares against the PyTorch model on every molecule in the
dataset.

  python tests/test_browser_parity.py      (needs Node installed)
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import features as F                                   # noqa: E402
from train_nn import HIDDEN, INPUT_DROPOUT, MultiTaskNet   # noqa: E402

# float32 arithmetic in two different runtimes will not match to the last bit;
# anything under 1e-5 is numerically identical for every practical purpose
TOLERANCE = 1e-5

NODE_SCRIPT = r"""
const fs = require('fs'), path = require('path');
const root = process.argv[1], smilesFile = process.argv[2];

global.window = {};
global.self = global.window;
eval(fs.readFileSync(path.join(root, 'docs', 'model_meta.js'), 'utf8'));
const meta = global.window.TOX_META;
const P = require(path.join(root, 'docs', 'predict.js'));
const initRDKitModule = require(path.join(root, 'docs', 'vendor',
                                          'RDKit_minimal.js'));

const bin = fs.readFileSync(path.join(root, 'docs', 'model_weights.bin'));
const buf = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
const model = P.loadModel(buf, meta);

const smiles = JSON.parse(fs.readFileSync(smilesFile, 'utf8'));
const fpArgs = JSON.stringify({ radius: meta.fp_radius, nBits: meta.fp_bits });

initRDKitModule({
  locateFile: () => path.join(root, 'docs', 'vendor', 'RDKit_minimal.wasm')
}).then(RDKit => {
  const out = smiles.map(s => {
    const mol = RDKit.get_mol(s);
    if (!mol || !mol.is_valid()) { if (mol) mol.delete(); return null; }
    const fp = mol.get_morgan_fp(fpArgs);
    mol.delete();
    let bitsOn = 0;
    for (let i = 0; i < fp.length; i++) if (fp[i] === '1') bitsOn++;
    const scored = P.score(fp, model);
    return { probs: scored.map(s => s.probability), bitsOn: bitsOn };
  });
  console.log(JSON.stringify(out));
}).catch(e => { console.error(String(e)); process.exit(1); });
"""


def main():
    meta = json.loads(
        (ROOT / "docs" / "model_meta.js").read_text()
        .split("window.TOX_META = ", 1)[1].rsplit(";", 2)[0])

    model = MultiTaskNet(n_in=F.FP_BITS, hidden=HIDDEN, n_tasks=len(F.TASKS),
                         input_dropout=INPUT_DROPOUT)
    model.load_state_dict(torch.load(ROOT / "results" / "model.pt",
                                     map_location="cpu"))
    model.eval()

    df = pd.read_csv(ROOT / "data" / "tox21_clean.csv")
    smiles = list(df.smiles) + [
        "Cn1c(=O)c2c(ncn2C)n(C)c1=O",          # caffeine
        "O=[N+]([O-])c1ccccc1",                # nitrobenzene
        "CCO",                                 # ethanol
        "CC(=O)Oc1ccccc1C(=O)O",               # aspirin
    ]

    tmp = ROOT / "tests" / "_smiles.json"
    tmp.write_text(json.dumps(smiles))
    try:
        proc = subprocess.run(["node", "-e", NODE_SCRIPT, "--", str(ROOT), str(tmp)],
                              capture_output=True, text=True, timeout=1800)
    except FileNotFoundError:
        sys.exit("Node is not installed - skipping the parity test.")
    finally:
        tmp.unlink(missing_ok=True)

    if proc.returncode != 0:
        sys.exit("Node failed:\n" + proc.stderr[-2000:])

    js = json.loads(proc.stdout)

    worst_prob = worst_bits = 0.0
    compared = failures = 0
    for smi, j in zip(smiles, js):
        mol = F.parse(smi)
        if mol is None or j is None:
            continue
        compared += 1

        fp = F.fingerprint_from_mol(mol)
        worst_bits = max(worst_bits, abs(int(fp.sum()) - j["bitsOn"]))

        with torch.no_grad():
            logits = model(torch.tensor(fp).unsqueeze(0))[0].numpy()
        a = np.array([c["a"] for c in meta["calibration"]])
        b = np.array([c["b"] for c in meta["calibration"]])
        py = 1.0 / (1.0 + np.exp(-(a * logits + b)))

        diff = float(np.max(np.abs(np.array(j["probs"]) - py)))
        worst_prob = max(worst_prob, diff)
        if diff > TOLERANCE:
            failures += 1
            if failures <= 5:
                print(f"  MISMATCH {smi[:44]}: max difference {diff:.3e}")

    print(f"compared {compared} molecules x 12 assays")
    print(f"largest difference in fingerprint bits set: {worst_bits:.0f}")
    print(f"largest difference in predicted probability: {worst_prob:.3e}")

    if failures or worst_bits > 0:
        sys.exit(f"FAILED: {failures} molecules disagree by more than {TOLERANCE}")
    print(f"PASS - the browser and PyTorch agree to {TOLERANCE}")


if __name__ == "__main__":
    main()
