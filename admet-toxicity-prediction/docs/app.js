/*
 * The page.
 *
 * model_meta.js       shapes, assay names and the measured scores
 * model_weights.bin   the trained network, 559,000 float32 numbers
 * predict.js          the arithmetic, shared with the Node parity test
 * RDKit.js            chemistry compiled to WebAssembly - parses the SMILES,
 *                     computes the fingerprint, draws the structure
 *
 * Everything runs locally. There is no server.
 */
(function () {
  "use strict";

  var META = window.TOX_META;
  var P = window.toxPredict;
  var RDKit = null;
  var MODEL = null;

  var $ = function (id) { return document.getElementById(id); };
  var box = $("smiles"), alertBox = $("alert"), drawing = $("drawing");
  var caption = $("caption"), alarms = $("alarms");

  var FP_ARGS = JSON.stringify({ radius: META.fp_radius, nBits: META.fp_bits });

  /* --------------------------------------------------------------- colours */

  function colourFor(p) {
    if (p >= 0.6) return "var(--hot)";
    if (p >= 0.3) return "var(--warn)";
    return "var(--calm)";
  }

  /* ---------------------------------------------------------- alarm panel */

  function buildAlarms() {
    var html = "";
    ["hormone", "stress"].forEach(function (family) {
      html += '<p class="family">' +
        (family === "hormone" ? "Hormone alarms &mdash; the molecule imitates a signal"
                              : "Stress alarms &mdash; the cell is in trouble") +
        "</p>";
      META.tasks.forEach(function (task) {
        var info = META.task_labels[task];
        if (info.family !== family) return;
        html +=
          '<div class="alarm" data-task="' + task + '">' +
            '<span class="alarm__name">' + info.name +
              '<span class="alarm__what">' + info.what + "</span></span>" +
            '<span class="alarm__track"><span class="alarm__fill"></span></span>' +
            '<span class="alarm__value">&mdash;</span>' +
          "</div>";
      });
    });
    alarms.innerHTML = html;
  }

  function renderAlarms(scores) {
    scores.forEach(function (s) {
      var row = alarms.querySelector('[data-task="' + s.task + '"]');
      if (!row) return;
      var fill = row.querySelector(".alarm__fill");
      fill.style.width = Math.round(s.probability * 100) + "%";
      fill.style.background = colourFor(s.probability);
      row.querySelector(".alarm__value").textContent = s.probability.toFixed(2);
    });
  }

  function clearAlarms() {
    alarms.querySelectorAll(".alarm").forEach(function (row) {
      row.querySelector(".alarm__fill").style.width = "0%";
      row.querySelector(".alarm__value").textContent = "\u2014";
    });
  }

  /* -------------------------------------------------------------- results */

  function renderResults() {
    var m = META.metrics || {};
    var rows = [];

    if (m.baselines) {
      rows.push(["Logistic regression", "12 measured properties",
                 m.baselines.logistic_regression.mean_valid,
                 m.baselines.logistic_regression.mean_test]);
      rows.push(["Random forest", "2,048 structural pieces",
                 m.baselines.random_forest.mean_valid,
                 m.baselines.random_forest.mean_test]);
    }
    if (m.single_vs_multi) {
      rows.push(["Neural network, one per alarm", "no sharing, blanks dropped",
                 m.single_vs_multi.single_task.valid_mean,
                 m.single_vs_multi.single_task.test_mean]);
    }
    if (m.neural_net) {
      rows.push(["Neural network, multi-task", "shared body, blanks masked",
                 m.neural_net.seed_valid_mean, m.neural_net.seed_test_mean]);
    }
    if (!rows.length) return;

    var best = rows.reduce(function (a, b) { return b[2] > a[2] ? b : a; });

    var html = '<table class="results"><thead><tr>' +
      "<th>Model</th><th>Reads</th><th>Validation</th><th>Test</th>" +
      "</tr></thead><tbody>";
    rows.forEach(function (r) {
      html += "<tr" + (r === best ? ' class="winner"' : "") + ">" +
        "<td>" + r[0] + "</td><td>" + r[1] + "</td>" +
        '<td class="num">' + r[2].toFixed(3) + "</td>" +
        '<td class="num">' + r[3].toFixed(3) + "</td></tr>";
    });
    html += "</tbody></table>";
    $("results").innerHTML = html;

    if (m.single_vs_multi) {
      var gain = m.single_vs_multi.gain_test;
      $("verdict").innerHTML =
        "The random forest wins overall &mdash; a documented result at this " +
        "dataset size, not a surprise. But the network's own claim holds: " +
        "sharing one body across the twelve alarms and masking the blanks is " +
        "worth <strong>" + (gain >= 0 ? "+" : "") + gain.toFixed(3) +
        "</strong> over the same network trained one alarm at a time.";
    }
  }

  /* --------------------------------------------------------------- update */

  function fail(message) {
    alertBox.textContent = message;
    alertBox.hidden = false;
    clearAlarms();
    caption.textContent = "";
  }

  function update() {
    if (!RDKit || !MODEL) return;
    var smiles = box.value.trim();
    if (!smiles) return fail("Enter a SMILES string to see a prediction.");

    var mol = null;
    try { mol = RDKit.get_mol(smiles); } catch (e) { mol = null; }
    if (!mol || !mol.is_valid()) {
      if (mol) mol.delete();
      return fail("RDKit could not read that as a molecule. Check the SMILES.");
    }

    try {
      alertBox.hidden = true;
      drawing.innerHTML = mol.get_svg(330, 200);

      var fp = mol.get_morgan_fp(FP_ARGS);
      var bitsOn = 0;
      for (var i = 0; i < fp.length; i++) if (fp[i] === "1") bitsOn++;
      caption.textContent = bitsOn + " of " + META.fp_bits +
                            " structural slots switched on";

      renderAlarms(P.score(fp, MODEL));
    } finally {
      mol.delete();
    }
  }

  /* ----------------------------------------------------------------- init */

  buildAlarms();
  renderResults();

  box.addEventListener("input", update);
  $("examples").addEventListener("click", function (e) {
    var btn = e.target.closest("button[data-smiles]");
    if (!btn) return;
    box.value = btn.dataset.smiles;
    update();
  });

  Promise.all([
    fetch("model_weights.bin").then(function (r) {
      if (!r.ok) throw new Error("weights " + r.status);
      return r.arrayBuffer();
    }),
    initRDKitModule({ locateFile: function (f) { return "vendor/" + f; } })
  ]).then(function (both) {
    MODEL = P.loadModel(both[0], META);
    RDKit = both[1];
    update();
  }).catch(function (err) {
    drawing.innerHTML = "";
    fail("Could not load the model or the chemistry engine (" + err.message +
         "). Reload the page to try again.");
  });
})();
