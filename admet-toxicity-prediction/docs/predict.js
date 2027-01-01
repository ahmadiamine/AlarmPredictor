/*
 * The network, running in the browser.
 *
 * model_weights.bin holds every weight as raw float32, in the order
 * src/export_web.py wrote them: for each layer, the weight matrix (out x in,
 * row-major) then the bias vector. model_meta.js describes the shapes.
 *
 * RDKit.js produces the 2048-bit fingerprint using the same C++ code as Python
 * RDKit, so the only thing ported by hand is the arithmetic below: three matrix
 * multiplications, two ReLUs, and a sigmoid.
 *
 * Dropout is NOT applied here. Dropout only exists while training; at
 * prediction time the full network is used, which is also what PyTorch does
 * once model.eval() is called.
 *
 * Kept separate from app.js so tests/test_browser_parity.py can run it under
 * Node and check every number against PyTorch.
 */
(function (root) {
  "use strict";

  /* raw bytes + meta -> a model object with a predict() method */
  function loadModel(buffer, meta) {
    var all = new Float32Array(buffer);
    var offset = 0;
    var layers = meta.layers.map(function (spec) {
      var nW = spec.out * spec.in;
      var W = all.subarray(offset, offset + nW);
      offset += nW;
      var b = all.subarray(offset, offset + spec.out);
      offset += spec.out;
      return { W: W, b: b, in: spec.in, out: spec.out,
               activation: spec.activation };
    });

    if (offset !== all.length) {
      throw new Error("weight file does not match the declared shapes: used " +
                      offset + " of " + all.length);
    }

    return { layers: layers, meta: meta, predict: function (x) {
      return forward(layers, x);
    } };
  }

  /* "0101..." -> Float32Array of 0s and 1s */
  function bitsToArray(bitstring) {
    var x = new Float32Array(bitstring.length);
    for (var i = 0; i < bitstring.length; i++) {
      if (bitstring.charCodeAt(i) === 49) x[i] = 1;   // '1'
    }
    return x;
  }

  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }

  /* one layer: y = activation(W x + b), with W stored row-major as (out x in) */
  function applyLayer(layer, x) {
    var y = new Float32Array(layer.out);
    for (var o = 0; o < layer.out; o++) {
      var sum = layer.b[o];
      var base = o * layer.in;
      for (var i = 0; i < layer.in; i++) {
        var xi = x[i];
        if (xi !== 0) sum += layer.W[base + i] * xi;   // the input is sparse
      }
      y[o] = layer.activation === "relu" ? (sum > 0 ? sum : 0)
           : layer.activation === "sigmoid" ? sigmoid(sum)
           : sum;
    }
    return y;
  }

  function forward(layers, x) {
    var h = x;
    for (var i = 0; i < layers.length; i++) h = applyLayer(layers[i], h);
    return h;
  }

  /*
   * raw scores -> calibrated probabilities.
   *
   * The last layer hands out raw scores, not probabilities. Training used a
   * heavy positive-class weight to cope with assays that fire for only 2.6% of
   * molecules, which skews those scores towards the middle. Platt scaling,
   * fitted on the validation pile in src/export_web.py, maps them back:
   *
   *     p = sigmoid(a * score + b)
   *
   * This is a monotonic transform, so it changes no ranking and therefore no
   * ROC-AUC anywhere in the project. It only makes the displayed number mean
   * what it appears to mean.
   */
  function calibrate(logits, calibration) {
    var out = new Float32Array(logits.length);
    for (var k = 0; k < logits.length; k++) {
      var c = calibration ? calibration[k] : null;
      var z = c ? c.a * logits[k] + c.b : logits[k];
      out[k] = sigmoid(z);
    }
    return out;
  }

  /* fingerprint bitstring -> one probability per assay, as a named list */
  function score(bitstring, model) {
    var logits = model.predict(bitsToArray(bitstring));
    var probs = calibrate(logits, model.meta.calibration);
    return model.meta.tasks.map(function (task, k) {
      var info = model.meta.task_labels[task];
      return { task: task, name: info.name, what: info.what,
               family: info.family,
               probability: probs[k], raw_score: logits[k] };
    });
  }

  var api = { loadModel: loadModel, bitsToArray: bitsToArray,
              forward: forward, calibrate: calibrate, score: score };

  if (typeof module === "object" && module.exports) module.exports = api;
  else root.toxPredict = api;
})(typeof self !== "undefined" ? self : this);
