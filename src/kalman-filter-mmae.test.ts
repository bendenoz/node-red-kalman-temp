import { KalmanFilter } from "./kalman-filter";
import { IMMFilter, transitionMatrix } from "./imm-filter";
import fs from "fs";
import testData2 from "../fixtures/test-data-2.json";

const WRITE_FIXTURE_OUTPUT = process.env.WRITE_FIXTURE_OUTPUT === "1";

function mae(preds: number[], actuals: number[]) {
  return (
    preds.reduce((sum, pred, i) => sum + Math.abs(pred - actuals[i]), 0) /
    actuals.length
  );
}

describe("KalmanFilter / MMAE / IMM MAE comparison", () => {
  it("compares 1-step-ahead MAE of slow, fast, fixed-Pi MMAE, and IMM on testData2", () => {
    const R = 0.8;
    const Q = 0.0015;
    const fastQFactor = 10;

    const kfSlow = new KalmanFilter(R, Q);
    const kfFast = new KalmanFilter(R, Q * fastQFactor);
    const imm = new IMMFilter({ R, Q, fastQFactor });

    const startData = testData2[0];
    const initTs = new Date(startData.created_at).getTime();
    kfSlow.init(startData.field5, initTs);
    kfFast.init(startData.field5, initTs);
    imm.init(startData.field5, initTs);

    const actuals: number[] = [];
    const slowPreds: number[] = [];
    const fastPreds: number[] = [];
    const mmaePreds: number[] = [];
    const immPreds: number[] = [];
    const weights: number[][] = [];
    let mu = [0, 1];
    const p11 = 0.995;
    const p22 = 0.95;
    const Pi = [
      [p11, 1 - p11],
      [1 - p22, p22],
    ];

    testData2.slice(1).forEach((data) => {
      const ts = new Date(data.created_at).getTime();
      actuals.push(data.field5);

      kfSlow.predict(ts);
      kfFast.predict(ts);
      const slowOneStep = kfSlow.mean()[0] ?? 0;
      const fastOneStep = kfFast.mean()[0] ?? 0;
      slowPreds.push(slowOneStep);
      fastPreds.push(fastOneStep);

      const muPrior = [
        Pi[0][0] * mu[0] + Pi[1][0] * mu[1],
        Pi[0][1] * mu[0] + Pi[1][1] * mu[1],
      ];
      mmaePreds.push(muPrior[0] * slowOneStep + muPrior[1] * fastOneStep);

      kfSlow.correct(data.field5, ts);
      kfFast.correct(data.field5, ts);

      const logL = [
        kfSlow.logL ?? Number.NEGATIVE_INFINITY,
        kfFast.logL ?? Number.NEGATIVE_INFINITY,
      ];
      const maxLogL = Math.max(...logL);
      let w = muPrior.map((m, i) => m * Math.exp(logL[i] - maxLogL));
      let muSum = w.reduce((a, b) => a + b, 0);
      if (!isFinite(muSum) || muSum === 0) {
        w = [0.5, 0.5];
        muSum = 1;
      }
      mu = w.map((wi) => wi / muSum);
      weights.push([...mu]);

      // Compute IMM 1-step-ahead prediction before calling step()
      const dt = Math.max(0, (ts - imm.correctTS) / 1000);
      const piImm = transitionMatrix(dt, imm.tauSlow, imm.tauFast);
      const muPriorImm = [
        piImm[0][0] * imm.mu[0] + piImm[1][0] * imm.mu[1],
        piImm[0][1] * imm.mu[0] + piImm[1][1] * imm.mu[1],
      ];
      const s0 = imm.kfSlow.previousCorrected!;
      const s1 = imm.kfFast.previousCorrected!;
      let immOneStep = 0;
      for (let j = 0; j < 2; j++) {
        const cj = muPriorImm[j];
        const mw = [
          (piImm[0][j] * imm.mu[0]) / cj,
          (piImm[1][j] * imm.mu[1]) / cj,
        ];
        const mx0 = mw[0] * s0.mean[0][0] + mw[1] * s1.mean[0][0];
        const mx1 = mw[0] * s0.mean[1][0] + mw[1] * s1.mean[1][0];
        immOneStep += muPriorImm[j] * (mx0 + mx1 * (dt / 60));
      }
      immPreds.push(immOneStep);

      imm.step(data.field5, ts);
    });

    const slowMAE = mae(slowPreds, actuals);
    const fastMAE = mae(fastPreds, actuals);
    const mmaeMAE = mae(mmaePreds, actuals);
    const immMAE = mae(immPreds, actuals);

    expect(Number.isFinite(fastMAE)).toBe(true);
    expect(immMAE).toBeLessThan(slowMAE);
    expect(immMAE).toBeLessThan(mmaeMAE);

    if (WRITE_FIXTURE_OUTPUT) {
      fs.writeFileSync(
        "./fixtures/kalman-filter-mae-comparison.json",
        JSON.stringify(
          {
            slowMAE,
            fastMAE,
            mmaeMAE,
            immMAE,
            slowPreds,
            fastPreds,
            mmaePreds,
            immPreds,
            actuals,
            weights,
          },
          null,
          2
        )
      );
      const tsvHeader = [
        "index",
        "actual",
        "slowPred",
        "fastPred",
        "mmaePred",
        "immPred",
        "weightSlow",
        "weightFast",
      ].join("\t");
      const tsvRows = actuals.map((actual, i) =>
        [
          i,
          (actual ?? 0).toFixed(6),
          (slowPreds[i] ?? 0).toFixed(6),
          (fastPreds[i] ?? 0).toFixed(6),
          (mmaePreds[i] ?? 0).toFixed(6),
          (immPreds[i] ?? 0).toFixed(6),
          (weights[i]?.[0] ?? 0).toFixed(6),
          (weights[i]?.[1] ?? 0).toFixed(6),
        ].join("\t")
      );
      fs.writeFileSync(
        "./fixtures/kalman-filter-mae-comparison.tsv",
        [tsvHeader, ...tsvRows].join("\n")
      );
    }
  });
});
