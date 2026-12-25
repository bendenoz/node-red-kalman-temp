import {
  IMMFilter,
  DEFAULT_TAU_SLOW,
  DEFAULT_TAU_FAST,
  transitionMatrix,
  TransitionMatrix,
} from "./imm-filter";
import { KalmanFilter } from "./kalman-filter";
import testData from "../fixtures/test-data.json";
import testData2 from "../fixtures/test-data-2.json";

type Datum = { created_at: string | number; field5: number };

function oneStepBench(
  data: Datum[],
  R: number,
  Q: number,
  fastQFactor: number
) {
  const initTs = new Date(data[0].created_at).getTime();
  const initVal = data[0].field5;

  const slow = new KalmanFilter(R, Q);
  const fast = new KalmanFilter(R, Q * fastQFactor);
  const mmaeSlow = new KalmanFilter(R, Q);
  const mmaeFast = new KalmanFilter(R, Q * fastQFactor);
  const imm = new IMMFilter({ R, Q, fastQFactor });

  slow.init(initVal, initTs);
  fast.init(initVal, initTs);
  mmaeSlow.init(initVal, initTs);
  mmaeFast.init(initVal, initTs);
  imm.init(initVal, initTs);

  const PiFixed: TransitionMatrix = [
    [0.995, 0.005],
    [0.05, 0.95],
  ];
  let mmaeMu: [number, number] = [0, 1];

  let slowErr = 0;
  let fastErr = 0;
  let mmaeErr = 0;
  let immErr = 0;

  for (let i = 1; i < data.length; i++) {
    const ts = new Date(data[i].created_at).getTime();
    const y = data[i].field5;

    slow.predict(ts);
    slowErr += Math.abs((slow.mean()[0] as number) - y);
    slow.correct(y, ts);

    fast.predict(ts);
    fastErr += Math.abs((fast.mean()[0] as number) - y);
    fast.correct(y, ts);

    const muPriorMmae: [number, number] = [
      PiFixed[0][0] * mmaeMu[0] + PiFixed[1][0] * mmaeMu[1],
      PiFixed[0][1] * mmaeMu[0] + PiFixed[1][1] * mmaeMu[1],
    ];
    mmaeSlow.predict(ts);
    mmaeFast.predict(ts);
    const mmaePred =
      muPriorMmae[0] * (mmaeSlow.mean()[0] as number) +
      muPriorMmae[1] * (mmaeFast.mean()[0] as number);
    mmaeErr += Math.abs(mmaePred - y);
    mmaeSlow.correct(y, ts);
    mmaeFast.correct(y, ts);
    const ll = [
      mmaeSlow.logL ?? Number.NEGATIVE_INFINITY,
      mmaeFast.logL ?? Number.NEGATIVE_INFINITY,
    ];
    const maxLL = Math.max(ll[0], ll[1]);
    const w0 = muPriorMmae[0] * Math.exp(ll[0] - maxLL);
    const w1 = muPriorMmae[1] * Math.exp(ll[1] - maxLL);
    mmaeMu = [w0 / (w0 + w1), w1 / (w0 + w1)];

    // True IMM 1-step-ahead prediction via imm.predict(ts)
    imm.predict(ts);
    immErr += Math.abs((imm.mean()[0] as number) - y);
    imm.step(y, ts);
  }

  const n = data.length - 1;
  return {
    slowMAE: slowErr / n,
    fastMAE: fastErr / n,
    mmaeMAE: mmaeErr / n,
    immMAE: immErr / n,
  };
}

describe("IMMFilter", () => {
  it("returns [null, null] before init and throws on predict/step without mutating Pi", () => {
    const imm = new IMMFilter({ R: 0.2, Q: 0.001 });
    const initialPi = imm.Pi.map((r: number[]) => [...r]);
    expect(imm.mean()).toEqual([null, null]);
    expect(imm.correctedMean()).toEqual([null, null]);
    expect(() => imm.predict(1000)).toThrow("No KF instance");
    expect(() => imm.step(20, 1000)).toThrow("No KF instance");
    expect(imm.Pi).toEqual(initialPi);
  });

  it("validates constructor parameters including fastQFactor >= 1 and Pi bounds", () => {
    expect(() => new IMMFilter({ R: 0.2, Q: 0.001, tauSlow: 0 })).toThrow(
      TypeError
    );
    expect(() => new IMMFilter({ R: 0.2, Q: 0.001, tauFast: -1 })).toThrow(
      TypeError
    );
    expect(() => new IMMFilter({ R: 0.2, Q: 0.001, fastQFactor: 0 })).toThrow(
      TypeError
    );
    expect(() => new IMMFilter({ R: 0.2, Q: 0.001, fastQFactor: 0.5 })).toThrow(
      TypeError
    );
    expect(() => new IMMFilter({ R: 0.2, Q: 0.001, fastQFactor: NaN })).toThrow(
      TypeError
    );
    expect(
      () => new IMMFilter({ R: 0.2, Q: 10, fastQFactor: 1e308 })
    ).toThrow(TypeError);
    expect(
      () =>
        new IMMFilter({
          R: 0.2,
          Q: 0.001,
          Pi: [
            [1.2, -0.2],
            [0.1, 0.9],
          ],
        })
    ).toThrow(TypeError);
    expect(
      () =>
        new IMMFilter({
          R: 0.2,
          Q: 0.001,
          Pi: [
            [0.8, 0.5],
            [0.1, 0.9],
          ],
        })
    ).toThrow(TypeError);
  });

  it("initializes with fast mode active (mu = [0, 1])", () => {
    const imm = new IMMFilter({ R: 0.2, Q: 0.001 });
    imm.init(21.5, 1000);
    expect(imm.mu).toEqual([0, 1]);
    expect(imm.mean()).toEqual([21.5, 0]);
    expect(imm.correctedMean()).toEqual([21.5, 0]);
    expect(imm.correctTS).toBe(1000);
    expect(imm.stateTS).toBe(1000);
  });

  it("performs exact 2-mode IMM mixing for BOTH slow and fast modes including spread-of-the-means", () => {
    const Pi: TransitionMatrix = [
      [0.9, 0.1],
      [0.2, 0.8],
    ];
    const imm = new IMMFilter({ R: 0.2, Q: 0.001, Pi });
    imm.init(20, 0);

    imm.mu = [0.6, 0.4];
    const m0 = [[20], [0.05]];
    const m1 = [[18], [0.2]];
    const P0 = [
      [0.04, 0.001],
      [0.001, 0.002],
    ];
    const P1 = [
      [0.09, -0.002],
      [-0.002, 0.01],
    ];
    imm.kfSlow.setPreviousCorrected(m0, P0);
    imm.kfFast.setPreviousCorrected(m1, P1);

    const muPrior = [0.9 * 0.6 + 0.2 * 0.4, 0.1 * 0.6 + 0.8 * 0.4];
    const weights = [
      [(0.9 * 0.6) / muPrior[0], (0.2 * 0.4) / muPrior[0]],
      [(0.1 * 0.6) / muPrior[1], (0.8 * 0.4) / muPrior[1]],
    ];

    const expected = weights.map((w) => {
      const mx0 = w[0] * m0[0][0] + w[1] * m1[0][0];
      const mx1 = w[0] * m0[1][0] + w[1] * m1[1][0];
      const d0 = [m0[0][0] - mx0, m0[1][0] - mx1];
      const d1 = [m1[0][0] - mx0, m1[1][0] - mx1];
      const p00 =
        w[0] * (P0[0][0] + d0[0] * d0[0]) + w[1] * (P1[0][0] + d1[0] * d1[0]);
      const p01 =
        w[0] * (P0[0][1] + d0[0] * d0[1]) + w[1] * (P1[0][1] + d1[0] * d1[1]);
      const p11 =
        w[0] * (P0[1][1] + d0[1] * d0[1]) + w[1] * (P1[1][1] + d1[1] * d1[1]);
      return { mean: [mx0, mx1], p00, p01, p11 };
    });

    const capturedMeans: number[][][] = [];
    const capturedCovs: number[][][] = [];
    [imm.kfSlow, imm.kfFast].forEach((kf, j) => {
      const origPredict = kf.predict.bind(kf);
      jest.spyOn(kf, "predict").mockImplementation((ts) => {
        capturedMeans[j] = kf.previousCorrected!.mean.map((r: number[]) => [
          ...r,
        ]);
        capturedCovs[j] = kf.previousCorrected!.covariance.map(
          (r: number[]) => [...r]
        );
        return origPredict(ts);
      });
    });

    imm.step(17.9, 60000);

    for (let j = 0; j < 2; j++) {
      const w = weights[j];
      const exp = expected[j];
      expect(capturedMeans[j][0][0]).toBeCloseTo(exp.mean[0], 10);
      expect(capturedMeans[j][1][0]).toBeCloseTo(exp.mean[1], 10);
      expect(capturedCovs[j][0][0]).toBeCloseTo(exp.p00, 10);
      expect(capturedCovs[j][0][1]).toBeCloseTo(exp.p01, 10);
      expect(capturedCovs[j][1][0]).toBeCloseTo(exp.p01, 10);
      expect(capturedCovs[j][1][1]).toBeCloseTo(exp.p11, 10);
      expect(capturedCovs[j][0][0]).toBeGreaterThan(
        w[0] * P0[0][0] + w[1] * P1[0][0]
      );
    }
  });

  it("predict-only ticks extrapolate without mutating correctedMean(), previousCorrected, mu, correctTS, or future step()", () => {
    const immA = new IMMFilter({ R: 0.2, Q: 0.001 });
    const immB = new IMMFilter({ R: 0.2, Q: 0.001 });
    immA.init(20, 0);
    immB.init(20, 0);

    for (let i = 1; i <= 5; i++) {
      const ts = i * 60000;
      const val = 20 - 0.1 * i;
      immA.step(val, ts);
      immB.step(val, ts);
    }

    const prevSlowMean = immA.kfSlow.previousCorrected!.mean.map(
      (r: number[]) => [...r]
    );
    const prevSlowCov = immA.kfSlow.previousCorrected!.covariance.map(
      (r: number[]) => [...r]
    );
    const prevFastMean = immA.kfFast.previousCorrected!.mean.map(
      (r: number[]) => [...r]
    );
    const prevFastCov = immA.kfFast.previousCorrected!.covariance.map(
      (r: number[]) => [...r]
    );
    const prevMu = [...immA.mu];
    const prevCorrectTS = immA.correctTS;
    const prevCorrectedMean = immA.correctedMean();
    const [valBefore] = immA.mean();

    immA.predict(330000);
    immA.predict(360000);

    const [valAfter, rateAfter] = immA.mean();
    expect(rateAfter as number).toBeLessThan(0);
    expect(valAfter as number).toBeLessThan(valBefore as number);
    expect(immA.correctedMean()).toEqual(prevCorrectedMean);
    expect(immA.kfSlow.previousCorrected!.mean).toEqual(prevSlowMean);
    expect(immA.kfSlow.previousCorrected!.covariance).toEqual(prevSlowCov);
    expect(immA.kfFast.previousCorrected!.mean).toEqual(prevFastMean);
    expect(immA.kfFast.previousCorrected!.covariance).toEqual(prevFastCov);
    expect(immA.mu).toEqual(prevMu);
    expect(immA.correctTS).toBe(prevCorrectTS);
    expect(immA.stateTS).toBe(360000);

    immA.step(19.4, 360000);
    immB.step(19.4, 360000);
    expect(immA.mean()[0]).toBeCloseTo(immB.mean()[0] as number, 12);
    expect(immA.mean()[1]).toBeCloseTo(immB.mean()[1] as number, 12);
    expect(immA.mu[0]).toBeCloseTo(immB.mu[0], 12);
  });

  it("keeps mu locked (does not teleport to [0.5, 0.5]) on dt === 0 after mode collapse", () => {
    const imm = new IMMFilter({ R: 0.2, Q: 0.001, fastQFactor: 10 });
    imm.init(20, 0);
    for (let m = 1; m <= 20; m++) {
      imm.step(20, m * 60000);
    }
    // DS18B20 power-on-reset glitch collapses mu to [0, 1]
    const spikeTs = 21 * 60000;
    imm.step(85, spikeTs);
    expect(imm.mu).toEqual([0, 1]);

    // Same-timestamp packet (dt === 0, Pi = I): joint log-space Bayes keeps mu = [0, 1]
    imm.step(20, spikeTs);
    expect(imm.mu).toEqual([0, 1]);
  });

  it("rolls back both KFs and IMM state transactionally if a mode throws during step()", () => {
    const imm = new IMMFilter({ R: 0.2, Q: 0.001, fastQFactor: 10 });
    imm.init(20, 0);
    imm.step(20.1, 60000);

    const snapSlowMean = imm.kfSlow.previousCorrected!.mean.map(
      (r: number[]) => [...r]
    );
    const snapFastMean = imm.kfFast.previousCorrected!.mean.map(
      (r: number[]) => [...r]
    );
    const snapSlowTS = imm.kfSlow.correctTS;
    const snapFastTS = imm.kfFast.correctTS;
    const snapMu = [...imm.mu];
    const snapImmTS = imm.correctTS;

    jest.spyOn(imm.kfFast, "correct").mockImplementationOnce(() => {
      throw new RangeError("simulated fast mode failure");
    });

    expect(() => imm.step(20.2, 120000)).toThrow("simulated fast mode failure");
    expect(imm.kfSlow.previousCorrected!.mean).toEqual(snapSlowMean);
    expect(imm.kfFast.previousCorrected!.mean).toEqual(snapFastMean);
    expect(imm.kfSlow.correctTS).toBe(snapSlowTS);
    expect(imm.kfFast.correctTS).toBe(snapFastTS);
    expect(imm.mu).toEqual(snapMu);
    expect(imm.correctTS).toBe(snapImmTS);
  });

  it("handles dt <= 0, initTs = 0, R === 0, non-finite inputs, and zero muPrior", () => {
    const imm = new IMMFilter({ R: 0.2, Q: 0.001 });
    imm.init(20, 0);
    imm.predict(0);
    imm.predict(-1000);
    expect(imm.stateTS).toBe(0);

    imm.step(20.1, 0);
    expect(imm.correctTS).toBe(0);
    imm.step(20.2, 60000);
    imm.step(20.15, 30000);
    expect(imm.correctTS).toBe(60000);
    expect(imm.stateTS).toBe(60000);
    expect(imm.mu[0] + imm.mu[1]).toBeCloseTo(1, 10);

    const snapshotMean = imm.mean();
    const snapshotMu = [...imm.mu];
    expect(() => imm.predict(NaN)).toThrow(TypeError);
    expect(() => imm.step(Infinity, 120000)).toThrow(TypeError);
    expect(() => imm.step(20, NaN)).toThrow(TypeError);
    expect(imm.mean()).toEqual(snapshotMean);
    expect(imm.mu).toEqual(snapshotMu);

    // R === 0 singular covariance
    const exactImm = new IMMFilter({ R: 0, Q: 0.001 });
    exactImm.init(15, 0);
    exactImm.step(15, 0);
    exactImm.step(15.2, 60000);
    expect(Number.isFinite(exactImm.mean()[0])).toBe(true);
    expect(exactImm.mu[0] + exactImm.mu[1]).toBeCloseTo(1, 10);

    // Zero muPrior fallback
    const zeroPi: TransitionMatrix = [
      [0, 0],
      [0, 0],
    ];
    const zeroImm = new IMMFilter({ R: 0.2, Q: 0.001, Pi: zeroPi });
    zeroImm.init(10, 0);
    zeroImm.step(10, 60000);
    expect(zeroImm.mu).toEqual([0.5, 0.5]);
  });

  it("scales Pi via exact 2-state CTMC exp(Q * dt) including subnormal tau, Infinity dt, and tiny dt", () => {
    expect(transitionMatrix(0)).toEqual([
      [1, 0],
      [0, 1],
    ]);

    const pi60 = transitionMatrix(60, DEFAULT_TAU_SLOW, DEFAULT_TAU_FAST);
    expect(pi60[0][0]).toBeCloseTo(0.9958, 3);
    expect(pi60[1][1]).toBeCloseTo(0.967, 3);

    const statSlow = DEFAULT_TAU_SLOW / (DEFAULT_TAU_SLOW + DEFAULT_TAU_FAST);
    const statFast = DEFAULT_TAU_FAST / (DEFAULT_TAU_SLOW + DEFAULT_TAU_FAST);
    const piHuge = transitionMatrix(1e6, DEFAULT_TAU_SLOW, DEFAULT_TAU_FAST);
    expect(piHuge[0][0]).toBeCloseTo(statSlow, 4);
    expect(piHuge[1][0]).toBeCloseTo(statSlow, 4);
    expect(piHuge[1][1]).toBeCloseTo(statFast, 4);

    // dt = Infinity -> stationary distribution (not identity)
    const piInf = transitionMatrix(Infinity, DEFAULT_TAU_SLOW, DEFAULT_TAU_FAST);
    expect(piInf[0][0]).toBeCloseTo(statSlow, 12);
    expect(piInf[1][0]).toBeCloseTo(statSlow, 12);
    expect(piInf[1][1]).toBeCloseTo(statFast, 12);

    // Tiny dt preserves positive off-diagonal probability via expm1
    const piTiny = transitionMatrix(1e-13, DEFAULT_TAU_SLOW, DEFAULT_TAU_FAST);
    expect(piTiny[0][1]).toBeGreaterThan(0);
    expect(piTiny[0][0] + piTiny[0][1]).toBeCloseTo(1, 12);

    // Subnormal tau does not produce NaN
    const piSub = transitionMatrix(60, 1e-310, 1800);
    expect(Number.isFinite(piSub[0][0])).toBe(true);
    expect(Number.isFinite(piSub[0][1])).toBe(true);
    expect(Number.isFinite(piSub[1][0])).toBe(true);
    expect(Number.isFinite(piSub[1][1])).toBe(true);

    expect(() => transitionMatrix(60, 0, DEFAULT_TAU_FAST)).toThrow(TypeError);
    expect(() => transitionMatrix(60, DEFAULT_TAU_SLOW, -5)).toThrow(TypeError);
  });

  it("matches single KalmanFilter(R, Q) when fastQFactor === 1", () => {
    const imm = new IMMFilter({ R: 0.2, Q: 0.001, fastQFactor: 1 });
    const kf = new KalmanFilter(0.2, 0.001);
    const t0 = new Date(testData2[0].created_at).getTime();
    imm.init(testData2[0].field5, t0);
    kf.init(testData2[0].field5, t0);

    for (let i = 1; i < 20; i++) {
      const ts = new Date(testData2[i].created_at).getTime();
      const y = testData2[i].field5;
      imm.step(y, ts);
      kf.predict(ts);
      kf.correct(y, ts);
      expect(imm.mean()[0]).toBeCloseTo(kf.mean()[0] as number, 10);
      expect(imm.mean()[1]).toBeCloseTo(kf.mean()[1] as number, 10);
    }
  });

  it("settles into slow mode, adapts quickly during a synthetic 60s indoor transient, and returns to slow mode", () => {
    let seed = 42;
    const randn = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const u1 = (seed + 1) / 4294967297;
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const u2 = (seed + 1) / 4294967297;
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };

    const imm = new IMMFilter({ R: 0.2, Q: 0.001, fastQFactor: 10 });
    imm.init(20 + 0.2 * randn(), 0);
    let maxFastMu = 0;
    let slowMuBeforeTransient = 0;

    for (let m = 1; m <= 180; m++) {
      let truth = 20;
      if (m > 60 && m <= 75) truth = 20 - 0.15 * (m - 60);
      else if (m > 75 && m <= 120) truth = 17.75 + 0.05 * (m - 75);
      imm.step(truth + 0.2 * randn(), m * 60000);

      if (m === 60) {
        slowMuBeforeTransient = imm.mu[0];
      }
      if (m >= 60 && m <= 85) {
        maxFastMu = Math.max(maxFastMu, imm.mu[1]);
      }
      expect(imm.mu[0] + imm.mu[1]).toBeCloseTo(1, 10);
      for (const kf of [imm.kfSlow, imm.kfFast]) {
        const P = kf.previousCorrected!.covariance;
        expect(P[0][0]).toBeGreaterThan(0);
        expect(P[0][0] * P[1][1] - P[0][1] * P[1][0]).toBeGreaterThanOrEqual(0);
        expect(Math.abs(P[0][1] - P[1][0])).toBeLessThan(1e-12);
      }
    }

    expect(slowMuBeforeTransient).toBeGreaterThan(0.5);
    expect(maxFastMu).toBeGreaterThan(0.8);
    expect(imm.mu[0]).toBeGreaterThan(0.7);
  });

  it("outperforms slow, fast, and fixed-Pi MMAE on 1-step-ahead MAE for default params", () => {
    const res2 = oneStepBench(testData2, 0.2, 0.001, 10);
    expect(res2.immMAE).toBeLessThan(res2.slowMAE);
    expect(res2.immMAE).toBeLessThan(res2.fastMAE);
    expect(res2.immMAE).toBeLessThan(res2.mmaeMAE);

    const res1 = oneStepBench(testData, 0.2, 0.001, 10);
    expect(res1.immMAE).toBeLessThan(res1.slowMAE);
    expect(res1.immMAE).toBeLessThan(res1.fastMAE);
    expect(res1.immMAE).toBeLessThan(res1.mmaeMAE);
  });
});
