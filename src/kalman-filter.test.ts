import { KalmanFilter } from "./kalman-filter";
import fs from "fs";

import testData from "../fixtures/test-data.json";
import testData2 from "../fixtures/test-data-2.json";

const WRITE_FIXTURE_OUTPUT = process.env.WRITE_FIXTURE_OUTPUT === "1";

describe("KalmanFilter", function () {
  let kf: KalmanFilter;

  beforeEach(function () {
    kf = new KalmanFilter(0.2, 0.0015);
  });

  it("should validate constructor parameters including square overflow", function () {
    expect(() => new KalmanFilter(-0.1, 0.001)).toThrow(TypeError);
    expect(() => new KalmanFilter(0.2, -0.001)).toThrow(TypeError);
    expect(() => new KalmanFilter(NaN, 0.001)).toThrow(TypeError);
    expect(() => new KalmanFilter(0.2, Infinity)).toThrow(TypeError);
    expect(() => new KalmanFilter(1e155, 0.001)).toThrow(TypeError);
    expect(() => new KalmanFilter(0.2, 1e155)).toThrow(TypeError);
  });

  it("should initialize the Kalman filter", function () {
    kf.init(0);
    expect(kf.kf).not.toBeUndefined();
    expect(kf.state).not.toBeNull();
    expect(kf.previousCorrected).not.toBeNull();
    expect(typeof kf.lastTS).toBe("number");
    expect(kf.mean()).toEqual([0, 0]);
    expect(kf.innovation).toBeNull();
    expect(kf.logL).toBeNull();
    expect(kf.nis).toBeNull();
  });

  it("should keep lastTS === -1 if setPreviousCorrected is called pre-init", function () {
    kf.setPreviousCorrected(
      [[20], [0]],
      [
        [0.04, 0],
        [0, 0.04],
      ]
    );
    expect(kf.lastTS).toBe(-1);
  });

  it("should reject non-finite inputs without mutating state", function () {
    expect(() => kf.init(NaN, 0)).toThrow(TypeError);
    expect(() => kf.init(10, Infinity)).toThrow(TypeError);
    expect(() => kf.predict(1000)).toThrow("No KF instance");

    kf.init(20, 1000);
    kf.predict(61000);
    kf.correct(20.5, 61000);
    const snapMean = kf.mean();
    const snapTS = kf.correctTS;

    expect(() => kf.predict(NaN)).toThrow(TypeError);
    expect(() => kf.correct(Infinity, 121000)).toThrow(TypeError);
    expect(() => kf.correct(21, NaN)).toThrow(TypeError);
    expect(kf.mean()).toEqual(snapMean);
    expect(kf.correctTS).toBe(snapTS);
  });

  it("should handle initTs = 0 and dt <= 0 monotonically", function () {
    kf.init(20, 0);
    expect(kf.lastTS).toBe(0);

    kf.predict(0);
    kf.predict(-5000);
    expect(kf.stateTS).toBe(0);

    kf.correct(20.1, 0);
    expect(kf.correctTS).toBe(0);
    expect(kf.stateTS).toBe(0);

    kf.predict(60000);
    kf.correct(20.2, 60000);
    expect(kf.correctTS).toBe(60000);

    // Out-of-order earlier timestamp clamps steptime to 0 and keeps monotonic timestamps
    kf.predict(30000);
    kf.correct(20.15, 30000);
    expect(kf.correctTS).toBe(60000);
    expect(kf.stateTS).toBe(60000);

    const [temp, rate] = kf.mean();
    expect(Number.isFinite(temp)).toBe(true);
    expect(Number.isFinite(rate)).toBe(true);
    expect(Number.isFinite(kf.logL)).toBe(true);
    expect(Number.isFinite(kf.nis)).toBe(true);

    const P = kf.previousCorrected!.covariance;
    expect(P[0][0]).toBeGreaterThan(0);
    expect(P[1][1]).toBeGreaterThan(0);
    expect(P[0][0] * P[1][1] - P[0][1] * P[1][0]).toBeGreaterThanOrEqual(0);
    expect(Math.abs(P[0][1] - P[1][0])).toBeLessThan(1e-12);
  });

  it("should avoid Cauchy-Schwarz throw in predict() for R=0, Q=0, dt=83s", function () {
    const zeroKf = new KalmanFilter(0, 0);
    zeroKf.init(20, 0);
    expect(() => {
      zeroKf.predict(83000);
      zeroKf.correct(20.1, 83000);
    }).not.toThrow();
    expect(Number.isFinite(zeroKf.mean()[0])).toBe(true);
  });

  it("should resist (I - KH)P cancellation for huge dt / small R", function () {
    const kfDefault = new KalmanFilter(0.2, 0.001);
    kfDefault.init(20, 0);
    const dt2000d = 2000 * 86400 * 1000;
    kfDefault.predict(dt2000d);
    kfDefault.correct(20.5, dt2000d);
    expect(kfDefault.previousCorrected!.covariance[0][0]).toBeCloseTo(0.04, 6);

    const kfPrec = new KalmanFilter(0.001, 0.1);
    kfPrec.init(20, 0);
    const dt5e6m = 5e6 * 60 * 1000;
    kfPrec.predict(dt5e6m);
    kfPrec.correct(20.5, dt5e6m);
    expect(kfPrec.previousCorrected!.covariance[0][0]).toBeCloseTo(1e-6, 10);
  });

  it("should reject S / state overflow without corrupting state and preserve +Infinity NIS", function () {
    const kf1 = new KalmanFilter(0.2, 0.001);
    kf1.init(20, 0);
    kf1.predict(60000);
    kf1.correct(20.1, 60000);
    const snapMean = kf1.mean();
    const snapCov = kf1.previousCorrected!.covariance.map((r: number[]) => [
      ...r,
    ]);
    const snapTS = kf1.correctTS;

    // Huge timestamp overflows process noise / S
    expect(() => kf1.predict(1e108)).toThrow(RangeError);
    expect(kf1.mean()).toEqual(snapMean);
    expect(kf1.previousCorrected!.covariance).toEqual(snapCov);
    expect(kf1.correctTS).toBe(snapTS);

    // Extreme finite value overflows mean[1][0] when K[1] > 1
    const kf2 = new KalmanFilter(0.01, 0.001);
    kf2.init(20, 0);
    kf2.predict(1000);
    const snap2Mean = kf2.mean();
    const snap2TS = kf2.correctTS;
    expect(() => kf2.correct(1e308, 1000)).toThrow(RangeError);
    expect(kf2.mean()).toEqual(snap2Mean);
    expect(kf2.correctTS).toBe(snap2TS);

    // NIS overflow stays +Infinity (never coerced to 0)
    const kf3 = new KalmanFilter(0.2, 0.001);
    kf3.init(20, 0);
    kf3.predict(60000);
    kf3.correct(1e160, 60000);
    expect(kf3.nis).toBe(Number.POSITIVE_INFINITY);
    expect(kf3.logL).toBe(Number.NEGATIVE_INFINITY);
  });

  it("should handle singular innovation covariance when R === 0 without double-incrementing count()", function () {
    const exactKf = new KalmanFilter(0, 0.001);
    exactKf.init(20, 0);
    exactKf.predict(0); // S = [[0]]
    exactKf.correct(20, 0);
    expect(exactKf.nis).toBe(0);
    expect(Number.isFinite(exactKf.logL)).toBe(true);
    expect(exactKf.mean()[0]).toBe(20);

    const normalKf = new KalmanFilter(0.2, 0.001);
    normalKf.init(20, 0);
    normalKf.predict(0);
    normalKf.correct(20, 0);
    expect(exactKf.count()).toBe(normalKf.count());

    exactKf.predict(0);
    exactKf.correct(21, 0);
    expect(exactKf.nis).toBe(Number.POSITIVE_INFINITY);
    expect(exactKf.logL).toBe(Number.NEGATIVE_INFINITY);
    expect(Number.isFinite(exactKf.mean()[0])).toBe(true);
  });

  it("should replace previousCorrected via setPreviousCorrected()", function () {
    kf.init(10, 0);
    kf.setPreviousCorrected(
      [[25], [0.5]],
      [
        [0.04, 0],
        [0, 0.01],
      ]
    );
    kf.predict(60000); // +1 min at +0.5 °C/min -> 25.5 °C
    const [temp, rate] = kf.mean();
    expect(temp).toBeCloseTo(25.5, 10);
    expect(rate).toBeCloseTo(0.5, 10);
  });

  it("should predict, correct, and expose mean and count", function () {
    kf.init(0, 1000);
    kf.predict(61000);
    expect(kf.state).not.toBeNull();
    kf.correct(1, 61000);
    expect(kf.state).not.toBeNull();
    const mean = kf.mean();
    expect(Array.isArray(mean)).toBe(true);
    expect(mean).toHaveLength(2);
    expect(mean[0]).toBeGreaterThan(0);
    expect(typeof kf.count()).toBe("number");
    expect(kf.count()).toBe(0);
  });

  it("should process testData with finite states and bounded 1-step-ahead MAE", function () {
    const startData = testData[0];
    const initTs = new Date(startData.created_at).getTime();
    kf.init(startData.field5, initTs);
    const out = [
      { ts: initTs, in: startData.field5, out: kf.mean()[0], state: kf.state },
    ];
    let oneStepAbsErr = 0;
    testData.slice(1).forEach((data) => {
      const ts = new Date(data.created_at).getTime();
      kf.predict(ts);
      oneStepAbsErr += Math.abs((kf.mean()[0] as number) - data.field5);
      kf.correct(data.field5, ts);
      const mean = kf.mean();
      expect(Number.isFinite(mean[0])).toBe(true);
      expect(Number.isFinite(mean[1])).toBe(true);
      out.push({ ts, in: data.field5, out: mean[0], state: kf.state });
    });
    expect(oneStepAbsErr / (testData.length - 1)).toBeLessThan(0.3);

    if (WRITE_FIXTURE_OUTPUT) {
      fs.writeFileSync(
        "./fixtures/kalman-filter-out.json",
        JSON.stringify(out, null, 2)
      );
    }
  });

  it("should process testData with intermediate predict-only ticks", function () {
    const startData = testData[0];
    const initTs = new Date(startData.created_at).getTime();
    kf.init(startData.field5, initTs);
    const out = [
      {
        ts: initTs,
        in: startData.field5 as number | undefined,
        out: kf.mean()[0],
        state: kf.state,
      },
    ];
    testData.slice(1).forEach((data) => {
      const ts = new Date(data.created_at).getTime();
      kf.predict(ts);
      kf.correct(data.field5, ts);
      const prevCorrected = kf.previousCorrected;
      out.push({ ts, in: data.field5, out: kf.mean()[0], state: kf.state });

      kf.predict(ts + 5 * 60e3);
      expect(Number.isFinite(kf.mean()[0])).toBe(true);
      out.push({
        ts: ts + 5 * 60e3,
        in: undefined,
        out: kf.mean()[0],
        state: kf.state,
      });

      kf.predict(ts + 10 * 60e3);
      expect(Number.isFinite(kf.mean()[0])).toBe(true);
      expect(kf.previousCorrected).toBe(prevCorrected);
      out.push({
        ts: ts + 10 * 60e3,
        in: undefined,
        out: kf.mean()[0],
        state: kf.state,
      });
    });

    if (WRITE_FIXTURE_OUTPUT) {
      fs.writeFileSync(
        "./fixtures/kalman-filter-inter-out.json",
        JSON.stringify(out, null, 2)
      );
    }
  });

  it("should process testData2 with symmetric PSD covariances and bounded 1-step-ahead MAE", function () {
    const startData = testData2[0];
    const initTs = new Date(startData.created_at).getTime();
    kf.init(startData.field5, initTs);
    const out = [
      {
        ts: initTs,
        in: startData.field5,
        out: kf.mean()[0],
        state: kf.state,
        nis: kf.nis,
        logL: kf.logL,
      },
    ];
    let oneStepAbsErr = 0;
    testData2.slice(1).forEach((data) => {
      const ts = new Date(data.created_at).getTime();
      kf.predict(ts);
      oneStepAbsErr += Math.abs((kf.mean()[0] as number) - data.field5);
      kf.correct(data.field5, ts);
      const mean = kf.mean();
      expect(Number.isFinite(mean[0])).toBe(true);
      expect(Number.isFinite(kf.logL)).toBe(true);
      expect(Number.isFinite(kf.nis)).toBe(true);
      const P = kf.previousCorrected!.covariance;
      expect(P[0][0]).toBeGreaterThan(0);
      expect(P[0][0] * P[1][1] - P[0][1] * P[1][0]).toBeGreaterThanOrEqual(0);
      expect(Math.abs(P[0][1] - P[1][0])).toBeLessThan(1e-12);
      out.push({
        ts,
        in: data.field5,
        out: mean[0],
        state: kf.state,
        nis: kf.nis,
        logL: kf.logL,
      });
    });
    expect(oneStepAbsErr / (testData2.length - 1)).toBeLessThan(0.35);

    if (WRITE_FIXTURE_OUTPUT) {
      fs.writeFileSync(
        "./fixtures/kalman-filter-data2-out.json",
        JSON.stringify(out, null, 2)
      );
    }
  });
});
