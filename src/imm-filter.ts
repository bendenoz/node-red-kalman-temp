import { KalmanFilter } from "./kalman-filter";

export const DEFAULT_TAU_SLOW = 14400; // s (4 h; p11 ≈ 0.9958 at dt = 60 s, ≈ 0.952 at dt = 900 s)
export const DEFAULT_TAU_FAST = 1800; // s (30 min; p22 ≈ 0.967 at dt = 60 s, ≈ 0.619 at dt = 900 s)
export const DEFAULT_FAST_Q_FACTOR = 10;

const MIN_POSITIVE_COV = 1e-150;

export type TransitionMatrix = [[number, number], [number, number]];

/**
 * Compute exact 2-state continuous-time Markov chain (CTMC) transition matrix exp(Q * dt)
 * with transition rates lambda_12 = 1 / tauSlow and lambda_21 = 1 / tauFast.
 */
export function transitionMatrix(
  dt: number,
  tauSlow = DEFAULT_TAU_SLOW,
  tauFast = DEFAULT_TAU_FAST
): TransitionMatrix {
  if (
    !Number.isFinite(tauSlow) ||
    tauSlow <= 0 ||
    !Number.isFinite(tauFast) ||
    tauFast <= 0
  ) {
    throw new TypeError("tauSlow and tauFast must be finite positive numbers");
  }
  const safeDt = Number.isFinite(dt) && dt > 0 ? dt : 0;
  const lambda12 = 1 / tauSlow;
  const lambda21 = 1 / tauFast;
  const totalRate = lambda12 + lambda21;
  const decay = Math.exp(-totalRate * safeDt);
  const p11 = (lambda21 + lambda12 * decay) / totalRate;
  const p22 = (lambda12 + lambda21 * decay) / totalRate;
  return [
    [p11, 1 - p11], // from slow -> [slow, fast]
    [1 - p22, p22], // from fast -> [slow, fast]
  ];
}

export const DEFAULT_PI: TransitionMatrix = transitionMatrix(
  60,
  DEFAULT_TAU_SLOW,
  DEFAULT_TAU_FAST
);

export interface IMMFilterOptions {
  /** Measurement noise std dev (°C) */
  R: number;
  /** Base process noise std dev for slow mode (°C/min/√min) */
  Q: number;
  /** Multiplier applied to Q for the fast mode (default 10) */
  fastQFactor?: number;
  /** Optional fixed Markov transition matrix */
  Pi?: TransitionMatrix;
  /** Slow mode dwell time constant in seconds (default 14400) */
  tauSlow?: number;
  /** Fast mode dwell time constant in seconds (default 1800) */
  tauFast?: number;
}

export class IMMFilter {
  kfSlow: KalmanFilter;
  kfFast: KalmanFilter;
  fastQFactor: number;
  Pi: TransitionMatrix;
  fixedPi: boolean;
  tauSlow: number;
  tauFast: number;
  mu: [number, number] = [0, 1];
  stateTS = 0;
  correctTS = 0;

  constructor({
    R,
    Q,
    fastQFactor = DEFAULT_FAST_Q_FACTOR,
    Pi,
    tauSlow = DEFAULT_TAU_SLOW,
    tauFast = DEFAULT_TAU_FAST,
  }: IMMFilterOptions) {
    if (
      !Number.isFinite(tauSlow) ||
      tauSlow <= 0 ||
      !Number.isFinite(tauFast) ||
      tauFast <= 0
    ) {
      throw new TypeError("tauSlow and tauFast must be finite positive numbers");
    }
    if (!Number.isFinite(fastQFactor) || fastQFactor <= 0) {
      throw new TypeError("fastQFactor must be a finite positive number");
    }
    this.fastQFactor = fastQFactor;
    this.kfSlow = new KalmanFilter(R, Q);
    this.kfFast = new KalmanFilter(R, Q * fastQFactor);
    this.tauSlow = tauSlow;
    this.tauFast = tauFast;
    this.fixedPi = Boolean(Pi);
    const basePi = Pi || DEFAULT_PI;
    this.Pi = [
      [basePi[0][0], basePi[0][1]],
      [basePi[1][0], basePi[1][1]],
    ];
  }

  /**
   * Initialize both mode filters with initial temperature and timestamp (ms).
   */
  init(initValue: number, initTs: number) {
    if (!Number.isFinite(initValue) || !Number.isFinite(initTs)) {
      throw new TypeError("initValue and initTs must be finite numbers");
    }
    this.kfSlow.init(initValue, initTs);
    this.kfFast.init(initValue, initTs);
    this.mu = [0, 1]; // start in fast mode for quick initial convergence
    this.stateTS = initTs;
    this.correctTS = initTs;
  }

  /**
   * Predict-only tick: extrapolates from the last corrected mode states
   * without mutating previousCorrected, mu, Pi, or correctTS.
   */
  predict(ts: number) {
    if (!Number.isFinite(ts)) {
      throw new TypeError("ts must be a finite number");
    }
    if (!this.kfSlow.kf || !this.kfFast.kf) {
      throw new Error("No KF instance");
    }
    this.kfSlow.predict(ts);
    this.kfFast.predict(ts);
    this.stateTS = Math.max(ts, this.correctTS);
  }

  /**
   * Full IMM measurement update: mixing -> predict -> correct -> mu update.
   */
  step(value: number, ts: number) {
    if (!Number.isFinite(value) || !Number.isFinite(ts)) {
      throw new TypeError("value and ts must be finite numbers");
    }
    if (!this.kfSlow.kf || !this.kfFast.kf) {
      throw new Error("No KF instance");
    }

    const filters: [KalmanFilter, KalmanFilter] = [this.kfSlow, this.kfFast];
    if (!this.fixedPi) {
      const dt = Math.max(0, (ts - this.correctTS) / 1000);
      this.Pi = transitionMatrix(dt, this.tauSlow, this.tauFast);
    }

    // 1. Predicted mode probabilities c_j = sum_i Pi[i][j] * mu[i]
    const muPrior: [number, number] = [
      this.Pi[0][0] * this.mu[0] + this.Pi[1][0] * this.mu[1],
      this.Pi[0][1] * this.mu[0] + this.Pi[1][1] * this.mu[1],
    ];

    // Mixing weights mu_{i|j} = Pi[i][j] * mu[i] / c_j
    const mixingWeights: [[number, number], [number, number]] = [
      muPrior[0] > 0 && Number.isFinite(muPrior[0])
        ? [
            (this.Pi[0][0] * this.mu[0]) / muPrior[0],
            (this.Pi[1][0] * this.mu[1]) / muPrior[0],
          ]
        : [0.5, 0.5],
      muPrior[1] > 0 && Number.isFinite(muPrior[1])
        ? [
            (this.Pi[0][1] * this.mu[0]) / muPrior[1],
            (this.Pi[1][1] * this.mu[1]) / muPrior[1],
          ]
        : [0.5, 0.5],
    ];

    // 2. State & covariance mixing from previousCorrected
    const prev0 = this.kfSlow.previousCorrected;
    const prev1 = this.kfFast.previousCorrected;
    if (prev0 && prev1) {
      const prevPair = [prev0, prev1];
      const mixedMeans: number[][][] = [];
      const mixedCovs: number[][][] = [];

      for (let j = 0; j < 2; j++) {
        const w = mixingWeights[j];
        const m0 = prev0.mean;
        const m1 = prev1.mean;
        const mixedMean = [
          [w[0] * m0[0][0] + w[1] * m1[0][0]],
          [w[0] * m0[1][0] + w[1] * m1[1][0]],
        ];

        const mixedCov = [
          [0, 0],
          [0, 0],
        ];
        for (let i = 0; i < 2; i++) {
          const mi = prevPair[i].mean;
          const PiCov = prevPair[i].covariance;
          const d0 = mi[0][0] - mixedMean[0][0];
          const d1 = mi[1][0] - mixedMean[1][0];

          mixedCov[0][0] += w[i] * (PiCov[0][0] + d0 * d0);
          mixedCov[0][1] += w[i] * (PiCov[0][1] + d0 * d1);
          mixedCov[1][0] += w[i] * (PiCov[1][0] + d1 * d0);
          mixedCov[1][1] += w[i] * (PiCov[1][1] + d1 * d1);
        }

        // Enforce symmetry, Cauchy-Schwarz, and avoid subnormal (< 1e-150) underflow in p * p
        mixedCov[0][0] =
          mixedCov[0][0] >= MIN_POSITIVE_COV ? mixedCov[0][0] : 0;
        mixedCov[1][1] =
          mixedCov[1][1] >= MIN_POSITIVE_COV ? mixedCov[1][1] : 0;
        const maxOff = Math.sqrt(mixedCov[0][0] * mixedCov[1][1]);
        let symOff = 0.5 * (mixedCov[0][1] + mixedCov[1][0]);
        if (Math.abs(symOff) > maxOff) {
          symOff = symOff < 0 ? -maxOff : maxOff;
        }
        mixedCov[0][1] = symOff;
        mixedCov[1][0] = symOff;

        mixedMeans.push(mixedMean);
        mixedCovs.push(mixedCov);
      }

      filters[0].setPreviousCorrected(mixedMeans[0], mixedCovs[0]);
      filters[1].setPreviousCorrected(mixedMeans[1], mixedCovs[1]);
    }

    // 3. Mode-matched predict & correct
    for (let j = 0; j < 2; j++) {
      filters[j].predict(ts);
      filters[j].correct(value, ts);
    }

    // 4. Mode probability update
    const logL: [number, number] = [
      filters[0].logL ?? Number.NEGATIVE_INFINITY,
      filters[1].logL ?? Number.NEGATIVE_INFINITY,
    ];
    const maxLogL = Math.max(logL[0], logL[1]);
    let weights: [number, number] = [
      muPrior[0] * Math.exp(logL[0] - maxLogL),
      muPrior[1] * Math.exp(logL[1] - maxLogL),
    ];
    let muSum = weights[0] + weights[1];
    if (!Number.isFinite(muSum) || muSum <= 0) {
      weights = [0.5, 0.5];
      muSum = 1;
    }
    this.mu = [weights[0] / muSum, weights[1] / muSum];

    const effectiveTs = Math.max(ts, this.correctTS);
    this.correctTS = effectiveTs;
    this.stateTS = effectiveTs;
  }

  /**
   * Innovation diagnostics from the fast mode filter.
   */
  fastInnovation(): { nis: number; innovation: number } {
    return {
      nis: this.kfFast.nis ?? 0,
      innovation: this.kfFast.innovation ?? 0,
    };
  }

  /**
   * Fused [temperature (°C), rate (°C/min)] estimate weighted by mode probabilities mu.
   */
  mean(): [number | null, number | null] {
    const [valSlow, rateSlow] = this.kfSlow.mean();
    const [valFast, rateFast] = this.kfFast.mean();
    if (
      valSlow === null ||
      rateSlow === null ||
      valFast === null ||
      rateFast === null
    ) {
      return [null, null];
    }
    return [
      this.mu[0] * valSlow + this.mu[1] * valFast,
      this.mu[0] * rateSlow + this.mu[1] * rateFast,
    ];
  }
}
