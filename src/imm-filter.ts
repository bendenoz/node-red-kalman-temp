import { KalmanFilter, sanitizeCovariance2x2 } from "./kalman-filter";
import StateType from "kalman-filter/lib/state";

export const DEFAULT_TAU_SLOW = 14400; // s (4 h; p11 ≈ 0.9958 at dt = 60 s, ≈ 0.952 at dt = 900 s)
export const DEFAULT_TAU_FAST = 1800; // s (30 min; p22 ≈ 0.967 at dt = 60 s, ≈ 0.619 at dt = 900 s)
export const DEFAULT_FAST_Q_FACTOR = 10;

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
  const tauSum = tauSlow + tauFast;
  const pi1 = Number.isFinite(tauSum)
    ? tauSlow / tauSum
    : tauSlow >= tauFast
    ? 1
    : 0;
  const pi2 = 1 - pi1;

  if (dt === Number.POSITIVE_INFINITY) {
    return [
      [pi1, pi2],
      [pi1, pi2],
    ];
  }
  if (!Number.isFinite(dt) || dt <= 0) {
    return [
      [1, 0],
      [0, 1],
    ];
  }

  const rate = 1 / tauSlow + 1 / tauFast;
  const x = rate * dt;
  const oneMinusDecay = Number.isFinite(x) ? -Math.expm1(-x) : 1;
  const p12 = pi2 * oneMinusDecay;
  const p11 = 1 - p12;
  const p21 = pi1 * oneMinusDecay;
  const p22 = 1 - p21;

  return [
    [p11, p12], // from slow -> [slow, fast]
    [p21, p22], // from fast -> [slow, fast]
  ];
}

export const DEFAULT_PI: TransitionMatrix = transitionMatrix(
  60,
  DEFAULT_TAU_SLOW,
  DEFAULT_TAU_FAST
);

interface KFSnapshot {
  state: StateType | null;
  previousCorrected: StateType | null;
  correctTS: number;
  stateTS: number;
  logL: number | null;
  nis: number | null;
  innovation: number | null;
}

function snapshotKF(kf: KalmanFilter): KFSnapshot {
  return {
    state: kf.state,
    previousCorrected: kf.previousCorrected,
    correctTS: kf.correctTS,
    stateTS: kf.stateTS,
    logL: kf.logL,
    nis: kf.nis,
    innovation: kf.innovation,
  };
}

function restoreKF(kf: KalmanFilter, snap: KFSnapshot) {
  kf.state = snap.state;
  kf.previousCorrected = snap.previousCorrected;
  kf.correctTS = snap.correctTS;
  kf.stateTS = snap.stateTS;
  kf.logL = snap.logL;
  kf.nis = snap.nis;
  kf.innovation = snap.innovation;
}

export interface IMMFilterOptions {
  /** Measurement noise std dev (°C) */
  R: number;
  /** Base process noise std dev for slow mode (°C/min/√min) */
  Q: number;
  /** Multiplier applied to Q for the fast mode (default 10, must be >= 1) */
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
    if (!Number.isFinite(fastQFactor) || fastQFactor < 1) {
      throw new TypeError("fastQFactor must be a finite number >= 1");
    }
    const qFast = Q * fastQFactor;
    if (!Number.isFinite(qFast) || !Number.isFinite(qFast * qFast)) {
      throw new TypeError("Q * fastQFactor must be a finite number");
    }
    if (Pi) {
      if (
        !Array.isArray(Pi) ||
        Pi.length !== 2 ||
        !Array.isArray(Pi[0]) ||
        Pi[0].length !== 2 ||
        !Array.isArray(Pi[1]) ||
        Pi[1].length !== 2
      ) {
        throw new TypeError("Pi must be a 2x2 matrix");
      }
      for (let r = 0; r < 2; r++) {
        for (let c = 0; c < 2; c++) {
          const val = Pi[r][c];
          if (!Number.isFinite(val) || val < 0 || val > 1) {
            throw new TypeError("Pi entries must be finite numbers in [0, 1]");
          }
        }
        if (Pi[r][0] + Pi[r][1] > 1 + 1e-9) {
          throw new TypeError("Pi row sums must not exceed 1");
        }
      }
    }

    this.fastQFactor = fastQFactor;
    this.kfSlow = new KalmanFilter(R, Q);
    this.kfFast = new KalmanFilter(R, qFast);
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
    const snapSlow = snapshotKF(this.kfSlow);
    const snapFast = snapshotKF(this.kfFast);
    try {
      this.kfSlow.predict(ts);
      this.kfFast.predict(ts);
      this.stateTS = Math.max(ts, this.correctTS);
    } catch (err) {
      restoreKF(this.kfSlow, snapSlow);
      restoreKF(this.kfFast, snapFast);
      throw err;
    }
  }

  /**
   * Transactional IMM measurement update: mixing -> predict -> correct -> joint log-space mu update.
   */
  step(value: number, ts: number) {
    if (!Number.isFinite(value) || !Number.isFinite(ts)) {
      throw new TypeError("value and ts must be finite numbers");
    }
    if (!this.kfSlow.kf || !this.kfFast.kf) {
      throw new Error("No KF instance");
    }
    const rawDiff = ts - this.correctTS;
    if (!Number.isFinite(rawDiff)) {
      throw new RangeError("Timestamp delta overflow");
    }

    const snapSlow = snapshotKF(this.kfSlow);
    const snapFast = snapshotKF(this.kfFast);
    const snapPi: TransitionMatrix = [
      [this.Pi[0][0], this.Pi[0][1]],
      [this.Pi[1][0], this.Pi[1][1]],
    ];
    const snapMu: [number, number] = [this.mu[0], this.mu[1]];
    const snapCorrectTS = this.correctTS;
    const snapStateTS = this.stateTS;

    try {
      const filters: [KalmanFilter, KalmanFilter] = [this.kfSlow, this.kfFast];
      if (!this.fixedPi) {
        const dt = rawDiff > 0 ? rawDiff / 1000 : 0;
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

          mixedMeans.push(mixedMean);
          mixedCovs.push(sanitizeCovariance2x2(mixedCov));
        }

        filters[0].setPreviousCorrected(mixedMeans[0], mixedCovs[0]);
        filters[1].setPreviousCorrected(mixedMeans[1], mixedCovs[1]);
      }

      // 3. Mode-matched predict & correct
      for (let j = 0; j < 2; j++) {
        filters[j].predict(ts);
        filters[j].correct(value, ts);
      }

      // 4. Joint log-space mode probability update (includes log(muPrior))
      const logL: [number, number] = [
        filters[0].logL ?? Number.NEGATIVE_INFINITY,
        filters[1].logL ?? Number.NEGATIVE_INFINITY,
      ];
      const logJoint: [number, number] = [
        muPrior[0] > 0 && Number.isFinite(logL[0])
          ? Math.log(muPrior[0]) + logL[0]
          : Number.NEGATIVE_INFINITY,
        muPrior[1] > 0 && Number.isFinite(logL[1])
          ? Math.log(muPrior[1]) + logL[1]
          : Number.NEGATIVE_INFINITY,
      ];
      const maxLogJoint = Math.max(logJoint[0], logJoint[1]);
      if (Number.isFinite(maxLogJoint)) {
        let weights: [number, number] = [
          Math.exp(logJoint[0] - maxLogJoint),
          Math.exp(logJoint[1] - maxLogJoint),
        ];
        let muSum = weights[0] + weights[1];
        if (!Number.isFinite(muSum) || muSum <= 0) {
          weights = [0.5, 0.5];
          muSum = 1;
        }
        this.mu = [weights[0] / muSum, weights[1] / muSum];
      } else {
        const priorSum = muPrior[0] + muPrior[1];
        if (Number.isFinite(priorSum) && priorSum > 0) {
          this.mu = [muPrior[0] / priorSum, muPrior[1] / priorSum];
        } else {
          this.mu = [0.5, 0.5];
        }
      }

      const effectiveTs = Math.max(ts, this.correctTS);
      this.correctTS = effectiveTs;
      this.stateTS = effectiveTs;
    } catch (err) {
      restoreKF(this.kfSlow, snapSlow);
      restoreKF(this.kfFast, snapFast);
      this.Pi = snapPi;
      this.mu = snapMu;
      this.correctTS = snapCorrectTS;
      this.stateTS = snapStateTS;
      throw err;
    }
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
   * Fused [temperature (°C), rate (°C/min)] estimate from current state (may include predict/lookAhead).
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

  /**
   * Fused [temperature (°C), rate (°C/min)] from the last corrected states (invariant across predict/lookAhead).
   */
  correctedMean(): [number | null, number | null] {
    const s0 = this.kfSlow.previousCorrected;
    const s1 = this.kfFast.previousCorrected;
    if (!s0 || !s1) return [null, null];
    return [
      this.mu[0] * s0.mean[0][0] + this.mu[1] * s1.mean[0][0],
      this.mu[0] * s0.mean[1][0] + this.mu[1] * s1.mean[1][0],
    ];
  }
}
