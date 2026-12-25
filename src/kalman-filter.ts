import KalmanClass from "kalman-filter/lib/kalman-filter";
import StateType from "kalman-filter/lib/state";

require("kalman-filter"); // must be required to init default models

const MIN_POSITIVE_COV = 1e-150;
const INIT_RATE_STDEV = 0.2; // °C/min (12 °C/h)

/**
 * Enforce finiteness, symmetry, subnormal floor, and Cauchy-Schwarz PSD bounds on a 2x2 covariance matrix.
 */
export function sanitizeCovariance2x2(
  cov: number[][]
): [[number, number], [number, number]] {
  const c00 = cov[0][0];
  const c01 = cov[0][1];
  const c10 = cov[1][0];
  const c11 = cov[1][1];
  if (
    !Number.isFinite(c00) ||
    !Number.isFinite(c01) ||
    !Number.isFinite(c10) ||
    !Number.isFinite(c11)
  ) {
    throw new RangeError("Non-finite covariance");
  }
  const p00 = c00 >= MIN_POSITIVE_COV ? c00 : 0;
  const p11 = c11 >= MIN_POSITIVE_COV ? c11 : 0;
  let off = 0.5 * (c01 + c10);
  const prod = p00 * p11;
  const maxOff = Number.isFinite(prod)
    ? Math.sqrt(prod)
    : Math.sqrt(p00) * Math.sqrt(p11);
  if (Math.abs(off) > maxOff) {
    off = off < 0 ? -maxOff : maxOff;
  }
  return [
    [p00, off],
    [off, p11],
  ];
}

export class KalmanFilter {
  kf: KalmanClass | undefined;

  /** last predicted or corrected state */
  state: StateType | null = null;

  /** last corrected state */
  previousCorrected: StateType | null = null;

  /** timestamp of last state (predicted or corrected), in milliseconds */
  stateTS = 0;

  /** timestamp of last corrected state, in milliseconds */
  correctTS = 0;

  /** measurement noise std dev R (°C) */
  R: number;

  /** process acceleration noise std dev Q (°C/min/√min) */
  Q: number;

  /** innovation from last correct() call */
  innovation: number | null = null;

  /** log-likelihood from last correct() call */
  logL: number | null = null;

  /** Normalized Innovation Squared from last correct() call */
  nis: number | null = null;

  constructor(R: number, Q: number) {
    if (
      !Number.isFinite(R) ||
      R < 0 ||
      !Number.isFinite(R * R) ||
      !Number.isFinite(Q) ||
      Q < 0 ||
      !Number.isFinite(Q * Q)
    ) {
      throw new TypeError("R and Q must be finite non-negative numbers");
    }
    this.R = R;
    this.Q = Q;
  }

  /** Backward-compatible timestamp getter (in milliseconds) */
  get lastTS(): number {
    return this.kf && this.previousCorrected ? this.correctTS : -1;
  }

  /**
   * Instantiate kalman filter with initial value and timestamp (ms).
   */
  init(initValue: number, initTs = Date.now()) {
    if (!Number.isFinite(initValue) || !Number.isFinite(initTs)) {
      throw new TypeError("initValue and initTs must be finite numbers");
    }
    try {
      this.kf = new KalmanClass({
        observation: {
          dimension: 1,
          // R
          covariance: [[this.R ** 2]],
        },
        dynamic: {
          dimension: 2, // [temperature (°C), rate (°C/min)]
          init: {
            mean: [[initValue], [0]],
            // Initial P: measurement variance R^2 and realistic initial rate variance
            covariance: [this.R ** 2, INIT_RATE_STDEV ** 2],
            index: -1,
          },
          transition: ({ steptime }: { steptime: number }) => {
            const dTmin = Math.max(0, steptime) / 60;
            return [
              [1, dTmin],
              [0, 1],
            ];
          },
          /** Q (process noise) */
          covariance: ({ steptime }: { steptime: number }) => {
            const dTmin = Math.max(0, steptime) / 60;
            // Continuous White Acceleration Noise (CWAN) model
            const qNoise = this.Q ** 2;
            const rateVar = qNoise * dTmin;
            const valueVar = (qNoise * dTmin ** 3) / 3;
            const covar = (qNoise * dTmin ** 2) / 2;
            return [
              [valueVar, covar],
              [covar, rateVar],
            ];
          },
        },
      });
    } catch (e) {
      console.error(e);
      throw e;
    }
    this.state = this.kf.getInitState();
    this.previousCorrected = this.state;
    this.correctTS = initTs;
    this.stateTS = initTs;
    this.innovation = null;
    this.logL = null;
    this.nis = null;
  }

  /**
   * Replace previousCorrected state (used by IMM mixing).
   */
  setPreviousCorrected(mean: number[][], covariance: number[][]) {
    const m0 = mean[0][0];
    const m1 = mean[1][0];
    if (!Number.isFinite(m0) || !Number.isFinite(m1)) {
      throw new RangeError("Non-finite mean");
    }
    const sanitizedCov = sanitizeCovariance2x2(covariance);
    this.previousCorrected = new StateType({
      mean: [[m0], [m1]],
      covariance: sanitizedCov,
      index: this.previousCorrected ? this.previousCorrected.index : -1,
    });
  }

  /**
   * Predict state at timestamp `ts` (ms) without mutating previousCorrected.
   */
  predict(ts = Date.now()) {
    if (!this.kf || !this.previousCorrected) {
      throw new Error("No KF instance");
    }
    if (!Number.isFinite(ts)) {
      throw new TypeError("ts must be a finite number");
    }
    const rawDiff = ts - this.correctTS;
    if (!Number.isFinite(rawDiff)) {
      throw new RangeError("Timestamp delta overflow");
    }
    const steptime = rawDiff > 0 ? rawDiff / 1000 : 0;
    const dTmin = steptime / 60;
    if (!Number.isFinite((this.Q ** 2 * dTmin ** 3) / 3)) {
      throw new RangeError("Process noise overflow");
    }

    const predicted = this.kf.predict({
      previousCorrected: this.previousCorrected,
      steptime,
    });
    const pMean0 = predicted.mean[0][0];
    const pMean1 = predicted.mean[1][0];
    if (!Number.isFinite(pMean0) || !Number.isFinite(pMean1)) {
      throw new RangeError("Kalman prediction overflow");
    }
    const sanitizedCov = sanitizeCovariance2x2(predicted.covariance);
    this.state = new StateType({
      mean: [[pMean0], [pMean1]],
      covariance: sanitizedCov,
      index: predicted.index,
    });
    this.stateTS = Math.max(ts, this.correctTS);
  }

  /**
   * Correct predicted state with a new measurement at timestamp `ts` (ms)
   * using exact cancellation-free 2x2 Joseph-equivalent posterior covariance.
   */
  correct(value: number, ts: number) {
    if (!this.kf) throw new Error("No KF instance");
    if (!this.state) throw new Error("No State");
    if (!Number.isFinite(value) || !Number.isFinite(ts)) {
      throw new TypeError("value and ts must be finite numbers");
    }

    const x0 = this.state.mean[0][0];
    const x1 = this.state.mean[1][0];
    const p00 = this.state.covariance[0][0];
    const p01 = this.state.covariance[0][1];
    const p11 = this.state.covariance[1][1];
    const rVar = this.R * this.R;

    const nu = value - x0;
    if (!Number.isFinite(nu)) {
      throw new RangeError("Innovation overflow");
    }

    const sVal = p00 + rVar;
    if (!Number.isFinite(sVal)) {
      throw new RangeError("Innovation covariance overflow");
    }

    const log2Pi = Math.log(2 * Math.PI);
    let corrected: StateType;
    let nextInnovation: number;
    let nextNis: number;
    let nextLogL: number;

    if (sVal <= MIN_POSITIVE_COV) {
      // Truly singular innovation covariance (e.g., R === 0 and P[0][0] === 0)
      nextInnovation = nu;
      nextNis = nu === 0 ? 0 : Number.POSITIVE_INFINITY;
      nextLogL =
        nu === 0
          ? -0.5 * (log2Pi + Math.log(Number.MIN_VALUE))
          : Number.NEGATIVE_INFINITY;
      corrected = new StateType({
        mean: [[x0], [x1]],
        covariance: sanitizeCovariance2x2(this.state.covariance),
        index: this.state.index,
      });
    } else {
      const k0 = p00 / sVal;
      const k1 = p01 / sVal;
      const x0Post = x0 + k0 * nu;
      const x1Post = x1 + k1 * nu;
      if (!Number.isFinite(x0Post) || !Number.isFinite(x1Post)) {
        throw new RangeError("Kalman state overflow");
      }

      // Cancellation-free 2x2 posterior covariance (avoids (1 - p00 / S) loss of precision)
      const c00 = k0 * rVar;
      const c01 = k1 * rVar;
      const detP = p00 * p11 - p01 * p01;
      const p11R = p11 * rVar;
      const c11 =
        Number.isFinite(detP) && Number.isFinite(p11R)
          ? (Math.max(0, detP) + p11R) / sVal
          : Math.max(0, p11 - k1 * p01);
      const sanitizedCov = sanitizeCovariance2x2([
        [c00, c01],
        [c01, c11],
      ]);

      const z = nu / Math.sqrt(sVal);
      const rawNis = z * z;
      nextInnovation = nu;
      nextNis = Number.isNaN(rawNis) ? Number.POSITIVE_INFINITY : rawNis;
      const logDetS = Math.log(Math.max(sVal, Number.MIN_VALUE));
      const logLikelihood = Number.isFinite(rawNis)
        ? -0.5 * (rawNis + log2Pi + logDetS)
        : Number.NEGATIVE_INFINITY;
      nextLogL = Number.isFinite(logLikelihood)
        ? logLikelihood
        : Number.NEGATIVE_INFINITY;

      corrected = new StateType({
        mean: [[x0Post], [x1Post]],
        covariance: sanitizedCov,
        index: this.state.index,
      });
    }

    this.innovation = nextInnovation;
    this.nis = nextNis;
    this.logL = nextLogL;

    const effectiveTs = Math.max(ts, this.correctTS);
    this.previousCorrected = corrected;
    this.correctTS = effectiveTs;
    this.state = corrected;
    this.stateTS = effectiveTs;
  }

  mean(): [number | null, number | null] {
    if (this.state === null) return [null, null];
    return [this.state.mean[0][0], this.state.mean[1][0]];
  }

  count(): number {
    return this.state === null ? 0 : this.state.index;
  }
}
