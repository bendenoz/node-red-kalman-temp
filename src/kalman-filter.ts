import KalmanClass from "kalman-filter/lib/kalman-filter";
import { add, subtract as sub, matMul, invert, transpose } from "simple-linalg";
import StateType from "kalman-filter/lib/state";

require("kalman-filter"); // must be required to init default models

const MIN_POSITIVE_COV = 1e-150;
const INIT_RATE_STDEV = 0.2; // °C/min (12 °C/h)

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
    if (!Number.isFinite(R) || R < 0 || !Number.isFinite(Q) || Q < 0) {
      throw new TypeError("R and Q must be finite non-negative numbers");
    }
    this.R = R;
    this.Q = Q;
  }

  /** Backward-compatible timestamp getter (in milliseconds) */
  get lastTS(): number {
    return this.previousCorrected ? this.correctTS : -1;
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
    this.previousCorrected = new StateType({
      mean,
      covariance,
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
    const rawSteptime = (ts - this.correctTS) / 1000;
    const steptime = rawSteptime > 0 ? rawSteptime : 0;
    const predicted = this.kf.predict({
      previousCorrected: this.previousCorrected,
      steptime,
    });
    this.state = predicted;
    this.stateTS = Math.max(ts, this.correctTS);
  }

  /**
   * Correct predicted state with a new measurement at timestamp `ts` (ms).
   */
  correct(value: number, ts: number) {
    if (!this.kf) throw new Error("No KF instance");
    if (!this.state) throw new Error("No State");
    if (!Number.isFinite(value) || !Number.isFinite(ts)) {
      throw new TypeError("value and ts must be finite numbers");
    }

    /** aka H ([[1,0]] here) */
    const stateProjection = this.kf.getValue(
      this.kf.observation.stateProjection
    );
    const predictedObservation = this.kf.getPredictedObservation({
      stateProjection,
      opts: { predicted: this.state },
    });

    /** ν (nu) */
    const innovation = sub([[value]], predictedObservation);
    const nu = innovation[0][0];

    const R = this.kf.observation.covariance;

    /** S = H · P · Hᵀ + R */
    const S = add(
      matMul(
        matMul(stateProjection, this.state.covariance),
        transpose(stateProjection)
      ),
      R
    );

    const log2Pi = Math.log(2 * Math.PI);
    const sVal = S[0][0];
    const S_inv =
      Number.isFinite(sVal) && sVal > MIN_POSITIVE_COV ? invert(S) : null;

    let corrected: StateType;
    if (!S_inv) {
      // Singular innovation covariance (e.g., R === 0 and P[0][0] === 0)
      this.innovation = nu;
      this.nis = nu === 0 ? 0 : Number.POSITIVE_INFINITY;
      this.logL =
        nu === 0
          ? -0.5 * (log2Pi + Math.log(Number.MIN_VALUE))
          : Number.NEGATIVE_INFINITY;
      corrected = new StateType({
        mean: this.state.mean,
        covariance: this.state.covariance,
        index: (this.state.index ?? 0) + 1,
      });
    } else {
      /**
       * NIS = innovationᵀ·inv(S)·innovation — squared Mahalanobis distance
       */
      const nis = matMul(matMul(transpose(innovation), S_inv), innovation)[0][0];
      const detS = Math.max(sVal, Number.MIN_VALUE); // 1x1 matrix
      const logDetS = Math.log(detS);
      const logLikelihood = -0.5 * (nis + log2Pi + logDetS);

      this.innovation = nu;
      this.logL = Number.isFinite(logLikelihood)
        ? logLikelihood
        : Number.NEGATIVE_INFINITY;
      this.nis = Number.isFinite(nis) ? nis : 0;

      corrected = this.kf.correct({
        predicted: this.state,
        observation: [value],
      });

      // Enforce symmetry, Cauchy-Schwarz, and avoid subnormal (< 1e-150) underflow in p * p
      const cov = corrected.covariance;
      const p00 = cov[0][0] >= MIN_POSITIVE_COV ? cov[0][0] : 0;
      const p11 = cov[1][1] >= MIN_POSITIVE_COV ? cov[1][1] : 0;
      const maxOff = Math.sqrt(p00 * p11);
      let off = 0.5 * (cov[0][1] + cov[1][0]);
      if (Math.abs(off) > maxOff) {
        off = off < 0 ? -maxOff : maxOff;
      }
      corrected = new StateType({
        mean: corrected.mean,
        covariance: [
          [p00, off],
          [off, p11],
        ],
        index: corrected.index,
      });
    }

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
