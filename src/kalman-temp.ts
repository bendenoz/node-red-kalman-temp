import { Node, NodeDef, NodeAPI, NodeStatus } from "node-red";
import { performance as perfHooksPerformance } from "perf_hooks";
import { IMMFilter } from "./imm-filter";

export const DEFAULT_MAX_PREDICT_GAP_SEC = 3600; // 1 hour
export const MAX_PREDICT_INTERVAL_SEC = 86400; // 24 hours (safely below 32-bit setTimeout limit)
export const MAX_LOOK_AHEAD_SEC = 86400; // 24 hours
export const MAX_NOISE_PARAM = 1e6;
export const MAX_FAST_Q_FACTOR = 1e6;

export interface ConfigNumberBounds {
  minExclusive?: number;
  minInclusive?: number;
  maxExclusive?: number;
  maxInclusive?: number;
}

/**
 * Parse a numeric Node-RED config field safely (handles strings, blanks, and 0).
 */
export function parseConfigNumber(
  raw: number | string | undefined,
  fallback: number,
  bounds: ConfigNumberBounds = {}
): number {
  const isNumericInput =
    typeof raw === "number" ||
    (typeof raw === "string" && raw.trim() !== "");
  if (!isNumericInput) return fallback;
  const n = Number(raw);
  if (!Number.isFinite(n)) return fallback;
  if (bounds.minExclusive !== undefined && n <= bounds.minExclusive) {
    return fallback;
  }
  if (bounds.minInclusive !== undefined && n < bounds.minInclusive) {
    return fallback;
  }
  if (bounds.maxExclusive !== undefined && n >= bounds.maxExclusive) {
    return fallback;
  }
  if (bounds.maxInclusive !== undefined && n > bounds.maxInclusive) {
    return fallback;
  }
  return n;
}

export interface KalmanTempNodeDef extends NodeDef {
  label?: string;
  R?: number | string;
  Q?: number | string;
  predictInterval?: number | string;
  lookAhead?: number | string;
  fastQFactor?: number | string;
  topic?: string;
}

interface Props {
  imm: IMMFilter;
  lastMsg: Record<string, unknown> | null;
}

function nowMs(): number {
  // Prefer global.performance when present (Node 16+ and Jest fake timers);
  // fall back to perf_hooks.performance (monotonic since Node 8.5 / Node 10).
  const globalPerf =
    typeof global !== "undefined" ? (global as any).performance : undefined;
  if (globalPerf && typeof globalPerf.now === "function") {
    return globalPerf.now();
  }
  return perfHooksPerformance.now();
}

function formatStatus(
  temp: number,
  rate: number,
  slowMu: number,
  fastQFactor: number,
  isPrediction: boolean
): NodeStatus {
  let dir = "→";
  if (rate > 0.05) dir = "↑";
  else if (rate > 0.01) dir = "↗";
  else if (rate < -0.05) dir = "↓";
  else if (rate < -0.01) dir = "↘";

  const isSingleMode = fastQFactor === 1;
  const isSlow = isSingleMode || slowMu >= 0.5;
  const modeSuffix = isSingleMode ? "" : isSlow ? " slow" : " fast";
  const sign = rate >= 0 ? "+" : "";

  return {
    fill: isSlow ? "green" : "blue",
    shape: isPrediction ? "ring" : "dot",
    text: `${dir} ${temp.toFixed(2)} °C (${sign}${rate.toFixed(3)} °C/m)${modeSuffix}`,
  };
}

const nodeInit = Object.assign(
  function (RED: NodeAPI) {
    function KalmanTempNode(this: Node, config: KalmanTempNodeDef) {
      RED.nodes.createNode(this, config);
      const node = this;

      const R = parseConfigNumber(config.R, 0.2, {
        minExclusive: 0,
        maxInclusive: MAX_NOISE_PARAM,
      });
      const Q = parseConfigNumber(config.Q, 0.001, {
        minExclusive: 0,
        maxInclusive: MAX_NOISE_PARAM,
      });
      const intervalMs =
        parseConfigNumber(config.predictInterval, 60, {
          minInclusive: 1,
          maxInclusive: MAX_PREDICT_INTERVAL_SEC,
        }) * 1000;
      const lookAheadMs =
        parseConfigNumber(config.lookAhead, 0, {
          minInclusive: 0,
          maxInclusive: MAX_LOOK_AHEAD_SEC,
        }) * 1000;
      // fastQFactor may be missing on upgraded nodes; default to 1 for backward compatibility
      const fastQFactor = parseConfigNumber(config.fastQFactor, 1, {
        minInclusive: 1,
        maxInclusive: MAX_FAST_Q_FACTOR,
      });
      const maxPredictGapMs = DEFAULT_MAX_PREDICT_GAP_SEC * 1000;

      let props: Props | undefined;
      let timeoutId: NodeJS.Timeout | undefined;

      const setStatus = (status: NodeStatus) => {
        if (typeof node.status === "function") {
          node.status(status);
        }
      };

      const clearTimer = () => {
        if (timeoutId) {
          clearTimeout(timeoutId);
          timeoutId = undefined;
        }
      };

      const cloneMsg = (raw: Record<string, unknown>): Record<string, unknown> => {
        if (RED.util && typeof RED.util.cloneMessage === "function") {
          return RED.util.cloneMessage(raw as any) as unknown as Record<
            string,
            unknown
          >;
        }
        try {
          if (typeof structuredClone === "function") {
            return structuredClone(raw);
          }
        } catch {
          // Fall back to shallow clone for non-cloneable properties (e.g. req/res)
        }
        return { ...raw };
      };

      const emitState = (
        sendNow: number,
        isPrediction: boolean,
        baseMsg: Record<string, unknown>,
        emitFn: (msg: any) => void
      ) => {
        if (!props) return;
        if (isPrediction || lookAheadMs > 0) {
          props.imm.predict(sendNow + lookAheadMs);
        }
        const [fusedTemp, fusedRate] = props.imm.mean();
        if (
          fusedTemp === null ||
          fusedRate === null ||
          !Number.isFinite(fusedTemp) ||
          !Number.isFinite(fusedRate)
        ) {
          return;
        }

        let outMsg: Record<string, unknown>;
        if (isPrediction) {
          outMsg = cloneMsg(baseMsg);
          if (RED.util && typeof RED.util.generateId === "function") {
            outMsg._msgid = RED.util.generateId();
          } else {
            delete outMsg._msgid;
          }
        } else {
          outMsg = { ...baseMsg };
        }

        outMsg.payload = fusedTemp;
        outMsg.rate = fusedRate;
        outMsg.slowConfidence = props.imm.mu[0];
        outMsg.topic = config.topic || (baseMsg.topic as string | undefined);

        setStatus(
          formatStatus(
            fusedTemp,
            fusedRate,
            props.imm.mu[0],
            fastQFactor,
            isPrediction
          )
        );
        emitFn([outMsg]);
      };

      const schedulePrediction = () => {
        clearTimer();
        timeoutId = setTimeout(() => {
          timeoutId = undefined;
          try {
            if (!props) return;
            const now = nowMs();
            if (now - props.imm.correctTS >= maxPredictGapMs) {
              const [lastTemp] = props.imm.correctedMean();
              props.lastMsg = null;
              setStatus({
                fill: "yellow",
                shape: "ring",
                text:
                  lastTemp !== null && Number.isFinite(lastTemp)
                    ? `Stale (last ${lastTemp.toFixed(2)} °C)`
                    : "Stale",
              });
              return;
            }
            if (!props.lastMsg) return;
            emitState(now, true, props.lastMsg, (m) => node.send(m));
            schedulePrediction();
          } catch (err) {
            clearTimer();
            setStatus({
              fill: "red",
              shape: "dot",
              text: "Prediction error",
            });
            if (typeof node.error === "function") {
              node.error(err);
            }
          }
        }, intervalMs);
      };

      node.on("input", (msg, send, done) => {
        const raw = msg.payload;
        const isNumericInput =
          typeof raw === "number" ||
          (typeof raw === "string" && raw.trim() !== "");
        const pv = isNumericInput ? Number(raw) : NaN;
        if (!Number.isFinite(pv)) {
          clearTimer();
          node.warn("Input must be a valid number.");
          setStatus({ fill: "red", shape: "dot", text: "Invalid input" });
          if (done) done();
          return;
        }

        // Node-RED 0.x compat - https://nodered.org/docs/creating-nodes/node-js#sending-messages
        const nodeSend =
          send ||
          function (...args: any[]) {
            (node.send as any).apply(node, args);
          };

        try {
          const now = nowMs();
          const msgRecord = msg as unknown as Record<string, unknown>;
          if (!props || now - props.imm.correctTS >= maxPredictGapMs) {
            const imm = new IMMFilter({ R, Q, fastQFactor });
            imm.init(pv, now);
            props = { imm, lastMsg: cloneMsg(msgRecord) };
          } else {
            props.imm.step(pv, now);
            props.lastMsg = cloneMsg(msgRecord);
          }

          emitState(now, false, msgRecord, nodeSend);
          schedulePrediction();
          if (done) done();
        } catch (err) {
          clearTimer();
          setStatus({ fill: "red", shape: "dot", text: "Filter error" });
          if (done) {
            done(err as Error);
          } else if (typeof node.error === "function") {
            node.error(err, msg);
          }
        }
      });

      node.on("close", () => {
        clearTimer();
        props = undefined;
        setStatus({});
      });
    }

    RED.nodes.registerType("kalman-temp", KalmanTempNode);
  },
  {
    DEFAULT_MAX_PREDICT_GAP_SEC,
    MAX_PREDICT_INTERVAL_SEC,
    MAX_LOOK_AHEAD_SEC,
    MAX_NOISE_PARAM,
    MAX_FAST_Q_FACTOR,
    parseConfigNumber,
  }
);

module.exports = nodeInit;
