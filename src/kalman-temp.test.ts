import fs from "fs";
import path from "path";
import vm from "vm";
import {
  KalmanTempNodeDef,
  DEFAULT_MAX_PREDICT_GAP_SEC,
  MAX_PREDICT_INTERVAL_SEC,
  parseConfigNumber,
} from "./kalman-temp";
import { IMMFilter } from "./imm-filter";
import openWeatherExample from "../examples/OpenWeatherMap.json";

const nodeModule = require("./kalman-temp");

function createHarness(configOverrides: Partial<KalmanTempNodeDef> = {}) {
  let idCounter = 0;
  const RED: any = {
    nodes: {
      createNode: jest.fn(),
      registerType: jest.fn(),
    },
    util: {
      cloneMessage: jest.fn((msg: any) => JSON.parse(JSON.stringify(msg))),
      generateId: jest.fn(() => `gen-${++idCounter}`),
    },
  };

  nodeModule(RED);
  const NodeCtor = RED.nodes.registerType.mock.calls[0][1];

  const handlers: Record<string, (...args: any[]) => void> = {};
  const node: any = {
    on: jest.fn((event: string, cb: (...args: any[]) => void) => {
      handlers[event] = cb;
    }),
    send: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
    status: jest.fn(),
  };

  const config: Partial<KalmanTempNodeDef> = {
    id: "1",
    type: "kalman-temp",
    R: 0.2,
    Q: 0.001,
    predictInterval: 60,
    lookAhead: 0,
    fastQFactor: 10,
    ...configOverrides,
  };

  NodeCtor.call(node, config);

  const sendInput = (msg: Record<string, unknown>) => {
    const send = jest.fn();
    const done = jest.fn();
    handlers.input(msg, send, done);
    return { send, done };
  };

  const close = () => {
    if (handlers.close) handlers.close();
  };

  return { RED, node, handlers, sendInput, close };
}

function loadEditorDefinition() {
  const html = fs.readFileSync(
    path.resolve(__dirname, "../kalman-temp.html"),
    "utf8"
  );
  const match = html.match(
    /<script type="text\/javascript">([\s\S]*?)<\/script>/
  );
  if (!match) {
    throw new Error("Could not find editor script in kalman-temp.html");
  }
  const registered: Record<string, any> = {};
  const elements: Record<string, { val: jest.Mock; length: number }> = {};
  const $: any = (selector: string) => {
    if (!elements[selector]) {
      let currentVal: any = "";
      elements[selector] = {
        length: 1,
        val: jest.fn((v?: any) => {
          if (v !== undefined) {
            currentVal = v;
            return elements[selector];
          }
          return currentVal;
        }),
      };
    }
    return elements[selector];
  };
  const RED: any = {
    nodes: {
      registerType: (name: string, def: any) => {
        registered[name] = def;
      },
    },
    notify: jest.fn(),
  };
  vm.runInNewContext(match[1], { RED, $, Number, String });
  return { def: registered["kalman-temp"], RED, elements };
}

describe("KalmanTempNode", () => {
  afterEach(() => {
    jest.restoreAllMocks();
    jest.useRealTimers();
  });

  it("registers the node type and exports helpers", () => {
    const { RED } = createHarness();
    expect(RED.nodes.registerType).toHaveBeenCalledWith(
      "kalman-temp",
      expect.any(Function)
    );
    expect(typeof nodeModule).toBe("function");
    expect(nodeModule.DEFAULT_MAX_PREDICT_GAP_SEC).toBe(3600);
    expect(DEFAULT_MAX_PREDICT_GAP_SEC).toBe(3600);
    expect(nodeModule.MAX_PREDICT_INTERVAL_SEC).toBe(86400);
    expect(MAX_PREDICT_INTERVAL_SEC).toBe(86400);
    expect(typeof nodeModule.parseConfigNumber).toBe("function");
    expect(parseConfigNumber("", 0.2, { minExclusive: 0 })).toBe(0.2);
    expect(parseConfigNumber("0", 0.2, { minExclusive: 0 })).toBe(0.2);
    expect(parseConfigNumber("0", 0, { minInclusive: 0 })).toBe(0);
    expect(parseConfigNumber("1.5", 0.2, { minExclusive: 0 })).toBe(1.5);
  });

  it("initializes cleanly without double-updating, outputs payload/rate/slowConfidence/topic, sets status, and calls done()", () => {
    jest.useFakeTimers();
    const { node, sendInput, close } = createHarness({ topic: "LivingRoom" });

    const { send, done } = sendInput({
      _msgid: "orig-1",
      payload: 21.5,
      topic: "sensor/raw",
    });

    expect(done).toHaveBeenCalledTimes(1);
    expect(send).toHaveBeenCalledTimes(1);
    const out = send.mock.calls[0][0][0];
    expect(out.payload).toBeCloseTo(21.5, 10);
    expect(out.rate).toBe(0);
    expect(out.slowConfidence).toBe(0); // starts in fast mode
    expect(out.topic).toBe("LivingRoom");
    expect(node.status).toHaveBeenCalledWith(
      expect.objectContaining({
        fill: "blue",
        shape: "dot",
        text: expect.stringContaining("21.50 °C"),
      })
    );
    close();
  });

  it("updates filtered temp, rate, slowConfidence, and status over multiple measurements", () => {
    jest.useFakeTimers();
    const { node, sendInput, close } = createHarness();

    sendInput({ payload: 20, topic: "room" });
    let lastOut: any;
    for (let i = 1; i <= 30; i++) {
      jest.advanceTimersByTime(60000);
      const { send, done } = sendInput({ payload: 20, topic: "room" });
      expect(done).toHaveBeenCalledTimes(1);
      lastOut = send.mock.calls[0][0][0];
    }

    expect(lastOut.payload).toBeCloseTo(20, 2);
    expect(Math.abs(lastOut.rate)).toBeLessThan(0.05);
    expect(lastOut.slowConfidence).toBeGreaterThan(0.5);
    expect(lastOut.topic).toBe("room");
    expect(node.status).toHaveBeenLastCalledWith(
      expect.objectContaining({
        fill: "green",
        shape: "dot",
        text: expect.stringContaining("slow"),
      })
    );
    close();
  });

  it.each([
    "invalid",
    "",
    "   ",
    null,
    undefined,
    false,
    true,
    [],
    {},
    NaN,
    Infinity,
    -Infinity,
  ])(
    "rejects non-numeric payload %p with warn, red status, done(), and no send",
    (badPayload) => {
      const { node, sendInput, close } = createHarness();
      const { send, done } = sendInput({ payload: badPayload });

      expect(node.warn).toHaveBeenCalledWith("Input must be a valid number.");
      expect(node.status).toHaveBeenCalledWith({
        fill: "red",
        shape: "dot",
        text: "Invalid input",
      });
      expect(send).not.toHaveBeenCalled();
      expect(done).toHaveBeenCalledTimes(1);
      close();
    }
  );

  it("pauses periodic timer on invalid input and keeps red status until next valid reading", () => {
    jest.useFakeTimers();
    const { node, sendInput, close } = createHarness({ predictInterval: 60 });

    sendInput({ payload: 20 });
    jest.advanceTimersByTime(30000);
    const bad = sendInput({ payload: "unavailable" });
    expect(bad.done).toHaveBeenCalledTimes(1);
    expect(node.status).toHaveBeenLastCalledWith({
      fill: "red",
      shape: "dot",
      text: "Invalid input",
    });

    // Next timer tick must NOT fire or overwrite red status
    jest.advanceTimersByTime(180000);
    expect(node.send).not.toHaveBeenCalled();
    expect(node.status).toHaveBeenLastCalledWith({
      fill: "red",
      shape: "dot",
      text: "Invalid input",
    });

    // Valid reading resumes predictions
    sendInput({ payload: 20.1 });
    jest.advanceTimersByTime(60000);
    expect(node.send).toHaveBeenCalledTimes(1);
    close();
  });

  it("handles out-of-range/string/empty config fields safely and defaults missing fastQFactor to 1", () => {
    jest.useFakeTimers();
    const { node, sendInput, close } = createHarness({
      R: "",
      Q: "-5",
      predictInterval: 9999999, // > 86400 -> falls back to 60s
      lookAhead: "",
      fastQFactor: undefined,
    });

    const { send, done } = sendInput({ payload: "22.5" });
    expect(done).toHaveBeenCalledTimes(1);
    const out = send.mock.calls[0][0][0];
    expect(out.payload).toBeCloseTo(22.5, 10);
    expect(out.rate).toBe(0);
    const statusCall = node.status.mock.calls[0][0];
    expect(statusCall.fill).toBe("green");
    expect(statusCall.text).not.toContain("slow");
    expect(statusCall.text).not.toContain("fast");

    // Verify predictInterval fell back to 60s (not 1ms overflow flood)
    jest.advanceTimersByTime(60000);
    expect(node.send).toHaveBeenCalledTimes(1);
    close();

    // fastQFactor < 1 falls back to 1 (single-mode green status without mode tag)
    const h2 = createHarness({ fastQFactor: 0.5 });
    h2.sendInput({ payload: 21 });
    expect(h2.node.status.mock.calls[0][0].fill).toBe("green");
    expect(h2.node.status.mock.calls[0][0].text).not.toContain("fast");
    h2.close();
  });

  it("emits periodic predictions via node.send (not captured send), honors lookAhead, isolates nested mutation, pauses at 1h showing correctedMean, and resets on reconnect", () => {
    jest.useFakeTimers();
    const { node, sendInput, close } = createHarness({
      predictInterval: 600, // 10 min
      lookAhead: 120,
    });

    const r1 = sendInput({ _msgid: "m1", payload: 20, topic: "t" });
    expect(r1.send).toHaveBeenCalledTimes(1);

    jest.advanceTimersByTime(600000); // t=10m
    expect(node.send).toHaveBeenCalledTimes(1);
    expect(r1.send).toHaveBeenCalledTimes(1); // captured send NOT reused after done()

    const nestedMsg = {
      _msgid: "m2",
      payload: 22,
      topic: "t",
      meta: { tags: ["orig"], count: 0 },
    };
    const r2 = sendInput(nestedMsg);
    expect(r2.send).toHaveBeenCalledTimes(1);
    const directOut = r2.send.mock.calls[0][0][0];
    // Mutate nested object on direct output (simulates downstream Function node)
    directOut.meta.tags.push("mutated");
    directOut.meta.count = 999;

    // Last corrected temp (at t=10m) is ~21.33, whereas lookAhead (+2m) shifts directOut higher
    const lastCorrectedTemp = directOut.payload - directOut.rate * 2;
    expect(directOut.payload).toBeGreaterThan(lastCorrectedTemp);

    jest.advanceTimersByTime(600000); // t=20m
    expect(node.send).toHaveBeenCalledTimes(2);
    expect(r2.send).toHaveBeenCalledTimes(1);
    const predOut = node.send.mock.calls[1][0][0];
    expect(predOut._msgid).toBeDefined();
    expect(predOut._msgid).not.toBe("m2");
    expect(predOut.meta).toEqual({ tags: ["orig"], count: 0 });
    expect(node.status).toHaveBeenLastCalledWith(
      expect.objectContaining({ shape: "ring" })
    );

    // Advance past 1h since last measurement (t=10m -> t=70m)
    jest.advanceTimersByTime(5 * 600000); // t=70m (dt = 3600s >= maxPredictGap)
    expect(node.status).toHaveBeenLastCalledWith(
      expect.objectContaining({
        fill: "yellow",
        shape: "ring",
        text: `Stale (last ${lastCorrectedTemp.toFixed(2)} °C)`,
      })
    );
    const sendCountAtStale = node.send.mock.calls.length;
    jest.advanceTimersByTime(1200000); // no further extrapolation while stale
    expect(node.send).toHaveBeenCalledTimes(sendCountAtStale);

    // Reconnect after stale gap re-initializes cleanly (no rate sign inversion)
    const r3 = sendInput({ _msgid: "m3", payload: 19.5, topic: "t" });
    const resetOut = r3.send.mock.calls[0][0][0];
    expect(resetOut.payload).toBeCloseTo(19.5, 10);
    expect(resetOut.rate).toBe(0);
    expect(resetOut.slowConfidence).toBe(0);
    close();
  });

  it("calls done(err) on input errors and node.error on timer errors without throwing", () => {
    jest.useFakeTimers();
    const { node, sendInput, close } = createHarness({ predictInterval: 60 });

    sendInput({ payload: 20 });
    jest.spyOn(IMMFilter.prototype, "step").mockImplementationOnce(() => {
      throw new RangeError("step boom");
    });
    const failedInput = sendInput({ payload: 21 });
    expect(failedInput.done).toHaveBeenCalledTimes(1);
    expect(failedInput.done.mock.calls[0][0]).toBeInstanceOf(RangeError);
    expect(node.status).toHaveBeenLastCalledWith({
      fill: "red",
      shape: "dot",
      text: "Filter error",
    });

    // Re-arm timer, then force predict() to throw on timer tick
    sendInput({ payload: 20.2 });
    jest.spyOn(IMMFilter.prototype, "predict").mockImplementationOnce(() => {
      throw new RangeError("predict boom");
    });
    expect(() => jest.advanceTimersByTime(60000)).not.toThrow();
    expect(node.error).toHaveBeenCalledTimes(1);
    expect(node.status).toHaveBeenLastCalledWith({
      fill: "red",
      shape: "dot",
      text: "Prediction error",
    });
    close();
  });

  it("clears timers and resets status on node close", () => {
    jest.useFakeTimers();
    const { node, sendInput, close } = createHarness({ predictInterval: 60 });

    const { send } = sendInput({ payload: 20 });
    expect(send).toHaveBeenCalledTimes(1);

    close();
    expect(node.status).toHaveBeenLastCalledWith({});

    jest.advanceTimersByTime(180000);
    expect(send).toHaveBeenCalledTimes(1);
    expect(node.send).not.toHaveBeenCalled();
  });

  it("validates kalman-temp.html editor validators, non-mutating migration, and examples/OpenWeatherMap.json", () => {
    const { def, RED, elements } = loadEditorDefinition();
    expect(def).toBeDefined();

    // Validators
    expect(def.defaults.R.validate("0.2")).toBe(true);
    expect(def.defaults.R.validate("0")).toBe(false);
    expect(def.defaults.R.validate("-1")).toBe(false);
    expect(def.defaults.R.validate("")).toBe(false);
    expect(def.defaults.R.validate(1e7)).toBe(false);

    expect(def.defaults.Q.validate("0.001")).toBe(true);
    expect(def.defaults.Q.validate("0")).toBe(false);
    expect(def.defaults.Q.validate("abc")).toBe(false);
    expect(def.defaults.Q.validate(1e7)).toBe(false);

    expect(def.defaults.predictInterval.validate("1")).toBe(true);
    expect(def.defaults.predictInterval.validate("86400")).toBe(true);
    expect(def.defaults.predictInterval.validate("86401")).toBe(false);
    expect(def.defaults.predictInterval.validate("0")).toBe(false);
    expect(def.defaults.predictInterval.validate("0.5")).toBe(false);

    expect(def.defaults.lookAhead.required).toBe(false);
    expect(def.defaults.lookAhead.validate(undefined)).toBe(true);
    expect(def.defaults.lookAhead.validate("0")).toBe(true);
    expect(def.defaults.lookAhead.validate("86400")).toBe(true);
    expect(def.defaults.lookAhead.validate("86401")).toBe(false);
    expect(def.defaults.lookAhead.validate("")).toBe(false);
    expect(def.defaults.lookAhead.validate("-1")).toBe(false);

    expect(def.defaults.fastQFactor.required).toBe(false);
    expect(def.defaults.fastQFactor.validate(undefined)).toBe(true);
    expect(def.defaults.fastQFactor.validate("")).toBe(false);
    expect(def.defaults.fastQFactor.validate("   ")).toBe(false);
    expect(def.defaults.fastQFactor.validate(null)).toBe(false);
    expect(def.defaults.fastQFactor.validate("0.5")).toBe(false);
    expect(def.defaults.fastQFactor.validate("1")).toBe(true);
    expect(def.defaults.fastQFactor.validate("10")).toBe(true);
    expect(def.defaults.fastQFactor.validate("1000001")).toBe(false);

    // Upgraded node migration does NOT mutate `this.fastQFactor`
    const legacyNode: any = { fastQFactor: undefined };
    def.oneditprepare.call(legacyNode);
    expect(legacyNode.fastQFactor).toBeUndefined();
    expect(elements["#node-input-fastQFactor"].val).toHaveBeenCalledWith("1");
    expect(RED.notify).toHaveBeenCalledWith(
      expect.stringContaining("defaulted to 1"),
      "info"
    );

    // Blank defaults backfilled
    expect(elements["#node-input-R"].val).toHaveBeenCalledWith("0.2");
    expect(elements["#node-input-Q"].val).toHaveBeenCalledWith("0.001");
    expect(elements["#node-input-predictInterval"].val).toHaveBeenCalledWith(
      "60"
    );
    expect(elements["#node-input-lookAhead"].val).toHaveBeenCalledWith("0");

    // Existing node with fastQFactor keeps its value without notification
    RED.notify.mockClear();
    const currentNode: any = { fastQFactor: 10 };
    def.oneditprepare.call(currentNode);
    expect(currentNode.fastQFactor).toBe(10);
    expect(RED.notify).not.toHaveBeenCalled();

    // oneditsave backfills blank fastQFactor/lookAhead to documented defaults
    elements["#node-input-fastQFactor"].val("");
    elements["#node-input-lookAhead"].val("   ");
    def.oneditsave.call({});
    expect(elements["#node-input-fastQFactor"].val()).toBe("10");
    expect(elements["#node-input-lookAhead"].val()).toBe("0");

    // oneditsave preserves explicit values
    elements["#node-input-fastQFactor"].val("1");
    elements["#node-input-lookAhead"].val("30");
    def.oneditsave.call({});
    expect(elements["#node-input-fastQFactor"].val()).toBe("1");
    expect(elements["#node-input-lookAhead"].val()).toBe("30");

    // OpenWeatherMap example passes every validator with IMM enabled
    const exampleNode = (openWeatherExample as any[]).find(
      (n) => n.type === "kalman-temp"
    );
    expect(exampleNode).toBeDefined();
    expect(exampleNode.fastQFactor).toBe(10);
    for (const [key, spec] of Object.entries<any>(def.defaults)) {
      if (typeof spec.validate === "function") {
        expect(spec.validate(exampleNode[key])).toBe(true);
      }
    }
  });

  it("works on Node 10 / Node-RED 0.19.x without global.performance, send, or done, and has no globalThis", () => {
    const src = fs.readFileSync(
      path.resolve(__dirname, "./kalman-temp.ts"),
      "utf8"
    );
    expect(src).not.toContain("globalThis");

    const origPerfDesc = Object.getOwnPropertyDescriptor(global, "performance");
    try {
      Object.defineProperty(global, "performance", {
        value: undefined,
        configurable: true,
        writable: true,
      });
      const { node, handlers, close } = createHarness();
      handlers.input({ payload: 21.5 }, undefined, undefined);
      expect(node.error).not.toHaveBeenCalled();
      expect(node.send).toHaveBeenCalledTimes(1);
      expect(node.send.mock.calls[0][0][0].payload).toBeCloseTo(21.5, 10);
      close();
    } finally {
      if (origPerfDesc) {
        Object.defineProperty(global, "performance", origPerfDesc);
      }
    }
  });
});
