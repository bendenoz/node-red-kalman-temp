import fs from "fs";
import path from "path";
import vm from "vm";
import {
  KalmanTempNodeDef,
  DEFAULT_MAX_PREDICT_GAP_SEC,
  parseConfigNumber,
} from "./kalman-temp";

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

  return { RED, node, sendInput, close };
}

function loadEditorDefinition() {
  const html = fs.readFileSync(
    path.resolve(__dirname, "../kalman-temp.html"),
    "utf8"
  );
  const match = html.match(/<script type="text\/javascript">([\s\S]*?)<\/script>/);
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
    expect(typeof nodeModule.parseConfigNumber).toBe("function");
    expect(parseConfigNumber("", 0.2, { minExclusive: 0 })).toBe(0.2);
    expect(parseConfigNumber("0", 0.2, { minExclusive: 0 })).toBe(0.2);
    expect(parseConfigNumber("0", 0, { minInclusive: 0 })).toBe(0);
    expect(parseConfigNumber("1.5", 0.2, { minExclusive: 0 })).toBe(1.5);
  });

  it("initializes cleanly without double-updating, outputs payload/rate/slowConfidence/topic, sets status, and calls done()", () => {
    jest.useFakeTimers();
    jest.setSystemTime(new Date("2026-01-01T00:00:00Z"));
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
    jest.setSystemTime(new Date("2026-01-01T00:00:00Z"));
    const { node, sendInput, close } = createHarness();

    sendInput({ payload: 20, topic: "room" });
    let lastOut: any;
    for (let i = 1; i <= 30; i++) {
      jest.setSystemTime(new Date(Date.parse("2026-01-01T00:00:00Z") + i * 60000));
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

  it("handles string/empty/invalid config fields safely and defaults missing fastQFactor to 1", () => {
    jest.useFakeTimers();
    jest.setSystemTime(new Date("2026-01-01T00:00:00Z"));
    const { node, sendInput, close } = createHarness({
      R: "",
      Q: "-5",
      predictInterval: "0",
      lookAhead: "",
      fastQFactor: undefined,
    });

    const { send, done } = sendInput({ payload: "22.5" });
    expect(done).toHaveBeenCalledTimes(1);
    const out = send.mock.calls[0][0][0];
    expect(out.payload).toBeCloseTo(22.5, 10);
    expect(out.rate).toBe(0);
    // Single-mode (fastQFactor=1) shows green status without "slow"/"fast" tag
    const statusCall = node.status.mock.calls[0][0];
    expect(statusCall.fill).toBe("green");
    expect(statusCall.text).not.toContain("slow");
    expect(statusCall.text).not.toContain("fast");
    close();
  });

  it("emits periodic predictions with fresh _msgid, honors lookAhead, pauses after maxPredictGap, and resumes on next reading", () => {
    jest.useFakeTimers();
    jest.setSystemTime(new Date("2026-01-01T00:00:00Z"));
    const { node, sendInput, close } = createHarness({
      predictInterval: 60,
      lookAhead: 120,
      maxPredictGap: 150,
    });

    const r1 = sendInput({ _msgid: "m1", payload: 20, topic: "t" });
    jest.advanceTimersByTime(60000);
    sendInput({ _msgid: "m2", payload: 21, topic: "t" });
    const latestSend = r1.send;

    // Input m2 emits directly; advancing 60s triggers periodic prediction using m2's nodeSend
    const r2 = sendInput({ _msgid: "m2b", payload: 22, topic: "t" });
    expect(r2.send).toHaveBeenCalledTimes(1);
    const directOut = r2.send.mock.calls[0][0][0];
    expect(directOut.payload).toBeGreaterThan(20); // lookAhead extrapolates upward

    jest.advanceTimersByTime(60000); // dt=60s < 150s -> prediction emitted
    expect(r2.send).toHaveBeenCalledTimes(2);
    const predOut1 = r2.send.mock.calls[1][0][0];
    expect(predOut1._msgid).toBeDefined();
    expect(predOut1._msgid).not.toBe("m2b");
    expect(predOut1.payload).toBeGreaterThan(directOut.payload);
    expect(node.status).toHaveBeenLastCalledWith(
      expect.objectContaining({ shape: "ring" })
    );

    jest.advanceTimersByTime(60000); // dt=120s < 150s -> prediction emitted
    expect(r2.send).toHaveBeenCalledTimes(3);

    jest.advanceTimersByTime(60000); // dt=180s >= 150s -> stale pause
    expect(r2.send).toHaveBeenCalledTimes(3);
    expect(node.status).toHaveBeenLastCalledWith(
      expect.objectContaining({
        fill: "yellow",
        shape: "ring",
        text: expect.stringMatching(/^Stale \(last /),
      })
    );

    // No further predictions while stale
    jest.advanceTimersByTime(120000);
    expect(r2.send).toHaveBeenCalledTimes(3);
    expect(latestSend).toHaveBeenCalled();

    // Resumes on next valid measurement
    const r3 = sendInput({ _msgid: "m3", payload: 23, topic: "t" });
    expect(r3.send).toHaveBeenCalledTimes(1);
    jest.advanceTimersByTime(60000);
    expect(r3.send).toHaveBeenCalledTimes(2);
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
  });

  it("validates kalman-temp.html editor validators and fastQFactor migration", () => {
    const { def, RED, elements } = loadEditorDefinition();
    expect(def).toBeDefined();

    // Validators
    expect(def.defaults.R.validate("0.2")).toBe(true);
    expect(def.defaults.R.validate("0")).toBe(false);
    expect(def.defaults.R.validate("-1")).toBe(false);
    expect(def.defaults.R.validate("")).toBe(false);

    expect(def.defaults.Q.validate("0.001")).toBe(true);
    expect(def.defaults.Q.validate("0")).toBe(false);
    expect(def.defaults.Q.validate("abc")).toBe(false);

    expect(def.defaults.predictInterval.validate("1")).toBe(true);
    expect(def.defaults.predictInterval.validate("0")).toBe(false);
    expect(def.defaults.predictInterval.validate("0.5")).toBe(false);

    expect(def.defaults.lookAhead.validate("0")).toBe(true);
    expect(def.defaults.lookAhead.validate("30")).toBe(true);
    expect(def.defaults.lookAhead.validate("-1")).toBe(false);

    expect(def.defaults.fastQFactor.validate("")).toBe(true);
    expect(def.defaults.fastQFactor.validate("10")).toBe(true);
    expect(def.defaults.fastQFactor.validate("0")).toBe(false);
    expect(def.defaults.fastQFactor.validate("-2")).toBe(false);

    // Upgraded node migration (fastQFactor === undefined -> 1 + notify)
    const legacyNode: any = { fastQFactor: undefined };
    def.oneditprepare.call(legacyNode);
    expect(legacyNode.fastQFactor).toBe(1);
    expect(elements["#node-input-fastQFactor"].val).toHaveBeenCalledWith(1);
    expect(RED.notify).toHaveBeenCalledWith(
      expect.stringContaining("defaulted to 1"),
      "info"
    );

    // Blank defaults backfilled
    expect(elements["#node-input-R"].val).toHaveBeenCalledWith("0.2");
    expect(elements["#node-input-Q"].val).toHaveBeenCalledWith("0.001");
    expect(elements["#node-input-predictInterval"].val).toHaveBeenCalledWith("60");
    expect(elements["#node-input-lookAhead"].val).toHaveBeenCalledWith("0");

    // Existing node with fastQFactor keeps its value without notification
    RED.notify.mockClear();
    const currentNode: any = { fastQFactor: 10 };
    def.oneditprepare.call(currentNode);
    expect(currentNode.fastQFactor).toBe(10);
    expect(RED.notify).not.toHaveBeenCalled();
  });
});
