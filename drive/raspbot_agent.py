#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Raspbot 에이전트 — 로봇에서 실행해 두는 프로그램

PC의 Raspbot Studio가 보내는 모델을 받아 저장하고, 시작/정지 명령에 따라 자율주행합니다.

실행 (로봇의 Jupyter Lab 터미널에서):
    python3 raspbot_agent.py
끝낼 때: Ctrl+C

주행 시작 후 RUN_SECONDS초가 지나면 멈춥니다. 시작할 때와 멈출 때 부저가 울립니다.

주의: 카메라를 쓰는 다른 노트북(데이터 수집, 자율주행)은 먼저 종료하세요.
"""
import base64, collections, json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import cv2
import onnxruntime as ort

PORT = 8765
MODEL_DIR = "studio_model"            # 받은 모델을 저장하는 폴더 (다음에 켤 때 다시 읽음)
CAMERA_INDEX = 0
CAM_W, CAM_H, CAM_FPS = 640, 480, 30
CAMERA_STALE_S = 0.5

RUN_SECONDS = 18.0       # 주행 시작 후 이 시간(초)이 지나면 정지
BEEP_START_S = 0.5       # 시작 부저 (초, 0 = 끔)
BEEP_END_S = 1.0         # 정지 부저 (초, 0 = 끔)

FORWARD, RIGHT, LEFT, STOP, ARC_LEFT, ARC_RIGHT, REVERSE = 0, 1, 2, 3, 4, 5, 6
ACTION_NAMES = ["전진", "우회전", "좌회전", "정지", "완만한 좌", "완만한 우", "후진"]


class Robot:
    """모터 0, 1 = 왼쪽 / 2, 3 = 오른쪽"""

    def __init__(self):
        from Raspbot_Lib import Raspbot
        self.bot = Raspbot()
        self.lock = threading.RLock()
        self.stop()
        try:
            with self.lock:
                self.bot.Ctrl_Ulatist_Switch(1)
        except Exception as e:
            print("초음파 센서 켜기 실패:", e)

    def set_wheels(self, left, right):
        left = int(max(-255, min(255, left)))
        right = int(max(-255, min(255, right)))
        with self.lock:
            self.bot.Ctrl_Muto(0, left)
            self.bot.Ctrl_Muto(1, left)
            self.bot.Ctrl_Muto(2, right)
            self.bot.Ctrl_Muto(3, right)

    def stop(self):
        for _ in range(2):
            try:
                self.set_wheels(0, 0)
            except Exception as e:
                print("모터 정지 명령 실패:", e)

    def set_camera(self, pan, tilt):
        with self.lock:
            self.bot.Ctrl_Servo(1, int(max(0, min(180, pan))))
            self.bot.Ctrl_Servo(2, int(max(0, min(110, tilt))))

    def read_ultrasonic(self):
        try:
            with self.lock:
                high = self.bot.read_data_array(0x1b, 1)[0]
                low = self.bot.read_data_array(0x1a, 1)[0]
            return (int(high) << 8) | int(low)
        except Exception:
            return -1

    def beep(self, seconds=1.0):
        def run():
            try:
                with self.lock:
                    self.bot.Ctrl_BEEP_Switch(1)
                time.sleep(seconds)
            except Exception as e:
                print("부저 오류:", e)
            finally:
                try:
                    with self.lock:
                        self.bot.Ctrl_BEEP_Switch(0)
                except Exception:
                    pass
        threading.Thread(target=run, daemon=True).start()

    def close(self):
        self.stop()
        try:
            with self.lock:
                self.bot.Ctrl_Ulatist_Switch(0)
        except Exception:
            pass


class Camera:
    def __init__(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError("카메라를 열 수 없습니다. 다른 노트북 커널이 카메라를 쓰고 있지 않은지 확인하세요.")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
        self.lock = threading.Lock()
        self.frame, self.t = None, 0.0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        t_end = time.time() + 3.0
        while self.latest()[0] is None and time.time() < t_end:
            time.sleep(0.05)
        if self.latest()[0] is None:
            self.close()
            raise RuntimeError("카메라는 열렸지만 영상이 들어오지 않습니다.")

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.t = frame, time.time()
            else:
                time.sleep(0.01)

    def latest(self):
        with self.lock:
            return self.frame, self.t

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


class Agent:
    def __init__(self):
        self.robot = Robot()
        self.camera = Camera()
        self.lock = threading.RLock()
        self.logs = collections.deque(maxlen=12)

        self.session = None
        self.info = None
        self.period = 1.0 / 30
        self.stack, self.ultra_median, self.use_ultra = 5, 3, False
        self.img_w = self.img_h = 32
        self.ultra_max = 1000
        self.class_actions = []
        self.wheels = {}

        self.driving = False
        self.end_reason = ""
        self.run_t0 = 0.0
        self.opts = dict(prob_smooth=1, max_run_s=60, safety_stop_mm=0, heartbeat_s=1.5)
        self.last_seen = time.time()
        self._reset_history()

        self.action, self.probs, self.distance = STOP, None, -1
        self.infer_ms, self.overruns, self.camera_ok = 0.0, 0, True
        self.counts, self.ticks, self.infer_sum, self.infer_max = {}, 0, 0.0, 0.0
        self.summary = ""

        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        self._load_saved()

    def log(self, msg):
        line = time.strftime("%H:%M:%S ") + msg
        self.logs.append(line)
        print(line, flush=True)

    def _reset_history(self):
        self.frames = collections.deque(maxlen=self.stack)
        self.ultra_clean = collections.deque(maxlen=max(1, self.ultra_median))
        self.ultra_hist = collections.deque(maxlen=self.stack)
        self.probs_hist = collections.deque(maxlen=max(1, int(self.opts.get("prob_smooth", 1))))
        self.last_valid = None

    # ---------------- 모델 ----------------
    def _load_saved(self):
        try:
            with open(os.path.join(MODEL_DIR, "model.json"), encoding="utf-8") as f:
                info = json.load(f)
            with open(os.path.join(MODEL_DIR, "model.onnx"), "rb") as f:
                self.set_model(info, f.read(), save=False)
            self.log("저장되어 있던 모델을 읽었습니다")
        except FileNotFoundError:
            self.log("저장된 모델이 없습니다 — PC에서 모델을 보내 주세요")
        except Exception as e:
            self.log(f"저장된 모델을 읽지 못했습니다: {e!r}")

    def set_model(self, info, onnx_bytes, save=True):
        with self.lock:
            if self.driving:
                raise RuntimeError("주행 중에는 모델을 바꿀 수 없습니다. 먼저 정지하세요.")
            rec, pre = info["must_match_when_driving"], info["preprocessing"]
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            session = ort.InferenceSession(onnx_bytes, sess_options=opts, providers=["CPUExecutionProvider"])
            stack = int(pre["stack"])
            shape = session.get_inputs()[0].shape
            if list(shape[1:]) != [stack * 3, rec["img_h"], rec["img_w"]]:
                raise RuntimeError(f"모델 입력 {shape} 이 model.json의 설정과 맞지 않습니다.")
            class_actions = [int(c["action_id"]) for c in info["output"]["classes"]]
            f, to, ti = rec["speed_forward"], rec["turn_outer"], rec["turn_inner"]
            wheels = {FORWARD: (f, f), RIGHT: (to, ti), LEFT: (ti, to), STOP: (0, 0)}
            if rec.get("arc_outer") is not None and rec.get("arc_inner") is not None:
                wheels[ARC_LEFT] = (rec["arc_inner"], rec["arc_outer"])
                wheels[ARC_RIGHT] = (rec["arc_outer"], rec["arc_inner"])
            if rec.get("speed_reverse") is not None:
                wheels[REVERSE] = (-rec["speed_reverse"], -rec["speed_reverse"])
            missing = [ACTION_NAMES[a] for a in class_actions if a not in wheels]
            if missing:
                raise RuntimeError("model.json에 바퀴 속도가 없는 행동이 있습니다: " + ", ".join(missing))

            self.session, self.info = session, info
            self.period = 1.0 / float(rec["control_hz"])
            self.stack, self.use_ultra = stack, bool(pre["use_ultrasonic"])
            self.ultra_median, self.ultra_max = max(1, int(pre["ultra_median"])), pre["ultra_max_mm"]
            self.img_w, self.img_h = int(rec["img_w"]), int(rec["img_h"])
            self.class_actions, self.wheels = class_actions, wheels
            self._reset_history()
            self.robot.set_camera(rec["camera_pan"], rec["camera_tilt"])
            if save:
                os.makedirs(MODEL_DIR, exist_ok=True)
                with open(os.path.join(MODEL_DIR, "model.onnx"), "wb") as fh:
                    fh.write(onnx_bytes)
                with open(os.path.join(MODEL_DIR, "model.json"), "w", encoding="utf-8") as fh:
                    json.dump(info, fh, ensure_ascii=False, indent=2)
        self.log("모델 적용: " + str(info.get("name") or info.get("created")) + " — 출력 "
                 + ", ".join(ACTION_NAMES[a] for a in class_actions)
                 + f" · {rec['control_hz']}Hz · 카메라 {rec['camera_pan']}/{rec['camera_tilt']} · 전진 {rec['speed_forward']}")

    # ---------------- 시작 / 정지 ----------------
    def start(self, opts):
        with self.lock:
            if self.session is None:
                raise RuntimeError("모델이 없습니다.")
            if self.driving:
                raise RuntimeError("이미 주행 중입니다.")
            if not self.camera_ok or len(self.frames) < self.stack:
                raise RuntimeError("카메라 영상이 아직 준비되지 않았습니다. 잠시 뒤 다시 시도하세요.")
            for k in self.opts:
                if k in opts:
                    self.opts[k] = float(opts[k])
            self.probs_hist = collections.deque(maxlen=max(1, int(self.opts["prob_smooth"])))
            self.counts, self.ticks, self.infer_sum, self.infer_max, self.overruns = {}, 0, 0.0, 0.0, 0
            self.end_reason, self.summary = "", ""
            self.last_seen = time.time()
            self.run_t0 = time.time()
            self.driving = True
        if BEEP_START_S > 0:
            self.robot.beep(BEEP_START_S)
        self.log(f"주행 시작 ({RUN_SECONDS:.0f}초 뒤 정지)")

    def stop(self, reason="정지"):
        with self.lock:
            was = self.driving
            self.driving = False
        try:
            self.robot.stop()
        except Exception:
            pass
        if was:
            self.end_reason = reason
            n = max(1, self.ticks)
            ratio = " · ".join(f"{ACTION_NAMES[a]} {c * 100 // n}%" for a, c in sorted(self.counts.items()))
            self.summary = (f"{time.time() - self.run_t0:.1f}초, {self.ticks}회 추론 ({ratio}) · 추론 평균 "
                            f"{self.infer_sum / n:.1f}ms / 최대 {self.infer_max:.1f}ms · 주기 지연 {self.overruns}회")
            self.log(f"정지: {reason} — {self.summary}")

    # ---------------- 메인 루프 ----------------
    def _preprocess(self, frame):
        img = cv2.resize(frame, (self.img_w, self.img_h), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(img.transpose(2, 0, 1))

    def _infer(self):
        frames = list(self.frames)
        frames = [frames[0]] * (self.stack - len(frames)) + frames
        feed = {"image": np.concatenate(frames)[None].astype(np.float32)}
        if self.use_ultra:
            u = list(self.ultra_hist)
            u = [u[0]] * (self.stack - len(u)) + u
            feed["ultrasonic"] = np.asarray(u, dtype=np.float32)[None]
        return self.session.run(["probs"], feed)[0][0]

    def _loop(self):
        next_t = time.perf_counter()
        try:
            while self.running:
                now = time.time()
                with self.lock:
                    frame, t_frame = self.camera.latest()
                    camera_ok = frame is not None and (now - t_frame) < CAMERA_STALE_S
                    self.camera_ok = camera_ok
                    raw = self.robot.read_ultrasonic()
                    if raw > 0:
                        self.last_valid = float(raw)
                    value = self.last_valid if self.last_valid is not None else float(self.ultra_max)
                    self.ultra_clean.append(value)
                    distance = float(np.median(self.ultra_clean))
                    self.ultra_hist.append(distance)
                    self.distance = distance if self.last_valid is not None else -1
                    if camera_ok:
                        self.frames.append(self._preprocess(frame))

                    action, probs, infer_ms = STOP, None, 0.0
                    if self.driving:
                        o = self.opts
                        if RUN_SECONDS > 0 and now - self.run_t0 >= RUN_SECONDS:
                            self.stop(f"{RUN_SECONDS:.0f}초 완료")
                            if BEEP_END_S > 0:
                                self.robot.beep(BEEP_END_S)
                        elif not camera_ok:
                            self.stop("카메라 프레임 없음")
                        elif o["heartbeat_s"] > 0 and now - self.last_seen > o["heartbeat_s"]:
                            self.stop("PC와의 연결이 끊김")
                        elif o["max_run_s"] > 0 and now - self.run_t0 > o["max_run_s"]:
                            self.stop(f"최대 주행 시간 {o['max_run_s']:.0f}초")
                        elif o["safety_stop_mm"] > 0 and self.last_valid is not None and distance < o["safety_stop_mm"]:
                            self.stop(f"정면 {distance:.0f}mm — 안전거리 안")
                        else:
                            t1 = time.perf_counter()
                            self.probs_hist.append(self._infer())
                            probs = np.mean(self.probs_hist, axis=0)
                            infer_ms = (time.perf_counter() - t1) * 1000.0
                            action = self.class_actions[int(probs.argmax())]
                    if self.driving:
                        self.robot.set_wheels(*self.wheels[action])
                        self.counts[action] = self.counts.get(action, 0) + 1
                        self.ticks += 1
                        self.infer_sum += infer_ms
                        self.infer_max = max(self.infer_max, infer_ms)
                    else:
                        action = STOP
                        self.robot.set_wheels(0, 0)
                    self.action, self.probs, self.infer_ms = action, probs, infer_ms
                    period = self.period

                next_t += period
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    if self.driving:
                        self.overruns += 1
                    next_t = time.perf_counter()
        except Exception as e:
            self.driving = False
            self.log(f"제어 루프 오류로 정지: {e!r}")
        finally:
            self.robot.stop()

    def status(self):
        self.last_seen = time.time()
        info = self.info
        probs = None
        if self.probs is not None:
            probs = [[ACTION_NAMES[a], round(float(p), 3)] for a, p in zip(self.class_actions, self.probs)]
        return dict(ok=True, has_model=self.session is not None,
                    model=(info.get("name") or info.get("created")) if info else None,
                    classes=[ACTION_NAMES[a] for a in self.class_actions],
                    driving=self.driving, elapsed=round(time.time() - self.run_t0, 1) if self.driving else 0,
                    action=ACTION_NAMES[self.action], probs=probs, distance=round(self.distance),
                    infer_ms=round(self.infer_ms, 1), overruns=self.overruns, camera_ok=self.camera_ok,
                    end_reason=self.end_reason, summary=self.summary, logs=list(self.logs)[::-1])

    def close(self):
        self.stop("에이전트 종료")
        self.running = False
        self.thread.join(timeout=1.0)
        self.robot.close()
        self.camera.close()


AGENT = None


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n).decode("utf-8")) if n else {}

    def do_GET(self):
        if self.path.split("?")[0] == "/status":
            self._send(200, AGENT.status())
        else:
            self._send(404, dict(ok=False, error="not found"))

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            if path == "/model":
                d = self._body()
                AGENT.set_model(d["info"], base64.b64decode(d["onnx_b64"]))
                self._send(200, AGENT.status())
            elif path == "/start":
                AGENT.start(self._body())
                self._send(200, AGENT.status())
            elif path == "/stop":
                AGENT.stop("PC에서 정지")
                self._send(200, AGENT.status())
            else:
                self._send(404, dict(ok=False, error="not found"))
        except Exception as e:
            self._send(400, dict(ok=False, error=str(e)))

    def log_message(self, fmt, *args):
        pass


def main():
    global AGENT
    try:
        AGENT = Agent()
    except Exception as e:
        print("시작 실패:", e)
        sys.exit(1)
    try:
        import signal
        signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))   # 터미널을 닫아도 모터를 세우고 끝냄
    except Exception:
        pass
    try:
        server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    except OSError:
        AGENT.close()
        print(f"포트 {PORT}을 열 수 없습니다. 에이전트가 이미 실행 중인지 확인하세요.")
        sys.exit(1)
    print(f"Raspbot 에이전트 실행 중 — 포트 {PORT}.  PC의 Raspbot Studio에서 이 로봇의 주소를 입력하세요.  종료: Ctrl+C", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        AGENT.close()
        server.server_close()
        print("종료: 모터 정지, 카메라 해제")


if __name__ == "__main__":
    main()
