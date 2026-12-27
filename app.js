"use strict";

const app = document.getElementById("app");
const size = 16;
const styles = ["regular", "whisper"];
const labels = ["실제 사람의 일반적인 발화", "실제 사람의 속삭이는 발화"];
const csvFields = [
  "evaluator_id", "dataset_id", "presentation_order", "clip_id", "predicted_style",
  "naturalness_score", "audio_duration_seconds", "response_time_seconds",
  "playback_count", "timestamp",
];

let dataset;
let session;
let storageKey;
let savedValue;

function show(template) {
  app.querySelectorAll("audio").forEach((player) => player.pause());
  app.replaceChildren(document.getElementById(template).content.cloneNode(true));
  app.setAttribute("aria-busy", "false");
  app.querySelector("h1[tabindex]")?.focus();
  window.scrollTo(0, 0);
}

function keyFor(id) {
  return JSON.stringify(["tts-mos-blind-v1", dataset.dataset_id, id]);
}

function shuffledOrder(id) {
  // FNV-1a seed and a fixed 32-bit generator keep Fisher–Yates reproducible.
  let state = 2166136261;
  for (const byte of new TextEncoder().encode(id)) {
    state = Math.imul(state ^ byte, 16777619);
  }
  const order = dataset.samples.map((_, index) => index);
  for (let i = order.length - 1; i > 0; i--) {
    state = (state + 0x6d2b79f5) | 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value ^= value + Math.imul(value ^ (value >>> 7), 61 | value);
    const random = ((value ^ (value >>> 14)) >>> 0) / 4294967296;
    const j = Math.floor(random * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  return order;
}

function save(next) {
  if (localStorage.getItem(storageKey) !== savedValue) {
    throw new Error("다른 탭에서 평가 기록이 변경됐습니다. 이 페이지를 새로고침한 뒤 재개해 주세요.");
  }
  const serialized = JSON.stringify(next);
  localStorage.setItem(storageKey, serialized);
  savedValue = serialized;
  session = next;
}

function storageError(error) {
  return error.name === "Error" ? error.message :
    "평가 기록을 저장할 수 없습니다. 브라우저의 사이트 저장소 설정을 확인해 주세요.";
}

function newPlayer(info, label, status, onComplete, onPlay = () => {}) {
  const player = document.createElement("audio");
  player.controls = true;
  player.preload = "metadata";
  player.setAttribute("controlslist", "nodownload noplaybackrate noremoteplayback");
  player.disableRemotePlayback = true;
  player.setAttribute("aria-label", label);
  player.src = info.path;

  let startedFromBeginning = false;
  let qualified = false;
  let playedFor = 0;
  let playingSince = null;
  const tolerance = 0.04;

  function stopClock() {
    if (playingSince !== null) {
      playedFor += (performance.now() - playingSince) / 1000;
      playingSince = null;
    }
  }

  player.addEventListener("play", () => {
    app.querySelectorAll("audio").forEach((other) => {
      if (other !== player) other.pause();
    });
    onPlay();
  });
  player.addEventListener("playing", () => {
    if (player.seeking) return;
    if (player.currentTime <= tolerance) startedFromBeginning = true;
    playingSince ??= performance.now();
  });
  player.addEventListener("pause", stopClock);
  player.addEventListener("waiting", stopClock);
  player.addEventListener("seeking", () => {
    startedFromBeginning = false;
    playedFor = 0;
    playingSince = null;
  });
  player.addEventListener("seeked", () => {
    if (!player.paused && player.currentTime <= tolerance) {
      startedFromBeginning = true;
      playingSince ??= performance.now();
    }
  });
  player.addEventListener("ratechange", () => {
    if (player.playbackRate !== 1 || player.defaultPlaybackRate !== 1) {
      startedFromBeginning = false;
      player.defaultPlaybackRate = 1;
      player.playbackRate = 1;
    }
  });
  player.addEventListener("ended", () => {
    stopClock();
    const { played, duration } = player;
    let covered = 0;
    for (let index = 0; index < played.length; index++) {
      if (played.start(index) > covered + tolerance) break;
      covered = Math.max(covered, played.end(index));
    }
    if (startedFromBeginning && Number.isFinite(duration) && covered >= duration - tolerance
        && playedFor >= duration - 0.2) {
      qualified = onComplete();
    } else if (!qualified) {
      status.textContent = "재생 위치를 건너뛰지 않고 처음부터 끝까지 들어 주세요.";
    }
    startedFromBeginning = false;
    playedFor = 0;
  });
  player.addEventListener("error", () => {
    status.textContent = "음성을 불러올 수 없습니다. 연결을 확인한 뒤 페이지를 새로고침해 주세요.";
  });
  return player;
}

function welcome() {
  show("welcome");
  const input = document.getElementById("evaluator-id");
  const button = document.getElementById("start-button");
  const status = document.getElementById("start-status");
  const listened = new Set();

  function updateStart() {
    const id = input.value.trim();
    try {
      const existing = id && localStorage.getItem(keyFor(id));
      button.textContent = existing ? "평가 재개" : "평가 시작";
      button.disabled = !id || (!existing && listened.size !== styles.length);
      status.textContent = existing ? "이 ID로 저장된 평가를 이어서 진행할 수 있습니다." :
        "새 평가를 시작하려면 ID를 입력하고 참고 음성 두 편을 끝까지 들어 주세요.";
    } catch (error) {
      button.disabled = true;
      status.textContent = storageError(error);
    }
  }

  styles.forEach((style, index) => {
    const card = document.createElement("div");
    const title = document.createElement("p");
    title.className = "reference-label";
    title.textContent = labels[index];
    const playbackStatus = document.createElement("p");
    playbackStatus.className = "hint";
    playbackStatus.setAttribute("role", "status");
    const player = newPlayer(dataset.references[style], labels[index], playbackStatus, () => {
      listened.add(style);
      playbackStatus.textContent = "청취 완료";
      updateStart();
      return true;
    });
    card.append(title, player, playbackStatus);
    document.getElementById("reference-grid").append(card);
  });

  input.addEventListener("input", updateStart);
  document.getElementById("start-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const id = input.value.trim();
    if (!id || button.disabled) return;
    try {
      storageKey = keyFor(id);
      savedValue = localStorage.getItem(storageKey);
      if (savedValue !== null) {
        session = JSON.parse(savedValue);
      } else {
        if (listened.size !== styles.length) return;
        save({ id, order: shuffledOrder(id), responses: [], breakTaken: false, draft: null });
      }
      route();
    } catch (error) {
      status.textContent = storageError(error);
    }
  });
  updateStart();
}

function route() {
  const count = session.responses.length;
  if (count === size) {
    complete();
  } else if (count === size / 2 && !session.breakTaken) {
    show("break");
    const button = document.getElementById("continue-button");
    button.addEventListener("click", () => {
      try {
        beginTrial({ ...session, breakTaken: true });
      } catch (error) {
        document.querySelector("#app > p").textContent = storageError(error);
      }
    });
  } else {
    beginTrial(session);
  }
}

function beginTrial(current) {
  if (!current.draft) {
    save({
      ...current,
      draft: { enteredAt: Date.now(), playbackCount: 0, listened: false, style: "", score: "" },
    });
  }
  show("trial");
  const index = session.responses.length;
  const sample = dataset.samples[session.order[index]];
  const title = `Audio ${String(index + 1).padStart(2, "0")}`;
  document.getElementById("trial-title").textContent = title;
  document.getElementById("progress-text").textContent = `${index + 1} / ${size}`;
  const progress = document.getElementById("progress");
  progress.value = index + 1;
  progress.setAttribute("aria-valuetext", `${size}개 중 ${index + 1}번째`);

  const form = document.getElementById("response-form");
  const next = document.getElementById("next-button");
  const status = document.getElementById("next-status");
  const playbackStatus = document.createElement("p");
  playbackStatus.className = "hint";
  playbackStatus.setAttribute("role", "status");

  function updateNext() {
    const { listened, style, score } = session.draft;
    next.disabled = !(listened && style && score);
    status.textContent = listened ? (next.disabled ? "두 질문에 모두 응답해 주세요." : "") :
      "음성을 처음부터 끝까지 들어 주세요.";
  }

  function updateDraft(fields) {
    try {
      save({ ...session, draft: { ...session.draft, ...fields } });
      updateNext();
      return true;
    } catch (error) {
      status.textContent = storageError(error);
      next.disabled = true;
      return false;
    }
  }

  const audio = newPlayer(sample, title, playbackStatus, () => {
    playbackStatus.textContent = "";
    return updateDraft({ listened: true });
  }, () => updateDraft({ playbackCount: session.draft.playbackCount + 1 }));
  document.getElementById("trial-audio").append(audio, playbackStatus);

  for (const input of form.querySelectorAll("input")) {
    input.checked = session.draft[input.name] === input.value;
  }
  form.addEventListener("change", (event) => {
    const input = event.target;
    if (!updateDraft({ [input.name]: input.value })) {
      for (const radio of form.querySelectorAll("input")) {
        radio.checked = session.draft[radio.name] === radio.value;
      }
    }
  });
  if (index + 1 === size) next.textContent = "평가 완료";
  updateNext();

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const { enteredAt, playbackCount, listened, style, score } = session.draft;
    if (next.disabled || !listened || !style || !score) return;
    const confirmedAt = Date.now();
    const response = {
      evaluator_id: session.id,
      dataset_id: dataset.dataset_id,
      presentation_order: index + 1,
      clip_id: sample.clip_id,
      predicted_style: style,
      naturalness_score: Number(score),
      audio_duration_seconds: sample.audio_duration_seconds.toFixed(6),
      response_time_seconds: (Math.max(0, confirmedAt - enteredAt) / 1000).toFixed(3),
      playback_count: playbackCount,
      timestamp: new Date(confirmedAt).toISOString(),
    };
    try {
      save({ ...session, responses: [...session.responses, response], draft: null });
    } catch (error) {
      status.textContent = storageError(error);
      return;
    }
    audio.pause();
    try {
      route();
    } catch (error) {
      next.disabled = true;
      status.textContent = storageError(error);
    }
  });
}

function complete() {
  show("complete");
  const uploadUrl = document.querySelector('meta[name="response-upload-url"]')?.content.trim();
  if (URL.canParse(uploadUrl)) {
    const formUrl = new URL(uploadUrl);
    if (formUrl.protocol === "https:" && !formUrl.username && !formUrl.password) {
      const uploadLink = document.getElementById("upload-link");
      uploadLink.href = formUrl.href;
      uploadLink.hidden = false;
      document.getElementById("submission-instructions").textContent =
        "CSV를 내려받은 뒤 응답 파일 제출을 눌러 새 탭에서 파일을 첨부해 주세요.";
    }
  }
  document.getElementById("download-button").addEventListener("click", () => {
    const csvCell = (value) => `"${String(value).replaceAll('"', '""')}"`;
    const lines = [csvFields.join(","), ...session.responses.map((response) =>
      csvFields.map((field) => csvCell(response[field])).join(","))];
    const file = new Blob(["\ufeff", lines.join("\r\n"), "\r\n"], { type: "text/csv;charset=utf-8" });
    const link = document.createElement("a");
    const url = URL.createObjectURL(file);
    link.href = url;
    link.download = `mos_results_${session.id}.csv`;
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
}

async function load() {
  try {
    const response = await fetch("./evaluation.json", { cache: "no-cache" });
    if (!response.ok) throw new Error("manifest");
    dataset = await response.json();
    const validAudio = (audio) => audio && typeof audio.path === "string" &&
      Number.isFinite(audio.audio_duration_seconds) && audio.audio_duration_seconds > 0;
    const clipIdFormat = /^clip_[0-9a-f]{32}$/;
    const validSample = (sample) => validAudio(sample) && clipIdFormat.test(sample.clip_id)
      && sample.path === `clips/${sample.clip_id}.wav`;
    if (dataset.kind !== "tts-mos-public-v1" || !/^[0-9a-f]{32}$/.test(dataset.dataset_id) ||
        dataset.samples?.length !== size || !dataset.samples.every(validSample) ||
        new Set(dataset.samples.map((sample) => sample.clip_id)).size !== size ||
        !styles.every((style) => validAudio(dataset.references?.[style]))) {
      throw new Error("manifest");
    }
    welcome();
  } catch {
    app.setAttribute("aria-busy", "false");
    app.textContent = "평가 자료를 불러올 수 없습니다. 연구자에게 접속 주소와 평가 파일을 확인해 달라고 요청해 주세요.";
  }
}

load();
