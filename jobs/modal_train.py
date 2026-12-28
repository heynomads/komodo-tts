"""Example: train the Komodo demo voice on Modal (https://modal.com) with the default-track recipe.

The same steps as training/train_official.sh, packaged as a Modal app. It needs
no account details beyond your own `modal` login. Adapt the names freely.

Recipe (unchanged from our certified pipeline):
  official StyleTTS2 code (yl4579, pinned) + StyleTTS2-LibriTTS epochs_2nd_00020.pth (pinned
  Hugging Face revision), copied to first_stage.pth; train_second.py only
  (second_stage_load_pretrained = true, so stage 1 is skipped); epochs_2nd 20, batch 2,
  max_len 260, diff_epoch 2 / joint_epoch 4, SLM critic min 120 / max 160 /
  batch_percentage 1.0 / scale 0.03 (instrumented: it must fire), lambda_F0 2.5,
  espeak en-us front end, torch 2.0.1 cu118. Renders with render/komodo_session.py
  (sacrificial sentence zero, md5 per-sentence seed, matched styles = 1/2 text-matched
  clip + 1/2 anchor, pitch-centre lock, DSTEPS 10, alpha 0.3, beta 0.7, REFCAP 400).

Data: Hi-Fi TTS (NVIDIA, OpenSLR 109, CC BY 4.0), one reader's "clean" subset, ~150 min,
official transcripts (no ASR), clips 2.5-11.5 s, resampled to 24 kHz mono. Put the
extracted `hi_fi_tts_v0/` folder (with <reader>_manifest_clean_train.json and the wav/
tree) into the data volume yourself, e.g.:
    modal volume put komodo-data /local/hi_fi_tts_v0 /hifitts/hi_fi_tts_v0
Base-weights terms: the LibriTTS checkpoint may be used commercially with
open-access speakers (Hi-Fi TTS readers are); otherwise state that the speech is synthetic.

Phases: prep (CPU) -> train_and_render (one A100-40GB; the function timeout is your cost cap)
Run:    modal run --detach jobs/modal_train.py::main            (from the repo root)
        modal run --detach jobs/modal_train.py::main --skip-prep
Outputs land in the data volume under /komodo/ship/ (probes, checkpoints, renders, logs).
"""
import pathlib

import modal

REPO = pathlib.Path(__file__).resolve().parent.parent
ST2_COMMIT = "5cedc71c333f8d8b8551ca59378bdcc7af4c9529"      # yl4579/StyleTTS2
BASE_REPO = "yl4579/StyleTTS2-LibriTTS"
BASE_REV = "3aa7ba7f8f275ec13dce21682a61494c35089e2a"       # Hugging Face revision
READER, VOICE = "6097", "komodo"      # Hi-Fi TTS reader id; clip-name prefix (provenance tag)
TARGET_MIN = 150
GPU = "A100"                          # 40 GB
GPU_TIMEOUT_S = 7 * 3600              # hard cap: the most this job can bill
TRAIN_BUDGET_S = int(5.9 * 3600)      # stop training here, leave time for the final renders
CRITIC_GUARD_S = 45 * 60              # abort if the critic is silent this long AFTER joint training began
REFCAP = 400

app = modal.App("komodo-train")
data = modal.Volume.from_name("komodo-data", create_if_missing=True)
hf = modal.Volume.from_name("komodo-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "espeak-ng", "libsndfile1", "build-essential", "procps")
    .run_commands(
        "pip install -q --upgrade pip setuptools wheel",
        "pip install -q torch==2.0.1 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118",
        "pip install -q soundfile librosa munch pyyaml einops einops-exts tqdm scipy nltk phonemizer-fork "
        "espeakng-loader 'transformers==4.46.3' 'tokenizers<0.21' accelerate matplotlib pandas pydub tensorboard "
        "defusedxml 'numpy<2' soxr huggingface_hub hf_transfer",
        "pip install -q git+https://github.com/resemble-ai/monotonic_align.git",
        f"git clone -q https://github.com/yl4579/StyleTTS2.git /root/st2 && cd /root/st2 && git checkout -q {ST2_COMMIT}",
        "cd /tmp && python -c \"import torch,torchaudio,phonemizer,nltk,monotonic_align;print('deps ok',torch.__version__)\"",
        "python -c \"import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)\"",
    )
    .env({"HF_HOME": "/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "HOME": "/root", "PYTHONPATH": "/root/st2"})
    .add_local_dir(REPO / "configs", "/root/komodo/configs")
    .add_local_dir(REPO / "patches", "/root/komodo/patches")
    .add_local_dir(REPO / "render", "/root/komodo/render")
    .add_local_dir(REPO / "training", "/root/komodo/training")
    .add_local_dir(REPO / "gates", "/root/komodo/gates")
)
K = "/root/komodo"

# General-purpose demo texts (one per style), rendered with narration pacing
DEMO = {
    "story": "The storm had passed by the time we reached the harbour. Nobody spoke. The boats were still there, "
             "every single one of them, rocking gently as if nothing had happened at all.",
    "explainer": "Here is the surprising part. A model with only a few billion parameters can now read a page aloud "
                 "so naturally that most listeners cannot tell it apart from a person.",
    "assistant": "Sure, I can help with that. Your flight leaves at seven forty in the morning, so I would head to the "
                 "airport around five thirty, just to be safe.",
    "energetic": "This is it, the moment we have all been waiting for! Doors open at nine, the first hundred people get "
                 "in free, and trust me, you do not want to miss this.",
    "question": "Wait, you are telling me the whole thing was built by one person? In how long?",
    "long": "There is a particular kind of silence that settles over a city just before dawn. The traffic has not yet "
            "begun, the bakeries are only now turning on their ovens, and for a few minutes the streets belong to the "
            "people who chose to be awake. I used to walk through those streets on my way to work, past the closed "
            "shops and the sleeping cafes, and I would try to guess which windows would light up first. It became a "
            "small game, and like most small games, it taught me something I did not expect. I learned that every "
            "street has its own rhythm. Some wake all at once, as if someone had flipped a switch. Others come alive "
            "one window at a time, slowly, almost reluctantly. And some streets never really sleep at all.",
}
# One calm, slow piece rendered with the renderer's default (slow) pacing
CALM = ("Take a slow breath in, and let it go. Notice the weight of your hands, resting where they are. "
        "Allow your shoulders to soften. There is nothing you need to do right now. Pause. "
        "Breathe in gently, and breathe out a little longer. Let the next thought come and go, like a cloud.")
NARRATION_PACING = {"GAP_SENT_S": "0.45", "GAP_OPEN_S": "0.3", "GAP_CUE_S": "1.2"}


@app.function(image=image, volumes={"/data": data}, cpu=8, memory=16384, timeout=3600)
def prep():
    """Hi-Fi TTS reader -> /root/work (clips + metadata.json) -> espeak lists in /root/tr; both to the volume."""
    import json
    import os
    import shutil
    import subprocess
    r1 = subprocess.run(["python", f"{K}/training/official_corpus.py", "hifitts",
                         "--root", "/data/hifitts/hi_fi_tts_v0", "--reader", READER, "--minutes", str(TARGET_MIN),
                         "--out", "/root/work", "--prefix", VOICE], capture_output=True, text=True)
    r2 = subprocess.run(["python", f"{K}/configs/styletts2_libritts/prep_espeak.py",
                         "--metadata-json", "/root/work/metadata.json", "--clips", "/root/work/originals",
                         "--out", "/root/tr", "--lang", "en-us"],
                        capture_output=True, text=True, cwd="/root/st2", env={**os.environ, "ST2_DIR": "/root/st2"})
    ok = r1.returncode == 0 and r2.returncode == 0
    clips = len(json.load(open("/root/work/metadata.json"))) if r1.returncode == 0 else 0
    out = {"clips": clips, "corpus_rc": r1.returncode, "prep_rc": r2.returncode,
           "corpus_tail": (r1.stdout + r1.stderr)[-600:], "prep_tail": (r2.stdout + r2.stderr)[-400:]}
    if ok:
        for d in ("work", "tr"):
            shutil.rmtree(f"/data/komodo/{d}", ignore_errors=True)
            shutil.copytree(f"/root/{d}", f"/data/komodo/{d}")
        json.dump(out, open("/data/komodo/prep_report.json", "w"), indent=1)
        data.commit()
    print(json.dumps(out, indent=1))
    return out


@app.function(image=image, gpu=GPU, volumes={"/data": data, "/hf": hf}, cpu=8, memory=65536, timeout=GPU_TIMEOUT_S)
def train_and_render():
    import glob
    import json
    import os
    import shutil
    import subprocess
    import threading
    import time
    t0 = time.time()
    V = "/data/komodo"
    for d in ("probes", "ckpts", "renders"):
        os.makedirs(f"{V}/ship/{d}", exist_ok=True)
    log = open(f"{V}/ship/job.log", "a")

    def say(m):
        line = f"[{time.strftime('%H:%M:%S')} +{int(time.time() - t0)}s] {m}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    # 1) base weights (public, pinned revision) into the official folder layout
    from huggingface_hub import hf_hub_download
    os.makedirs("/root/st2/Models/LibriTTS", exist_ok=True)
    for f in ("Models/LibriTTS/epochs_2nd_00020.pth", "Models/LibriTTS/config.yml"):
        shutil.copyfile(hf_hub_download(BASE_REPO, f, revision=BASE_REV), f"/root/st2/{f}")
    hf.commit()
    # 2) prepared corpus -> local disk (never train from a network volume)
    for d in ("work", "tr"):
        shutil.copytree(f"{V}/{d}", f"/root/{d}", dirs_exist_ok=True)
    say(f"corpus local: {len(os.listdir('/root/work/originals'))} clips")
    # 3) champion config + critic instrumentation + stage-1 skip
    env = dict(os.environ, ST2_DIR="/root/st2", KOMODO_TRAIN_DIR="/root/tr", EPOCHS_1ST="8", EPOCHS_2ND="20",
               MAXLEN="260", LAMBDA_F0="2.5", SLM_MINLEN="120", SLM_MAXLEN="160", SLM_BP="1.0", SLM_SCALE="0.03")
    r = subprocess.run(["python", f"{K}/configs/styletts2_libritts/make_config.py"], env=env,
                       capture_output=True, text=True, cwd="/root/st2")
    say("cfg: " + (r.stdout + r.stderr)[-400:])
    assert "CFG_OK" in r.stdout, "config generation failed"
    r = subprocess.run(["python", f"{K}/patches/instrument_slm_critic.py", "/root/st2"], capture_output=True, text=True)
    say("patch: " + (r.stdout + r.stderr)[-200:])
    assert "instrumented" in r.stdout, "critic instrumentation failed"
    os.makedirs("/root/tr/logs", exist_ok=True)
    shutil.copyfile("/root/st2/Models/LibriTTS/epochs_2nd_00020.pth", "/root/tr/logs/first_stage.pth")
    import yaml
    joint = yaml.safe_load(open("/root/tr/config.yml"))["loss_params"]["joint_epoch"]

    stop = threading.Event()
    s2log = "/root/s2.log"
    open(s2log, "w").close()

    def render(ckpt, text_file, out_dir, metadata="/root/work/metadata.json", extra=None, timeout=900):
        e = dict(os.environ, REF_PREFIX=f"{VOICE}_", JITTER="0", ESPEAK_LANG="en-us", STYLEMODE="matched",
                 CKPT=ckpt, CFG="/root/tr/config.yml", OUT=out_dir, SESSION_TXT=text_file, ST2DIR="/root/st2",
                 METADATA=metadata, CLIPS_DIR="/root/work/originals")
        e.update(extra or {})
        os.makedirs(out_dir, exist_ok=True)
        rr = subprocess.run(["python", f"{K}/render/komodo_session.py"], env=e, capture_output=True, text=True,
                            timeout=timeout, cwd="/root/st2")
        return (rr.stdout + rr.stderr)[-600:]

    def watcher():  # probe every finished checkpoint, ship it, heartbeat, budget and critic guards
        seen, joint_start = set(), None
        while not stop.is_set():
            cks = sorted(glob.glob("/root/tr/logs/epoch_2nd_*.pth"))
            for ck in cks[:-1]:  # the newest may still be writing
                name = os.path.basename(ck)[:-4]
                if name in seen:
                    continue
                seen.add(name)
                try:
                    tail = render(ck, f"{K}/render/texts/probe_en.txt", f"/root/probes/{name}")
                    for f in glob.glob(f"/root/probes/{name}/*.wav"):
                        shutil.copyfile(f, f"{V}/ship/probes/{name}__{os.path.basename(f)}")
                    say(f"probe {name}: {tail.strip().splitlines()[-2:] if tail.strip() else 'no output'}")
                except Exception as ex:
                    say(f"probe {name} failed: {ex}")
                shutil.copyfile(ck, f"{V}/ship/ckpts/{name}.pth")
                for old in sorted(glob.glob(f"{V}/ship/ckpts/epoch_2nd_*.pth"))[:-3]:  # keep the newest three
                    os.remove(old)
            text = open(s2log, errors="ignore").read()
            fires = text.count("SLMADV_FIRED")
            open(f"{V}/ship/s2_tail.log", "w").write(text[-1500:])
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip()
            open(f"{V}/ship/heartbeat.txt", "w").write(
                f"{time.strftime('%H:%M:%S')} +{int(time.time() - t0)}s gpu={gpu} critic_fire_lines={fires} "
                f"ckpts={len(cks)}\n")
            data.commit()
            if time.time() - t0 > TRAIN_BUDGET_S:
                say("training budget reached: stopping train_second (the latest checkpoint is kept)")
                subprocess.run(["pkill", "-f", "train_secon[d].py"])
            # schedule-aware critic guard: the critic can only fire once joint training has begun,
            # i.e. after checkpoint epoch (joint - 1) was saved. A wall-clock guard from job start
            # kills healthy runs whose first joint epoch begins later than the guard.
            if joint_start is None and os.path.exists(f"/root/tr/logs/epoch_2nd_{joint - 1:05d}.pth"):
                joint_start = time.time()
                say(f"joint training began (epoch {joint}); critic guard armed")
            if joint_start and fires == 0 and time.time() - joint_start > CRITIC_GUARD_S:
                say(f"critic silent {CRITIC_GUARD_S // 60} min into joint training: aborting (recipe guard)")
                subprocess.run(["pkill", "-f", "train_secon[d].py"])
            stop.wait(180)

    th = threading.Thread(target=watcher, daemon=True)
    th.start()
    say("=== TRAIN stage 2 only (champion recipe) ===")
    with open(s2log, "a") as lf:
        rc = subprocess.run(["python", "train_second.py", "--config_path", "/root/tr/config.yml"],
                            stdout=lf, stderr=subprocess.STDOUT, cwd="/root/st2").returncode
    time.sleep(5)
    stop.set()
    th.join(timeout=1200)
    fires = open(s2log, errors="ignore").read().count("SLMADV_FIRED")
    cks = sorted(glob.glob("/root/tr/logs/epoch_2nd_*.pth"))
    say(f"s2 rc={rc} critic_fire_lines={fires} ckpts={len(cks)}")
    if fires < 1000:
        say(f"WARNING: only {fires} critic fire lines (under 1,000)")
    shutil.copyfile(s2log, f"{V}/ship/s2.log")
    if not cks or fires == 0:
        data.commit()
        raise RuntimeError("no stage-2 checkpoint" if not cks else "the SLM critic never fired")
    final = cks[-1]
    if len(cks) > 1 and os.path.getsize(final) < 0.9 * os.path.getsize(cks[-2]):
        final = cks[-2]  # newest truncated by a crash mid-save
    shutil.copyfile(final, f"{V}/ship/ckpts/{os.path.basename(final)}")
    shutil.copyfile("/root/tr/config.yml", f"{V}/ship/config.yml")
    # 4) final renders: REFCAP (style references from the first 400 clips), narration pacing for the
    #    six general styles, the renderer's default slow pacing for the calm piece
    meta = json.load(open("/root/work/metadata.json"))
    json.dump(meta[:REFCAP] if len(meta) > REFCAP else meta, open("/root/work/metadata_refs.json", "w"))
    for name, text in {**DEMO, "calm": CALM}.items():
        open(f"/root/demo_{name}.txt", "w").write(text)
        pacing = None if name == "calm" else NARRATION_PACING
        say(f"render {name}: " + render(final, f"/root/demo_{name}.txt", f"/root/renders/{name}",
                                       "/root/work/metadata_refs.json", pacing, 1800)[-300:])
    r = subprocess.run(["python", f"{K}/gates/burst_gate.py", *sorted(glob.glob("/root/renders/*/session.wav"))],
                       capture_output=True, text=True)
    say("burst report:\n" + r.stdout)
    for f in glob.glob("/root/renders/*/*.wav"):
        shutil.copyfile(f, f"{V}/ship/renders/{f.split('/')[-2]}__{os.path.basename(f)}")
    data.commit()
    say(f"DONE in {int(time.time() - t0)} s")
    return open(f"{V}/ship/job.log").read()[-3000:]


@app.local_entrypoint()
def main(skip_prep: bool = False):
    if not skip_prep:
        out = prep.remote()
        if out["corpus_rc"] != 0 or out["prep_rc"] != 0 or out["clips"] < 600:
            raise SystemExit(f"prep failed: {out}")
    print(train_and_render.remote())
