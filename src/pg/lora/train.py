"""5단계 LoRA 학습: SD 1.5 인페인팅 UNet 어텐션에만 LoRA (글자 인코더·VAE 고정).

입력 9채널 = 잡음 latent(정답) + 마스크(64×64) + 가린 그림 latent(입력 crop × (1-마스크)), 잡음 예측 MSE.
저장은 diffusers save_lora_weights 형식 → 처리(pg.models.get_sd_inpaint)의 load_lora_weights로 그대로 읽힌다.

torch·diffusers·peft가 필요한 부분은 함수 안에서 import (PC 테스트는 그 밖의 순수 함수만).
"""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

from pg.config import project_path
from pg.lora import data as D


def tcfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return ((cfg.get("lora", {}) or {}).get("train", {}) or {})


def save_steps(total: int, every: int) -> list[int]:
    """저장·검증할 단계 (마지막 단계는 항상 포함)."""
    s = list(range(every, total + 1, every)) if every > 0 else []
    if total not in s:
        s.append(total)
    return s


def lr_factor(step: int, warmup: int) -> float:
    """선형 워밍업 후 고정."""
    return 1.0 if warmup <= 0 else min(1.0, (step + 1) / warmup)


def lora_config_kwargs(t: dict[str, Any]) -> dict[str, Any]:
    return {"r": int(t.get("rank", 16)), "lora_alpha": int(t.get("alpha", 16)), "init_lora_weights": "gaussian",
            "target_modules": list(t.get("target_modules", ["to_q", "to_k", "to_v", "to_out.0"]))}


def prompt_table(rows: Sequence[dict[str, Any]]) -> tuple[list[str], list[int]]:
    """샘플 문장 → (고유 문장 목록, 샘플별 번호). 문장 임베딩은 고유 문장만 한 번 계산."""
    prompts: list[str] = []
    idx = []
    for r in rows:
        p = r.get("prompt", "")
        if p not in prompts:
            prompts.append(p)
        idx.append(prompts.index(p))
    return prompts, idx


def load_pair(row: dict[str, Any], root: Path, size: int, flip: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """manifest 한 줄 → (정답 -1~1 (3,H,W), 가린 입력 -1~1 (3,H,W), 마스크 0/1 (1,H,W)) float32.
    가린 입력 = 입력 crop × (1-마스크) — 구멍은 0(회색), diffusers 인페인팅 파이프라인과 같은 방식."""
    def rgb(p: str) -> np.ndarray:
        with Image.open(root / p) as im:
            im = im.convert("RGB")
            if im.size != (size, size):
                im = im.resize((size, size), Image.BICUBIC)
            return np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    with Image.open(root / row["mask"]) as im:
        im = im.convert("L")
        if im.size != (size, size):
            im = im.resize((size, size), Image.NEAREST)
        m = (np.asarray(im) > 127).astype(np.float32)
    img, tgt = rgb(row["image"]), rgb(row["target"])
    if flip:
        img, tgt, m = img[:, ::-1], tgt[:, ::-1], m[:, ::-1]
    masked = img * (1.0 - m[..., None])
    chw = lambda a: np.ascontiguousarray(a.transpose(2, 0, 1))   # noqa: E731
    return chw(tgt), chw(masked), np.ascontiguousarray(m[None])


def val_rows(data_dir: Path, n: int) -> list[dict[str, Any]]:
    p = data_dir / "val.jsonl"
    return D.read_manifest(p)[:n] if p.exists() else []


def _label_font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def grid(rows: Sequence[Sequence[Image.Image]], headers: Sequence[str], cell: int = 256) -> Image.Image:
    """줄마다 그림 여러 장 → 표 그림 (맨 위에 열 제목)."""
    ncol = max((len(r) for r in rows), default=len(headers))
    head = 28
    sheet = Image.new("RGB", (cell * ncol, head + cell * len(rows)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    f = _label_font(18)
    for j, h in enumerate(headers):
        d.text((j * cell + 6, 4), h, fill=(0, 0, 0), font=f)
    for i, r in enumerate(rows):
        for j, im in enumerate(r):
            sheet.paste(im.convert("RGB").resize((cell, cell)), (j * cell, head + i * cell))
    return sheet


def promote_final(step_dir: Path, final_dir: Path) -> Path:
    """마지막(또는 고른) 단계 폴더를 final/로 복사 (config process.replace.lora_path가 가리키는 곳)."""
    final_dir.mkdir(parents=True, exist_ok=True)
    for p in step_dir.iterdir():
        if p.is_file():
            shutil.copy2(p, final_dir / p.name)
    (final_dir / "FROM.txt").write_text(step_dir.name + "\n", encoding="utf-8")
    return final_dir


# ---------------- 학습 (파드 H200 / 노트북 8GB, GPU) ----------------

class ManifestDataset:
    """manifest 샘플 → (정답, 가린 입력, 마스크, 문장 번호) 텐서. 모듈 맨 위에 둔다
    (Windows의 DataLoader worker는 spawn이라 함수 안 클래스는 넘길 수 없음)."""

    def __init__(self, rows: Sequence[dict[str, Any]], pidx: Sequence[int], root: Path, size: int, hflip: float):
        self.rows, self.pidx, self.root, self.size, self.hflip = list(rows), list(pidx), Path(root), size, hflip

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        import torch
        flip = float(torch.rand(1).item()) < self.hflip            # worker마다 torch 시드가 다름
        tgt, masked, m = load_pair(self.rows[i], self.root, self.size, flip)
        return torch.from_numpy(tgt), torch.from_numpy(masked), torch.from_numpy(m), self.pidx[i]


def speed_report(steps: int, seconds: float, peak_gb: float, reserved_gb: float, full_steps: int,
                 limit_gb: Optional[float] = None) -> str:
    """--steps 20 같은 빠른 확인 뒤 한 줄: 최대 GPU 메모리, 초당 단계, 전체 예상 시간."""
    sps = steps / seconds if seconds > 0 else 0.0
    eta = full_steps / sps / 60 if sps > 0 else float("inf")
    s = (f"속도·메모리: {steps}단계 {seconds:.0f}초 = {sps:.3f}단계/초, 최대 GPU 메모리 {peak_gb:.2f}GB "
         f"(예약 {reserved_gb:.2f}GB), 전체 {full_steps}단계 예상 {eta:.0f}분 (검증 그림 시간 제외)")
    if limit_gb:
        verdict = "들어감" if reserved_gb <= limit_gb * 0.95 else "넘침 위험"
        s += f" → {verdict} (GPU {limit_gb:.1f}GB 기준)"
    return s


def train(cfg: dict[str, Any], log: Callable[[str], None] = print, steps: Optional[int] = None,
          validate: bool = True) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from diffusers import (AutoencoderKL, DDPMScheduler, StableDiffusionInpaintPipeline,
                           UNet2DConditionModel)
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    from transformers import CLIPTextModel, CLIPTokenizer

    from pg.models import available_cpus

    t = tcfg(cfg)
    d = D.dcfg(cfg)
    rcfg = ((cfg.get("process", {}) or {}).get("replace", {}) or {})
    model = str(t.get("model", rcfg.get("model")))
    full_steps = int(t.get("steps", 4000))
    total = int(steps or full_steps)
    every = int(t.get("save_every", 1000))
    bs = int(t.get("batch", 8))
    accum = max(1, int(t.get("grad_accum", 1)))
    size = int(d.get("size", 512))
    data_dir = project_path(d.get("out_dir", "data_ext/lora/korean_v1"))
    out_dir = project_path(t.get("out_dir", "models/lora/korean_v1"))
    log_dir = project_path(t.get("log_dir", "outputs/lora/korean_v1"))
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    rows = D.read_manifest(data_dir / "manifest.jsonl")
    if not rows:
        raise RuntimeError(f"{data_dir}/manifest.jsonl 비어 있음 → scripts/lora_prep.py 먼저")
    prompts, pidx = prompt_table(rows)
    mp = str(t.get("mixed_precision", "bf16"))
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(mp)
    # 고정 가중치(UNet 본체·글자 인코더) 정밀도. fp16이면 메모리 절반 (LoRA 파라미터는 항상 fp32)
    wdt = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(str(t.get("weight_dtype", "fp32")), torch.float32)
    attention = str(t.get("attention", "sdpa"))
    dev = "cuda"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU 없음 (torch.cuda.is_available() False) → CUDA용 torch 설치 확인")
    torch.manual_seed(int(t.get("seed", 42)))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

    log(f"GPU {torch.cuda.get_device_name(0)} ({gpu_gb:.1f}GB), 모델 {model}")
    log(f"샘플 {len(rows)}개 (A {sum(r['kind'] == 'A' for r in rows)}, B {sum(r['kind'] == 'B' for r in rows)}), "
        f"단계 {total}, 배치 {bs} × 누적 {accum} = {bs * accum}, 정밀도 {mp}, 고정 가중치 {str(wdt).split('.')[-1]}, "
        f"어텐션 {attention}, checkpointing {bool(t.get('gradient_checkpointing', False))}")
    tok = CLIPTokenizer.from_pretrained(model, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(model, subfolder="text_encoder", variant="fp16", torch_dtype=wdt).to(dev).eval()
    # VAE는 fp32 (fp16 VAE는 가끔 NaN·검은 그림). 약 0.3GB
    vae = AutoencoderKL.from_pretrained(model, subfolder="vae", variant="fp16", torch_dtype=torch.float32).to(dev).eval()
    unet = UNet2DConditionModel.from_pretrained(model, subfolder="unet", variant="fp16", torch_dtype=wdt)
    sched = DDPMScheduler.from_pretrained(model, subfolder="scheduler")
    te.requires_grad_(False)
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(**lora_config_kwargs(t)))
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:                                            # LoRA는 fp32로 학습 (fp16 기울기 손실 방지)
        p.data = p.data.float()
    unet.to(dev)
    if t.get("gradient_checkpointing"):
        unet.enable_gradient_checkpointing()
    if attention == "slicing":
        unet.set_attention_slice("auto")
    log(f"LoRA 학습 파라미터 {sum(p.numel() for p in params) / 1e6:.2f}M (랭크 {t.get('rank')}, alpha {t.get('alpha')})")
    sf = float(vae.config.scaling_factor)
    pred_type = sched.config.get("prediction_type", "epsilon")

    with torch.no_grad():
        ids = tok(prompts, padding="max_length", max_length=tok.model_max_length, truncation=True,
                  return_tensors="pt").input_ids.to(dev)
        emb_table = te(ids)[0].to(wdt)                          # (문장 수, 77, 768)

    nw = max(0, min(int(t.get("num_workers", 8)), available_cpus() - 1))
    ds = ManifestDataset(rows, pidx, data_dir, size, float(t.get("hflip", 0.5)))
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True, num_workers=nw,
                                     pin_memory=True, persistent_workers=nw > 0)
    opt = torch.optim.AdamW(params, lr=float(t.get("lr", 1e-4)), weight_decay=1e-2)
    warm = int(t.get("warmup", 100))
    lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, warm))
    scaler = torch.cuda.amp.GradScaler(enabled=(mp == "fp16"))

    # 검증 준비
    vrows = val_rows(data_dir, int(t.get("val_images", 8))) if validate else []
    neg = str(rcfg.get("negative", ""))
    vprompt = str(d.get("prompt_b", ""))
    pipe = None
    if vrows:
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            model, unet=unet, vae=vae, text_encoder=te, tokenizer=tok, variant="fp16", torch_dtype=wdt,
            safety_checker=None, requires_safety_checker=False)
        pipe.set_progress_bar_config(disable=True)
        if attention == "slicing":
            pipe.enable_attention_slicing()
    base_imgs: list[Image.Image] = []

    def run_val(lora_on: bool) -> list[Image.Image]:
        out = []
        unet.eval()
        if lora_on:
            unet.enable_adapters()
        else:
            unet.disable_adapters()
        for k, r in enumerate(vrows):
            img = Image.open(data_dir / r["image"]).convert("RGB")
            msk = Image.open(data_dir / r["mask"]).convert("L")
            g = torch.Generator(device=dev).manual_seed(int(t.get("val_seed", 1234)) + k)
            with torch.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                res = pipe(prompt=vprompt, negative_prompt=neg, image=img, mask_image=msk, height=size, width=size,
                           num_inference_steps=int(t.get("val_steps", 30)), guidance_scale=7.5, generator=g)
            out.append(res.images[0])
        unet.enable_adapters()
        for p in params:                                         # 어댑터를 다시 켜면 학습 대상 표시도 복구
            p.requires_grad_(True)
        unet.train()
        torch.cuda.empty_cache()
        return out

    def save(step: int, loss: float) -> Path:
        nonlocal base_imgs
        sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
        sdir = out_dir / f"step_{step:04d}"
        StableDiffusionInpaintPipeline.save_lora_weights(save_directory=str(sdir), unet_lora_layers=sd,
                                                         safe_serialization=True)
        info = {"step": step, "loss_recent": loss, "samples": len(rows), "model": model, "train": t,
                "prompts": prompts}
        (sdir / "train_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        if vrows:
            if not base_imgs:
                base_imgs = run_val(False)
            lora_imgs = run_val(True)
            rows_img = [[Image.fromarray(D.overlay(np.asarray(Image.open(data_dir / r["image"]).convert("RGB")),
                                                   np.asarray(Image.open(data_dir / r["mask"]).convert("L")) > 127)),
                         b, l] for r, b, l in zip(vrows, base_imgs, lora_imgs)]
            grid(rows_img, ["input + mask", "base SD", f"LoRA step {step}"]).save(
                log_dir / f"val_step_{step:04d}.jpg", quality=88)
        return sdir

    marks = set(save_steps(total, every))
    step, micro, t0, recent = 0, 0, time.time(), []
    t_train = 0.0                                                # 검증·저장 시간을 뺀 학습 시간
    jl = open(log_dir / "train_log.jsonl", "a", encoding="utf-8")
    unet.train()
    last_dir: Optional[Path] = None
    le = int(t.get("log_every", 25))
    opt.zero_grad(set_to_none=True)
    tick = time.time()
    while step < total:
        for tgt, masked, m, pi in dl:
            tgt, masked, m = tgt.to(dev, non_blocking=True), masked.to(dev, non_blocking=True), m.to(dev)
            with torch.no_grad():
                lat = vae.encode(tgt).latent_dist.sample() * sf
                mlat = vae.encode(masked).latent_dist.mode() * sf
                mm = F.interpolate(m, size=lat.shape[-2:])
                enc = emb_table[pi.to(dev)]
            noise = torch.randn_like(lat)
            ts = torch.randint(0, sched.config.num_train_timesteps, (lat.shape[0],), device=dev).long()
            noisy = sched.add_noise(lat, noise, ts)
            inp = torch.cat([noisy, mm, mlat], dim=1).to(wdt)
            target = sched.get_velocity(lat, noise, ts) if pred_type == "v_prediction" else noise
            with torch.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                pred = unet(inp, ts, enc).sample
            loss = F.mse_loss(pred.float(), target.float())
            scaler.scale(loss / accum).backward()
            micro += 1
            recent.append(float(loss.item()))
            recent = recent[-100 * accum:]
            if micro % accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, float(t.get("grad_clip", 1.0)))
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            lr_sched.step()
            step += 1
            if not math.isfinite(float(np.mean(recent[-accum:]))):
                raise RuntimeError(f"손실이 NaN/inf (단계 {step}) → mixed_precision을 바꾸거나 lr을 낮춰 다시")
            if step % le == 0 or step == 1 or step == total:
                t_train += time.time() - tick
                tick = time.time()
                rec = {"step": step, "loss": round(float(np.mean(recent[-le * accum:])), 5),
                       "loss100": round(float(np.mean(recent)), 5), "lr": opt.param_groups[0]["lr"],
                       "it_s": round(step / max(t_train, 1e-6), 3),
                       "eta_min": round(t_train / step * (total - step) / 60, 1),
                       "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                       "gpu_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2)}
                jl.write(json.dumps(rec) + "\n")
                jl.flush()
                log(f"단계 {step}/{total} 손실 {rec['loss']:.4f} (최근100 {rec['loss100']:.4f}) lr {rec['lr']:.2e} "
                    f"{rec['it_s']}단계/초 남은 {rec['eta_min']}분 GPU {rec['gpu_gb']}GB")
            if step in marks:
                t_train += time.time() - tick
                last_dir = save(step, float(np.mean(recent)))
                tick = time.time()
                log(f"저장: {last_dir}" + (f" (검증 그림 {log_dir / f'val_step_{step:04d}.jpg'})" if vrows else ""))
            if step >= total:
                break
    jl.close()
    peak = torch.cuda.max_memory_allocated() / 1e9
    reserved = torch.cuda.max_memory_reserved() / 1e9
    report = speed_report(step, t_train, peak, reserved, full_steps, gpu_gb)
    log(report)
    final = promote_final(last_dir, out_dir / "final") if (last_dir and total == full_steps) else None
    mins = (time.time() - t0) / 60
    log(f"학습 끝: {mins:.1f}분" + (f", final ← {last_dir.name}" if final else " (빠른 확인이라 final 안 만듦)"))
    return {"steps": step, "minutes": round(mins, 1), "loss100": round(float(np.mean(recent)), 5),
            "final": str(final) if final else None, "samples": len(rows), "peak_gb": round(peak, 2),
            "reserved_gb": round(reserved, 2), "steps_per_s": round(step / max(t_train, 1e-6), 3),
            "report": report}
